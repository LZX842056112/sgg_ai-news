import torch
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence


def process(
        task,
        data_path,
        max_examples,
        batch_size,
        tokenizer,
        train_ratio=0.8,
        test_ratio=0.1,
        category_list=None,
):
    """数据预处理函数"""

    # 内部函数：对每一批次的数据进行分词和映射操作
    def _map_fn(batch):
        # 使用 tokenizer 对"新闻文本(text)"进行分词，截断至最大长度 1024，并取出 input_ids
        fn = {
            "input_ids": tokenizer(batch["text"], max_length=1024, truncation=True)["input_ids"]
        }
        if task == "summarize":
            # 如果是摘要任务，对"摘要(summary)"目标文本分词，截断至 128
            fn["summary"] = tokenizer(
                batch["summary"], max_length=128, truncation=True
            )["input_ids"]
        elif task == "classify":
            # 如果是分类任务，将字符串类型的类别转化为数字索引
            fn["category"] = [category_map[cat] for cat in batch["category"]]
        return fn

    # 内部函数：用于 DataLoader 拼接同一批次（Batch）中的数据，进行 Padding
    def _collate_fn(batch):
        # 提取 input_ids 转为 Tensor
        input_ids = [torch.tensor(x["input_ids"]) for x in batch]
        # 用 pad_token_id 填充 input_ids，使一个 batch 内的序列长度一致
        input_ids = pad_sequence(input_ids, True, tokenizer.pad_token_id)
        # 生成注意力掩码 (1 表示有效 token，0 表示 padding 的 token)
        attention_mask = (input_ids != tokenizer.pad_token_id).int()

        if task == "summarize":
            # 摘要任务的标签是目标文本的 tokens
            labels = [torch.tensor(x["summary"]) for x in batch]
            # 对标签序列进行 padding，填充值为 -100（在计算交叉熵时默认忽略 -100）
            labels = pad_sequence(labels, True, -100)
        elif task == "classify":
            # 分类任务的标签是类别的数字索引
            labels = torch.tensor([x["category"] for x in batch])

        # 返回组织好的 batch 字典
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    # 根据任务类型配置列名和类别映射
    if task == "classify":
        assert category_list is not None, "缺少分类类别列表参数"
        columns = ["text", "category"]
        category_map = {cat: i for i, cat in enumerate(category_list)}
    elif task == "summarize":
        columns = ["text", "summary"]
    else:
        raise ValueError("任务类型须为 classify 或 summarize")

    # 读取 CSV 文件中需要的列，并丢弃包含空值的行
    df = pd.read_csv(data_path)[columns].dropna()
    # 随机采样，数量不超过文件最大行数和设定的 max_examples
    df = df.sample(min(len(df), max_examples))
    # 转化为 HuggingFace 的 Dataset 格式
    dataset = Dataset.from_pandas(df)

    # 批量应用 map_fn 进行分词映射
    dataset = dataset.map(_map_fn, batched=True)

    # 划分训练、验证、测试集
    train_size = int(dataset.num_rows * train_ratio)
    dataset = dataset.train_test_split(test_size=test_ratio)
    dataset["train"], dataset["valid"] = (
        dataset["train"].train_test_split(train_size=train_size).values()
    )

    # 将切分好的数据集转化为 PyTorch 的 DataLoader，训练集打乱顺序
    return {
        phase: DataLoader(
            dataset=dataset[phase],
            batch_size=batch_size,
            collate_fn=_collate_fn,
            shuffle=(phase == "train"),
        )
        for phase in ["train", "test", "valid"]
    }


if __name__ == "__main__":
    from common import Config
    from transformers import AutoTokenizer

    dataloader = process(
        task="summarize",
        data_path=Config.DATA_PATH,
        train_ratio=Config.TRAIN_RATIO,
        test_ratio=Config.TEST_RATIO,
        max_examples=200,
        batch_size=Config.BATCH_SIZE,
        tokenizer=AutoTokenizer.from_pretrained(Config.BART_PATH),
        category_list=Config.CATEGORY_LIST,
    )
    print(next(iter(dataloader["train"])))
