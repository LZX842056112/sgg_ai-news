from collections import defaultdict
from transformers import AutoTokenizer, DataCollatorForSeq2Seq, DataCollatorWithPadding
from datasets import load_dataset, ClassLabel, load_from_disk
import sys
from pathlib import Path
import logging

# 将配置模块所在目录加入系统路径以便导入
src_path = Path(__file__).parent.parent
sys.path.append(str(src_path))
from configuration import config  # 导入刚才定义的 config

# 配置日志系统，方便在控制台输出带时间戳的信息
logging.basicConfig(encoding="utf-8",
                    level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S"
                    )
logger = logging.getLogger(__file__)


def process_data():
    """预处理并缓存数据集的主函数"""
    # 从本地 csv 读取全部新闻数据
    all_dataset = load_dataset('csv', data_files=[str(config.DATA_PATH / 'raw' / 'news.csv')])
    # 加载 BART 的中文分词器
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_PATH / 'bart-base-chinese')
    # 定义分类任务的标签体系（共7类）
    category_label = ClassLabel(names=["财经", "社会", "教育", "科技", "时政", "体育", "游戏"])

    # 定义数据映射（转换）函数
    def _map_fn(batch, task_type):
        # 1. 无论什么任务，都要对新闻正文 "text" 进行分词和截断
        tokenized_batch = tokenizer(
            batch["text"],
            truncation=True,
            max_length=config.MAX_INPUT_LENGTH,
        )

        # 2. 如果是分类任务
        if task_type == "category":
            # 将字符串的分类名转化为对应的整数 ID
            tokenized_batch["labels"] = [category_label.str2int(cat) for cat in batch["category"]]

        # 3. 如果是摘要任务（生成任务）
        elif task_type == "summary":
            # tokenized_labels = tokenizer(
            #     batch["summary"],
            #     truncation = True,
            #     max_length = config.MAX_INPUT_LENGTH,
            #     # padding="max_length",  # 保持 batch 内长度一致
            # )
            # labels = [
            #     [(label if label != tokenizer.pad_token_id else -100) for label in label_seq]
            #     for label_seq in tokenized_labels["input_ids"]
            # ]
            # return {
            # "input_ids":tokenized_batch["input_ids"],
            # "attention_mask":tokenized_batch["attention_mask"],
            # "labels" : labels
            # }
            # 过滤掉 summary 为空的样本
            valid_indices = [i for i, s in enumerate(batch["summary"]) if s and isinstance(s, str) and s.strip()]
            if not valid_indices:
                return {}  # 跳过这个 batch

            texts = [batch["text"][i] for i in valid_indices]
            summaries = [batch["summary"][i] for i in valid_indices]

            model_inputs = tokenizer(
                texts,
                truncation=True,
                max_length=config.MAX_INPUT_LENGTH,
            )

            # with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                summaries,
                truncation=True,
                max_length=config.MAX_INPUT_LENGTH,
            )

            model_inputs["labels"] = labels["input_ids"]
            return model_inputs

    category_dataset = all_dataset.map(_map_fn, batched=True, remove_columns=["category", "text", "summary"],
                                       fn_kwargs={"task_type": "category"})
    summary_dataset = all_dataset.map(_map_fn, batched=True, remove_columns=["category", "text", "summary"],
                                      fn_kwargs={"task_type": "summarize"})

    category_data = category_dataset['train'].train_test_split(test_size=config.TEST_DATA_RATIO)
    category_train_val = category_data["train"].train_test_split(train_size=0.8 / 0.9)
    category_data["train"], category_data["valid"] = category_train_val["train"], category_train_val["test"]
    category_data.save_to_disk(config.DATA_PATH / 'processed' / 'category')

    summary_data = summary_dataset['train'].train_test_split(test_size=config.TEST_DATA_RATIO)
    summary_train_val = summary_data["train"].train_test_split(train_size=0.8 / 0.9)
    summary_data["train"], summary_data["valid"] = summary_train_val["train"], summary_train_val["test"]
    summary_data.save_to_disk(config.DATA_PATH / 'processed' / 'summary')


def get_dataloader(split="train", tokenizer=None, task_type=None, select_num=None, batch_size=None):
    """根据任务类型，加载已处理好的磁盘数据并返回 DataLoader"""
    from torch.utils.data import DataLoader
    from datasets import load_from_disk
    from transformers import DataCollatorWithPadding, DataCollatorForTokenClassification
    # 获取缓存到磁盘的数据集路径
    data_path = str(config.DATA_PATH / 'processed' / task_type / split)
    # 如果指定了 select_num，则只取前几条数据（通常用于快速测试或 debug）
    if select_num:
        dataset = load_from_disk(dataset_path=data_path).select(range(select_num))
    else:
        dataset = load_from_disk(dataset_path=data_path)

    # 根据不同任务选择不同的 DataCollator（数据补齐器，用于动态 Padding 到 batch 内最长长度）
    # data_collator = DataCollatorWithPadding(tokenizer,padding=True,return_tensors='pt') # 使用这个没有对label进行pad，导致无法构建torch张量
    if task_type == "category":
        # 分类任务只需要补齐 input_ids
        data_collator = DataCollatorWithPadding(tokenizer, padding=True, return_tensors='pt')
    elif task_type == "summary":
        # 摘要任务是 Seq2Seq，不仅要补齐 input_ids，还要补齐 labels
        # 并且为了在计算损失时不计算 padding 部分，它会自动将 label 的 padding 填充为 -100
        # 这里会对label进行填充，填充完成后，在进行forward时，需要判断哪里填充了-100，然后使用pad_token_id来进行填充构造
        data_collator = DataCollatorForSeq2Seq(tokenizer, padding=True, return_tensors='pt')
    else:
        raise ValueError("task type WRONG")
    # 构造 PyTorch 的数据加载器
    # data_collator = DataCollatorForTokenClassification(tokenizer,padding=True,return_tensors='pt')
    data_loader = DataLoader(dataset, batch_size=config.BATCH_SIZE if not batch_size else batch_size, shuffle=True,
                             collate_fn=data_collator)
    return data_loader


def test_get_data():
    data_loader = get_dataloader(split="valid",
                                 tokenizer=AutoTokenizer.from_pretrained(
                                     str(config.PRETRAINED_PATH / 'bart-base-chinese')), task_type="category")
    # print(len(data_loader))
    for data in data_loader:
        print(data)


if __name__ == '__main__':
    process_data()
    test_get_data()
