# 两种方式，一种是使用原生API来进行训练，不自己单写
from transformers.trainer import Trainer, TrainingArguments, EvalPrediction
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, BartForSequenceClassification, \
    DataCollatorWithPadding
from transformers import BartForConditionalGeneration, AutoTokenizer, DataCollatorForSeq2Seq, EarlyStoppingCallback
import sys
from pathlib import Path

file_path = Path(__file__).parent
sys.path.append(str(file_path))
from configuration import config
from datasets import load_from_disk
from evaluate import load
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_PATH / 'bart-base-chinese')


def remove_padding_2d(labels, pad_token_id=-100):
    """清理多维数组中的 padding（-100）标记"""
    cleaned = []
    for row in labels:
        # 只保留不等于 pad_token_id 的有效标签
        cleaned.append(row[row != pad_token_id])
    return cleaned


def eval_metrics(eval_prediction: EvalPrediction) -> dict:
    """定义验证集上的评估指标（宏平均 P/R/F1）"""
    # 拆包预测结果，获取 logits 和真实 labels
    logits, labels = eval_prediction.predictions[0], eval_prediction.label_ids
    # 在最后一维取概率最大的作为预测类别
    preds = np.argmax(logits, axis=-1)
    # 构建掩码，忽略被 padding 填充的 -100 标签
    mask = labels != -100
    # 通过布尔索引，可以自动将结果铺平为一维数组，
    y_true = labels[mask]
    y_pred = preds[mask]
    acc = (y_true == y_pred).mean()  # 计算准确率，正确样本数  / 总样本数
    # 调用 sklearn 计算精确率、召回率、F1
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    outputs_result = {
        "accuracy": float(acc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
    }
    print(outputs_result)
    return outputs_result


def train():
    CATEGORY_LIST = ["财经", "社会", "教育", "科技", "时政", "体育", "游戏"]
    # 构建模型：加载预训练 BART 并在顶部附加一个用于多分类的头
    model = BartForSequenceClassification.from_pretrained(config.PRETRAINED_PATH / 'bart-base-chinese',
                                                          num_labels=len(CATEGORY_LIST))
    train_dataset = load_from_disk(config.DATA_PATH / 'processed' / 'category' / 'train')
    eval_dataset = load_from_disk(config.DATA_PATH / 'processed' / 'category' / 'valid').select(range(500))
    data_collator = DataCollatorWithPadding(tokenizer)
    # 配置训练参数：全盘托管给 Trainer，再也不用手写 loss.backward() 和 optimizer.step()
    training_arguments = TrainingArguments(
        # resume_from_checkpoint=str(config.FINETUNED_PATH / 'checkpoint-17500'),
        output_dir=str(config.FINETUNED_PATH / 'category'),  # 结果保存路径
        overwrite_output_dir=True,
        do_train=True,
        do_eval=True,
        eval_accumulation_steps=20,
        eval_strategy="steps",
        eval_steps=300,  #
        per_device_train_batch_size=config.BATCH_SIZE,  # 训练批次大小
        per_device_eval_batch_size=config.BATCH_SIZE,  # 评估批次大小
        learning_rate=config.LEARNING_RATE,  # 学习率
        num_train_epochs=config.NUM_EPOCHES,  # 轮数
        metric_for_best_model="eval_f1",  # 评估最佳模型的依据：验证集上的 F1
        lr_scheduler_type="linear",  # 学习率衰减策略：线性
        warmup_ratio=0.1,  # 预热比例：前 10% 步数逐步增加学习率
        save_strategy="steps",  # 按照步数保存 checkpoint
        save_steps=200,  # 每 200 步保存一次
        fp16=True,  # 开启半精度计算，极大降低显存占用并加速
        greater_is_better=True,  # 评价指标（F1）是越大越好
    )
    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=eval_metrics,
        data_collator=data_collator
    )
    trainer.train()
    # 最终评估
    final_eval_metrics = trainer.evaluate()
    print(final_eval_metrics)
    # 逻辑：如果最后一次的模型比历史记录最好模型还要好，覆盖保存为 best
    # 获取当前最佳模型的f1分数
    best_metric = getattr(trainer.state, "best_metric", 0.0)
    best_dir = config.FINETUNED_PATH / 'category' / "best"
    # 如果最终验证的f1分数高于之前的最佳分数，则保存为最佳模型
    if final_eval_metrics.get("eval_f1", 0.0) >= best_metric:
        trainer.save_model(best_dir)
        tokenizer.save_pretrained(best_dir)
    # 如果最终模型不是最佳的，则将最佳检查点保存为 best
    else:
        import os
        import shutil
        best_checkpoint = trainer.state.best_model_checkpoint
        if best_checkpoint:
            if os.path.exists(best_dir):
                shutil.rmtree(best_dir)
            shutil.copytree(best_checkpoint, best_dir, dirs_exist_ok=True)
            tokenizer.save_pretrained(best_dir)


if __name__ == '__main__':
    train()
