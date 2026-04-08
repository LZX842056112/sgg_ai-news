import torch
import random
import numpy as np


class Config:
    # 原始数据集的文件路径
    DATA_PATH = "../data/raw/news.csv"
    # 新闻分类的类别列表，共7个类别
    CATEGORY_LIST = ["财经", "社会", "教育", "科技", "时政", "体育", "游戏"]
    # 预训练 BART 模型的本地存放路径
    BART_PATH = "../pretrained/bart-base-chinese"
    # 自动检测是否支持 GPU (CUDA)，不支持则回退使用 CPU
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    TRAIN_RATIO = 0.8
    TEST_RATIO = 0.1
    BATCH_SIZE = 10


def set_seed(seed):
    """设置随机数种子"""
    # 设置 Python 内置 random 模块的随机数种子
    random.seed(seed)
    # 设置 NumPy 的随机数种子，由于 Pandas 底层基于 NumPy，这也会影响 Pandas 的随机采样
    np.random.seed(seed)
    # 设置 PyTorch 的 CPU 随机数种子
    torch.manual_seed(seed)
    # 设置 PyTorch 当前 GPU 的随机数种子
    torch.cuda.manual_seed(seed)
    # 设置 PyTorch 所有可用 GPU 的随机数种子（如果有多个 GPU）
    torch.cuda.manual_seed_all(seed)
