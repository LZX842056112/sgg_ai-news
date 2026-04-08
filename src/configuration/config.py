# 导入 pathlib 用于跨平台的路径处理
from pathlib import Path

# 获取当前文件所在目录的上一级的上一级，作为项目根目录
ROOT_PATH = Path(__file__).parent.parent.parent

# 定义各类文件/数据的存放路径
DATA_PATH = ROOT_PATH / 'data'  # 数据集根目录
PRETRAINED_PATH = ROOT_PATH / 'pretrained'  # 本地预训练模型存放路径
FINETUNED_PATH = ROOT_PATH / 'finetuned'  # 微调后的模型保存路径
CHECKPOINT_PATH = ROOT_PATH / 'finetuned'  # 训练过程中的检查点保存路径

# 数据处理参数
MAX_INPUT_LENGTH = 1024  # 模型输入文本的最大 Token 长度，超出会截断

# 训练参数（超参数）
NUM_EPOCHES = 3  # 训练轮数（遍历完整数据集的次数）
BATCH_SIZE = 8  # 每个批次送入模型的数据量
LEARNING_RATE = 5e-5  # 学习率，决定权重更新的幅度
TEST_DATA_RATIO = 0.1  # 测试集划分比例 (10%)
WEIGHT_DECAY = 1e-4  # 权重衰减系数，用于 L2 正则化，防止模型过拟合
