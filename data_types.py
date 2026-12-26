from dataclasses import dataclass
from typing import Dict, List


@dataclass
class Episode:
    """存储一条轨迹（提示词 + 模型的补全）的详细信息"""
    prompt: str  # 提示词
    full_text: str  # 提示词 + 模型的补全
    prompt_token_ids: List[int]  # 提示词对应的token ids
    response_token_ids: List[int]  # 模型的补全对应的token ids
    is_finished: bool  # 如果是生成<|im_end|>结束的，为True，如果是截断的，为False
    reward: float  # 一条轨迹的奖励得分
    # {
    #   "format_reward": 1.0, # 格式准确性奖励
    #   "accuracy_reward": 1.0, # 答案准确性奖励
    # }
    reward_info: Dict[str, float]


@dataclass
class MiniBatch:
    """每个Step训练所需要的批次数据"""
    prompt: List[str]  # 一批提示词
    prompt_token_ids: List[List[int]]  # 一批提示词的token ids
    ground_truth: List[int]  # 一批问题对应的正确答案
