import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional

from torch.utils.data import Dataset

from data_types import MiniBatch

SYSTEM_MESSAGE = "你是一个有用的助手。你首先在脑海中思考推理过程，然后为用户提供答案。"

# 用户提问模板
USER_TEMPLATE = (
    "有一道数学题是 <question> {question} </question>，请帮忙解答一下。"
    "在 <think> </think> 标签中展示你的解题过程。"
    "并在 <answer> </answer> 标签中返回答案，例如 <answer>10</answer>。"
)

DATA_DIR = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> List[Dict[str, str]]:
    """读取jsonl数据集"""
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


class GSM8KDataset(Dataset):
    def __init__(self, tokenizer, split: str = "train", test_size: int = 100):
        data_path = DATA_DIR / f"{split}-zh.jsonl"
        data = load_jsonl(data_path)
        self.data = data if split == "train" else data[:test_size]
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        item.update(
            # 将问题按照聊天模板格式化
            self.encode_prompt(
                item["question"]
            )
        )
        return item

    def encode_prompt(self, question: str):
        # 使用用户问题模板格式化问题
        user_message = USER_TEMPLATE.format(question=question)
        # 自定义聊天模板
        self.tokenizer.chat_template = r"""
{% for message in messages %}
{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}
{% endfor %}
{% if add_generation_prompt %}
{{ '<|im_start|>assistant\n让我一步一步来解决问题。\n<think>\n' }}
{% endif %}
"""
        # 提示词的token ids
        prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": user_message},
            ],
            add_generation_prompt=True,
        )

        return {
            # 保留特殊token，解码成文本
            "prompt": self.tokenizer.decode(prompt["input_ids"], skip_special_tokens=False),
            "prompt_token_ids": prompt["input_ids"]
        }

    @staticmethod
    def collate_fn(batch: List[Dict[str, Any]]) -> MiniBatch:
        """将数据整理成一个批次"""
        prompt = [item["prompt"] for item in batch]
        prompt_token_ids = [item["prompt_token_ids"] for item in batch]
        ground_truth = [item["answer"] for item in batch]

        return MiniBatch(
            prompt=prompt,
            prompt_token_ids=prompt_token_ids,
            ground_truth=ground_truth
        )


def format_reward_function(
    response: str,  # 模型的补全
    end_token: Optional[str] = None  # <|im_end|>
):
    """格式准确性奖励：检查response中是否有think和answer标签"""
    # 如果存在<|im_end|>，则去掉，防止影响正则表达式的匹配
    if end_token and response.endswith(end_token):
        response = response[:-len(end_token)]

    # 定义正则表达式
    think_regex = r"<think>.*?<\/think>"  # 寻找think标签
    answer_regex = r"<answer>.*?<\/answer>"  # 寻找answer标签
    # 既寻找think又寻找answer
    full_format_regex = r"<think>.*?<\/think>\n<answer>.*?<\/answer>$"

    think_match = re.search(think_regex, response, re.DOTALL)
    answer_match = re.search(answer_regex, response, re.DOTALL)
    full_format_match = re.match(full_format_regex, response, re.DOTALL)

    if full_format_match:
        return 1.0

    reward = 0.0

    if think_match:
        reward += 0.1

    if answer_match:
        reward += 0.5

    return reward


def answer_reward_function(response, ground_truth):
    """答案准确性奖励：answer标签中包含的是否为正确答案"""
    # answer标签的正则表达式
    answer_regex = r"<answer>(.*?)<\/answer>"
    answer_match = re.search(answer_regex, response, re.DOTALL)
    if not answer_match:
        return 0.0

    # 提取出answer标签包含的内容
    answer_content = answer_match.group(1).strip()
    if not answer_content:
        # answer标签中包含的是空字符串
        return 0.0

    # 支持整数、负数、小数，以及带规范千位分隔符的数字
    number_regex = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    if not re.fullmatch(number_regex, answer_content):
        return 0.0

    # 检测是否和正确答案相等
    try:
        predicted = Decimal(answer_content.replace(",", ""))
        expected = Decimal(str(ground_truth).strip().replace(",", ""))
        return 1.0 if predicted == expected else 0.0
    except InvalidOperation:
        return 0.0

#
def reward_function(
    response: str,  # 模型的补全
    ground_truth: int = None,  # 正确答案
    end_token: str = None
) -> Dict[str, Any]:
    """总奖励 = 0.1 x 格式准确性奖励 + 答案准确性奖励"""
    format_reward = format_reward_function(
        "<think>" + response,
        end_token
    )
    answer_reward = answer_reward_function(
        response,
        ground_truth
    )
    return {
        "reward": format_reward * 0.1 + answer_reward,
        "reward_info": {
            "format_reward": format_reward,
            "answer_reward": answer_reward,
        }
    }


if __name__ == "__main__":
    from transformers import AutoTokenizer
    model_path = "Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    dataset = GSM8KDataset(tokenizer)
    print(dataset[0])
