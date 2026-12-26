import torch
from torch.utils.data import DataLoader
from pathlib import Path

from gsm8k_task import GSM8KDataset, reward_function
from grpo import rollout, update_policy

from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np


def main():
    model_path = "./Qwen2.5-1.5B-Instruct"
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.set_default_device(device)
    torch.random.manual_seed(1337)
    # 批次大小
    BATCH_SIZE = 256
    NUM_QUESTIONS_PER_BATCH = 32  # 一批32道数学题
    NUM_ANSWERS_PER_QUESTION = BATCH_SIZE // NUM_QUESTIONS_PER_BATCH

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    dataset = GSM8KDataset(
        tokenizer=tokenizer
    )

    generator = torch.Generator(device=device)

    dataloader = DataLoader(
        dataset,
        shuffle=True,
        collate_fn=GSM8KDataset.collate_fn,
        generator=generator,
        batch_size=NUM_QUESTIONS_PER_BATCH,
        drop_last=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16).train()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1.0e-5, weight_decay=0.0, betas=[0.9, 0.999])

    for step, batch in enumerate(dataloader, start=1):
        # ① 模型采样轨迹
        episodes = rollout(
            model,
            batch,
            tokenizer,
            1024,
            NUM_ANSWERS_PER_QUESTION,
            reward_function,
            device
        )
        # ② 更新策略模型
        loss = update_policy(
            model, optimizer, episodes, 2, tokenizer.pad_token_id, device, dtype
        )

        # 同步操作
        torch.cuda.synchronize()

        # 计算一些统计指标
        reward = [episode.reward for episode in episodes]
        mean_reward = np.mean(reward)
        answer_reward = [episode.reward_info["answer_reward"]
                         for episode in episodes]
        success_rate = np.mean(answer_reward)
        print(
            f"\r步骤：{step}, 平均奖励：{mean_reward:.2f}, "
            f"计算正确率：{success_rate:.2f}"
        )

        for episode in episodes:
            if not (episode.reward_info["format_reward"] == 1.0 and episode.reward_info["answer_reward"] == 1.0):
                continue
            print(episode.full_text)
            break


if __name__ == "__main__":
    main()
