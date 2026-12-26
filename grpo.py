import numpy as np
from collections import defaultdict
import dataclasses
import gc
from typing import Callable, List
import torch
from data_types import Episode, MiniBatch


@torch.no_grad()
def rollout(
    model,  # 策略模型
    batch: MiniBatch,  # 一批数学题
    tokenizer,  # 分词器
    max_new_tokens: int,  # 最大生成长度
    num_answer_per_question: int,  # 每个问题采样多少条回答
    reward_function: Callable,  # 奖励函数
    device: torch.device
) -> List[Episode]:
    end_token = tokenizer.eos_token  # <|im_end|>
    end_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id  # <|endoftext|>
    # 一批问题的token ids：List[List[int]]
    prompt_token_ids = batch.prompt_token_ids
    # 批次大小：问题数量 x 每个问题的回答数量
    bsz = len(batch.prompt) * num_answer_per_question
    # 最短问题长度
    min_prompt_len = min(len(t) for t in prompt_token_ids)
    # 最长问题长度
    max_prompt_len = max(len(t) for t in prompt_token_ids)
    # 轨迹的总长度
    total_len = max_prompt_len + max_new_tokens
    # 构建一个都是pad token id的张量
    # 张量的形状：(bsz, total_len)
    tokens = torch.full(
        (bsz, total_len),
        pad_token_id,
        dtype=torch.long,
        device=device
    )

    # 先将问题部分填入tokens张量
    for k, t in enumerate(prompt_token_ids):
        # k表示第k个问题，t是第k个问题的token ids
        offset = k * num_answer_per_question  # 偏移量，第k个问题的第0个问题的索引（tokens的行号）
        for i in range(num_answer_per_question):
            # 第k个问题的第i条轨迹
            tokens[offset + i, :len(t)] = torch.tensor(
                t,
                dtype=torch.long,
                device=device
            )

    # 构建一个和tokens相同形状的掩码张量，问题部分对应的掩码为T，填充符对应的掩码是F
    input_text_mask = tokens != pad_token_id
    # 构建一个bsz大小的全0向量
    is_finished = torch.zeros(
        (bsz,),
        dtype=torch.bool,
        device=device
    )

    prev_pos = 0  # 指针最开始指向第0个token
    past_key_values = None  # 最开始kv cache为空
    # 并行预测下一个token，从最短问题长度开始预测
    for cur_pos in range(min_prompt_len, total_len):
        print(
            f"\r* 生成轨迹:{cur_pos-min_prompt_len:>4d}/{total_len-min_prompt_len:>4d}",
            flush=True,
            end="",
        )
        # 当前上下文，第0次循环的时候是0～最短问题长度的token ids
        current_tokens = tokens[:, prev_pos:cur_pos]
        attention_mask = tokens[:, :cur_pos] != pad_token_id
        # 设置为推理模型
        with torch.inference_mode():
            # 第0次循环时，会进行prefill,然后输出下一个token的logits
            outputs = model(
                input_ids=current_tokens,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            logits = outputs.logits
            past_key_values = outputs.past_key_values

        # 将logits转换成概率分布
        probs = torch.softmax(logits[:, -1], dim=-1)
        # 采样一个token出来
        next_token = torch.multinomial(probs, num_samples=1)
        # 去掉最后一个维度，(bsz,)
        next_token = next_token.squeeze(-1)

        # 针对长问题进行过滤，cur_pos如果已经有token了（长问题），那么使用原来的token
        next_token = torch.where(
            input_text_mask[:, cur_pos],  # 如果为True,那么选择原来的token
            tokens[:, cur_pos],
            next_token
        )

        # 针对短回答进行过滤
        next_token = torch.where(
            is_finished,  # 如果轨迹结束了，那么继续添加填充符
            pad_token_id,
            next_token
        )

        tokens[:, cur_pos] = next_token

        # 如果有<|im_end|>
        if end_token is not None:
            # 首先检查next_token是否为<|im_end|>
            is_end_token = next_token == end_token_id
            # 需要判断<|im_end|>是否是模型预测出来的
            is_generated_token = ~input_text_mask[:, cur_pos]
            is_finished = is_finished | (is_end_token & is_generated_token)

        # 第0次循环结束，prev_pos = min_prompt_len
        # 第1次循环开始时，prev_pos = min_prompt_len, cur_pos = min_prompt_len+1
        prev_pos = cur_pos
        # 判断所有轨迹是否都正常结束
        if is_finished.all():
            break

    # 手动垃圾回收
    gc.collect()
    # 清空cuda显存
    torch.cuda.empty_cache()

    is_finished_list = is_finished.tolist()
    tokens_list = tokens.tolist()

    # 准备存放轨迹数据的数组
    episodes = []
    for i in range(bsz // num_answer_per_question):
        # 第i个问题
        for j in range(num_answer_per_question):
            # 第i个问题的第j个回答
            idx = i * num_answer_per_question + j
            # 截取出模型补全的部分
            response_token_ids = tokens_list[idx][len(
                batch.prompt_token_ids[i]):]
            # 删除补全中的填充符
            if pad_token_id in response_token_ids:
                response_token_ids = response_token_ids[:response_token_ids.index(
                    pad_token_id)]
            # 生成的文本
            response_text = tokenizer.decode(response_token_ids)
            # 计算第i个问题的第j个回答的奖励得分
            rewards = reward_function(
                response=response_text,
                ground_truth=batch.ground_truth[i],
                end_token=end_token
            )
            episode = Episode(
                prompt=batch.prompt[i],
                full_text=batch.prompt[i] + response_text,
                prompt_token_ids=batch.prompt_token_ids[i],
                response_token_ids=response_token_ids,
                is_finished=is_finished_list[idx],
                reward=rewards["reward"],
                reward_info=rewards["reward_info"]
            )
            episodes.append(episode)
    # 清空输出内容
    print("\r", end=" " * 100, flush=True)
    return episodes


def normalize_rewards_per_group(episodes: List[Episode]) -> List[Episode]:
    """计算组内优势"""
    # key: 问题q
    # value: [tau_1, tau_2, ..., tau_G]
    groups = defaultdict(list)
    for episode in episodes:
        groups[tuple(episode.prompt)].append(episode)

    output = []

    # 遍历每一个问题对应的一组轨迹
    for group in groups.values():
        # [r_{i,1}, r_{i,2}, ..., r_{i,G}]
        group_rewards = [item.reward for item in group]
        mean_reward = np.mean(group_rewards)
        std_reward = np.std(group_rewards)
        # (r - mean) / std ---> 组内优势
        for episode in group:
            # 组内优势
            normalized_reward = (
                episode.reward - mean_reward) / (std_reward + 1e-4)
            # 将reward字段替换为轨迹的组内优势
            episode = dataclasses.replace(
                episode,
                reward=normalized_reward
            )
            output.append(episode)
    return output


def update_policy(
    model,  # 策略模型
    optimizer,  # 优化器
    episodes: List[Episode],  # 一批轨迹
    micro_batch_size: int,  # 使用多少条轨迹计算策略梯度
    pad_token_id: int,  # 填充符
    device: torch.device,  # 设备
    dtype: torch.dtype,  # 张量数据类型
):
    # 计算出每一条轨迹的组内优势
    episodes = normalize_rewards_per_group(episodes)
    # 按轨迹的token数量进行排序，更好的微批次
    episodes.sort(
        key=lambda x: len(x.prompt_token_ids) + len(x.response_token_ids)
    )

    # 计算一下一个微批次中模型真正补全的tokens数量
    num_target_tokens = sum(len(episode.response_token_ids)
                            for episode in episodes)

    # 2条2条的计算策略梯度
    for i in range(0, len(episodes), micro_batch_size):
        print(
            f"\r* 计算策略梯度: {i:>2d}/{len(episodes):>2d}",
            flush=True,
            end=""
        )
        # 防止数组越界
        j = min(i + micro_batch_size, len(episodes))
        # 取出[i:j]这两条轨迹
        batch_episodes = episodes[i:j]
        # 计算每一条轨迹的长度
        batch_lengths = [len(episode.prompt_token_ids) +
                         len(episode.response_token_ids) for episode in batch_episodes]
        # 微批次中的最大长度
        batch_max_length = max(batch_lengths)
        # 对齐长度
        batch_token_ids = [
            episode.prompt_token_ids + episode.response_token_ids +
            [pad_token_id] * (batch_max_length - batch_lengths[i])
            for i, episode in enumerate(batch_episodes)
        ]
        # 创建掩码
        batch_masks = [
            # 提示词部分掩码为0
            [0] * len(episode.prompt_token_ids)
            # 模型真正补全的部分掩码为1
            + [1] * len(episode.response_token_ids)
            # 填充符对应的掩码为0
            + [0] * (batch_max_length - batch_lengths[i])
            for i, episode in enumerate(batch_episodes)
        ]

        # 取出每一条轨迹的组内优势
        batch_advantages = [episode.reward for episode in batch_episodes]

        # 转换成torch.tensor
        batch_token_ids = torch.tensor(
            batch_token_ids, device=device, dtype=torch.long)
        batch_masks = torch.tensor(
            batch_masks, device=device, dtype=torch.bool)
        batch_advantages = torch.tensor(
            batch_advantages, device=device, dtype=torch.float32)

        # 计算一条轨迹中模型真正补全的token的对数概率
        # 混合精度的计算
        with torch.autocast(device_type=device.type, dtype=dtype):
            # 去掉最后一个token
            input_token_ids = batch_token_ids[:, :-1]
            target_token_ids = batch_token_ids[:, 1:]
            target_masks = batch_masks[:, 1:]
            logits = model(input_token_ids).logits

        # 交叉熵损失是负对数概率，所以对数概率就是负交叉熵损失
        log_probs = -torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),  # (B*T, V)
            target_token_ids.reshape(-1),  # (B*T,)
            ignore_index=pad_token_id,  # 填充符部分不计算损失
            reduction="none",  # 保留每一个token的对数概率，不计算平均值
        ).reshape(input_token_ids.shape[0], -1)  # (B, T)

        # 目标
        # batch_advantages[:, None] 等价于 batch_advantages.unsqueeze(-1)
        # 优势 * logπ_theta(a_t|s_t)
        obj = log_probs * batch_advantages[:, None]
        # 计算每个token的obj的均值
        obj = (obj * target_masks).sum() / num_target_tokens
        loss = -obj
        # 这里只计算梯度，不更新模型
        loss.backward()

    # 等256条轨迹都求完梯度，再更新模型
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    # 清空梯度
    optimizer.zero_grad(set_to_none=True)
    return loss.item()


if __name__ == "__main__":
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from gsm8k_task import GSM8KDataset, reward_function
    from torch.utils.data import DataLoader
    device = torch.device("cuda")
    torch.set_default_device(device)
    model_path = "Qwen2.5-0.5B-Instruct"
    model = AutoModelForCausalLM.from_pretrained(model_path).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    dataset = GSM8KDataset(tokenizer)
    generator = torch.Generator(device=device)
    dataloader = DataLoader(
        dataset,
        shuffle=True,
        collate_fn=GSM8KDataset.collate_fn,
        generator=generator,
        batch_size=2,
    )
    mini_batch = next(iter(dataloader))
    episodes = rollout(model, mini_batch, tokenizer,
                       1024, 2, reward_function, device)
    for episode in episodes:
        print("===================")
        print(episode.full_text)
        print("===================\n\n\n")
