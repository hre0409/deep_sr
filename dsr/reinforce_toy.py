"""任务 8：用于验证 REINFORCE / policy gradient 的玩具模块。

这个文件故意不和表达式系统混在一起。它只训练一个很小的分类策略，
让模型学会生成目标序列 A B C。这样可以先单独验证：

- Categorical 采样是否正确；
- 每一步 log_prob 是否能累加；
- reward-weighted policy gradient 是否能训练；
- baseline 是否能降低更新波动；
- entropy bonus 是否能鼓励探索；
- 固定 seed 后训练是否可复现。

等这个最小例子跑通后，再把同样的思想迁移到任务 9 的 LSTM 表达式采样器。
"""

from __future__ import annotations

# dataclass 用来定义只保存数据的配置类和结果类；field 用来给 list 设置默认工厂。
from dataclasses import dataclass, field

import torch
# nn 是 PyTorch 的神经网络模块，ToySequencePolicy 会继承 nn.Module。
from torch import nn
# Categorical 是离散分布：给一组 logits/probs，就可以按概率采样一个类别。
from torch.distributions import Categorical


# 玩具任务的词表。每个 token 后面会映射成一个整数 id：A->0, B->1, C->2。
TOY_TOKENS = ("A", "B", "C")
# 目标序列。训练目标就是让 policy 生成这个序列的概率越来越大。
TOY_TARGET = ("A", "B", "C")


@dataclass(slots=True)
class ToyReinforceConfig:
    """A-B-C 玩具 REINFORCE 任务的训练配置。"""

    # 可选 token 集合；默认只有 A/B/C 三个离散动作。
    tokens: tuple[str, ...] = TOY_TOKENS
    # 目标序列；reward 会根据生成序列和 target 的逐位置匹配数量计算。
    target: tuple[str, ...] = TOY_TARGET
    # 每次更新采样多少条序列。batch 越大，reward 均值和梯度估计越稳定。
    batch_size: int = 256
    # 训练更新轮数。每一轮都会 sample 一批序列，然后做一次 optimizer.step()。
    num_steps: int = 300
    # Adam 优化器学习率；这个玩具任务很小，所以可以用相对大的学习率。
    learning_rate: float = 0.12
    # entropy bonus 系数；鼓励模型在训练早期保留一点探索。
    entropy_coef: float = 1e-3
    # 随机种子。固定后，采样和训练结果可以复现。
    seed: int = 0


@dataclass(slots=True)
class ToyBatch:
    """从 toy policy 采样出来的一批序列及其训练所需信息。"""

    # 采样得到的 token id，形状是 (batch_size, sequence_length)。
    token_ids: torch.Tensor
    # token id 转回字符串后的序列，主要用于调试和人工查看。
    sequences: list[tuple[str, ...]]
    # 每条序列的 reward，形状是 (batch_size,)。
    rewards: torch.Tensor
    # 每条序列所有位置 log_prob 的和，policy gradient 会用它。
    log_prob_sums: torch.Tensor
    # 每条序列所有位置 entropy 的和，entropy bonus 会用它。
    entropy_sums: torch.Tensor


@dataclass(slots=True)
class ToyLossResult:
    """一次 REINFORCE 更新的 loss 组成部分。"""

    # 最终用于 backward 的 loss。
    loss: torch.Tensor
    # 不含 entropy bonus 的 policy-gradient loss。
    policy_gradient_loss: torch.Tensor
    # 当前 batch 的平均 entropy，用来鼓励探索。
    entropy_bonus: torch.Tensor
    # baseline 通常取 batch 平均 reward，用来把 raw reward 转成 advantage。
    baseline: torch.Tensor


@dataclass(slots=True)
class ToyTrainingResult:
    """训练结束后返回的汇总结果。"""

    # 训练好的 policy 对象，里面保存最终 logits 参数。
    policy: "ToySequencePolicy"
    # 训练前目标序列 A B C 的概率。
    initial_target_probability: float
    # 训练后目标序列 A B C 的概率。
    final_target_probability: float
    # 每一步训练时的 batch 平均 reward 记录。
    reward_history: list[float] = field(default_factory=list)
    # 每一步训练后 P(A B C) 的记录。
    probability_history: list[float] = field(default_factory=list)


class ToySequencePolicy(nn.Module):
    """按位置生成固定长度序列的简单 categorical policy。

    这里没有 LSTM，也没有输入状态；它只是给序列中每个位置维护一组可学习 logits。
    对目标 A B C 来说：

    - 第 0 个位置应该学会选择 A；
    - 第 1 个位置应该学会选择 B；
    - 第 2 个位置应该学会选择 C。
    """

    def __init__(self, sequence_length: int = 3, vocab_size: int = 3) -> None:
        # 初始化 nn.Module 基类，PyTorch 需要这一步来正确管理参数。
        super().__init__()
        # 序列长度。任务 8 固定为 3，对应 A/B/C 三个位置。
        self.sequence_length = sequence_length
        # 词表大小。默认是 3，对应 A、B、C 三个 token。
        self.vocab_size = vocab_size
        # logits 是可学习参数，形状为 (sequence_length, vocab_size)。
        # 初始全 0 时，每个位置 softmax 后都是均匀分布：A/B/C 各 1/3。
        self.logits = nn.Parameter(torch.zeros(sequence_length, vocab_size))

    def forward(self) -> torch.Tensor:
        """返回 logits，形状是 (sequence_length, vocab_size)。"""

        # 这里直接返回可学习表；任务 9 的 LSTM policy 会换成真正的神经网络前向计算。
        return self.logits


def token_ids_for_sequence(
    sequence: tuple[str, ...],
    tokens: tuple[str, ...] = TOY_TOKENS,
) -> torch.Tensor:
    """把字符串序列转换成整数 id 序列。

    例子：
        ("A", "B", "C") -> tensor([0, 1, 2])
    """

    # enumerate 会同时给出下标和值，因此可构造 {"A": 0, "B": 1, "C": 2}。
    token_to_id = {token: i for i, token in enumerate(tokens)}
    # dtype=torch.long 是分类 id 的常用整数类型，Categorical/log_prob 会使用这种 id。
    return torch.tensor([token_to_id[token] for token in sequence], dtype=torch.long)


def sample_toy_batch(
    policy: ToySequencePolicy,
    batch_size: int,
    tokens: tuple[str, ...] = TOY_TOKENS,
    target: tuple[str, ...] = TOY_TARGET,
) -> ToyBatch:
    """从当前 policy 中采样一批序列，并累加 log_prob 和 entropy。"""

    # 调用 policy.forward() 得到每个位置上的 token logits。
    logits = policy()
    # 防御性检查：logits 必须是一张“位置 x token”的表。
    if logits.shape != (len(target), len(tokens)):
        raise ValueError(
            f"Policy logits must have shape {(len(target), len(tokens))}, got {tuple(logits.shape)}."
        )

    # 原始 logits 形状是 (sequence_length, vocab_size)。
    # unsqueeze(0) 增加 batch 维度，变成 (1, sequence_length, vocab_size)。
    # expand(batch_size, -1, -1) 复制成 batch_size 条相同的 categorical policy。
    batch_logits = logits.unsqueeze(0).expand(batch_size, -1, -1)
    # Categorical(logits=...) 会自动对最后一维做 softmax，形成离散概率分布。
    dist = Categorical(logits=batch_logits)

    # sample() 按概率采样 token id，形状是 (batch_size, sequence_length)。
    token_ids = dist.sample()
    # log_prob(token_ids) 得到每个位置实际采样 token 的 log 概率。
    # sum(dim=1) 把一条序列的多个位置相加，得到整条序列的 log_prob_sum。
    log_prob_sums = dist.log_prob(token_ids).sum(dim=1)
    # entropy() 衡量分布有多随机；sum(dim=1) 得到整条序列的 entropy_sum。
    entropy_sums = dist.entropy().sum(dim=1)
    # reward = 与目标序列逐位置匹配的比例，例如 A A C 对 A B C 的 reward 是 2/3。
    rewards = compute_match_rewards(token_ids, token_ids_for_sequence(target, tokens))
    # detach().cpu() 表示只拿采样结果做展示，不让这个字符串转换参与梯度计算。
    sequences = [
        tuple(tokens[int(token_id)] for token_id in row)
        for row in token_ids.detach().cpu()
    ]

    # 把一次采样所需的所有信息打包返回，训练函数后面会直接使用这些字段。
    return ToyBatch(
        token_ids=token_ids,
        sequences=sequences,
        rewards=rewards,
        log_prob_sums=log_prob_sums,
        entropy_sums=entropy_sums,
    )


def compute_match_rewards(token_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """计算 reward：匹配位置数量 / 序列长度。"""

    # token_ids 必须是一批序列，所以要求二维：(batch_size, sequence_length)。
    if token_ids.ndim != 2:
        raise ValueError("token_ids must have shape (batch_size, sequence_length).")
    # 保证 target_ids 和 token_ids 在同一个设备上，比如同在 CPU 或同在 GPU。
    target_ids = target_ids.to(device=token_ids.device)
    # target_ids 是单条目标序列，所以应该是一维：(sequence_length,)。
    if target_ids.ndim != 1 or target_ids.shape[0] != token_ids.shape[1]:
        raise ValueError("target_ids must have shape (sequence_length,).")
    # target_ids.unsqueeze(0) 变成 (1, sequence_length)，可以和整批 token_ids 广播比较。
    # 比较结果是 bool 矩阵；float() 后 True=1, False=0；mean(dim=1) 得到匹配比例。
    return (token_ids == target_ids.unsqueeze(0)).float().mean(dim=1)


def reinforce_loss(
    log_prob_sums: torch.Tensor,
    rewards: torch.Tensor,
    entropy_sums: torch.Tensor,
    entropy_coef: float = 1e-3,
    baseline: torch.Tensor | None = None,
) -> ToyLossResult:
    """计算带 baseline 和 entropy bonus 的 REINFORCE loss。"""

    # 如果调用方没给 baseline，就用当前 batch 的平均 reward。
    if baseline is None:
        # detach() 表示 baseline 只是一个稳定训练的参考值，不参与梯度计算。
        baseline = rewards.mean().detach()
    else:
        # 外部传入 baseline 时也 detach，避免梯度错误流进 baseline。
        baseline = baseline.detach()

    # advantage 表示“这条序列比平均水平好多少”。
    # reward 高于 baseline 的序列会被提高概率；低于 baseline 的序列会被降低概率。
    advantage = rewards.detach() - baseline
    # PyTorch 优化器默认最小化 loss，所以前面加负号：
    # advantage 越高，最小化该项时越会提高对应 log_prob_sum。
    policy_gradient_loss = -(advantage * log_prob_sums).mean()
    # entropy_bonus 越大，说明 policy 越愿意探索不同 token。
    entropy_bonus = entropy_sums.mean()
    # 最终 loss = policy gradient loss - entropy_coef * entropy。
    # 减去 entropy 项，是因为我们最小化 loss；这样会鼓励 entropy 变大。
    loss = policy_gradient_loss - entropy_coef * entropy_bonus
    return ToyLossResult(
        loss=loss,
        policy_gradient_loss=policy_gradient_loss,
        entropy_bonus=entropy_bonus,
        baseline=baseline,
    )


def sequence_probability(
    policy: ToySequencePolicy,
    sequence: tuple[str, ...] = TOY_TARGET,
    tokens: tuple[str, ...] = TOY_TOKENS,
) -> torch.Tensor:
    """计算当前 policy 生成某个完整序列的概率 P(sequence)。"""

    # 先把目标序列转换成 token id，并放到 policy 参数所在设备。
    target_ids = token_ids_for_sequence(sequence, tokens).to(policy.logits.device)
    # softmax 把 logits 转成每个位置上的 token 概率。
    probs = torch.softmax(policy.logits, dim=-1)
    # 取出每个位置上目标 token 的概率。
    # 例如 A B C 会取 probs[0, A_id]、probs[1, B_id]、probs[2, C_id]。
    position_probs = probs[torch.arange(len(sequence), device=policy.logits.device), target_ids]
    # 固定长度序列的概率等于各位置条件概率的乘积。
    return torch.prod(position_probs)


def train_toy_reinforce(config: ToyReinforceConfig | None = None) -> ToyTrainingResult:
    """训练 toy policy，直到它明显偏向生成 A B C。"""

    # 没传配置时使用默认配置。
    config = config or ToyReinforceConfig()
    # 固定 PyTorch 随机种子，让 Categorical 采样和训练过程可复现。
    torch.manual_seed(config.seed)

    # 创建 toy policy：长度等于 target 长度，词表大小等于 tokens 数量。
    policy = ToySequencePolicy(
        sequence_length=len(config.target),
        vocab_size=len(config.tokens),
    )
    # Adam 负责更新 logits 参数，让高 reward 序列概率上升。
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    # 记录训练前 P(A B C)。初始均匀分布下是 (1/3)^3 = 0.037037...
    initial_probability = float(sequence_probability(policy, config.target, config.tokens).item())
    # 保存每步平均 reward，方便 debug 脚本观察训练过程。
    reward_history: list[float] = []
    # 保存每步 P(target)，用于确认目标序列概率是否持续上升。
    probability_history: list[float] = [initial_probability]

    for _ in range(config.num_steps):
        # 1. 按当前 policy 采样一批长度为 3 的序列。
        batch = sample_toy_batch(
            policy,
            batch_size=config.batch_size,
            tokens=config.tokens,
            target=config.target,
        )
        # 2. 根据 reward、log_prob_sum 和 entropy_sum 计算 REINFORCE loss。
        loss_result = reinforce_loss(
            batch.log_prob_sums,
            batch.rewards,
            batch.entropy_sums,
            entropy_coef=config.entropy_coef,
        )

        # 3. 清空上一轮梯度。
        optimizer.zero_grad()
        # 4. 反向传播，计算 logits 的梯度。
        loss_result.loss.backward()
        # 5. Adam 根据梯度更新 logits 参数。
        optimizer.step()

        # 6. 记录训练曲线，方便测试和调试。
        reward_history.append(float(batch.rewards.mean().item()))
        probability_history.append(
            float(sequence_probability(policy, config.target, config.tokens).item())
        )

    # 训练结束后再计算一次最终目标序列概率。
    final_probability = float(sequence_probability(policy, config.target, config.tokens).item())
    return ToyTrainingResult(
        policy=policy,
        initial_target_probability=initial_probability,
        final_target_probability=final_probability,
        reward_history=reward_history,
        probability_history=probability_history,
    )
