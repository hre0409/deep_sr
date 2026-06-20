"""任务 10：单 batch risk-seeking policy update。

这个文件实现 DSR 正式训练前的最小训练步骤：

1. 输入一批 `SampleResult` 和对应 reward；
2. 根据 epsilon 计算 reward 分位数 threshold；
3. 只保留 reward >= threshold 的 elite 样本；
4. 用 elite 样本的 log_prob 构造 policy-gradient loss；
5. 加入 entropy bonus；
6. 返回 loss、elite_mask、threshold 等调试信息。
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import torch

from .sampler import SampleResult


@dataclass(slots=True)
class RiskSeekingUpdateResult:
    """单 batch risk-seeking update 的返回结果。"""

    # 最终用于 backward 的 loss。
    loss: torch.Tensor
    # 不包含 entropy bonus 的 policy-gradient loss。
    policy_gradient_loss: torch.Tensor
    # elite 样本的平均 entropy。
    entropy: torch.Tensor
    # bool mask，表示 batch 中哪些样本进入 elite 集合。
    elite_mask: torch.Tensor
    # reward 分位数阈值，elite = rewards >= threshold。
    threshold: torch.Tensor
    # 每个样本的梯度权重，主要用于测试和调试。
    weights: torch.Tensor


def risk_seeking_update(
    samples: Sequence[SampleResult],
    rewards: torch.Tensor | Sequence[float],
    epsilon: float,
    entropy_coef: float = 0.0,
) -> RiskSeekingUpdateResult:
    """计算单 batch risk-seeking policy-gradient loss。"""

    # epsilon 表示参与更新的高 reward 样本比例，必须在 (0, 1] 内。
    if epsilon <= 0.0 or epsilon > 1.0:
        raise ValueError("epsilon must be in the interval (0, 1].")
    # batch 不能为空，否则无法计算 threshold 和 mean loss。
    if not samples:
        raise ValueError("samples must not be empty.")

    # 从 SampleResult 中取出每条表达式的 log_prob_sum。
    log_probs = torch.stack([sample.log_prob_sum for sample in samples])
    # entropy_sum 同样来自 SampleResult，后面只对 elite 样本求平均。
    entropies = torch.stack([sample.entropy_sum for sample in samples])
    # rewards 可能是 list，也可能已经是 tensor；这里统一到 log_probs 的 dtype/device。
    rewards_tensor = torch.as_tensor(
        rewards,
        dtype=log_probs.dtype,
        device=log_probs.device,
    )

    # rewards 数量必须和 samples 数量一致。
    if rewards_tensor.shape != log_probs.shape:
        raise ValueError("rewards must have one value per SampleResult.")

    # threshold 是 reward 的 1-epsilon 分位数。
    # epsilon=1.0 时 quantile=0，threshold 是最小 reward，所有样本都会进入 elite。
    threshold = torch.quantile(rewards_tensor.detach(), 1.0 - epsilon)
    # elite_mask 选择 reward >= threshold 的样本；由于包含等号，分数并列时会一起进入。
    elite_mask = rewards_tensor >= threshold

    # 理论上 quantile 至少会选出一个样本；这里保留兜底，防止数值异常。
    if not bool(elite_mask.any()):
        elite_mask = rewards_tensor == torch.max(rewards_tensor)

    # 只取 elite 样本参与 policy-gradient 更新。
    elite_rewards = rewards_tensor[elite_mask]
    elite_log_probs = log_probs[elite_mask]
    elite_entropies = entropies[elite_mask]

    # 权重是 reward 超过 threshold 的程度。
    # detach 表示 reward/threshold 只作为权重，不让梯度流进 reward 本身。
    weights = (elite_rewards - threshold.detach()).detach()
    # 任务要求的核心 loss：-mean((elite_rewards - threshold) * elite_log_probs)。
    policy_gradient_loss = -(weights * elite_log_probs).mean()
    # entropy 使用 elite 样本平均值；它越大，说明 policy 越愿意探索。
    entropy = elite_entropies.mean()
    # 最终 loss 加入 entropy bonus。因为优化器最小化 loss，所以这里减去 entropy 项。
    loss = policy_gradient_loss - entropy_coef * entropy

    return RiskSeekingUpdateResult(
        loss=loss,
        policy_gradient_loss=policy_gradient_loss,
        entropy=entropy,
        elite_mask=elite_mask,
        threshold=threshold,
        weights=weights,
    )
