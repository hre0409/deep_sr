"""Reward：根据表达式预测误差和复杂度计算奖励。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from dsr_core import evaluate

from .program import Program


# slots=True 固定 RewardResult 的字段，避免后续误写不存在的指标名。
@dataclass(slots=True)
class RewardResult:
    # reward 是训练/搜索真正要最大化的分数。
    reward: float
    # MSE 是均方误差：mean((y_pred - y) ** 2)，越小表示拟合越好。
    mse: float
    # NMSE 是归一化误差：mse / var(y)，方便比较不同尺度的数据任务。
    nmse: float
    # R2 = 1 - NMSE，用来表示表达式解释 y 变化的能力，越接近 1 越好。
    r2: float
    # success 表示表达式是否成功完成 evaluate 和 reward 计算。
    success: bool
    # error 保存失败原因；成功时为 None。
    error: str | None = None


def compute_reward(
    program: Program,
    X: np.ndarray,
    y: np.ndarray,
    const_values: np.ndarray | list[float] | None = None,
    alpha: float = 1e-3,
    invalid_penalty: float = 0.0,
) -> RewardResult:
    """计算推荐奖励：reward = 1 / (1 + NMSE + alpha * length)。"""

    # y 统一转成 float ndarray，保证后面 NumPy 计算稳定。
    y_array = np.asarray(y, dtype=float)
    # const_values 是可选的：有常数表达式时传优化后的常数；无常数时可为 None。
    constants = const_values
    if constants is None and program.const_count == 0:
        constants = None

    # 先调用第一阶段 evaluator 得到预测值；非法或数值失败时直接给惩罚。
    eval_result = evaluate(program.node, X, constants)
    if not eval_result.success or eval_result.y_pred is None:
        # invalid expression penalty：表达式非法或计算失败时，不再正常打分。
        # 例如常数数量不匹配、变量列越界、结果出现 nan/inf，都会走到这里。
        return RewardResult(
            reward=float(invalid_penalty),
            mse=math.inf,
            nmse=math.inf,
            r2=-math.inf,
            success=False,
            error=eval_result.error,
        )

    # MSE：预测值和真实 y 的平均平方误差，直接衡量“预测错了多少”。
    mse = float(np.mean((eval_result.y_pred - y_array) ** 2))
    # var(y) 是真实值自身的波动大小；过小时用 1e-12 兜底，防止除以 0。
    variance = float(np.var(y_array))
    # NMSE 把 MSE 除以 y 的方差，避免 y 的数值尺度影响评价。
    nmse = mse / max(variance, 1e-12)
    # R2 接近 1 表示几乎完美拟合；等于 0 表示大约只相当于预测平均值。
    # R2 小于 0 时，说明表达式比直接猜平均值还差。
    r2 = 1.0 - nmse
    # complexity penalty：表达式越长，alpha * length 越大，reward 会稍微降低。
    # 这样同样拟合好的情况下，搜索会更偏向短而清楚的表达式。
    reward = 1.0 / (1.0 + nmse + alpha * program.length)
    # 如果 reward 变成 nan/inf，说明数值异常，统一按失败处理。
    if not np.isfinite(reward):
        return RewardResult(
            reward=float(invalid_penalty),
            mse=mse,
            nmse=nmse,
            r2=r2,
            success=False,
            error="Reward is not finite.",
        )
    # 成功时返回完整指标，供 random search 排序和缓存。
    return RewardResult(
        reward=float(reward),
        mse=mse,
        nmse=float(nmse),
        r2=float(r2),
        success=True,
    )
