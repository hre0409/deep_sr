import numpy as np

from dsr import Program, TokenLibrary, compute_reward


def test_reward_metrics_for_perfect_prediction():
    # 构造 y = x1 + 1.3 的表达式；常数传 1.3 时应该几乎完美拟合。
    library = TokenLibrary(["add", "const", "x1"])
    program = Program.from_prefix("add x1 const", library)
    X = np.linspace(-1, 1, 50).reshape(-1, 1)
    y = X[:, 0] + 1.3

    # compute_reward 内部会 evaluate 表达式，再计算 MSE/NMSE/R2/reward。
    result = compute_reward(program, X, y, const_values=np.array([1.3]))

    # 完美预测时，误差应接近 0，R2 接近 1，reward 接近 1。
    assert result.success
    assert result.mse < 1e-12
    assert result.nmse < 1e-12
    assert result.r2 > 1.0 - 1e-12
    assert result.reward > 0.99


def test_complexity_penalty_lowers_reward_for_longer_equivalent_program():
    # short 和 long 表达式都能表示 y = x1 + 1，但 long 使用了更多 token。
    library = TokenLibrary(["add", "sub", "const", "x1"])
    short = Program.from_prefix("add x1 const", library)
    long = Program.from_prefix("add add x1 const sub const const", library)
    X = np.linspace(-1, 1, 50).reshape(-1, 1)
    y = X[:, 0] + 1.0

    # alpha 越大，表达式长度对 reward 的惩罚越明显。
    short_result = compute_reward(short, X, y, const_values=np.array([1.0]), alpha=1e-2)
    long_result = compute_reward(
        long,
        X,
        y,
        const_values=np.array([1.0, 0.0, 0.0]),
        alpha=1e-2,
    )

    # 两个表达式误差都接近 0，但更短的表达式 reward 应该更高。
    assert short_result.success
    assert long_result.success
    assert short_result.mse < 1e-12
    assert long_result.mse < 1e-12
    assert short_result.reward > long_result.reward


def test_invalid_expression_gets_invalid_penalty():
    # 这个表达式有 1 个 const，但故意不传 const_values，用来触发 evaluate 失败。
    library = TokenLibrary(["add", "const", "x1"])
    program = Program.from_prefix("add x1 const", library)
    X = np.linspace(-1, 1, 50).reshape(-1, 1)
    y = X[:, 0] + 1.0

    # 非法/失败表达式不参与正常打分，而是返回 invalid_penalty。
    result = compute_reward(program, X, y, const_values=None, invalid_penalty=-1.0)

    assert not result.success
    assert result.reward == -1.0
    assert np.isinf(result.mse)
