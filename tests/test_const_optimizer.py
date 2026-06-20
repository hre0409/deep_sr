"""Tests for constant optimization.

这些测试对应动手任务文档里的常数优化验收 case。每个 case 都是：
先固定表达式结构，再看 optimize_constants 能否恢复目标常数或稳定失败。
"""

import numpy as np

from dsr_core import optimize_constants, parse_prefix


def test_case_1_linear_constants():
    """Case 1：c0*x + c1 拟合 2.5x + 1.3。"""

    X = np.linspace(-1, 1, 200).reshape(-1, 1)
    y = 2.5 * X[:, 0] + 1.3
    node = parse_prefix("add mul const x1 const")

    result = optimize_constants(node, X, y, method="least_squares", seed=0)

    assert result.success
    assert result.train_mse < 1e-10
    np.testing.assert_allclose(result.const_values, [2.5, 1.3], atol=1e-3)


def test_case_2_quadratic_constants():
    """Case 2：c0*x^2 + c1 拟合 1.7x^2 - 0.4。"""

    X = np.linspace(-1, 1, 200).reshape(-1, 1)
    y = 1.7 * X[:, 0] ** 2 - 0.4
    node = parse_prefix("add mul const mul x1 x1 const")

    result = optimize_constants(node, X, y, method="least_squares", seed=0)

    assert result.success
    assert result.train_mse < 1e-10
    np.testing.assert_allclose(result.const_values, [1.7, -0.4], atol=1e-3)


def test_case_3_trig_inside_constant():
    """Case 3：sin(c0*x) 拟合 sin(2x)。"""

    X = np.linspace(-1, 1, 400).reshape(-1, 1)
    y = np.sin(2.0 * X[:, 0])
    node = parse_prefix("sin mul const x1")

    result = optimize_constants(node, X, y, method="least_squares", seed=0)

    assert result.success

    # 文档只要求误差达标，不强制 c0 必须等于 2.0。
    assert result.train_mse < 1e-8


def test_case_4_trig_amplitude_and_bias():
    """Case 4：c0*sin(x)+c1 拟合 3.0sin(x)+0.2。"""

    X = np.linspace(-1, 1, 300).reshape(-1, 1)
    y = 3.0 * np.sin(X[:, 0]) + 0.2
    node = parse_prefix("add mul const sin x1 const")

    result = optimize_constants(node, X, y, method="least_squares", seed=0)

    assert result.success
    assert result.train_mse < 1e-10
    np.testing.assert_allclose(result.const_values, [3.0, 0.2], atol=1e-3)


def test_case_5_two_dimensional_linear_function():
    """Case 5：二维线性函数 c0*x1 + c1*x2 + c2。"""

    # 用网格生成二维样本，确保 x1 和 x2 不是完全共线。
    # 如果 x2=-x1，常数会不可唯一识别，虽然 MSE 仍可为 0。
    grid = np.linspace(-1, 1, 20)
    x1, x2 = np.meshgrid(grid, grid)
    X = np.column_stack([x1.ravel(), x2.ravel()])

    y = 1.2 * X[:, 0] + 0.7 * X[:, 1] - 0.5
    node = parse_prefix("add add mul const x1 mul const x2 const")

    result = optimize_constants(node, X, y, method="least_squares", seed=0)

    assert result.success
    assert result.train_mse < 1e-10
    np.testing.assert_allclose(result.const_values, [1.2, 0.7, -0.5], atol=1e-3)


def test_case_6_failure_protection_returns_no_nan_or_exception():
    """Case 6：可能数值敏感的表达式不能报错或产生坏常数。"""

    X = np.linspace(-1, 1, 100).reshape(-1, 1)
    y = np.zeros(100)
    node = parse_prefix("log sub const const")

    result = optimize_constants(node, X, y, method="least_squares", seed=0)

    # 允许优化器成功返回有限 MSE，也允许它用 success=False 表示失败；
    # 关键是不能抛异常、不能产生 nan/inf。
    assert np.isfinite(result.train_mse) or not result.success
    if result.const_values is not None:
        assert np.all(np.isfinite(result.const_values))


def test_no_constant_expression_skips_optimizer():
    """没有 const 的表达式应直接 evaluate，不调用 SciPy 优化。"""

    X = np.linspace(-1, 1, 100).reshape(-1, 1)
    y = np.sin(X[:, 0])
    node = parse_prefix("sin x1")

    result = optimize_constants(node, X, y, method="least_squares", seed=0)

    assert result.success
    assert result.const_values is None
    assert result.train_mse < 1e-12


def test_bfgs_is_supported():
    """确认备选方法 BFGS 也能优化简单线性常数。"""

    X = np.linspace(-1, 1, 100).reshape(-1, 1)
    y = 2.5 * X[:, 0] + 1.3
    node = parse_prefix("add mul const x1 const")

    result = optimize_constants(node, X, y, method="BFGS", seed=0)

    assert result.train_mse < 1e-8
    np.testing.assert_allclose(result.const_values, [2.5, 1.3], atol=1e-3)
