"""Tests for the safe NumPy evaluator.

这些测试覆盖任务文档要求的 evaluator 行为，包括正常数值计算、
protected div/log/exp，以及常数数量不匹配时返回失败。
"""

import numpy as np

from dsr_core import evaluate, parse_prefix


def test_add_x1_const():
    """add x1 const, c=[1.3] 应等价于 x + 1.3。"""

    # 构造一列输入数据，变量 x1 对应 X[:, 0]。
    X = np.linspace(-1, 1, 25).reshape(-1, 1)
    node = parse_prefix("add x1 const")
    result = evaluate(node, X, np.array([1.3]))

    assert result.success
    np.testing.assert_allclose(result.y_pred, X[:, 0] + 1.3)
    assert result.y_pred.shape == (25,)


def test_linear_with_two_constants():
    """add mul const x1 const, c=[2.5, 1.3] 应等价于 2.5x + 1.3。"""

    X = np.linspace(-1, 1, 100).reshape(-1, 1)
    node = parse_prefix("add mul const x1 const")
    result = evaluate(node, X, np.array([2.5, 1.3]))

    assert result.success
    np.testing.assert_allclose(result.y_pred, 2.5 * X[:, 0] + 1.3)


def test_sin_mul_const_x1():
    """sin mul const x1, c=[2.0] 应等价于 sin(2x)。"""

    X = np.linspace(-1, 1, 100).reshape(-1, 1)
    node = parse_prefix("sin mul const x1")
    result = evaluate(node, X, np.array([2.0]))

    assert result.success
    np.testing.assert_allclose(result.y_pred, np.sin(2.0 * X[:, 0]))


def test_protected_div_by_zero_constant():
    """div x1 const 且 const=0 时不应产生 nan/inf。"""

    X = np.linspace(-1, 1, 100).reshape(-1, 1)
    node = parse_prefix("div x1 const")
    result = evaluate(node, X, np.array([0.0]))

    assert result.success
    assert np.all(np.isfinite(result.y_pred))

    # protected_div 约定分母过小时返回 1.0。
    np.testing.assert_allclose(result.y_pred, np.ones(100))


def test_protected_log_negative_input():
    """log x1 在负输入上应使用 protected_log，不产生 nan。"""

    X = np.linspace(-5, -1, 100).reshape(-1, 1)
    node = parse_prefix("log x1")
    result = evaluate(node, X, np.array([]))

    assert result.success
    assert np.all(np.isfinite(result.y_pred))


def test_protected_exp_large_input():
    """exp 大输入应先 clip，避免 overflow。"""

    X = np.array([[1000.0], [500.0], [-1000.0]])
    node = parse_prefix("exp x1")
    result = evaluate(node, X, np.array([]))

    assert result.success
    assert np.all(np.isfinite(result.y_pred))

    # 1000 会被裁剪成 20，因此第一个输出等于 exp(20)。
    np.testing.assert_allclose(result.y_pred[0], np.exp(20.0))


def test_constant_count_mismatch_returns_failure():
    """表达式需要两个 const，但只给一个常数时，应 success=False。"""

    X = np.linspace(-1, 1, 100).reshape(-1, 1)
    node = parse_prefix("add mul const x1 const")
    result = evaluate(node, X, np.array([2.5]))

    assert not result.success
    assert result.y_pred is None
    assert "Expected 2 constants" in result.error
