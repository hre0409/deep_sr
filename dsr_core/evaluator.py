"""Safe NumPy evaluator for symbolic regression expression trees.

parser.py 只负责“表达式长什么样”；本文件负责“表达式在数据 X 上算出来
是多少”。为了后续 DSR 训练稳定，这里所有容易产生 nan/inf 的运算都用
protected operator 包起来。
"""

# 让类型注解延迟解析，保持和 parser.py 一致；这对较复杂的类型提示更稳。
from __future__ import annotations

# dataclass 用来快速定义只保存数据的返回结果类 EvalResult。
from dataclasses import dataclass
# re 用来识别变量 token，比如 x1、x2、x10。
import re

import numpy as np

from .parser import FUNCTIONS, Node, count_consts


# evaluator 也需要识别变量 token，并把 x1 映射到 X 的第 0 列。
# 这个正则和 parser.py 保持一致：只接受 x 后面跟非零开头正整数的变量名。
# group(1) 可以取出 x 后面的编号，例如 x12 的 group(1) 是 "12"。
_VARIABLE_RE = re.compile(r"^x([1-9]\d*)$")


@dataclass(slots=True)
class EvalResult:
    """evaluate 的返回结果。

    success:
        是否计算成功。
    y_pred:
        成功时是一维预测数组，shape 为 (n_samples,)；失败时为 None。
    error:
        失败时保存错误信息，方便训练循环记录原因但不中断。
    """

    success: bool
    y_pred: np.ndarray | None
    error: str | None = None


class _EvalError(ValueError):
    """模块内部使用的 evaluator 错误类型。"""


def protected_div(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """安全除法。

    普通 a / b 在 b 接近 0 时会产生 inf 或极大值。符号回归训练会大量
    随机尝试表达式，所以这里按照任务文档要求：分母绝对值大于 eps 时
    正常除法，否则返回 1.0。
    """

    # np.errstate 临时关闭 NumPy 警告：divide 表示除以 0，invalid 表示 0/0
    # 这类无效计算，over 表示数值溢出。这里忽略警告不是放任错误，而是
    # 因为下一行 np.where 会把危险位置替换成安全值。
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # np.abs(b) > eps 是逐元素判断分母是否“足够远离 0”。
        # 不只判断 b != 0，是因为非常接近 0 的分母也会导致结果巨大。
        # np.where(condition, true_value, false_value) 是 NumPy 的批量 if：
        # 条件为 True 的位置用 a / b，条件为 False 的位置用 1.0。
        # 注意 NumPy 可能会先计算 a / b 再选择结果，所以即使危险位置最后
        # 被替换成 1.0，中间仍可能触发除零警告；这就是上面需要 errstate 的原因。
        return np.where(np.abs(b) > eps, a / b, 1.0)


def protected_log(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """安全对数。

    log(x) 在 x <= 0 时无定义。这里使用 log(abs(x) + eps)，让负数输入也
    可以得到有限值，并用 eps 避免 log(0)。
    """

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.log(np.abs(x) + eps)


def protected_exp(x: np.ndarray, clip: float = 20.0) -> np.ndarray:
    """安全指数。

    exp(很大的数) 很容易 overflow。这里先把输入裁剪到 [-20, 20]，
    再做 exp，保证输出是有限数。
    """

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.exp(np.clip(x, -clip, clip))


def evaluate(
    node: Node,
    X: np.ndarray,
    constants: np.ndarray | list[float] | tuple[float, ...] | None,
) -> EvalResult:
    """在输入矩阵 X 上计算表达式树的预测值。

    X 的形状必须是 (n_samples, n_variables)。constants 是一维数组，
    其长度必须等于表达式中的 const 数量。
    """

    try:
        # np.asarray 会尽量把 list/tuple 等输入转成 NumPy ndarray。
        # 如果输入已经是 ndarray，它通常会尽量复用原数据；dtype=float
        # 保证后面的数学运算统一使用浮点数。
        X_array = np.asarray(X, dtype=float)
        if X_array.ndim != 2:
            raise _EvalError("X must be a 2D array with shape (n_samples, n_variables).")

        # 先数表达式里需要多少个常数，再检查调用方是否给足。
        required_consts = count_consts(node)
        if constants is None:
            constants_array = np.array([], dtype=float)
        else:
            constants_array = np.asarray(constants, dtype=float)

        # constants 必须是一维向量，例如 [2.5, 1.3]。
        if constants_array.ndim != 1:
            raise _EvalError("constants must be a 1D array.")

        # const 数量不匹配时直接失败。这样常数优化器可以捕获失败并返回大残差。
        if len(constants_array) != required_consts:
            raise _EvalError(
                f"Expected {required_consts} constants, got {len(constants_array)}."
            )

        # 递归计算整棵树。每个节点都会返回 shape=(n_samples,) 的数组。
        y_pred = _eval_node(node, X_array, constants_array)
        y_pred = np.asarray(y_pred, dtype=float)

        # 最终输出必须是一维预测值，而不是标量或二维数组。
        if y_pred.shape != (X_array.shape[0],):
            raise _EvalError(
                f"Evaluation produced shape {y_pred.shape}, expected {(X_array.shape[0],)}."
            )

        # 最后一层兜底：任何 nan/inf 都视为失败。
        if not np.all(np.isfinite(y_pred)):
            raise _EvalError("Evaluation produced non-finite values.")

        return EvalResult(success=True, y_pred=y_pred)
    except Exception as exc:
        # evaluator 不向外抛异常，统一包装成 EvalResult。
        # 这样后续 DSR 训练循环不会因为某个坏表达式中断。
        return EvalResult(success=False, y_pred=None, error=str(exc))


def _eval_node(node: Node, X: np.ndarray, constants: np.ndarray) -> np.ndarray:
    """递归计算单个节点代表的子表达式。"""

    # const 节点：取出它的 const_id，再从 constants 数组中读取对应值。
    if node.token == "const":
        if node.const_id is None:
            raise _EvalError("Constant node is missing const_id.")
        if node.const_id >= len(constants):
            raise _EvalError(f"Missing constant value for c{node.const_id}.")
        return np.full(X.shape[0], constants[node.const_id], dtype=float)

    # 变量节点：x1 对应 X[:, 0]，x2 对应 X[:, 1]，以此类推。
    # X 是输入矩阵，行表示样本，列表示变量；X.shape[1] 就是变量列数。
    variable_match = _VARIABLE_RE.match(node.token)
    if variable_match:
        # group(1) 取出正则括号里捕获的变量编号，比如 x12 -> "12"。
        # 表达式变量从 x1 开始，但 NumPy 列索引从 0 开始，所以要减 1。
        column = int(variable_match.group(1)) - 1
        if column >= X.shape[1]:
            raise _EvalError(
                f"Variable {node.token!r} needs column {column}, but X has {X.shape[1]} columns."
            )
        # 返回这一列的所有样本值，shape 是 (n_samples,)。
        return X[:, column]

    # 函数节点必须在 FUNCTIONS 表里，并且子节点数量必须正确。
    if node.token not in FUNCTIONS:
        raise _EvalError(f"Unknown node token: {node.token!r}.")
    if len(node.children) != FUNCTIONS[node.token]:
        raise _EvalError(
            f"Node {node.token!r} expects {FUNCTIONS[node.token]} children, got {len(node.children)}."
        )

    # 先递归计算所有子节点，再把当前函数应用到这些子结果上。
    args = [_eval_node(child, X, constants) for child in node.children]

    # 每个分支都返回向量化结果，所以一次可以算完整个数据集。
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if node.token == "add":
            return args[0] + args[1]
        if node.token == "sub":
            return args[0] - args[1]
        if node.token == "mul":
            return args[0] * args[1]
        if node.token == "div":
            return protected_div(args[0], args[1])
        if node.token == "sin":
            return np.sin(args[0])
        if node.token == "cos":
            return np.cos(args[0])
        if node.token == "exp":
            return protected_exp(args[0])
        if node.token == "log":
            return protected_log(args[0])

    # 理论上不会走到这里；保留兜底错误，方便以后扩展 token 时定位问题。
    raise _EvalError(f"Unsupported function token: {node.token!r}.")
