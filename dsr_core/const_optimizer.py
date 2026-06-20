"""Constant optimization for symbolic regression expression trees.

DSR 论文里有一个 inner optimization loop：RNN 先生成表达式结构，
如果结构里含有常数占位符，再用黑盒优化器寻找最好的常数值。
本文件实现的就是这个“固定结构，优化常数”的模块。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .evaluator import evaluate
from .parser import Node, count_consts


@dataclass(slots=True)
class OptimizeResult:
    """常数优化器的统一返回结果。

    success:
        优化是否成功。失败时也不会抛异常，而是返回 success=False。
    const_values:
        优化得到的常数数组；无常数表达式返回 None。
    train_mse:
        使用优化后常数在训练数据上的均方误差。
    method:
        实际使用的优化方法名称。
    message:
        SciPy 优化器或本模块给出的补充信息。
    """

    success: bool
    const_values: np.ndarray | None
    train_mse: float
    method: str
    message: str | None = None


def optimize_constants(
    node: Node,
    X: np.ndarray,
    y: np.ndarray,
    method: str = "least_squares",
    seed: int = 0,
    const_min: float = -10.0,
    const_max: float = 10.0,
) -> OptimizeResult:
    """为固定表达式结构优化 const 占位符。

    参数说明：
    - node 是 parser 生成的表达式树；
    - X/y 是训练数据；
    - method 支持 least_squares 和 BFGS；
    - seed 控制随机初值，保证实验可复现；
    - const_min/const_max 是常数边界，默认 [-10, 10]。
    """

    # 先把 method 规范化，允许用户传入 BFGS、bfgs、minimize_bfgs。
    method_name = method.lower()
    if method_name in {"bfgs", "minimize_bfgs"}:
        method_name = "bfgs"

    # 不支持的方法直接返回失败，不进入优化流程。
    if method_name not in {"least_squares", "bfgs"}:
        return OptimizeResult(
            success=False,
            const_values=None,
            train_mse=math.inf,
            method=method,
            message=f"Unsupported optimization method: {method!r}.",
        )

    try:
        # 统一输入数据类型，避免 list、tuple、int dtype 造成后续计算不一致。
        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y, dtype=float)

        # X 必须是二维矩阵；y 必须是一维向量且长度等于样本数。
        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if y_array.ndim != 1 or y_array.shape[0] != X_array.shape[0]:
            raise ValueError("y must be a 1D array with one value per row of X.")

        # k 是表达式中 const 占位符数量，也是需要优化的参数维度。
        k = count_consts(node)

        # 没有 const 的表达式不需要调用 SciPy，直接 evaluate 并计算 MSE。
        if k == 0:
            eval_result = evaluate(node, X_array, None)
            if not eval_result.success or eval_result.y_pred is None:
                return OptimizeResult(False, None, math.inf, method_name, eval_result.error)
            mse = _mse(eval_result.y_pred, y_array)
            return OptimizeResult(
                np.isfinite(mse),
                None,
                mse,
                method_name,
                "No constants to optimize.",
            )

        # 边界必须是有效区间，否则 SciPy 会报错。
        if const_min >= const_max:
            raise ValueError("const_min must be less than const_max.")

        # SciPy 是任务文档指定的优化依赖。这里延迟导入，是为了让 parser/evaluator
        # 在没有 SciPy 的环境下也能单独使用。
        try:
            from scipy.optimize import least_squares, minimize
        except ImportError as exc:
            return OptimizeResult(
                success=False,
                const_values=np.zeros(k, dtype=float),
                train_mse=math.inf,
                method=method_name,
                message=f"SciPy is required for constant optimization: {exc}",
            )

        # 记录多组初值里表现最好的结果。符号回归里的表达式可能非凸，
        # 单个初值容易卡在局部最优，所以文档要求确定性多初值策略。
        best_values: np.ndarray | None = None
        best_mse = math.inf
        best_success = False
        best_message = "No optimization run improved the initial result."

        # 遍历 zeros、ones、-ones 和三组 seed 控制的随机初值。
        # 最后一组随机初值按任务文档固定为 uniform(-5, 5)，
        # 常数优化边界仍由 const_min/const_max 控制，默认是 [-10, 10]。
        for init in _initial_values(k, seed, const_min, const_max):
            # 初值也要裁剪进边界，保证传给优化器的是合法点。
            init = np.clip(init, const_min, const_max)
            try:
                if method_name == "least_squares":
                    # least_squares 直接接收“残差向量” residual(c)=pred-y。
                    # 它内部最小化 sum(residual ** 2)，也就是残差平方和。
                    # BFGS 也能通过 MSE 间接优化平方误差，但 BFGS 只看到一个
                    # 标量总分；least_squares 能看到每个样本的残差结构，并且
                    # 原生支持 bounds，所以更贴合“拟合数据”的常数优化任务。
                    result = least_squares(
                        # SciPy 要求传入的函数形如 func(c)，只让优化器调整 c。
                        # lambda c 把 node、X_array、y_array 固定住，只留下常数向量 c。
                        lambda c: _residual(node, X_array, y_array, c),
                        init,
                        # bounds 限制每个常数都必须在 [const_min, const_max] 内。
                        bounds=(const_min, const_max),
                        # max_nfev 是最大函数评估次数，避免难优化表达式一直跑。
                        max_nfev=2000,
                    )
                    # result 是 SciPy 返回的优化结果对象；result.x 是优化后的常数。
                    # 虽然 least_squares 已有 bounds，这里再 clip 一次做防御性保护。
                    candidate = np.clip(result.x, const_min, const_max)
                else:
                    # BFGS 是一种通用的拟牛顿优化算法：它最小化一个标量目标函数，
                    # 这里就是 MSE = mean((pred - y) ** 2)。它会根据多次函数调用
                    # 估计下降方向和曲面弯曲程度，比普通梯度下降更会“找谷底”。
                    # 但普通 BFGS 本身不支持 bounds，所以在 objective 内部和结果处都做 clip。
                    result = minimize(
                        # minimize 同样只负责调整 c；_objective 返回当前 c 的 MSE。
                        lambda c: _objective(node, X_array, y_array, c, const_min, const_max),
                        init,
                        method="BFGS",
                        # options 是传给 BFGS 的配置；maxiter 表示最多迭代 1000 轮，
                        # 防止复杂表达式长时间无法收敛。
                        options={"maxiter": 1000},
                    )
                    # result.x 是 BFGS 找到的常数；clip 保证最终常数不越界。
                    candidate = np.clip(result.x, const_min, const_max)

                # 优化器返回后，再用统一 evaluator 计算真实 MSE。
                # 这样 least_squares 和 BFGS 的结果比较标准完全一致。
                eval_result = evaluate(node, X_array, candidate)
                if not eval_result.success or eval_result.y_pred is None:
                    mse = math.inf
                else:
                    mse = _mse(eval_result.y_pred, y_array)

                # 只要当前初值找到的 MSE 更小，就更新 best。
                if mse < best_mse:
                    best_values = candidate
                    best_mse = mse
                    best_success = bool(getattr(result, "success", False)) and np.isfinite(mse)
                    best_message = str(getattr(result, "message", ""))
            except Exception as exc:
                # 单次初值失败不能影响其它初值，更不能中断训练流程。
                # 如果这是第一个失败结果，先放一个 zeros(k) 作为可返回值。
                if best_values is None:
                    best_values = np.zeros(k, dtype=float)
                    best_message = str(exc)

        # 理论上至少会有一个初值；这里是额外兜底。
        if best_values is None:
            best_values = np.zeros(k, dtype=float)

        # MSE 必须是有限数，才认为这个结果可用于训练。
        finite = np.isfinite(best_mse)
        return OptimizeResult(
            success=bool(best_success and finite),
            const_values=best_values,
            train_mse=float(best_mse) if finite else math.inf,
            method=method_name,
            message=best_message,
        )
    except Exception as exc:
        # 最外层兜底：任何异常都转成失败结果。
        # 这符合任务文档“任何异常都不能中断训练”的要求。
        k = count_consts(node)
        values = np.zeros(k, dtype=float) if k > 0 else None
        return OptimizeResult(False, values, math.inf, method_name, str(exc))


def _initial_values(
    k: int, seed: int, const_min: float, const_max: float
) -> list[np.ndarray]:
    """生成任务文档要求的确定性多初值列表。"""

    # rng 是 random number generator，即随机数生成器。
    # seed 是随机数种子：同一个 seed 会生成同一串“随机”数，方便复现实验。
    # default_rng(seed) 创建的是独立随机数生成器，不会污染 NumPy 的全局随机状态。
    rng = np.random.default_rng(seed)
    return [
        # k 是 const 占位符数量；这些数组都是长度为 k 的初始常数向量。
        np.zeros(k, dtype=float),
        np.ones(k, dtype=float),
        # 前面的 - 是取负号，表示生成全 -1 初值。
        -np.ones(k, dtype=float),
        rng.normal(0.0, 1.0, size=k),
        rng.uniform(-1.0, 1.0, size=k),
        rng.uniform(-5.0, 5.0, size=k),
    ]


def _residual(node: Node, X: np.ndarray, y: np.ndarray, constants: np.ndarray) -> np.ndarray:
    """least_squares 使用的残差函数：evaluate(program, X, c) - y。"""

    eval_result = evaluate(node, X, constants)

    # 如果表达式计算失败，返回一个很大的残差向量。
    # 这样优化器会自动远离这组常数，而不是因为异常停止。
    if not eval_result.success or eval_result.y_pred is None:
        return np.ones_like(y, dtype=float) * 1e6

    residual = eval_result.y_pred - y

    # 如果残差里出现 nan/inf，同样返回大残差。
    if not np.all(np.isfinite(residual)):
        return np.ones_like(y, dtype=float) * 1e6
    return residual


def _objective(
    node: Node,
    X: np.ndarray,
    y: np.ndarray,
    constants: np.ndarray,
    const_min: float,
    const_max: float,
) -> float:
    """BFGS 使用的标量目标函数：mean((pred - y) ** 2)。"""

    # BFGS 无边界约束，所以每次计算目标函数前先把常数裁剪到合法范围。
    constants = np.clip(constants, const_min, const_max)
    eval_result = evaluate(node, X, constants)

    # evaluate 失败时返回大目标值，避免优化器选择这一区域。
    if not eval_result.success or eval_result.y_pred is None:
        return 1e12

    mse = _mse(eval_result.y_pred, y)

    # 非有限 MSE 也视为坏结果。
    if not np.isfinite(mse):
        return 1e12
    return mse


def _mse(y_pred: np.ndarray, y: np.ndarray) -> float:
    """计算均方误差，并转成普通 Python float。"""

    return float(np.mean((y_pred - y) ** 2))
