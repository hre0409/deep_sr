"""Print constant-optimization examples required by the hands-on task.

这个脚本不是训练代码，而是一个调试/验收工具。它把任务文档中的固定
表达式结构逐个跑一遍，打印 prefix、优化前字符串、优化后常数、MSE
和 success，方便人工检查常数优化器是否工作正常。
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


# 脚本位于 scripts/ 目录下，项目根目录是它的上一级。
# 把项目根目录加入 sys.path 后，直接运行本脚本也能 import dsr_core。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dsr_core import optimize_constants, parse_prefix, tree_to_string


def run_case(name: str, prefix: str, X: np.ndarray, y: np.ndarray) -> None:
    """运行一个固定表达式结构的常数优化案例。"""

    # 先把 prefix 表达式解析成表达式树。
    node = parse_prefix(prefix)

    # 对这棵固定结构树里的 const 占位符做 least_squares 优化。
    result = optimize_constants(node, X, y, method="least_squares", seed=0)

    # 打印任务文档要求观察的关键信息。
    print("=" * 72)
    print(name)
    print(f"prefix: {prefix}")
    print(f"infix before optimization: {tree_to_string(node)}")
    print(f"optimized constants: {result.const_values}")
    print(f"train MSE: {result.train_mse}")
    print(f"success: {result.success}")
    if result.message:
        print(f"message: {result.message}")


def main() -> None:
    """构造任务文档里的 6 个验收 case 并逐个运行。"""

    # 一维输入数据，shape=(200, 1)。x[:, 0] 就是变量 x1。
    x = np.linspace(-1, 1, 200).reshape(-1, 1)

    # Case 1：线性函数 c0*x + c1，目标常数应恢复为 [2.5, 1.3]。
    run_case(
        "Case 1: linear constants",
        "add mul const x1 const",
        x,
        2.5 * x[:, 0] + 1.3,
    )

    # Case 2：二次函数 c0*x^2 + c1，目标常数应恢复为 [1.7, -0.4]。
    run_case(
        "Case 2: quadratic constants",
        "add mul const mul x1 x1 const",
        x,
        1.7 * x[:, 0] ** 2 - 0.4,
    )

    # Case 3：三角函数内部常数 sin(c0*x)，目标是 sin(2x)。
    run_case(
        "Case 3: trig inside constant",
        "sin mul const x1",
        x,
        np.sin(2.0 * x[:, 0]),
    )

    # Case 4：三角函数幅值和偏置 c0*sin(x)+c1。
    run_case(
        "Case 4: trig amplitude and bias",
        "add mul const sin x1 const",
        x,
        3.0 * np.sin(x[:, 0]) + 0.2,
    )

    # Case 5：二维线性函数。这里用 meshgrid 生成非共线的 x1/x2 数据，
    # 否则常数可能不可唯一识别。
    grid = np.linspace(-1, 1, 20)
    x1, x2 = np.meshgrid(grid, grid)
    X2 = np.column_stack([x1.ravel(), x2.ravel()])
    run_case(
        "Case 5: two-dimensional linear function",
        "add add mul const x1 mul const x2 const",
        X2,
        1.2 * X2[:, 0] + 0.7 * X2[:, 1] - 0.5,
    )

    # Case 6：安全性测试。log(sub const const) 可能接近 log(0)，
    # 但 protected_log 应保证不会产生 nan/inf 或中断。
    run_case(
        "Case 6: protected log/sub expression",
        "log sub const const",
        x,
        np.zeros(x.shape[0]),
    )


# 只有直接运行这个文件时才执行 main；被 import 时不会自动打印。
if __name__ == "__main__":
    main()
