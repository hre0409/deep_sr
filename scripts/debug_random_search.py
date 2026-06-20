from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

# 把项目根目录加入 sys.path，保证直接运行脚本时能 import dsr。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dsr import RandomSamplerConfig, TokenLibrary, random_search


def main() -> None:
    # 使用小 token 空间复现 R2 任务的 random search baseline。
    library = TokenLibrary(["add", "sub", "mul", "sin", "const", "x1"])
    config = RandomSamplerConfig(
        max_length=5,
        min_length=5,
        forbid_const_only=True,
        max_depth=3,
        max_const_count=2,
    )
    # 目标函数：y = 2.5*x + 1.3。
    X = np.linspace(-1, 1, 160).reshape(-1, 1)
    y = 2.5 * X[:, 0] + 1.3
    # random_search 会负责采样、缓存、常数优化和 reward 计算。
    result = random_search(
        X,
        y,
        num_samples=50000,
        library=library,
        sampler_config=config,
        seed=11,
        top_k=5,
    )

    # 下面这些字段对应 SearchResult，方便人工核对验收指标。
    print(f"num_samples: {result.num_samples}")
    print(f"num_unique_programs: {result.num_unique_programs}")
    print(f"cache_hit_rate: {result.cache_hit_rate:.4f}")
    print(f"best_prefix: {result.best_prefix}")
    print(f"best_infix: {result.best_infix}")
    print(f"best_constants: {result.best_constants}")
    print(f"best_mse: {result.best_mse}")
    print(f"best_reward: {result.best_reward}")
    print(f"runtime: {result.runtime:.4f}")
    print("top_k:")
    # top_k 展示排名靠前的表达式，便于观察是否找到合理结构。
    for score in result.top_k:
        print(
            f"- reward={score.reward:.6f}, mse={score.mse:.6g}, "
            f"prefix={score.program.prefix_string()}, const={score.const_values}"
        )


if __name__ == "__main__":
    # 直接运行该脚本时执行 main；被 import 时不会自动打印。
    main()
