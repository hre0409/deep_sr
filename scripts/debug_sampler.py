from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

# 把项目根目录加入 sys.path，保证脚本从 scripts 目录外运行也能找到 dsr。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dsr import RandomProgramSampler, RandomSamplerConfig, TokenLibrary
from dsr_core import is_valid_prefix


def main() -> None:
    # 使用小 token 空间观察采样器输出，便于人工检查表达式结构。
    library = TokenLibrary(["add", "sub", "mul", "sin", "const", "x1"])
    config = RandomSamplerConfig(
        max_length=10,
        min_length=2,
        forbid_const_only=True,
        max_depth=5,
        max_const_count=4,
    )
    # seed 固定后，每次运行脚本会得到同一批示例。
    sampler = RandomProgramSampler(library=library, config=config, seed=0)
    num_samples = 1000
    programs = [sampler.sample() for _ in range(num_samples)]
    # 统计合法率、平均长度、平均常数个数，快速检查采样器是否正常。
    valid_rate = sum(is_valid_prefix(program.prefix) for program in programs) / num_samples
    lengths = np.array([program.length for program in programs], dtype=float)
    const_counts = np.array([program.const_count for program in programs], dtype=float)

    print(f"num_samples: {num_samples}")
    print(f"valid_rate: {valid_rate:.4f}")
    print(f"avg_length: {lengths.mean():.4f}")
    print(f"avg_const_count: {const_counts.mean():.4f}")
    print("example_programs:")
    # 打印前 10 个样例，同时显示 prefix 和更易读的 infix。
    for program in programs[:10]:
        print(f"- {program.prefix_string()}  =>  {program.infix}")


if __name__ == "__main__":
    # 直接运行该脚本时执行 main；被 import 时不会自动打印。
    main()
