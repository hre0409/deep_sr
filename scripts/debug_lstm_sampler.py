from __future__ import annotations

from pathlib import Path
import sys

import torch

# 把项目根目录加入 sys.path，保证直接运行脚本时也能 import dsr。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dsr import LSTMPolicy, RandomSamplerConfig, TokenLibrary
from dsr_core import is_valid_prefix


def main() -> None:
    # 使用小 token 空间观察 LSTM sampler 输出，便于人工检查合法性。
    library = TokenLibrary(["add", "sub", "mul", "sin", "const", "x1"])
    constraints = RandomSamplerConfig(
        max_length=8,
        min_length=2,
        forbid_const_only=True,
        max_depth=4,
        max_const_count=3,
    )
    # 固定 seed 后，初始化和采样都可复现。
    policy = LSTMPolicy(vocab_size=16, embedding_dim=16, hidden_size=24, seed=0)
    torch.manual_seed(0)

    # 采样一批表达式，统计合法率和平均长度。
    num_samples = 1000
    results = [
        policy.sample_program(library, max_length=constraints.max_length, constraints=constraints)
        for _ in range(num_samples)
    ]
    valid_rate = sum(result.success and is_valid_prefix(result.program.prefix) for result in results) / num_samples
    avg_length = sum(result.program.length for result in results) / num_samples
    avg_entropy = sum(float(result.entropy_sum.detach()) for result in results) / num_samples

    print(f"num_samples: {num_samples}")
    print(f"valid_rate: {valid_rate:.4f}")
    print(f"avg_length: {avg_length:.4f}")
    print(f"avg_entropy_sum: {avg_entropy:.4f}")
    print("example_programs:")
    # 打印前 10 个样例，同时显示 prefix、infix、log_prob 和 entropy。
    for result in results[:10]:
        print(
            f"- prefix={result.program.prefix_string()} | infix={result.program.infix} | "
            f"log_prob_sum={float(result.log_prob_sum.detach()):.4f} | "
            f"entropy_sum={float(result.entropy_sum.detach()):.4f}"
        )


if __name__ == "__main__":
    # 直接运行该脚本时执行 main；被 import 时不会自动采样。
    main()
