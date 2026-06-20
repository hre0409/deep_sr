from __future__ import annotations

from pathlib import Path
import sys

import torch

# 把项目根目录加入 sys.path，保证直接运行脚本时也能 import dsr。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dsr import LSTMPolicy, RandomSamplerConfig, TokenLibrary, risk_seeking_update


def main() -> None:
    # 先用 LSTM policy 采样一个小 batch，模拟正式训练前的一次 batch。
    library = TokenLibrary(["add", "sub", "mul", "sin", "const", "x1"])
    constraints = RandomSamplerConfig(max_length=7, min_length=2, forbid_const_only=True)
    policy = LSTMPolicy(vocab_size=16, embedding_dim=16, hidden_size=24, seed=3)
    torch.manual_seed(3)
    samples = [
        policy.sample_program(library, max_length=constraints.max_length, constraints=constraints)
        for _ in range(8)
    ]

    # 这里用一组手工 reward 演示 risk-seeking update；正式训练中 reward 来自 compute_reward。
    rewards = torch.tensor([0.10, 0.20, 0.35, 0.90, 0.40, 0.75, 0.15, 0.60])
    result = risk_seeking_update(samples, rewards, epsilon=0.25, entropy_coef=1e-3)

    print(f"rewards: {rewards.tolist()}")
    print(f"threshold: {float(result.threshold):.4f}")
    print(f"elite_mask: {result.elite_mask.tolist()}")
    print(f"weights: {[round(float(x), 4) for x in result.weights]}")
    print(f"policy_gradient_loss: {float(result.policy_gradient_loss.detach()):.6f}")
    print(f"entropy: {float(result.entropy.detach()):.6f}")
    print(f"loss: {float(result.loss.detach()):.6f}")
    print("elite_programs:")
    # 打印进入 elite 的表达式，方便观察哪些样本参与更新。
    for is_elite, sample, reward in zip(result.elite_mask.tolist(), samples, rewards.tolist()):
        if is_elite:
            print(f"- reward={reward:.2f}, prefix={sample.program.prefix_string()}")


if __name__ == "__main__":
    # 直接运行该脚本时执行 main；被 import 时不会自动采样。
    main()
