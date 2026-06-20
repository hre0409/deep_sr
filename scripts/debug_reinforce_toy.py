from __future__ import annotations

from pathlib import Path
import sys

import torch

# 把项目根目录加入 sys.path，保证直接运行脚本时也能 import dsr。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dsr.reinforce_toy import TOY_TARGET, ToyReinforceConfig, sequence_probability, train_toy_reinforce


def main() -> None:
    # 使用固定配置训练 toy policy。目标是让 P(A B C) 超过 0.9。
    config = ToyReinforceConfig(seed=0, num_steps=300, batch_size=256)
    result = train_toy_reinforce(config)

    # 把训练后的 logits 转成概率，便于观察每个位置更偏向哪个 token。
    probs = torch.softmax(result.policy.logits.detach(), dim=-1)
    # 打印目标序列和训练前后目标序列概率。
    print(f"target_sequence: {' '.join(TOY_TARGET)}")
    print(f"initial_probability: {result.initial_target_probability:.6f}")
    print(f"final_probability: {result.final_target_probability:.6f}")
    print(f"final_mean_reward: {result.reward_history[-1]:.6f}")
    print("position_probabilities:")
    # 逐位置打印 A/B/C 的概率。例如第 1 个位置应接近 A=1。
    for position, row in enumerate(probs, start=1):
        values = ", ".join(
            f"{token}={float(prob):.4f}"
            for token, prob in zip(config.tokens, row)
        )
        print(f"- position_{position}: {values}")
    # 再调用 sequence_probability 复核一次 P(A B C)。
    print(f"checked_probability: {float(sequence_probability(result.policy).item()):.6f}")


if __name__ == "__main__":
    # 直接运行该脚本时执行 main；被 import 时不会自动训练和打印。
    main()
