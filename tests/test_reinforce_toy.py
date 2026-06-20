import torch

from dsr.reinforce_toy import (
    TOY_TARGET,
    ToyReinforceConfig,
    ToySequencePolicy,
    compute_match_rewards,
    reinforce_loss,
    sample_toy_batch,
    sequence_probability,
    token_ids_for_sequence,
    train_toy_reinforce,
)


def test_match_reward_counts_correct_positions():
    # 目标 A B C 会被转换成整数 id：[0, 1, 2]。
    target_ids = token_ids_for_sequence(TOY_TARGET)
    # 构造三条手动样本：
    # [0,1,2] 完全匹配，reward=1；
    # [0,0,2] 匹配第 1 和第 3 个位置，reward=2/3；
    # [2,2,2] 只匹配第 3 个位置，reward=1/3。
    token_ids = torch.tensor(
        [
            [0, 1, 2],
            [0, 0, 2],
            [2, 2, 2],
        ],
        dtype=torch.long,
    )

    # compute_match_rewards 应按“匹配位置数 / 序列长度”计算 reward。
    rewards = compute_match_rewards(token_ids, target_ids)

    torch.testing.assert_close(rewards, torch.tensor([1.0, 2.0 / 3.0, 1.0 / 3.0]))


def test_categorical_sampling_returns_log_prob_and_entropy_tensors():
    # 固定 seed 后，本次 Categorical 采样可复现。
    torch.manual_seed(0)
    # 初始 policy 的 logits 全 0，因此每个位置 A/B/C 概率相同。
    policy = ToySequencePolicy()

    # 采样 16 条序列，并返回 token_ids、reward、log_prob_sum、entropy_sum。
    batch = sample_toy_batch(policy, batch_size=16)

    # token_ids 是 16 条长度为 3 的序列。
    assert batch.token_ids.shape == (16, 3)
    # sequences 是给人看的字符串版本，也应该有 16 条。
    assert len(batch.sequences) == 16
    # 每条序列都有一个 log_prob_sum、entropy_sum 和 reward。
    assert batch.log_prob_sums.shape == (16,)
    assert batch.entropy_sums.shape == (16,)
    assert batch.rewards.shape == (16,)
    # 任务 8 明确要求 log_prob_sum 和 entropy_sum 都是 torch.Tensor。
    assert isinstance(batch.log_prob_sums, torch.Tensor)
    assert isinstance(batch.entropy_sums, torch.Tensor)
    # reward 是匹配比例，所以范围一定在 [0, 1]。
    assert torch.all((batch.rewards >= 0.0) & (batch.rewards <= 1.0))


def test_reinforce_loss_uses_baseline_entropy_and_can_backward():
    # 固定 seed，保证测试稳定。
    torch.manual_seed(1)
    policy = ToySequencePolicy()
    batch = sample_toy_batch(policy, batch_size=32)

    # reinforce_loss 会使用 batch 平均 reward 作为 baseline，并加入 entropy bonus。
    loss_result = reinforce_loss(
        batch.log_prob_sums,
        batch.rewards,
        batch.entropy_sums,
        entropy_coef=1e-3,
    )
    # loss 必须能 backward，这验证了 log_prob 和 policy 参数之间的梯度链路是通的。
    loss_result.loss.backward()

    # loss 是一个标量 tensor。
    assert loss_result.loss.ndim == 0
    # loss 和 baseline 都不能是 nan/inf。
    assert torch.isfinite(loss_result.loss)
    assert torch.isfinite(loss_result.baseline)
    # backward 后，policy.logits 应该拿到有效梯度。
    assert policy.logits.grad is not None
    assert torch.all(torch.isfinite(policy.logits.grad))


def test_training_increases_target_sequence_probability_above_threshold():
    # 用固定 seed 训练 300 步，目标是让 P(A B C) 明显超过 0.9。
    config = ToyReinforceConfig(seed=7, num_steps=300, batch_size=256)

    result = train_toy_reinforce(config)

    # 初始均匀概率约为 1/27=0.037，所以应小于 0.05。
    assert result.initial_target_probability < 0.05
    # 任务 8 验收标准：训练后 P(A B C) > 0.9。
    assert result.final_target_probability > 0.9
    # 最终概率必须比初始概率更高，说明 policy gradient 学到了东西。
    assert result.final_target_probability > result.initial_target_probability


def test_seed_reproducibility_for_training():
    # 同一个 config、同一个 seed，完整训练轨迹应该可复现。
    config = ToyReinforceConfig(seed=11, num_steps=120, batch_size=128)

    first = train_toy_reinforce(config)
    second = train_toy_reinforce(config)

    # 两次训练后的 logits 应完全一致。
    torch.testing.assert_close(first.policy.logits, second.policy.logits)
    # 记录下来的目标概率曲线也应该一致。
    assert first.probability_history == second.probability_history
    # 用最终 policy 重新计算 P(A B C)，两次结果也应该一致。
    assert sequence_probability(first.policy).item() == sequence_probability(second.policy).item()
