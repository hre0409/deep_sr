import torch

from dsr import Program, SampleResult, TokenLibrary, risk_seeking_update


def _samples_from_log_probs(log_probs: torch.Tensor) -> list[SampleResult]:
    # 构造一个最简单的 Program，测试 risk-seeking loss 时不关心表达式内容。
    library = TokenLibrary(["x1"])
    program = Program.from_prefix("x1", library)
    # 每个 SampleResult 使用一条 log_prob 和一个固定 entropy。
    return [
        SampleResult(
            program=program,
            log_prob_sum=log_probs[i],
            entropy_sum=torch.tensor(0.5, dtype=log_probs.dtype),
            success=True,
        )
        for i in range(log_probs.shape[0])
    ]


def test_epsilon_one_uses_all_samples():
    # epsilon=1.0 时 threshold 是最小 reward，因此所有样本都进入 elite。
    log_probs = torch.nn.Parameter(torch.tensor([-1.0, -2.0, -3.0]))
    samples = _samples_from_log_probs(log_probs)
    rewards = torch.tensor([0.1, 0.2, 0.3])

    result = risk_seeking_update(samples, rewards, epsilon=1.0)

    assert torch.equal(result.elite_mask, torch.tensor([True, True, True]))
    assert torch.isclose(result.threshold, torch.tensor(0.1))


def test_small_epsilon_selects_top_samples_only():
    # epsilon=0.1 时只保留最高 reward 附近的 top 样本。
    log_probs = torch.nn.Parameter(torch.tensor([-1.0, -2.0, -3.0, -4.0, -5.0]))
    samples = _samples_from_log_probs(log_probs)
    rewards = torch.tensor([0.1, 0.2, 0.9, 0.4, 0.3])

    result = risk_seeking_update(samples, rewards, epsilon=0.1)

    assert torch.equal(result.elite_mask, torch.tensor([False, False, True, False, False]))
    assert result.threshold > 0.4


def test_higher_reward_has_larger_gradient_weight():
    # reward 越高，weights = reward - threshold 越大，对 log_prob 的梯度影响也越大。
    log_probs = torch.nn.Parameter(torch.tensor([-1.0, -2.0, -3.0]))
    samples = _samples_from_log_probs(log_probs)
    rewards = torch.tensor([1.0, 2.0, 4.0])

    result = risk_seeking_update(samples, rewards, epsilon=1.0)
    result.loss.backward()

    assert result.weights[2] > result.weights[1] > result.weights[0]
    assert abs(log_probs.grad[2]) > abs(log_probs.grad[1]) > abs(log_probs.grad[0])


def test_loss_can_backward_and_has_no_nan():
    # loss 必须是有限标量，并且 backward 后梯度也不能出现 nan。
    log_probs = torch.nn.Parameter(torch.tensor([-0.5, -1.0, -1.5, -2.0]))
    samples = _samples_from_log_probs(log_probs)
    rewards = torch.tensor([0.2, 0.7, 0.4, 0.9])

    result = risk_seeking_update(samples, rewards, epsilon=0.5, entropy_coef=1e-3)
    result.loss.backward()

    assert result.loss.ndim == 0
    assert torch.isfinite(result.loss)
    assert log_probs.grad is not None
    assert torch.all(torch.isfinite(log_probs.grad))


def test_entropy_bonus_reduces_total_loss():
    # 加 entropy bonus 后，总 loss 应等于 pg_loss - entropy_coef * entropy。
    log_probs = torch.nn.Parameter(torch.tensor([-1.0, -2.0, -3.0]))
    samples = _samples_from_log_probs(log_probs)
    rewards = torch.tensor([0.3, 0.6, 0.9])

    result = risk_seeking_update(samples, rewards, epsilon=1.0, entropy_coef=0.2)

    expected = result.policy_gradient_loss - 0.2 * result.entropy
    torch.testing.assert_close(result.loss, expected)
