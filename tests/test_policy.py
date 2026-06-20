import torch

from dsr import LSTMPolicy, RandomSamplerConfig, TokenLibrary
from dsr_core import is_valid_prefix


def test_lstm_policy_samples_valid_programs_with_tensors_and_structure_keys():
    # 使用小 token 空间让采样速度稳定，同时覆盖函数、const 和变量。
    library = TokenLibrary(["add", "sub", "mul", "sin", "const", "x1"])
    # 约束和任务 9 要求一致：长度、深度、常数数量、非纯常数。
    constraints = RandomSamplerConfig(
        max_length=8,
        min_length=2,
        forbid_const_only=True,
        max_depth=4,
        max_const_count=3,
    )
    # 固定 seed 初始化 policy，让测试可复现。
    policy = LSTMPolicy(vocab_size=16, embedding_dim=16, hidden_size=24, seed=123)

    num_samples = 10000
    valid_count = 0
    for _ in range(num_samples):
        # 每次从 LSTM policy 采样一个表达式。
        result = policy.sample_program(library, max_length=constraints.max_length, constraints=constraints)
        # success 应为 True，说明动态 mask 成功约束了表达式生成。
        assert result.success
        # log_prob_sum 和 entropy_sum 是后续 policy gradient 需要的 tensor。
        assert isinstance(result.log_prob_sum, torch.Tensor)
        assert isinstance(result.entropy_sum, torch.Tensor)
        # 表达式长度不能超过 max_length。
        assert result.program.length <= constraints.max_length
        # forbid_const_only=True 时，表达式里必须至少包含一个变量。
        assert any(token.startswith("x") for token in result.program.prefix)
        # 每个表达式都应该能生成 structure_key，供 cache 使用。
        key = result.program.structure_key()
        assert isinstance(key, tuple)
        # parser 语法检查应该通过。
        if is_valid_prefix(result.program.prefix):
            valid_count += 1

    # 任务要求合法率 > 99%，动态 mask 正常时应接近 100%。
    assert valid_count / num_samples > 0.99


def test_lstm_policy_seed_reproducibility():
    # 同一个初始化 seed + 同一个采样 seed，应该得到完全一致的采样序列。
    library = TokenLibrary(["add", "sub", "mul", "sin", "const", "x1"])
    constraints = RandomSamplerConfig(max_length=7, min_length=2, forbid_const_only=True)

    first_policy = LSTMPolicy(vocab_size=16, embedding_dim=16, hidden_size=24, seed=7)
    torch.manual_seed(99)
    first_prefixes = [
        first_policy.sample_program(library, max_length=7, constraints=constraints).program.prefix
        for _ in range(100)
    ]

    second_policy = LSTMPolicy(vocab_size=16, embedding_dim=16, hidden_size=24, seed=7)
    torch.manual_seed(99)
    second_prefixes = [
        second_policy.sample_program(library, max_length=7, constraints=constraints).program.prefix
        for _ in range(100)
    ]

    assert first_prefixes == second_prefixes


def test_lstm_policy_remaining_steps_mask_forces_terminal_closure():
    # 这个配置 max_length=3，表达式要么是长度 3 的二元表达式，要么不能闭合。
    # remaining_steps == open_slots 时，mask 必须强制 terminal token，避免生成未闭合表达式。
    library = TokenLibrary(["add", "const", "x1"])
    constraints = RandomSamplerConfig(
        max_length=3,
        min_length=3,
        forbid_const_only=True,
        max_depth=2,
        max_const_count=1,
    )
    policy = LSTMPolicy(vocab_size=8, embedding_dim=12, hidden_size=16, seed=4)

    for _ in range(1000):
        result = policy.sample_program(library, max_length=3, constraints=constraints)
        assert result.success
        assert result.program.length == 3
        assert is_valid_prefix(result.program.prefix)
