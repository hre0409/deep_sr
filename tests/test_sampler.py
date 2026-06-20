import numpy as np

from dsr import RandomProgramSampler, RandomSamplerConfig, TokenLibrary
from dsr_core import evaluate, is_valid_prefix


def test_random_sampler_generates_valid_safe_programs():
    # 使用默认 token 空间，测试采样器在常见约束下能大量生成合法表达式。
    library = TokenLibrary()
    config = RandomSamplerConfig(
        max_length=12,
        min_length=2,
        forbid_const_only=True,
        max_depth=5,
        max_const_count=4,
    )
    sampler = RandomProgramSampler(library=library, config=config, seed=123)
    # X 提供 x1/x2/x3 三列，覆盖默认 library 里的三个变量。
    X = np.column_stack(
        [
            np.linspace(-1, 1, 50),
            np.linspace(1, -1, 50),
            np.linspace(-0.5, 0.5, 50),
        ]
    )

    num_samples = 10000
    valid_count = 0
    for _ in range(num_samples):
        program = sampler.sample()
        # is_valid_prefix 验证语法；evaluate 验证 protected operators 下数值安全。
        if is_valid_prefix(program.prefix):
            valid_count += 1
        assert program.length <= config.max_length
        assert any(token.startswith("x") for token in program.prefix)
        constants = np.ones(program.const_count)
        result = evaluate(program.node, X, constants)
        assert result.success

    # 目标是几乎全部合法，文档验收要求合法率 > 99.9%。
    assert valid_count / num_samples > 0.999


def test_random_sampler_seed_reproducibility():
    # 同一个 seed、同一个配置，前 100 个采样结果应该完全一致。
    library = TokenLibrary(["add", "sub", "mul", "sin", "const", "x1"])
    config = RandomSamplerConfig(max_length=8, min_length=2, forbid_const_only=True)
    first = RandomProgramSampler(library=library, config=config, seed=7)
    second = RandomProgramSampler(library=library, config=config, seed=7)

    first_prefixes = [first.sample().prefix for _ in range(100)]
    second_prefixes = [second.sample().prefix for _ in range(100)]

    assert first_prefixes == second_prefixes
