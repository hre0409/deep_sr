import numpy as np

from dsr import RandomSamplerConfig, TokenLibrary, random_search


def _x_grid(n: int = 120) -> np.ndarray:
    # 生成一列 x1 输入，形状是 (n, 1)，和 evaluator 的 X 约定一致。
    return np.linspace(-1, 1, n).reshape(-1, 1)


def test_random_search_runs_on_r1_to_r4_tasks():
    # 小 token 空间能覆盖线性、二次和 sin 相关表达式，同时让测试速度可控。
    library = TokenLibrary(["add", "sub", "mul", "sin", "const", "x1"])
    config = RandomSamplerConfig(
        max_length=7,
        min_length=3,
        forbid_const_only=True,
        max_depth=4,
        max_const_count=3,
    )
    X = _x_grid()
    # R1-R4 是动手任务里的典型目标函数。
    tasks = [
        X[:, 0] + 1.0,
        2.5 * X[:, 0] + 1.3,
        1.7 * X[:, 0] ** 2 - 0.4,
        3.0 * np.sin(X[:, 0]) + 0.2,
    ]

    for i, y in enumerate(tasks):
        # 每个任务跑一个小规模 random search，验证流程字段和缓存统计都正常。
        result = random_search(
            X,
            y,
            num_samples=1000,
            library=library,
            sampler_config=config,
            seed=i,
            top_k=3,
        )
        assert result.num_samples == 1000
        assert result.num_unique_programs > 0
        assert 0.0 <= result.cache_hit_rate <= 1.0
        assert result.best_prefix
        assert result.best_infix
        assert np.isfinite(result.best_mse)
        assert result.best_reward > 0.0
        assert len(result.top_k) <= 3


def test_random_search_finds_r2_reasonable_expression_within_50000_samples():
    # R2 目标是 y = 2.5*x + 1.3；搜索空间限制为长度 5，便于稳定找到等价结构。
    library = TokenLibrary(["add", "sub", "mul", "sin", "const", "x1"])
    config = RandomSamplerConfig(
        max_length=5,
        min_length=5,
        forbid_const_only=True,
        max_depth=3,
        max_const_count=2,
    )
    X = _x_grid(160)
    y = 2.5 * X[:, 0] + 1.3

    # 50000 次内应找到 MSE < 1e-6 的表达式，这是本阶段重点验收项。
    result = random_search(
        X,
        y,
        num_samples=50000,
        library=library,
        sampler_config=config,
        seed=11,
        top_k=5,
    )

    assert result.best_mse < 1e-6
    assert result.best_reward > 0.99
