"""Random search baseline：采样表达式、优化常数、计算奖励并保留最优结果。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time

import numpy as np

from dsr_core import optimize_constants

from .cache import CacheEntry, ProgramCache
from .library import TokenLibrary
from .program import Program
from .random_sampler import RandomProgramSampler, RandomSamplerConfig
from .reward import compute_reward


@dataclass(slots=True)
class ProgramScore:
    # 保存一个表达式结构对应的搜索结果，便于排序和输出 top-k。
    program: Program
    const_values: np.ndarray | None
    mse: float
    reward: float
    success: bool


@dataclass(slots=True)
class SearchResult:
    # 总采样次数，包含重复结构。
    num_samples: int
    # 实际出现过的不同结构数量。
    num_unique_programs: int
    # 缓存命中率，越高说明重复结构越多、缓存节省越明显。
    cache_hit_rate: float
    # 当前找到的最佳表达式信息。
    best_prefix: str
    best_infix: str
    best_constants: np.ndarray | None
    best_mse: float
    best_reward: float
    # 搜索耗时，单位是秒。
    runtime: float
    # 分数最高的若干表达式，方便调试和对比。
    top_k: list[ProgramScore] = field(default_factory=list)


def random_search(
    X: np.ndarray,
    y: np.ndarray,
    num_samples: int,
    library: TokenLibrary | None = None,
    sampler_config: RandomSamplerConfig | None = None,
    seed: int = 0,
    cache: ProgramCache | None = None,
    top_k: int = 5,
    alpha: float = 1e-3,
) -> SearchResult:
    """在合法表达式空间中做随机搜索。"""

    # 未显式传入时，使用默认 token library 和默认缓存。
    library = library or TokenLibrary()
    sampler = RandomProgramSampler(library=library, config=sampler_config, seed=seed)
    cache = cache or ProgramCache()
    # records 只保存每个结构第一次出现后的结果，避免 top-k 里全是重复项。
    records: dict[tuple[int, ...], ProgramScore] = {}
    best: ProgramScore | None = None
    start = time.perf_counter()

    for _ in range(num_samples):
        # 1. 随机采样一个语法合法的 Program。
        program = sampler.sample()
        # 2. 结构 key 只由 token id 组成，不包含常数优化后的数值。
        key = program.structure_key()
        # 3. 如果这个结构以前算过，就直接复用缓存结果。
        entry = cache.get(key)

        if entry is None:
            # 缓存未命中时才真正执行常数优化和 reward 计算。
            entry = _evaluate_program(program, X, y, alpha=alpha)
            cache.put(key, entry)

        if key not in records:
            # 第一次见到该结构时，记录下来用于 unique 统计和 top-k。
            records[key] = ProgramScore(
                program=program,
                const_values=entry.const_values,
                mse=entry.mse,
                reward=entry.reward,
                success=entry.success,
            )

        score = records[key]
        # 只用成功表达式竞争 best；reward 越大越好。
        if score.success and (best is None or score.reward > best.reward):
            best = score

    # 统计搜索耗时。
    runtime = time.perf_counter() - start
    # 排序优先保留成功表达式，其次 MSE 小、reward 大。
    sorted_scores = sorted(
        records.values(),
        key=lambda item: (item.success, -item.mse, item.reward),
        reverse=True,
    )
    top_scores = sorted_scores[:top_k]

    # 如果一个成功表达式都没有，返回空 best 字段，避免调用方崩溃。
    if best is None:
        best_prefix = ""
        best_infix = ""
        best_constants = None
        best_mse = math.inf
        best_reward = 0.0
    else:
        best_prefix = best.program.prefix_string()
        best_infix = best.program.infix
        best_constants = best.const_values
        best_mse = best.mse
        best_reward = best.reward

    # 汇总成 SearchResult，供测试、脚本和后续 DSR 训练模块使用。
    return SearchResult(
        num_samples=num_samples,
        num_unique_programs=len(records),
        cache_hit_rate=cache.hit_rate,
        best_prefix=best_prefix,
        best_infix=best_infix,
        best_constants=best_constants,
        best_mse=float(best_mse),
        best_reward=float(best_reward),
        runtime=runtime,
        top_k=top_scores,
    )


def _evaluate_program(program: Program, X: np.ndarray, y: np.ndarray, alpha: float) -> CacheEntry:
    # 默认无常数表达式不需要优化；有 const 才调用 dsr_core.optimize_constants。
    const_values: np.ndarray | None = None
    if program.const_count > 0:
        opt_result = optimize_constants(program.node, X, y, method="least_squares", seed=0)
        # 优化失败时把该结构标为失败，随机搜索主循环会跳过它竞争 best。
        if not opt_result.success or opt_result.const_values is None:
            return CacheEntry(
                reward=0.0,
                mse=math.inf,
                nmse=math.inf,
                r2=-math.inf,
                const_values=opt_result.const_values,
                success=False,
            )
        const_values = opt_result.const_values

    # 用优化后的常数计算 reward/mse/nmse/r2。
    reward_result = compute_reward(program, X, y, const_values=const_values, alpha=alpha)
    # CacheEntry 是缓存层保存的轻量结果，不把整个 Program 放进去。
    return CacheEntry(
        reward=reward_result.reward,
        mse=reward_result.mse,
        nmse=reward_result.nmse,
        r2=reward_result.r2,
        const_values=const_values,
        success=reward_result.success,
    )
