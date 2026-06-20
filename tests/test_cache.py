import numpy as np

from dsr import CacheEntry, Program, ProgramCache, TokenLibrary


def _entry(value: float) -> CacheEntry:
    # 测试缓存时不关心真实优化过程，用一个小工具快速造 CacheEntry。
    return CacheEntry(
        reward=value,
        mse=1.0 - value,
        nmse=1.0 - value,
        r2=value,
        const_values=np.array([value]),
        success=True,
    )


def test_same_token_sequence_hits_cache():
    # 同一个 prefix 生成同一个 structure_key，放入缓存后应能命中。
    library = TokenLibrary(["add", "const", "x1"])
    program = Program.from_prefix("add x1 const", library)
    cache = ProgramCache()

    # program.structure_key() 生成结构 key；_entry(0.5) 模拟 reward=0.5 的缓存结果。
    # cache.put(...) 就是把“这个表达式结构 -> 这份结果”存进缓存。
    cache.put(program.structure_key(), _entry(0.5))

    assert cache.get(program.structure_key()) is not None
    assert cache.num_hits == 1
    assert cache.num_misses == 0


def test_different_token_sequence_misses_cache():
    # add 和 sub 的 token 序列不同，所以 structure_key 不同，应该未命中。
    library = TokenLibrary(["add", "sub", "const", "x1"])
    first = Program.from_prefix("add x1 const", library)
    second = Program.from_prefix("sub x1 const", library)
    cache = ProgramCache()

    # 这里只缓存 first 的结构，后面查询 second 应该查不到。
    cache.put(first.structure_key(), _entry(0.5))

    assert cache.get(second.structure_key()) is None
    assert cache.num_misses == 1


def test_different_constant_values_share_structure_key():
    # 缓存 key 只看表达式结构，不看优化后的常数值。
    library = TokenLibrary(["add", "const", "x1"])
    first = Program.from_prefix("add x1 const", library)
    second = Program.from_prefix(["add", "x1", "const"], library)

    assert first.structure_key() == second.structure_key()

    cache = ProgramCache()
    # first 和 second 的结构 key 相同，所以第二次 put 会覆盖第一次的 entry。
    cache.put(first.structure_key(), _entry(0.1))
    cache.put(second.structure_key(), _entry(0.9))

    # 同一个 key 第二次 put 会覆盖旧值，但缓存大小仍为 1。
    assert cache.size == 1
    assert cache.get(first.structure_key()).reward == 0.9


def test_hit_rate_is_correct():
    # 查询 1 次命中、2 次未命中，因此 hit_rate 应该是 1/3。
    library = TokenLibrary(["add", "sub", "const", "x1"])
    first = Program.from_prefix("add x1 const", library)
    second = Program.from_prefix("sub x1 const", library)
    cache = ProgramCache()
    # 先放入 first，后面 get(first) 是命中，get(second) 是未命中。
    cache.put(first.structure_key(), _entry(0.5))

    cache.get(first.structure_key())
    cache.get(second.structure_key())
    cache.get(second.structure_key())

    assert cache.num_hits == 1
    assert cache.num_misses == 2
    assert cache.hit_rate == 1 / 3


def test_max_size_evicts_oldest_entry():
    # max_size=2 时，放入第三个不同结构会淘汰最早插入的 first。
    library = TokenLibrary(["add", "sub", "mul", "const", "x1"])
    first = Program.from_prefix("add x1 const", library)
    second = Program.from_prefix("sub x1 const", library)
    third = Program.from_prefix("mul x1 const", library)
    cache = ProgramCache(max_size=2)

    # 连续放 3 个不同 key，但容量只有 2，所以 first 会被 FIFO 淘汰。
    cache.put(first.structure_key(), _entry(0.1))
    cache.put(second.structure_key(), _entry(0.2))
    cache.put(third.structure_key(), _entry(0.3))

    assert cache.size == 2
    assert first.structure_key() not in cache
    assert second.structure_key() in cache
    assert third.structure_key() in cache
