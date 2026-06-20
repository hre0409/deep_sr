"""ProgramCache：按表达式结构缓存计算结果，避免重复优化同一表达式。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class CacheEntry:
    # 缓存里保存一次表达式评估后的核心结果。
    reward: float
    mse: float
    nmse: float
    r2: float
    # const_values 是这个结构优化出来的常数；没有常数时为 None。
    const_values: np.ndarray | None
    success: bool


class ProgramCache:
    """用 Program.structure_key() 作为 key 的 FIFO 缓存。

    key 的含义是“表达式结构的编号版”，例如 add x1 const 可能变成 (0, 4, 3)。
    key 只包含 token 结构，不包含优化出来的常数值。
    """

    def __init__(self, max_size: int | None = None) -> None:
        # max_size=None 表示不限容量；否则必须是正整数。
        if max_size is not None and max_size <= 0:
            raise ValueError("max_size must be positive or None.")
        self.max_size = max_size
        # OrderedDict 会保留插入顺序，便于超过容量时删除最早插入的项。
        self._entries: OrderedDict[tuple[int, ...], CacheEntry] = OrderedDict()
        # 命中/未命中计数用于计算 hit_rate。
        self.num_hits = 0
        self.num_misses = 0

    @property
    def size(self) -> int:
        # 当前缓存了多少个不同表达式结构。
        return len(self._entries)

    @property
    def hit_rate(self) -> float:
        # 命中率 = hits / (hits + misses)；没有查询过时返回 0。
        total = self.num_hits + self.num_misses
        return self.num_hits / total if total else 0.0

    def get(self, key: tuple[int, ...]) -> CacheEntry | None:
        # key 是 tuple[int, ...]，代表一个 prefix 表达式的 token id 序列。
        # 相同 key 表示表达式结构相同，因此可以复用之前的优化和 reward 结果。
        # get 同时负责统计命中情况：找到就 hits + 1。
        if key in self._entries:
            self.num_hits += 1
            return self._entries[key]
        # 没找到说明这个结构还没算过，需要外部重新 evaluate/optimize。
        self.num_misses += 1
        return None

    def put(self, key: tuple[int, ...], entry: CacheEntry) -> None:
        # 已存在的 key 直接覆盖结果，不改变缓存大小。
        if key in self._entries:
            # 这一行不能删：它负责用新的 entry 更新旧缓存。
            # 如果只 return，第二次 put 同一个 key 时，缓存里会一直保留旧结果。
            self._entries[key] = entry
            return
        # 如果达到容量上限，popitem(last=False) 删除最早插入的结构。
        if self.max_size is not None and len(self._entries) >= self.max_size:
            self._entries.popitem(last=False)
        # 新结构插入到 OrderedDict 的末尾。
        # 等价于把 “这个表达式结构 key -> 它的 CacheEntry 结果” 存起来。
        self._entries[key] = entry

    def __contains__(self, key: tuple[int, ...]) -> bool:
        # 支持写 `key in cache`，测试淘汰逻辑时很方便。
        return key in self._entries
