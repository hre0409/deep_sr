"""Program：把 prefix 表达式包装成后续搜索可直接使用的对象。"""

from __future__ import annotations

from dataclasses import dataclass

from dsr_core import Node, count_consts, parse_prefix, tree_to_string

from .library import TokenLibrary


# slots=True 会让 Program 只能拥有下面声明过的字段，不能运行时随便新增属性。
# 这样既能防止拼错属性名，也能让大量 Program 对象更省内存。
@dataclass(slots=True)
class Program:
    """一个已经解析完成的符号回归表达式。

    Program 同时保存原始 prefix、表达式树、字符串形式和统计信息。
    structure_key 只依赖 token 结构，不包含优化后的常数值。
    """

    # prefix 保存前缀 token，例如 ("add", "x1", "const")。
    prefix: tuple[str, ...]
    # node 是 dsr_core.parser 解析出来的表达式树根节点。
    node: Node
    # infix 是更适合人看的中缀字符串，例如 "(x1 + c0)"。
    infix: str
    # length 是表达式 token 数量，可用于复杂度惩罚。
    length: int
    # const_count 是表达式里 const 占位符的数量。
    const_count: int
    # library 记录这个 Program 使用的是哪一套 token/id 映射。
    library: TokenLibrary

    # @classmethod 表示这个方法属于类 Program 本身，不需要先创建对象再调用。
    # 它常用来写“替代构造器”：这里就是从 prefix 字符串/列表创建 Program 对象。
    @classmethod
    def from_prefix(
        cls,
        prefix: str | list[str] | tuple[str, ...],
        library: TokenLibrary | None = None,
    ) -> "Program":
        # 为了调用方便，允许用户传入字符串或 token 列表。
        if isinstance(prefix, str):
            # split() 会按空格、换行、Tab 等空白字符切分字符串。
            # 例如 "add x1 const".split() 得到 ["add", "x1", "const"]。
            # 再用 tuple(...) 固定成 ("add", "x1", "const")，后面不容易被误改。
            tokens = tuple(prefix.split())
        else:
            # 如果用户已经传 list/tuple，就统一转成 tuple 保存，保证内部格式一致。
            tokens = tuple(prefix)
        # 没传 library 时使用默认 token 空间。
        if library is None:
            library = TokenLibrary()
        # 先检查 token 是否在 library 里，错误会比 parser 更清晰。
        for token in tokens:
            if token not in library:
                raise ValueError(f"Token {token!r} is not in the library.")
        # 真正的前缀解析交给第一阶段实现的 dsr_core.parse_prefix。
        node = parse_prefix(tokens)
        # 把常用派生信息一次算好，后续 reward/cache/search 可直接读取。
        return cls(
            prefix=tokens,
            node=node,
            infix=tree_to_string(node),
            length=len(tokens),
            const_count=count_consts(node),
            library=library,
        )

    def structure_key(self) -> tuple[int, ...]:
        # 用 token id tuple 表示表达式结构，例如 ("add","x1") -> (0, 3)。
        # 这里故意不放 const_values，因为缓存按“结构”复用。
        # 同一个结构即使优化出不同常数，key 也相同，便于 cache 避免重复计算。
        return self.library.tokens_to_ids(self.prefix)

    def prefix_string(self) -> str:
        # 把 token tuple 还原成空格分隔字符串，方便打印和写结果文档。
        return " ".join(self.prefix)
