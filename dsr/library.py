"""TokenLibrary：管理表达式里 token 和编号之间的对应关系。"""

from __future__ import annotations

from dataclasses import dataclass, field

from dsr_core import FUNCTIONS


# 默认 token 空间：前 8 个是函数，后面是常数占位符和变量。
# x1/x2/x3 分别对应输入矩阵 X 的第 1/2/3 列。
DEFAULT_TOKENS = (
    "add",
    "sub",
    "mul",
    "div",
    "sin",
    "cos",
    "exp",
    "log",
    "const",
    "x1",
    "x2",
    "x3",
)


@dataclass(slots=True)
class TokenLibrary:
    """稳定保存 token/id 映射，并提供 arity 查询。

    缓存 key 会使用 tuple(token_ids)，所以同一个 library 里的编号必须稳定。
    注意：这里不保存优化后的常数值，只保存表达式结构本身。
    """

    # tokens 是当前搜索空间里允许出现的所有符号。
    tokens: tuple[str, ...] = DEFAULT_TOKENS
    # tuple 表示“有顺序、不可直接修改的一组数据”。
    # tuple[str, ...] 表示元组里全是字符串，... 表示长度不限。
    # DEFAULT_TOKENS 是默认值：用户不传 tokens 时就使用这套符号表。
    # _token_to_id 是内部字典，例如 {"add": 0, "const": 8}。
    # init=False 表示 dataclass 不自动要求用户传入它，而是在 __init__ 里手动创建。
    _token_to_id: dict[str, int] = field(init=False, repr=False)
    # dict[str, int] 表示字典：key 是字符串 token，value 是整数编号。
    # field 用来给 dataclass 字段加规则；init=False 表示创建对象时不用用户传它。
    # repr=False 表示 print(library) 时隐藏这个内部字典，让输出更干净。

    def __init__(self, tokens: list[str] | tuple[str, ...] | None = None) -> None:
        # 如果用户没指定 token 空间，就使用默认集合。
        if tokens is None:
            tokens = DEFAULT_TOKENS
        # token 必须唯一，否则同一个符号会对应多个含义，缓存 key 也会混乱。
        if len(tokens) != len(set(tokens)):
            raise ValueError("TokenLibrary tokens must be unique.")
        # 固定成 tuple，避免外部 list 被修改后影响 library。
        self.tokens = tuple(tokens)
        # 按 tokens 的顺序分配整数 id，后续 structure_key 就依赖这个顺序。
        self._token_to_id = {token: i for i, token in enumerate(self.tokens)}
        # enumerate(self.tokens) 会一边遍历 token，一边给出下标 i，例如 (0, "add")。
        # 字典生成式把这些配对变成 {"add": 0, "sub": 1, ...}，之后可快速查编号。

    def __contains__(self, token: str) -> bool:
        # 支持写 `"add" in library`，用于快速判断 token 是否被允许。
        # 对 dict 使用 in 时，默认检查 key，不检查 value。
        # 所以这里是在问：token 这个符号名是否存在于 _token_to_id 字典里。
        return token in self._token_to_id

    # @property 让一个无参数方法像属性一样访问，例如 library.token_to_id。
    # 这样外部不用写 library.token_to_id()，读起来更像“查看一个属性”。
    @property
    def token_to_id(self) -> dict[str, int]:
        # 返回一份拷贝，避免外部代码直接改坏内部映射。
        # dict(self._token_to_id) 会复制一份字典，外部修改返回值不会影响内部字典。
        return dict(self._token_to_id)

    @property
    def function_tokens(self) -> tuple[str, ...]:
        # arity > 0 的 token 都是函数节点，例如 add/sin。
        return tuple(token for token in self.tokens if self.arity(token) > 0)

    @property
    def terminal_tokens(self) -> tuple[str, ...]:
        # arity == 0 的 token 是叶子节点，例如 const/x1。
        return tuple(token for token in self.tokens if self.arity(token) == 0)

    @property
    def variable_tokens(self) -> tuple[str, ...]:
        # 变量 token 使用 x 开头，例如 x1、x2。
        return tuple(token for token in self.tokens if token.startswith("x"))

    def arity(self, token: str) -> int:
        # 函数的参数个数直接复用 dsr_core 里定义好的 FUNCTIONS。
        if token in FUNCTIONS:
            return FUNCTIONS[token]
        # const 和变量都是终端节点，不需要子节点，所以 arity 为 0。
        if token == "const" or token.startswith("x"):
            return 0
        # library 不认识的 token 直接报错，避免后续生成非法表达式。
        raise ValueError(f"Unknown token in library: {token!r}.")

    def token_id(self, token: str) -> int:
        # 把 token 转成整数 id；cache 的 key 会用整数 tuple 表示。
        try:
            return self._token_to_id[token]
        except KeyError as exc:
            raise ValueError(f"Token {token!r} is not in the library.") from exc

    def token_from_id(self, token_id: int) -> str:
        # 把整数 id 反查回 token，便于调试或以后解码模型输出。
        return self.tokens[token_id]

    def tokens_to_ids(self, tokens: tuple[str, ...] | list[str]) -> tuple[int, ...]:
        # 把整个 prefix token 序列转换成整数序列，作为结构缓存 key。
        return tuple(self.token_id(token) for token in tokens)
