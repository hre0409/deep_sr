"""Prefix-expression parser for symbolic regression programs.

本文件负责 DSR 底层最重要的一步：把 RNN 或人工给出的 prefix token
序列，解析成一棵表达式树。论文里的表达式生成使用的是“表达式树的
pre-order traversal”，也就是这里处理的前缀表达式。
"""

# 让类型注解延迟解析。这样下面写 list["Node"] 时，即使 Node 类还在定义中，
# Python 也不会立刻去找 Node 本体，而是把它延后处理，适合表达“树节点里还有树节点”。
from __future__ import annotations

# dataclass 用来自动生成 __init__ 等样板代码；field 用来给字段设置更细规则。
# 这里的 children 不能直接写成 []，否则多个 Node 会共享同一个列表。
from dataclasses import dataclass, field
# re 是 Python 的正则表达式模块，用“字符串模式”判断 token 是否符合某种格式。
import re


# FUNCTIONS 记录每个函数 token 的 arity，也就是它需要几个子节点。
# 二元算子 add/sub/mul/div 需要两个参数；一元算子 sin/cos/exp/log
# 只需要一个参数。parser 会根据这个表决定递归读取几个子表达式。
FUNCTIONS = {
    "add": 2,
    "sub": 2,
    "mul": 2,
    "div": 2,
    "sin": 1,
    "cos": 1,
    "exp": 1,
    "log": 1,
}

# 变量 token 的格式固定为 x1, x2, ..., xd。
# re.compile 会把正则规则预编译成一个可重复使用的匹配器。
# 这个规则表示：从开头 ^ 开始，必须是 x，后面跟一个非零开头的正整数，最后到结尾 $。
# 所以 x1、x2、x10 合法；x0、x01、x、x1a 不合法。
# 括号 ([1-9]\d*) 是捕获分组，后续 evaluator 可以用 group(1) 取出变量编号。
_VARIABLE_RE = re.compile(r"^x([1-9]\d*)$")


class ParseError(ValueError):
    """当前缀表达式无法组成一棵完整表达式树时抛出。"""


@dataclass(slots=True)
class Node:
    """表达式树节点。

    token:
        当前节点的符号，例如 add、x1、const。
    children:
        子节点列表。变量和常数没有子节点；函数节点根据 arity 有 1 或 2 个。
    const_id:
        只有 const 节点需要这个字段，用来表示它是第几个常数占位符。
        例如 add mul const x1 const 中两个 const 会分别编号为 c0 和 c1。
    """

    token: str
    # children 是“子节点列表”，列表里的元素也是 Node。
    # field(default_factory=list) 表示：如果创建 Node 时没传 children，
    # 就现场调用 list() 新建一个空列表。这样每个 Node 都有自己的列表，
    # 不会出现多个节点共享同一个默认 [] 的问题。
    children: list["Node"] = field(default_factory=list)
    const_id: int | None = None


def parse_prefix(tokens: list[str] | tuple[str, ...] | str) -> Node:
    """把 prefix token 序列解析成表达式树。

    例子：
        add mul const x1 const

    解析后的树等价于：
        ((c0 * x1) + c1)

    实现方式是递归下降：
    - 读到函数 token，就递归解析它需要的若干个子节点；
    - 读到变量或 const，就形成叶子节点；
    - 如果 token 不够，说明运算符缺参数；
    - 如果根节点解析完还有 token，说明表达式后面有多余内容。
    """

    # 为了调用方便，允许用户传入字符串；这里统一转成 token list。
    if isinstance(tokens, str):
        tokens = tokens.split()
    tokens = list(tokens)

    # raise 用来主动抛出错误。一旦执行，当前正常流程会中断；
    # 调用方可以用 try/except 捕获 ParseError，比如 is_valid_prefix 就是这么做的。
    # 空表达式无法形成树，直接报语法错误。
    if not tokens:
        raise ParseError("Empty token sequence.")

    # index 表示当前读到了第几个 token。
    # next_const_id 表示下一个 const 应该分配的编号。
    index = 0
    next_const_id = 0

    def parse_node() -> Node:
        """递归解析当前位置开始的一个完整子树。"""

        nonlocal index, next_const_id

        # 如果已经没有 token 可读，但上层还在等子节点，说明参数缺失。
        if index >= len(tokens):
            raise ParseError("Operator is missing one or more arguments.")

        # 取出当前 token，并立刻把 index 后移一位。
        # 这样递归子调用会从下一个 token 开始继续读。
        token = tokens[index]
        index += 1

        # 函数节点不是叶子。根据 arity 连续解析对应数量的子树。
        # 例如 add 需要两个子节点，sin 只需要一个子节点。
        if token in FUNCTIONS:
            children = [parse_node() for _ in range(FUNCTIONS[token])]
            return Node(token=token, children=children)

        # const 是常数占位符，不是一个固定数值。
        # 每出现一次 const，就按 prefix 顺序分配一个新编号。
        if token == "const":
            const_id = next_const_id
            next_const_id += 1
            return Node(token=token, const_id=const_id)

        # x1/x2/... 是变量叶子节点，后续 evaluator 会把 x1 映射到 X[:, 0]。
        if _VARIABLE_RE.match(token):
            return Node(token=token)

        # 既不是函数、常数，也不是合法变量，就是未知 token。
        raise ParseError(f"Unknown token: {token!r}.")

    # 从第一个 token 开始解析一整棵根树。
    root = parse_node()

    # 如果根树已经完整，但 index 没走到末尾，说明后面还有多余 token。
    # 例如 mul x1 x2 x3 中 mul x1 x2 已经是一棵完整树，x3 就是多余的。
    if index != len(tokens):
        extra = " ".join(tokens[index:])
        raise ParseError(f"Extra tokens after complete expression: {extra!r}.")

    return root


def is_valid_prefix(tokens: list[str] | tuple[str, ...] | str) -> bool:
    """判断 prefix 表达式语法是否合法。

    注意：这里只判断语法能不能组成表达式树，不判断数值计算是否安全。
    例如 div x1 const 在 const=0 时可能触发保护除法，但语法上仍然合法。
    """

    try:
        parse_prefix(tokens)
    except ParseError:
        return False
    return True


def count_consts(node: Node) -> int:
    """统计表达式树里 const 占位符的数量。"""

    # 当前节点如果是 const，就先计 1；否则计 0。
    total = 1 if node.token == "const" else 0

    # 再递归统计所有子节点中的 const 数量。
    return total + sum(count_consts(child) for child in node.children)


def tree_to_string(node: Node) -> str:
    """把表达式树转成人类容易读的字符串。

    这个函数主要用于调试、报告和检查 parser 是否按预期构建了树。
    """

    # const 节点显示为 c{id}，例如 const_id=0 显示为 c0。
    if node.token == "const":
        if node.const_id is None:
            raise ValueError("Constant node is missing const_id.")
        return f"c{node.const_id}"

    # 变量节点直接显示 x1、x2 等原始 token。
    if _VARIABLE_RE.match(node.token):
        return node.token

    # 走到这里应该只剩函数节点；如果不是，说明传入的树结构不合法。
    if node.token not in FUNCTIONS:
        raise ValueError(f"Unknown node token: {node.token!r}.")

    # 防御性检查：节点实际子节点数量必须等于函数 arity。
    arity = FUNCTIONS[node.token]
    if len(node.children) != arity:
        raise ValueError(
            f"Node {node.token!r} expects {arity} children, got {len(node.children)}."
        )

    # 一元函数使用 f(arg) 的形式显示。
    if arity == 1:
        return f"{node.token}({tree_to_string(node.children[0])})"

    # 二元函数使用带括号的中缀形式显示，避免优先级歧义。
    left = tree_to_string(node.children[0])
    right = tree_to_string(node.children[1])
    op = {
        "add": "+",
        "sub": "-",
        "mul": "*",
        "div": "/",
    }[node.token]
    return f"({left} {op} {right})"
