"""Tests for the prefix parser.

这些测试对应动手任务里的 parser 要求：判断合法性、构建树、给 const
按出现顺序编号，以及把树转成可读字符串。
"""

import pytest

from dsr_core import ParseError, count_consts, is_valid_prefix, parse_prefix, tree_to_string


def test_valid_prefix_examples():
    """任务文档列出的合法表达式都应该通过语法检查。"""

    assert is_valid_prefix("add mul const x1 const")
    assert is_valid_prefix("sin add x1 const")
    assert is_valid_prefix("mul add x1 x2 cos x1")


def test_invalid_prefix_examples():
    """缺参数、多余 token、空参数和未知 token 都应该判为非法。"""

    assert not is_valid_prefix("add x1")
    assert not is_valid_prefix("mul x1 x2 x3")
    assert not is_valid_prefix("sin")
    assert not is_valid_prefix("unknown x1 x2")


def test_parse_tree_and_constant_ids():
    """检查 parser 是否真的构建了正确树结构和 const 编号。"""

    # add mul const x1 const 对应 ((c0 * x1) + c1)。
    node = parse_prefix("add mul const x1 const")

    # 根节点是 add，左子树是 mul。
    assert node.token == "add"
    assert node.children[0].token == "mul"

    # 第一个 const 出现在 mul 的左侧，因此编号是 c0。
    assert node.children[0].children[0].token == "const"
    assert node.children[0].children[0].const_id == 0

    # mul 的右侧是变量 x1。
    assert node.children[0].children[1].token == "x1"

    # 第二个 const 是 add 的右子节点，因此编号是 c1。
    assert node.children[1].token == "const"
    assert node.children[1].const_id == 1

    # 整棵树一共有两个 const。
    assert count_consts(node) == 2


def test_tree_to_string():
    """检查表达式树是否能按任务文档规则转成字符串。"""

    node = parse_prefix("add mul const x1 const")
    assert tree_to_string(node) == "((c0 * x1) + c1)"


def test_parse_errors_are_clear():
    """解析失败时应该抛 ParseError，并给出可理解的错误信息。"""

    # add 是二元算子，但这里只有一个参数 x1。
    with pytest.raises(ParseError, match="missing"):
        parse_prefix("add x1")

    # mul x1 x2 已经完整，最后的 x3 是多余 token。
    with pytest.raises(ParseError, match="Extra tokens"):
        parse_prefix("mul x1 x2 x3")

    # unknown 不在函数、变量、常数 token 范围内。
    with pytest.raises(ParseError, match="Unknown token"):
        parse_prefix("unknown x1 x2")
