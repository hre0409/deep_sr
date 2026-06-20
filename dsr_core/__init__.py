"""Core expression utilities for Deep Symbolic Regression exercises.

只要文件夹里有 __init__.py，Python 就会把这个文件夹当作一个包。
这个文件同时也是 dsr_core 包的统一入口。外部代码只需要写：

    from dsr_core import parse_prefix, evaluate, optimize_constants

就能使用 parser、evaluator 和常数优化器，不必关心它们分别在哪个文件里。

实现原理是：Python 执行 import dsr_core 时，会先执行本文件；本文件再用
from .parser import parse_prefix 这类语句，把子模块里的函数重新导出到
dsr_core 这个包的顶层名字空间。
"""

# 导出常数优化相关接口。
from .const_optimizer import OptimizeResult, optimize_constants

# 导出数值计算和 protected operator。
from .evaluator import (
    EvalResult,
    evaluate,
    protected_div,
    protected_exp,
    protected_log,
)

# 导出表达式树、parser 和辅助函数。
from .parser import (
    FUNCTIONS,
    Node,
    ParseError,
    count_consts,
    is_valid_prefix,
    parse_prefix,
    tree_to_string,
)

# __all__ 明确声明这个包希望暴露给外部使用的名字。
# 这样以后即使内部文件变多，公共接口也保持清晰。
__all__ = [
    "FUNCTIONS",
    "EvalResult",
    "Node",
    "OptimizeResult",
    "ParseError",
    "count_consts",
    "evaluate",
    "is_valid_prefix",
    "optimize_constants",
    "parse_prefix",
    "protected_div",
    "protected_exp",
    "protected_log",
    "tree_to_string",
]
