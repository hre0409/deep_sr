"""生成 DSR 实现过程交互式思维导图。

运行方式：
    python scripts/build_dsr_mindmap.py

输出：
    test_results/dsr_implementation_mindmap.html

这个脚本只生成文档型 HTML，不修改 DSR 算法代码。
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "test_results" / "dsr_implementation_mindmap.html"


def node(
    node_id: str,
    label: str,
    kind: str,
    file: str = "",
    type_: str = "",
    summary: str = "",
    details: list[str] | None = None,
    inputs: str = "",
    outputs: str = "",
    values: list[str] | None = None,
    children: list[dict] | None = None,
) -> dict:
    """创建一个思维导图节点。"""

    return {
        "id": node_id,
        "label": label,
        "kind": kind,
        "file": file,
        "type": type_,
        "summary": summary,
        "details": details or [],
        "inputs": inputs,
        "outputs": outputs,
        "values": values or [],
        "children": children or [],
    }


def build_tree() -> dict:
    """构造覆盖 dsr_core 和 dsr 实现过程的树状节点数据。"""

    return node(
        "root",
        "DSR 实现过程总览",
        "project",
        summary="从 prefix 表达式到 reward、cache、random search，再到任务 8 toy policy gradient 的实现图谱。",
        details=[
            "实线表示目录、文件、类、函数和重要值之间的层级关系。",
            "虚线表示主要调用关系或数据流关系。",
            "点击节点可展开/收缩并查看详情，搜索会自动展开匹配路径。",
        ],
        children=[
            node(
                "flow_overview",
                "主实现流程",
                "concept",
                summary="DSR 当前实现的主数据流。",
                details=[
                    "prefix token 先被解析成表达式树 Node。",
                    "Node 在输入矩阵 X 上 evaluate 得到 y_pred。",
                    "含 const 的表达式会先 optimize_constants，再 compute_reward。",
                    "ProgramCache 按结构 key 缓存结果，random_search 复用缓存并更新 best。",
                    "任务 8 单独验证 Categorical + REINFORCE，为后续 LSTM policy 做准备。",
                ],
                children=[
                    node("flow_prefix", "prefix 表达式", "value", type_="str | list[str] | tuple[str, ...]", summary="前缀表达式输入，例如 add mul const x1 const。"),
                    node("flow_node", "Node 表达式树", "value", type_="dsr_core.parser.Node", summary="parser 输出的树结构，后续 evaluator 和 optimizer 都围绕它工作。"),
                    node("flow_eval", "y_pred", "value", type_="np.ndarray", summary="evaluate 在 X 上算出的预测值。"),
                    node("flow_const", "const_values", "value", type_="np.ndarray | None", summary="常数优化器给 const 占位符找到的具体数值。"),
                    node("flow_reward", "reward / mse / nmse / r2", "value", type_="float", summary="表达式质量指标和最终搜索分数。"),
                    node("flow_cache_key", "structure_key", "value", type_="tuple[int, ...]", summary="表达式结构的 token id 版本，用于缓存。"),
                    node("flow_policy", "任务8 policy gradient", "concept", summary="用 A B C 玩具任务验证 Categorical 采样和 REINFORCE 更新。"),
                ],
            ),
            build_dsr_core_branch(),
            build_dsr_branch(),
            build_scripts_branch(),
            node(
                "tests_note",
                "tests 暂不展开",
                "note",
                file="tests/",
                summary="当前思维导图聚焦实现过程，测试文件不展开详细节点。",
                details=[
                    "测试仍然存在并可运行，只是不作为本版思维导图的主体内容。",
                    "后续如果需要，可把 tests/test_*.py 按覆盖关系补成单独分支。",
                ],
            ),
        ],
    )


def build_dsr_core_branch() -> dict:
    """构造 dsr_core 底层表达式系统分支。"""

    return node(
        "dsr_core",
        "dsr_core 底层表达式系统",
        "package",
        file="dsr_core/",
        summary="负责 prefix 解析、表达式安全计算和常数内层优化。",
        children=[
            node(
                "parser_file",
                "parser.py",
                "module",
                file="dsr_core/parser.py",
                summary="把 prefix token 序列解析成表达式树，并提供合法性、常数统计和字符串输出工具。",
                children=[
                    node(
                        "parser_FUNCTIONS",
                        "FUNCTIONS",
                        "value",
                        file="dsr_core/parser.py",
                        type_="dict[str, int]",
                        summary="函数 token 到 arity 的映射。",
                        values=["add/sub/mul/div -> 2", "sin/cos/exp/log -> 1"],
                    ),
                    node(
                        "parser_VARIABLE_RE",
                        "_VARIABLE_RE",
                        "value",
                        file="dsr_core/parser.py",
                        type_="re.Pattern[str]",
                        summary="识别变量 token x1、x2、x10 等。",
                        details=["规则为 ^x([1-9]\\d*)$，禁止 x0、x01、x、x1a。"],
                    ),
                    node(
                        "parser_ParseError",
                        "ParseError",
                        "class",
                        file="dsr_core/parser.py",
                        type_="class ParseError(ValueError)",
                        summary="当前缀表达式无法组成完整表达式树时抛出。",
                    ),
                    node(
                        "parser_Node",
                        "Node",
                        "class",
                        file="dsr_core/parser.py",
                        type_="@dataclass(slots=True)",
                        summary="表达式树节点。",
                        values=["token: str", "children: list[Node]", "const_id: int | None"],
                        details=[
                            "函数节点通过 children 保存子表达式。",
                            "变量和 const 是叶子节点。",
                            "const 节点用 const_id 标记 c0、c1 等占位符编号。",
                        ],
                    ),
                    node(
                        "parser_parse_prefix",
                        "parse_prefix",
                        "function",
                        file="dsr_core/parser.py",
                        type_="(list[str] | tuple[str, ...] | str) -> Node",
                        inputs="prefix tokens 或空格分隔字符串。",
                        outputs="表达式树根节点 Node；失败时抛 ParseError。",
                        summary="递归下降解析 prefix 表达式。",
                        details=[
                            "读到函数 token 时，根据 FUNCTIONS 递归解析对应数量子节点。",
                            "读到 const 时分配递增 const_id。",
                            "读到 x1/x2/... 时生成变量叶子节点。",
                            "根节点解析完成后若还有 token，则判定为多余 token。",
                        ],
                    ),
                    node(
                        "parser_is_valid_prefix",
                        "is_valid_prefix",
                        "function",
                        file="dsr_core/parser.py",
                        type_="(tokens) -> bool",
                        summary="只判断 prefix 语法是否合法，不判断数值安全。",
                    ),
                    node(
                        "parser_count_consts",
                        "count_consts",
                        "function",
                        file="dsr_core/parser.py",
                        type_="(node: Node) -> int",
                        summary="递归统计表达式树里的 const 占位符数量。",
                    ),
                    node(
                        "parser_tree_to_string",
                        "tree_to_string",
                        "function",
                        file="dsr_core/parser.py",
                        type_="(node: Node) -> str",
                        summary="把表达式树转成便于阅读的中缀字符串。",
                        details=["例如 add mul const x1 const -> ((c0 * x1) + c1)。"],
                    ),
                ],
            ),
            node(
                "evaluator_file",
                "evaluator.py",
                "module",
                file="dsr_core/evaluator.py",
                summary="在输入矩阵 X 上安全计算表达式树，所有危险算子都使用 protected operator。",
                children=[
                    node(
                        "evaluator_VARIABLE_RE",
                        "_VARIABLE_RE",
                        "value",
                        file="dsr_core/evaluator.py",
                        type_="re.Pattern[str]",
                        summary="识别变量 token，并把 x1 映射到 X[:, 0]。",
                    ),
                    node(
                        "evaluator_EvalResult",
                        "EvalResult",
                        "class",
                        file="dsr_core/evaluator.py",
                        type_="@dataclass(slots=True)",
                        summary="evaluate 的统一返回结果。",
                        values=["success: bool", "y_pred: np.ndarray | None", "error: str | None"],
                    ),
                    node(
                        "evaluator_EvalError",
                        "_EvalError",
                        "class",
                        file="dsr_core/evaluator.py",
                        type_="class _EvalError(ValueError)",
                        summary="evaluator 内部使用的错误类型，不直接作为公开接口。",
                    ),
                    node(
                        "evaluator_protected_div",
                        "protected_div",
                        "function",
                        file="dsr_core/evaluator.py",
                        type_="(a: np.ndarray, b: np.ndarray, eps=1e-6) -> np.ndarray",
                        summary="安全除法，分母太接近 0 时返回 1.0。",
                        details=["规则：np.where(abs(b) > eps, a / b, 1.0)。"],
                    ),
                    node(
                        "evaluator_protected_log",
                        "protected_log",
                        "function",
                        file="dsr_core/evaluator.py",
                        type_="(x: np.ndarray, eps=1e-6) -> np.ndarray",
                        summary="安全对数，使用 log(abs(x) + eps)。",
                    ),
                    node(
                        "evaluator_protected_exp",
                        "protected_exp",
                        "function",
                        file="dsr_core/evaluator.py",
                        type_="(x: np.ndarray, clip=20.0) -> np.ndarray",
                        summary="安全指数，先把输入裁剪到 [-20, 20] 再 exp。",
                    ),
                    node(
                        "evaluator_evaluate",
                        "evaluate",
                        "function",
                        file="dsr_core/evaluator.py",
                        type_="(node: Node, X: np.ndarray, constants) -> EvalResult",
                        inputs="表达式树、二维输入矩阵 X、常数数组。",
                        outputs="EvalResult；成功时 y_pred shape 为 (n_samples,)。",
                        summary="统一入口：递归计算整棵表达式树并做形状、常数数量、有限值检查。",
                        details=[
                            "常数数量不匹配、变量列越界、结果出现 nan/inf 时返回 success=False。",
                            "不会向外抛异常，方便训练流程跳过坏表达式。",
                        ],
                    ),
                    node(
                        "evaluator_eval_node",
                        "_eval_node",
                        "function",
                        file="dsr_core/evaluator.py",
                        type_="(node: Node, X: np.ndarray, constants: np.ndarray) -> np.ndarray",
                        summary="递归计算单个节点代表的子表达式。",
                        details=[
                            "const 节点读取 constants[const_id]。",
                            "变量节点读取 X 的对应列。",
                            "函数节点先递归计算子节点，再应用 add/sub/mul/div/sin/cos/exp/log。",
                        ],
                    ),
                ],
            ),
            node(
                "optimizer_file",
                "const_optimizer.py",
                "module",
                file="dsr_core/const_optimizer.py",
                summary="固定表达式结构，优化 const 占位符的具体数值。",
                children=[
                    node(
                        "optimizer_OptimizeResult",
                        "OptimizeResult",
                        "class",
                        file="dsr_core/const_optimizer.py",
                        type_="@dataclass(slots=True)",
                        summary="常数优化器统一返回结果。",
                        values=[
                            "success: bool",
                            "const_values: np.ndarray | None",
                            "train_mse: float",
                            "method: str",
                            "message: str | None",
                        ],
                    ),
                    node(
                        "optimizer_optimize_constants",
                        "optimize_constants",
                        "function",
                        file="dsr_core/const_optimizer.py",
                        type_="(node, X, y, method='least_squares', seed=0, const_min=-10, const_max=10) -> OptimizeResult",
                        inputs="表达式树、训练数据、优化方法、随机种子和常数边界。",
                        outputs="OptimizeResult。",
                        summary="对固定结构中的 const 进行内层优化。",
                        details=[
                            "无 const 表达式直接 evaluate，不调用 SciPy。",
                            "默认使用 scipy.optimize.least_squares，也支持 BFGS。",
                            "使用确定性多初值，所有异常都被包装为失败结果。",
                        ],
                    ),
                    node(
                        "optimizer_initial_values",
                        "_initial_values",
                        "function",
                        file="dsr_core/const_optimizer.py",
                        type_="(k: int, seed: int, const_min: float, const_max: float) -> list[np.ndarray]",
                        summary="生成 zeros、ones、-ones、normal、uniform 等多组初值。",
                    ),
                    node(
                        "optimizer_residual",
                        "_residual",
                        "function",
                        file="dsr_core/const_optimizer.py",
                        type_="(node, X, y, constants) -> np.ndarray",
                        summary="least_squares 使用的残差函数：y_pred - y。",
                        details=["evaluate 失败时返回 1e6 大残差，避免优化器崩溃。"],
                    ),
                    node(
                        "optimizer_objective",
                        "_objective",
                        "function",
                        file="dsr_core/const_optimizer.py",
                        type_="(node, X, y, constants, const_min, const_max) -> float",
                        summary="BFGS 使用的标量目标函数：MSE。",
                        details=["evaluate 失败或 MSE 非有限时返回 1e12。"],
                    ),
                    node(
                        "optimizer_mse",
                        "_mse",
                        "function",
                        file="dsr_core/const_optimizer.py",
                        type_="(y_pred: np.ndarray, y: np.ndarray) -> float",
                        summary="计算均方误差 mean((y_pred - y) ** 2)。",
                    ),
                ],
            ),
        ],
    )


def build_dsr_branch() -> dict:
    """构造 dsr 正式模块分支。"""

    return node(
        "dsr",
        "dsr 正式模块",
        "package",
        file="dsr/",
        summary="在 dsr_core 之上封装 Program、Library、Reward、Cache、Sampler、Random Search、LSTM Policy、Risk-Seeking Update 和任务 8 toy policy。",
        children=[
            node(
                "dsr_init_file",
                "__init__.py",
                "module",
                file="dsr/__init__.py",
                summary="集中导出正式模块常用接口。",
                children=[
                    node("dsr_init_exports", "公开导出接口", "value", file="dsr/__init__.py", type_="__all__: list[str]", summary="允许 from dsr import Program, random_search 等简洁导入。"),
                ],
            ),
            node(
                "library_file",
                "library.py",
                "module",
                file="dsr/library.py",
                summary="管理 token 空间、token/id 映射和 arity 查询。",
                children=[
                    node("library_DEFAULT_TOKENS", "DEFAULT_TOKENS", "value", file="dsr/library.py", type_="tuple[str, ...]", summary="默认 token 空间：add/sub/mul/div/sin/cos/exp/log/const/x1/x2/x3。"),
                    node(
                        "library_TokenLibrary",
                        "TokenLibrary",
                        "class",
                        file="dsr/library.py",
                        type_="@dataclass(slots=True)",
                        summary="稳定保存 token/id 映射，并提供 arity、终端/函数/变量 token 查询。",
                        values=["tokens: tuple[str, ...]", "_token_to_id: dict[str, int]"],
                        children=[
                            node("library_init", "__init__", "method", file="dsr/library.py", type_="(tokens=None) -> None", summary="初始化 token 空间，并按顺序建立 token -> id 映射。"),
                            node("library_contains", "__contains__", "method", file="dsr/library.py", type_="(token: str) -> bool", summary="支持写 token in library，用于判断 token 是否在当前符号表里。"),
                            node("library_token_to_id", "token_to_id", "property", file="dsr/library.py", type_="-> dict[str, int]", summary="返回 token/id 映射拷贝。"),
                            node("library_function_tokens", "function_tokens", "property", file="dsr/library.py", type_="-> tuple[str, ...]", summary="返回 arity > 0 的函数 token。"),
                            node("library_terminal_tokens", "terminal_tokens", "property", file="dsr/library.py", type_="-> tuple[str, ...]", summary="返回 arity == 0 的终端 token。"),
                            node("library_variable_tokens", "variable_tokens", "property", file="dsr/library.py", type_="-> tuple[str, ...]", summary="返回 x 开头的变量 token。"),
                            node("library_arity", "arity", "method", file="dsr/library.py", type_="(token: str) -> int", summary="返回 token 的参数个数。"),
                            node("library_token_id", "token_id", "method", file="dsr/library.py", type_="(token: str) -> int", summary="把 token 转换成整数 id。"),
                            node("library_token_from_id", "token_from_id", "method", file="dsr/library.py", type_="(token_id: int) -> str", summary="把整数 id 反查为 token。"),
                            node("library_tokens_to_ids", "tokens_to_ids", "method", file="dsr/library.py", type_="(tokens) -> tuple[int, ...]", summary="把 prefix token 序列转换为结构 key。"),
                        ],
                    ),
                ],
            ),
            node(
                "program_file",
                "program.py",
                "module",
                file="dsr/program.py",
                summary="把 prefix、表达式树、infix 字符串和统计信息封装成 Program。",
                children=[
                    node(
                        "program_Program",
                        "Program",
                        "class",
                        file="dsr/program.py",
                        type_="@dataclass(slots=True)",
                        summary="一个完整的符号回归表达式对象。",
                        values=[
                            "prefix: tuple[str, ...]",
                            "node: Node",
                            "infix: str",
                            "length: int",
                            "const_count: int",
                            "library: TokenLibrary",
                        ],
                        children=[
                            node("program_from_prefix", "from_prefix", "classmethod", file="dsr/program.py", type_="(prefix, library=None) -> Program", summary="从字符串或 token 序列创建 Program。"),
                            node("program_structure_key", "structure_key", "method", file="dsr/program.py", type_="() -> tuple[int, ...]", summary="返回 token id tuple，作为 cache key。"),
                            node("program_prefix_string", "prefix_string", "method", file="dsr/program.py", type_="() -> str", summary="把 prefix tuple 转回空格分隔字符串。"),
                        ],
                    ),
                ],
            ),
            node(
                "reward_file",
                "reward.py",
                "module",
                file="dsr/reward.py",
                summary="根据表达式预测误差和复杂度计算 reward。",
                children=[
                    node(
                        "reward_RewardResult",
                        "RewardResult",
                        "class",
                        file="dsr/reward.py",
                        type_="@dataclass(slots=True)",
                        summary="reward 计算结果。",
                        values=["reward: float", "mse: float", "nmse: float", "r2: float", "success: bool", "error: str | None"],
                    ),
                    node(
                        "reward_compute_reward",
                        "compute_reward",
                        "function",
                        file="dsr/reward.py",
                        type_="(program, X, y, const_values=None, alpha=1e-3, invalid_penalty=0.0) -> RewardResult",
                        summary="调用 evaluate 后计算 MSE、NMSE、R2 和最终 reward。",
                        details=["核心公式：reward = 1 / (1 + NMSE + alpha * program.length)。"],
                    ),
                    node("reward_mse", "MSE", "value", file="dsr/reward.py", type_="float", summary="mean((y_pred - y) ** 2)，越小越好。"),
                    node("reward_nmse", "NMSE", "value", file="dsr/reward.py", type_="float", summary="MSE / max(var(y), 1e-12)，用于跨尺度比较。"),
                    node("reward_r2", "R2", "value", file="dsr/reward.py", type_="float", summary="1 - NMSE，越接近 1 拟合越好。"),
                    node("reward_penalties", "复杂度与非法惩罚", "concept", file="dsr/reward.py", summary="alpha * length 惩罚长表达式；evaluate 失败返回 invalid_penalty。"),
                ],
            ),
            node(
                "cache_file",
                "cache.py",
                "module",
                file="dsr/cache.py",
                summary="按表达式结构 key 缓存计算结果，避免重复优化。",
                children=[
                    node(
                        "cache_CacheEntry",
                        "CacheEntry",
                        "class",
                        file="dsr/cache.py",
                        type_="@dataclass(slots=True)",
                        summary="缓存中保存的单条表达式评估结果。",
                        values=["reward: float", "mse: float", "nmse: float", "r2: float", "const_values: np.ndarray | None", "success: bool"],
                    ),
                    node(
                        "cache_ProgramCache",
                        "ProgramCache",
                        "class",
                        file="dsr/cache.py",
                        summary="FIFO 缓存，key 为 Program.structure_key()。",
                        values=["max_size: int | None", "_entries: OrderedDict[tuple[int, ...], CacheEntry]", "num_hits: int", "num_misses: int"],
                        children=[
                            node("cache_init", "__init__", "method", file="dsr/cache.py", type_="(max_size: int | None = None) -> None", summary="初始化缓存容量、OrderedDict 和命中/未命中计数。"),
                            node("cache_size", "size", "property", file="dsr/cache.py", type_="-> int", summary="当前缓存的不同结构数量。"),
                            node("cache_hit_rate", "hit_rate", "property", file="dsr/cache.py", type_="-> float", summary="num_hits / (num_hits + num_misses)。"),
                            node("cache_get", "get", "method", file="dsr/cache.py", type_="(key: tuple[int, ...]) -> CacheEntry | None", summary="查缓存并统计命中/未命中。"),
                            node("cache_put", "put", "method", file="dsr/cache.py", type_="(key, entry) -> None", summary="写入或覆盖缓存；满容量时 FIFO 淘汰。"),
                            node("cache_contains", "__contains__", "method", file="dsr/cache.py", type_="(key) -> bool", summary="支持 key in cache。"),
                        ],
                    ),
                ],
            ),
            node(
                "sampler_file",
                "random_sampler.py",
                "module",
                file="dsr/random_sampler.py",
                summary="用 open_slots 机制随机生成合法 prefix 表达式。",
                children=[
                    node(
                        "sampler_Config",
                        "RandomSamplerConfig",
                        "class",
                        file="dsr/random_sampler.py",
                        type_="@dataclass(slots=True)",
                        summary="随机采样器配置。",
                        values=["max_length: int = 30", "min_length: int = 1", "forbid_const_only: bool = True", "max_depth: int | None", "max_const_count: int | None"],
                    ),
                    node(
                        "sampler_RandomProgramSampler",
                        "RandomProgramSampler",
                        "class",
                        file="dsr/random_sampler.py",
                        summary="随机合法表达式采样器。",
                        values=["library: TokenLibrary", "config: RandomSamplerConfig", "rng: np.random.Generator"],
                        children=[
                            node("sampler_init", "__init__", "method", file="dsr/random_sampler.py", type_="(library=None, config=None, seed=0) -> None", summary="保存 token library、采样配置，并创建可复现的随机数生成器。"),
                            node("sampler_sample", "sample", "method", file="dsr/random_sampler.py", type_="(max_attempts=1000) -> Program", summary="对外主入口，返回一个合法 Program。"),
                            node("sampler_sample_once", "_sample_tokens_once", "method", file="dsr/random_sampler.py", type_="() -> tuple[str, ...] | None", summary="尝试生成一条 prefix token 序列。"),
                            node("sampler_valid_candidates", "_valid_candidates", "method", file="dsr/random_sampler.py", type_="(prefix, depth_stack, const_count, variable_count) -> list[str]", summary="根据 open_slots、remaining_steps 等约束筛选候选 token。"),
                            node("sampler_accept_program", "_accept_program", "method", file="dsr/random_sampler.py", type_="(program: Program) -> bool", summary="采样结束后整体复查长度、常数数量和纯常数约束。"),
                        ],
                    ),
                    node("sampler_open_slots", "open_slots", "value", file="dsr/random_sampler.py", type_="int", summary="当前还需要填多少个表达式树节点。"),
                    node("sampler_remaining_steps", "remaining_steps", "value", file="dsr/random_sampler.py", type_="int", summary="在 max_length 限制下还可以放多少个 token。"),
                    node("sampler_force_terminal", "force_terminal", "value", file="dsr/random_sampler.py", type_="bool", summary="remaining_steps == open_slots 时必须选择 terminal token。"),
                ],
            ),
            node(
                "lstm_sampler_file",
                "sampler.py",
                "module",
                file="dsr/sampler.py",
                summary="任务 9 中 LSTM sampler 共用的数据结构、START token 和动态 mask 工具。",
                children=[
                    node("lstm_sampler_START", "START_TOKEN", "value", file="dsr/sampler.py", type_="str", summary="LSTM 第一步输入的起始符号，不属于表达式 token。"),
                    node(
                        "lstm_sampler_SampleResult",
                        "SampleResult",
                        "class",
                        file="dsr/sampler.py",
                        type_="@dataclass(slots=True)",
                        summary="LSTM policy 采样一个表达式后的统一返回结果。",
                        values=["program: Program", "log_prob_sum: torch.Tensor", "entropy_sum: torch.Tensor", "success: bool", "message: str | None"],
                    ),
                    node("lstm_sampler_normalize_constraints", "normalize_constraints", "function", file="dsr/sampler.py", type_="(max_length, constraints=None) -> RandomSamplerConfig", summary="把 None、dict 或 RandomSamplerConfig 统一成采样配置。"),
                    node("lstm_sampler_valid_token_mask", "valid_token_mask", "function", file="dsr/sampler.py", type_="(library, prefix, depth_stack, const_count, variable_count, config, device=None) -> torch.Tensor", summary="根据 open_slots、remaining_steps、深度和常数数量生成 bool 动态 mask。"),
                    node("lstm_sampler_program_ok", "program_satisfies_constraints", "function", file="dsr/sampler.py", type_="(program, config) -> bool", summary="采样结束后复查长度、常数数量和纯常数约束。"),
                    node("lstm_sampler_fallback", "fallback_program", "function", file="dsr/sampler.py", type_="(library: TokenLibrary) -> Program", summary="采样失败时构造最简单兜底 Program，保证 SampleResult 有 program 字段。"),
                ],
            ),
            node(
                "policy_file",
                "policy.py",
                "module",
                file="dsr/policy.py",
                summary="任务 9：用 LSTM hidden state、动态 mask 和 Categorical 采样生成合法 Program。",
                children=[
                    node(
                        "policy_LSTMPolicy",
                        "LSTMPolicy",
                        "class",
                        file="dsr/policy.py",
                        type_="nn.Module",
                        summary="一步一步生成 prefix 表达式 token 的 LSTM policy。",
                        values=["embedding: nn.Embedding", "lstm: nn.LSTM", "output_layer: nn.Linear", "start_token_id: int"],
                        children=[
                            node("policy_init", "__init__", "method", file="dsr/policy.py", type_="(vocab_size=64, embedding_dim=32, hidden_size=64, seed=None) -> None", summary="初始化 START token、embedding、LSTM 和输出层。"),
                            node("policy_forward_step", "forward_step", "method", file="dsr/policy.py", type_="(input_token_id, hidden) -> (logits, next_hidden)", summary="用上一步 token 和 hidden state 预测下一步 logits。"),
                            node("policy_sample_program", "sample_program", "method", file="dsr/policy.py", type_="(library, max_length, constraints=None) -> SampleResult", summary="使用动态 mask + Categorical 采样合法 Program，并累加 log_prob_sum / entropy_sum。"),
                        ],
                    ),
                    node("policy_embedding", "token embedding", "concept", file="dsr/policy.py", summary="把 START token 或上一步 token id 转成向量输入 LSTM。"),
                    node("policy_hidden", "LSTM hidden state", "concept", file="dsr/policy.py", summary="保存已经生成的 prefix 上下文，让下一步采样受历史影响。"),
                    node("policy_dynamic_mask", "dynamic mask", "concept", file="dsr/policy.py", summary="把非法 token 的 logits 设为极小值，防止 Categorical 采样到它们。"),
                ],
            ),
            node(
                "search_file",
                "random_search.py",
                "module",
                file="dsr/random_search.py",
                summary="串联 sampler、cache、常数优化和 reward，形成 random search baseline。",
                children=[
                    node("search_ProgramScore", "ProgramScore", "class", file="dsr/random_search.py", type_="@dataclass(slots=True)", summary="一个表达式结构的搜索得分记录。", values=["program: Program", "const_values: np.ndarray | None", "mse: float", "reward: float", "success: bool"]),
                    node(
                        "search_SearchResult",
                        "SearchResult",
                        "class",
                        file="dsr/random_search.py",
                        type_="@dataclass(slots=True)",
                        summary="random_search 的总结果。",
                        values=["num_samples", "num_unique_programs", "cache_hit_rate", "best_prefix", "best_infix", "best_constants", "best_mse", "best_reward", "runtime", "top_k"],
                    ),
                    node(
                        "search_random_search",
                        "random_search",
                        "function",
                        file="dsr/random_search.py",
                        type_="(X, y, num_samples, library=None, sampler_config=None, seed=0, cache=None, top_k=5, alpha=1e-3) -> SearchResult",
                        summary="随机采样表达式，查缓存，未命中则评估，持续更新 best 和 top_k。",
                    ),
                    node("search_evaluate_program", "_evaluate_program", "function", file="dsr/random_search.py", type_="(program, X, y, alpha) -> CacheEntry", summary="对单个 Program 优化常数并计算 reward，返回 CacheEntry。"),
                ],
            ),
            node(
                "training_step_file",
                "training_step.py",
                "module",
                file="dsr/training_step.py",
                summary="任务 10：实现单 batch risk-seeking policy update。",
                children=[
                    node(
                        "training_Result",
                        "RiskSeekingUpdateResult",
                        "class",
                        file="dsr/training_step.py",
                        type_="@dataclass(slots=True)",
                        summary="risk-seeking update 的 loss、elite mask、threshold 和调试信息。",
                        values=["loss: torch.Tensor", "policy_gradient_loss: torch.Tensor", "entropy: torch.Tensor", "elite_mask: torch.Tensor", "threshold: torch.Tensor", "weights: torch.Tensor"],
                    ),
                    node(
                        "training_update",
                        "risk_seeking_update",
                        "function",
                        file="dsr/training_step.py",
                        type_="(samples, rewards, epsilon, entropy_coef=0.0) -> RiskSeekingUpdateResult",
                        summary="根据 reward 分位数选择 elite 样本，计算 risk-seeking policy-gradient loss。",
                        details=["threshold = quantile(rewards, 1 - epsilon)", "elite = rewards >= threshold", "loss = pg_loss - entropy_coef * entropy"],
                    ),
                    node("training_epsilon", "epsilon", "value", file="dsr/training_step.py", type_="float", summary="参与更新的高 reward 样本比例，范围是 (0, 1]。"),
                    node("training_threshold", "threshold", "value", file="dsr/training_step.py", type_="torch.Tensor", summary="reward 的 1-epsilon 分位数。"),
                    node("training_elite_mask", "elite_mask", "value", file="dsr/training_step.py", type_="torch.Tensor[bool]", summary="标记哪些样本 reward >= threshold。"),
                    node("training_weights", "weights", "value", file="dsr/training_step.py", type_="torch.Tensor", summary="elite_rewards - threshold，reward 越高梯度权重越大。"),
                ],
            ),
            build_reinforce_branch(),
        ],
    )


def build_reinforce_branch() -> dict:
    """构造任务 8 toy REINFORCE 分支。"""

    return node(
        "reinforce_file",
        "reinforce_toy.py",
        "module",
        file="dsr/reinforce_toy.py",
        summary="任务 8：用 A B C 玩具序列验证 Categorical 采样和 REINFORCE 训练。",
        children=[
            node("reinforce_TOY_TOKENS", "TOY_TOKENS", "value", file="dsr/reinforce_toy.py", type_="tuple[str, ...]", summary="玩具词表：('A', 'B', 'C')。"),
            node("reinforce_TOY_TARGET", "TOY_TARGET", "value", file="dsr/reinforce_toy.py", type_="tuple[str, ...]", summary="目标序列：('A', 'B', 'C')。"),
            node("reinforce_Config", "ToyReinforceConfig", "class", file="dsr/reinforce_toy.py", type_="@dataclass(slots=True)", summary="toy REINFORCE 训练配置。", values=["batch_size=256", "num_steps=300", "learning_rate=0.12", "entropy_coef=1e-3", "seed=0"]),
            node("reinforce_Batch", "ToyBatch", "class", file="dsr/reinforce_toy.py", type_="@dataclass(slots=True)", summary="一次采样 batch 的 token_ids、sequences、rewards、log_prob_sums、entropy_sums。"),
            node("reinforce_LossResult", "ToyLossResult", "class", file="dsr/reinforce_toy.py", type_="@dataclass(slots=True)", summary="一次 REINFORCE 更新的 loss、pg_loss、entropy_bonus、baseline。"),
            node("reinforce_TrainingResult", "ToyTrainingResult", "class", file="dsr/reinforce_toy.py", type_="@dataclass(slots=True)", summary="训练后 policy、初始/最终目标概率和训练曲线。"),
            node(
                "reinforce_Policy",
                "ToySequencePolicy",
                "class",
                file="dsr/reinforce_toy.py",
                type_="nn.Module",
                summary="每个位置维护一个可学习 logits 向量的 categorical policy。",
                values=["logits: nn.Parameter, shape=(sequence_length, vocab_size)"],
                children=[
                    node("reinforce_policy_init", "__init__", "method", file="dsr/reinforce_toy.py", type_="(sequence_length=3, vocab_size=3) -> None", summary="初始化序列长度、词表大小和可学习 logits 参数。"),
                    node("reinforce_policy_forward", "forward", "method", file="dsr/reinforce_toy.py", type_="() -> torch.Tensor", summary="返回 logits，形状为 (sequence_length, vocab_size)。"),
                ],
            ),
            node("reinforce_token_ids", "token_ids_for_sequence", "function", file="dsr/reinforce_toy.py", type_="(sequence, tokens=TOY_TOKENS) -> torch.Tensor", summary="把 A/B/C 字符串序列转换为整数 id。"),
            node("reinforce_sample_batch", "sample_toy_batch", "function", file="dsr/reinforce_toy.py", type_="(policy, batch_size, tokens, target) -> ToyBatch", summary="使用 Categorical 批量采样序列，并累计 log_prob 和 entropy。"),
            node("reinforce_rewards", "compute_match_rewards", "function", file="dsr/reinforce_toy.py", type_="(token_ids, target_ids) -> torch.Tensor", summary="reward = 匹配位置数 / 序列长度。"),
            node("reinforce_loss", "reinforce_loss", "function", file="dsr/reinforce_toy.py", type_="(log_prob_sums, rewards, entropy_sums, entropy_coef, baseline=None) -> ToyLossResult", summary="计算带 baseline 和 entropy bonus 的 policy-gradient loss。"),
            node("reinforce_probability", "sequence_probability", "function", file="dsr/reinforce_toy.py", type_="(policy, sequence=TOY_TARGET, tokens=TOY_TOKENS) -> torch.Tensor", summary="计算当前 policy 生成完整目标序列的概率。"),
            node("reinforce_train", "train_toy_reinforce", "function", file="dsr/reinforce_toy.py", type_="(config=None) -> ToyTrainingResult", summary="反复采样、计算 loss、backward、optimizer.step，直到 A B C 概率明显上升。"),
            node("reinforce_categorical", "Categorical", "concept", file="torch.distributions", summary="离散概率分布，用 logits 采样 token，并提供 log_prob 和 entropy。"),
            node("reinforce_entropy", "entropy", "concept", file="dsr/reinforce_toy.py", summary="衡量分布随机性；entropy bonus 鼓励训练早期探索。"),
        ],
    )


def build_scripts_branch() -> dict:
    """构造调试脚本简略分支。"""

    return node(
        "scripts_branch",
        "scripts 调试入口",
        "package",
        file="scripts/",
        summary="只作为调试入口简略展示，不展开每个打印细节。",
        children=[
            node("script_debug_program", "debug_program.py", "script", file="scripts/debug_program.py", summary="打印 Program 的 prefix、infix、length、const_count、structure_key。"),
            node("script_debug_const", "debug_const_optimizer.py", "script", file="scripts/debug_const_optimizer.py", summary="打印常数优化前后常数、MSE 和 success。"),
            node("script_debug_sampler", "debug_sampler.py", "script", file="scripts/debug_sampler.py", summary="打印随机采样合法率、平均长度、平均常数数量和样例表达式。"),
            node("script_debug_search", "debug_random_search.py", "script", file="scripts/debug_random_search.py", summary="打印 random search 的 best、cache_hit_rate 和 top_k。"),
            node("script_debug_reinforce", "debug_reinforce_toy.py", "script", file="scripts/debug_reinforce_toy.py", summary="打印任务 8 目标序列概率和每个位置 A/B/C 概率。"),
            node("script_debug_lstm", "debug_lstm_sampler.py", "script", file="scripts/debug_lstm_sampler.py", summary="打印 LSTM sampler 的合法率、平均长度、平均 entropy 和样例表达式。"),
            node("script_debug_update", "debug_one_batch_update.py", "script", file="scripts/debug_one_batch_update.py", summary="打印 risk-seeking 单 batch update 的 threshold、elite_mask、weights 和 loss。"),
        ],
    )


def build_relations() -> list[dict]:
    """构造跨节点调用关系和数据流关系。"""

    return [
        {"source": "flow_prefix", "target": "parser_parse_prefix", "label": "解析 prefix"},
        {"source": "parser_parse_prefix", "target": "parser_Node", "label": "生成树"},
        {"source": "parser_Node", "target": "evaluator_evaluate", "label": "输入表达式树"},
        {"source": "evaluator_evaluate", "target": "flow_eval", "label": "输出 y_pred"},
        {"source": "parser_Node", "target": "optimizer_optimize_constants", "label": "固定结构"},
        {"source": "optimizer_optimize_constants", "target": "flow_const", "label": "优化常数"},
        {"source": "optimizer_optimize_constants", "target": "evaluator_evaluate", "label": "反复评估"},
        {"source": "reward_compute_reward", "target": "evaluator_evaluate", "label": "调用 evaluate"},
        {"source": "program_from_prefix", "target": "parser_parse_prefix", "label": "解析"},
        {"source": "program_from_prefix", "target": "parser_tree_to_string", "label": "生成 infix"},
        {"source": "program_from_prefix", "target": "parser_count_consts", "label": "统计 const"},
        {"source": "program_structure_key", "target": "library_tokens_to_ids", "label": "token 转 id"},
        {"source": "library_tokens_to_ids", "target": "library_token_id", "label": "逐个查 id"},
        {"source": "program_structure_key", "target": "cache_ProgramCache", "label": "作为 cache key"},
        {"source": "sampler_sample", "target": "program_from_prefix", "label": "构造 Program"},
        {"source": "sampler_valid_candidates", "target": "sampler_open_slots", "label": "使用"},
        {"source": "sampler_valid_candidates", "target": "sampler_remaining_steps", "label": "使用"},
        {"source": "sampler_valid_candidates", "target": "sampler_force_terminal", "label": "闭合约束"},
        {"source": "policy_sample_program", "target": "lstm_sampler_START", "label": "起始输入"},
        {"source": "policy_sample_program", "target": "policy_embedding", "label": "token 向量"},
        {"source": "policy_forward_step", "target": "policy_hidden", "label": "更新 hidden"},
        {"source": "policy_sample_program", "target": "lstm_sampler_valid_token_mask", "label": "动态 mask"},
        {"source": "policy_dynamic_mask", "target": "lstm_sampler_valid_token_mask", "label": "使用约束"},
        {"source": "policy_sample_program", "target": "program_from_prefix", "label": "构造 Program"},
        {"source": "policy_sample_program", "target": "lstm_sampler_SampleResult", "label": "返回采样结果"},
        {"source": "lstm_sampler_valid_token_mask", "target": "sampler_open_slots", "label": "复用概念"},
        {"source": "lstm_sampler_valid_token_mask", "target": "sampler_remaining_steps", "label": "复用概念"},
        {"source": "search_random_search", "target": "sampler_sample", "label": "采样"},
        {"source": "search_random_search", "target": "cache_get", "label": "查缓存"},
        {"source": "search_random_search", "target": "cache_put", "label": "写缓存"},
        {"source": "search_evaluate_program", "target": "optimizer_optimize_constants", "label": "优化 const"},
        {"source": "search_evaluate_program", "target": "reward_compute_reward", "label": "计算 reward"},
        {"source": "training_update", "target": "lstm_sampler_SampleResult", "label": "读取 log_prob/entropy"},
        {"source": "training_update", "target": "training_threshold", "label": "计算分位数"},
        {"source": "training_update", "target": "training_elite_mask", "label": "选择 elite"},
        {"source": "training_update", "target": "training_weights", "label": "梯度权重"},
        {"source": "training_epsilon", "target": "training_threshold", "label": "控制 elite 比例"},
        {"source": "reinforce_Policy", "target": "reinforce_sample_batch", "label": "提供 logits"},
        {"source": "reinforce_sample_batch", "target": "reinforce_token_ids", "label": "目标序列转 id"},
        {"source": "reinforce_sample_batch", "target": "reinforce_categorical", "label": "采样 token"},
        {"source": "reinforce_sample_batch", "target": "reinforce_rewards", "label": "计算 reward"},
        {"source": "reinforce_sample_batch", "target": "reinforce_entropy", "label": "累计 entropy"},
        {"source": "reinforce_loss", "target": "reinforce_entropy", "label": "entropy bonus"},
        {"source": "reinforce_train", "target": "reinforce_sample_batch", "label": "采样 batch"},
        {"source": "reinforce_train", "target": "reinforce_loss", "label": "计算 loss"},
        {"source": "reinforce_train", "target": "reinforce_probability", "label": "记录概率"},
        {"source": "reinforce_probability", "target": "reinforce_token_ids", "label": "目标 token id"},
    ]


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DSR 实现过程交互式思维导图</title>
  <style>
    :root {
      --bg: #f7f8fb;
      --panel: #ffffff;
      --ink: #172033;
      --muted: #667085;
      --line: #c7d0df;
      --relation: #7c8aa5;
      --active: #0f766e;
      --search: #f59e0b;
      --shadow: 0 12px 30px rgba(15, 23, 42, 0.10);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", Arial, sans-serif;
      color: var(--ink);
      background: var(--bg);
    }
    header {
      padding: 18px 22px 14px;
      background: #172033;
      color: white;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }
    header h1 {
      margin: 0;
      font-size: 20px;
      font-weight: 700;
      letter-spacing: 0;
    }
    header .meta {
      color: #cbd5e1;
      font-size: 13px;
      white-space: nowrap;
    }
    .toolbar {
      display: grid;
      grid-template-columns: minmax(260px, 1fr) auto auto auto;
      gap: 10px;
      padding: 14px 16px;
      background: var(--panel);
      border-bottom: 1px solid #e5e7eb;
      position: sticky;
      top: 0;
      z-index: 10;
    }
    .toolbar input {
      height: 38px;
      border: 1px solid #d0d5dd;
      border-radius: 6px;
      padding: 0 12px;
      font-size: 14px;
      outline: none;
    }
    .toolbar input:focus {
      border-color: var(--active);
      box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.12);
    }
    button {
      height: 38px;
      border: 1px solid #d0d5dd;
      background: #fff;
      border-radius: 6px;
      padding: 0 12px;
      font-size: 14px;
      cursor: pointer;
      color: #344054;
    }
    button:hover { background: #f2f4f7; }
    main {
      display: grid;
      grid-template-columns: minmax(720px, 1fr) 360px;
      gap: 16px;
      padding: 16px;
      height: calc(100vh - 116px);
    }
    #mapWrap {
      background: var(--panel);
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      overflow: auto;
      box-shadow: var(--shadow);
    }
    #mindmap {
      display: block;
      min-width: 1100px;
      min-height: 700px;
    }
    aside {
      background: var(--panel);
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      padding: 16px;
      overflow: auto;
      box-shadow: var(--shadow);
    }
    aside h2 {
      margin: 0 0 8px;
      font-size: 18px;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      border-radius: 999px;
      background: #e6fffb;
      color: #0f766e;
      font-size: 12px;
      padding: 3px 8px;
      margin: 0 6px 8px 0;
    }
    .detail-block {
      border-top: 1px solid #eef2f6;
      padding-top: 10px;
      margin-top: 10px;
    }
    .detail-block h3 {
      margin: 0 0 6px;
      font-size: 13px;
      color: #475467;
    }
    .detail-block p, .detail-block li {
      font-size: 13px;
      line-height: 1.55;
      color: #344054;
    }
    .detail-block ul {
      margin: 6px 0 0;
      padding-left: 18px;
    }
    .empty {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.6;
    }
    .hierarchy {
      fill: none;
      stroke: var(--line);
      stroke-width: 1.6;
    }
    .relation {
      fill: none;
      stroke: var(--relation);
      stroke-width: 1.2;
      stroke-dasharray: 5 5;
      opacity: 0.32;
    }
    .relation.active {
      stroke: var(--active);
      stroke-width: 2.2;
      opacity: 0.95;
    }
    .relation-label {
      font-size: 11px;
      fill: #64748b;
      opacity: 0.75;
      pointer-events: none;
    }
    .relation-label.active {
      fill: var(--active);
      font-weight: 700;
      opacity: 1;
    }
    .node rect {
      fill: #ffffff;
      stroke: #cfd8e3;
      stroke-width: 1.2;
      rx: 7;
      filter: drop-shadow(0 5px 10px rgba(15, 23, 42, 0.08));
    }
    .node:hover rect { stroke: var(--active); }
    .node.selected rect {
      stroke: var(--active);
      stroke-width: 2.4;
      fill: #f0fdfa;
    }
    .node.search-match rect {
      stroke: var(--search);
      stroke-width: 2.4;
      fill: #fffbeb;
    }
    .node text.label {
      font-size: 13px;
      font-weight: 700;
      fill: var(--ink);
      pointer-events: none;
    }
    .node text.kind {
      font-size: 11px;
      fill: #667085;
      pointer-events: none;
    }
    .node circle {
      fill: #172033;
      stroke: white;
      stroke-width: 1.5;
    }
    .node .toggle {
      font-size: 12px;
      fill: white;
      text-anchor: middle;
      dominant-baseline: central;
      pointer-events: none;
    }
    .kind-project rect { fill: #172033; stroke: #172033; }
    .kind-project text.label, .kind-project text.kind { fill: white; }
    .kind-package rect { fill: #eef6ff; }
    .kind-module rect { fill: #f8fafc; }
    .kind-class rect { fill: #f0fdf4; }
    .kind-function rect, .kind-method rect, .kind-classmethod rect { fill: #fff7ed; }
    .kind-value rect, .kind-property rect { fill: #fefce8; }
    .kind-concept rect { fill: #f5f3ff; }
    .kind-script rect { fill: #ecfeff; }
    .kind-note rect { fill: #f4f4f5; }
    @media (max-width: 980px) {
      main { grid-template-columns: 1fr; height: auto; }
      aside { min-height: 320px; }
      .toolbar { grid-template-columns: 1fr 1fr; }
      header { align-items: flex-start; flex-direction: column; }
    }
  </style>
</head>
<body>
  <header>
    <h1>DSR 实现过程交互式思维导图</h1>
    <div class="meta">生成时间：__GENERATED_AT__ · 离线 HTML · 聚焦实现过程</div>
  </header>
  <div class="toolbar">
    <input id="searchBox" type="search" placeholder="搜索函数、类、变量，例如 parse_prefix / ProgramCache / entropy" />
    <button id="expandAll">全部展开</button>
    <button id="collapseAll">全部收缩</button>
    <button id="resetView">重置视图</button>
  </div>
  <main>
    <section id="mapWrap">
      <svg id="mindmap" role="img" aria-label="DSR 实现过程思维导图"></svg>
    </section>
    <aside id="details">
      <h2>节点详情</h2>
      <p class="empty">点击任意节点查看类型、文件、作用、输入输出、关键字段和相关关系。</p>
    </aside>
  </main>

  <script>
    const treeData = __TREE_DATA__;
    const relationLinks = __RELATION_DATA__;

    const svg = document.getElementById("mindmap");
    const details = document.getElementById("details");
    const searchBox = document.getElementById("searchBox");
    const collapsed = new Set();
    const searchMatches = new Set();
    let selectedId = "root";
    let nodeIndex = new Map();
    let parentIndex = new Map();
    let depthIndex = new Map();

    const kindName = {
      project: "项目",
      package: "包/目录",
      module: "文件模块",
      class: "类",
      function: "函数",
      method: "方法",
      classmethod: "类方法",
      property: "属性",
      value: "重要值",
      concept: "概念",
      script: "调试脚本",
      note: "说明"
    };

    function walk(node, parent = null, depth = 0, visit = () => {}) {
      visit(node, parent, depth);
      for (const child of node.children || []) {
        walk(child, node, depth + 1, visit);
      }
    }

    function buildIndexes() {
      nodeIndex = new Map();
      parentIndex = new Map();
      depthIndex = new Map();
      walk(treeData, null, 0, (node, parent, depth) => {
        nodeIndex.set(node.id, node);
        depthIndex.set(node.id, depth);
        if (parent) parentIndex.set(node.id, parent.id);
      });
    }

    function initCollapsed() {
      collapsed.clear();
      walk(treeData, null, 0, (node, _parent, depth) => {
        if ((node.children || []).length && depth >= 2) {
          collapsed.add(node.id);
        }
      });
    }

    function visibleTree() {
      const rows = [];
      const edges = [];
      let row = 0;
      function visit(node, depth, parent = null) {
        const item = { node, depth, row: row++, parent };
        rows.push(item);
        if (parent) edges.push({ source: parent, target: item });
        if (!collapsed.has(node.id)) {
          for (const child of node.children || []) visit(child, depth + 1, item);
        }
      }
      visit(treeData, 0, null);
      return { rows, edges };
    }

    function pathBetween(a, b) {
      const x1 = a.x + 220;
      const y1 = a.y + 22;
      const x2 = b.x;
      const y2 = b.y + 22;
      const mid = (x1 + x2) / 2;
      return `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`;
    }

    function truncate(text, max = 25) {
      if (!text) return "";
      return text.length > max ? text.slice(0, max - 1) + "…" : text;
    }

    function isRelated(link, id) {
      return link.source === id || link.target === id;
    }

    function render() {
      const { rows, edges } = visibleTree();
      const rowHeight = 58;
      const colWidth = 270;
      const marginX = 28;
      const marginY = 26;
      const visibleById = new Map();
      let maxDepth = 0;

      for (const item of rows) {
        item.x = marginX + item.depth * colWidth;
        item.y = marginY + item.row * rowHeight;
        maxDepth = Math.max(maxDepth, item.depth);
        visibleById.set(item.node.id, item);
      }

      const width = Math.max(1180, marginX * 2 + (maxDepth + 1) * colWidth + 280);
      const height = Math.max(720, marginY * 2 + rows.length * rowHeight + 80);
      svg.setAttribute("width", width);
      svg.setAttribute("height", height);
      svg.innerHTML = "";

      const relationLayer = document.createElementNS("http://www.w3.org/2000/svg", "g");
      const hierarchyLayer = document.createElementNS("http://www.w3.org/2000/svg", "g");
      const nodeLayer = document.createElementNS("http://www.w3.org/2000/svg", "g");
      svg.appendChild(relationLayer);
      svg.appendChild(hierarchyLayer);
      svg.appendChild(nodeLayer);

      for (const edge of edges) {
        const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
        path.setAttribute("class", "hierarchy");
        path.setAttribute("d", pathBetween(edge.source, edge.target));
        hierarchyLayer.appendChild(path);
      }

      for (const link of relationLinks) {
        const source = visibleById.get(link.source);
        const target = visibleById.get(link.target);
        if (!source || !target) continue;
        const active = selectedId && isRelated(link, selectedId);
        const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
        path.setAttribute("class", active ? "relation active" : "relation");
        path.setAttribute("d", pathBetween(source, target));
        relationLayer.appendChild(path);

        if (active) {
          const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
          label.setAttribute("class", "relation-label active");
          label.setAttribute("x", (source.x + target.x + 220) / 2);
          label.setAttribute("y", (source.y + target.y) / 2 + 10);
          label.textContent = link.label;
          relationLayer.appendChild(label);
        }
      }

      for (const item of rows) {
        const n = item.node;
        const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
        const classes = ["node", `kind-${n.kind}`];
        if (n.id === selectedId) classes.push("selected");
        if (searchMatches.has(n.id)) classes.push("search-match");
        group.setAttribute("class", classes.join(" "));
        group.setAttribute("transform", `translate(${item.x},${item.y})`);
        group.style.cursor = "pointer";
        group.addEventListener("click", () => {
          selectedId = n.id;
          if ((n.children || []).length) {
            if (collapsed.has(n.id)) collapsed.delete(n.id);
            else collapsed.add(n.id);
          }
          render();
        });

        const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        rect.setAttribute("width", 220);
        rect.setAttribute("height", 44);
        group.appendChild(rect);

        const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
        label.setAttribute("class", "label");
        label.setAttribute("x", 14);
        label.setAttribute("y", 18);
        label.textContent = truncate(n.label, 24);
        group.appendChild(label);

        const kind = document.createElementNS("http://www.w3.org/2000/svg", "text");
        kind.setAttribute("class", "kind");
        kind.setAttribute("x", 14);
        kind.setAttribute("y", 35);
        kind.textContent = kindName[n.kind] || n.kind;
        group.appendChild(kind);

        if ((n.children || []).length) {
          const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
          circle.setAttribute("cx", 206);
          circle.setAttribute("cy", 22);
          circle.setAttribute("r", 10);
          group.appendChild(circle);
          const toggle = document.createElementNS("http://www.w3.org/2000/svg", "text");
          toggle.setAttribute("class", "toggle");
          toggle.setAttribute("x", 206);
          toggle.setAttribute("y", 22);
          toggle.textContent = collapsed.has(n.id) ? "+" : "−";
          group.appendChild(toggle);
        }

        nodeLayer.appendChild(group);
      }

      renderDetails(nodeIndex.get(selectedId) || treeData);
    }

    function htmlEscape(value) {
      return String(value || "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;");
    }

    function renderList(title, items) {
      if (!items || !items.length) return "";
      return `<div class="detail-block"><h3>${title}</h3><ul>${items.map(item => `<li>${htmlEscape(item)}</li>`).join("")}</ul></div>`;
    }

    function renderDetails(n) {
      const related = relationLinks.filter(link => isRelated(link, n.id));
      details.innerHTML = `
        <h2>${htmlEscape(n.label)}</h2>
        <span class="badge">${htmlEscape(kindName[n.kind] || n.kind)}</span>
        ${n.file ? `<span class="badge">${htmlEscape(n.file)}</span>` : ""}
        ${n.type ? `<div class="detail-block"><h3>类型</h3><p>${htmlEscape(n.type)}</p></div>` : ""}
        ${n.summary ? `<div class="detail-block"><h3>作用</h3><p>${htmlEscape(n.summary)}</p></div>` : ""}
        ${n.inputs ? `<div class="detail-block"><h3>输入</h3><p>${htmlEscape(n.inputs)}</p></div>` : ""}
        ${n.outputs ? `<div class="detail-block"><h3>输出</h3><p>${htmlEscape(n.outputs)}</p></div>` : ""}
        ${renderList("关键字段 / 重要值", n.values)}
        ${renderList("详细说明", n.details)}
        ${renderList("相关关系", related.map(link => `${nodeIndex.get(link.source)?.label || link.source} -> ${nodeIndex.get(link.target)?.label || link.target}：${link.label}`))}
      `;
    }

    function ancestorsOf(id) {
      const result = [];
      let current = id;
      while (parentIndex.has(current)) {
        current = parentIndex.get(current);
        result.push(current);
      }
      return result;
    }

    function searchableText(n) {
      return [
        n.id,
        n.label,
        n.kind,
        n.file,
        n.type,
        n.summary,
        n.inputs,
        n.outputs,
        ...(n.details || []),
        ...(n.values || [])
      ].join(" ").toLowerCase();
    }

    function runSearch() {
      const query = searchBox.value.trim().toLowerCase();
      searchMatches.clear();
      if (!query) {
        render();
        return;
      }
      for (const [id, n] of nodeIndex.entries()) {
        if (searchableText(n).includes(query)) {
          searchMatches.add(id);
          for (const ancestor of ancestorsOf(id)) collapsed.delete(ancestor);
        }
      }
      if (searchMatches.size) selectedId = searchMatches.values().next().value;
      render();
    }

    function expandAll() {
      collapsed.clear();
      render();
    }

    function collapseAll() {
      collapsed.clear();
      walk(treeData, null, 0, (node, _parent, depth) => {
        if ((node.children || []).length && depth > 0) collapsed.add(node.id);
      });
      selectedId = "root";
      render();
    }

    function resetView() {
      searchBox.value = "";
      searchMatches.clear();
      selectedId = "root";
      initCollapsed();
      render();
    }

    buildIndexes();
    initCollapsed();
    render();

    searchBox.addEventListener("input", runSearch);
    document.getElementById("expandAll").addEventListener("click", expandAll);
    document.getElementById("collapseAll").addEventListener("click", collapseAll);
    document.getElementById("resetView").addEventListener("click", resetView);
  </script>
</body>
</html>
"""


def build_html() -> str:
    """把 Python 数据注入 HTML 模板。"""

    tree = build_tree()
    relations = build_relations()
    html = HTML_TEMPLATE.replace("__TREE_DATA__", json.dumps(tree, ensure_ascii=False, indent=2))
    html = html.replace("__RELATION_DATA__", json.dumps(relations, ensure_ascii=False, indent=2))
    html = html.replace("__GENERATED_AT__", "2026-06-14")
    return html


def main() -> None:
    """生成 HTML 文件。"""

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(build_html(), encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
