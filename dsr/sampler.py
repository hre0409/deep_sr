"""任务 9：LSTM 表达式采样器共用的数据结构和动态 mask 工具。

这个文件不放神经网络本身，而是放 LSTM sampler 需要共用的东西：

- `SampleResult`：一次 policy 采样的统一返回结果；
- `START_TOKEN`：LSTM 第一步输入的起始符号；
- `normalize_constraints`：把采样约束统一成 `RandomSamplerConfig`；
- `valid_token_mask`：根据 open_slots / remaining_steps 等规则生成动态 mask；
- `program_satisfies_constraints`：采样结束后的最终合法性复查。

这样 `policy.py` 只负责神经网络和 Categorical 采样，合法性规则集中放在这里。
"""

from __future__ import annotations

# dataclass 用来定义采样结果这种“只保存数据”的结构。
from dataclasses import dataclass
from typing import Mapping, Any

import torch

from .library import TokenLibrary
from .program import Program
from .random_sampler import RandomSamplerConfig


# START_TOKEN 是 LSTM 生成第一个真实 token 之前的输入。
# 它不属于表达式 token 空间，只是告诉模型“现在要开始生成表达式了”。
START_TOKEN = "<START>"


@dataclass(slots=True)
class SampleResult:
    """LSTM policy 采样一个表达式后的统一返回结果。"""

    # program 是采样得到的表达式对象。正常情况下 success=True 且 program 合法。
    program: Program
    # log_prob_sum 是整条 prefix 序列每一步 log_prob 的总和，用于 policy gradient。
    log_prob_sum: torch.Tensor
    # entropy_sum 是整条 prefix 序列每一步 categorical entropy 的总和，用于 entropy bonus。
    entropy_sum: torch.Tensor
    # success 表示这次采样是否成功生成满足约束的合法 Program。
    success: bool
    # message 保存失败原因或调试信息；成功时通常为 None。
    message: str | None = None


def normalize_constraints(
    max_length: int,
    constraints: RandomSamplerConfig | Mapping[str, Any] | None = None,
) -> RandomSamplerConfig:
    """把外部传入的 constraints 统一成 RandomSamplerConfig。

    `LSTMPolicy.sample_program` 的接口里有 max_length 和 constraints 两部分。
    为了和前面随机采样器保持一致，这里最终都转成 RandomSamplerConfig。
    """

    # constraints=None 时使用默认配置，但 max_length 以 sample_program 参数为准。
    if constraints is None:
        return RandomSamplerConfig(max_length=max_length)

    # 如果已经是 RandomSamplerConfig，就复制它的其它字段，只覆盖 max_length。
    if isinstance(constraints, RandomSamplerConfig):
        return RandomSamplerConfig(
            max_length=max_length,
            min_length=constraints.min_length,
            forbid_const_only=constraints.forbid_const_only,
            max_depth=constraints.max_depth,
            max_const_count=constraints.max_const_count,
        )

    # 也允许传字典，方便以后从配置文件或实验参数里直接构造约束。
    return RandomSamplerConfig(
        max_length=max_length,
        min_length=int(constraints.get("min_length", 1)),
        forbid_const_only=bool(constraints.get("forbid_const_only", True)),
        max_depth=constraints.get("max_depth"),
        max_const_count=constraints.get("max_const_count"),
    )


def valid_token_mask(
    library: TokenLibrary,
    prefix: list[str],
    depth_stack: list[int],
    const_count: int,
    variable_count: int,
    config: RandomSamplerConfig,
    device: torch.device | None = None,
) -> torch.Tensor:
    """根据当前 prefix 状态生成 token 动态 mask。

    返回值是 bool Tensor，长度等于 `len(library.tokens)`：

    - True 表示当前步骤允许采样这个 token；
    - False 表示这个 token 会违反长度、深度、常数数量或闭合约束。
    """

    # 如果没有待填节点，说明表达式已经闭合，不应该继续采样任何 token。
    if not depth_stack:
        return torch.zeros(len(library.tokens), dtype=torch.bool, device=device)

    # open_slots 是当前还有多少个表达式树位置没填。
    open_slots = len(depth_stack)
    # remaining_steps 是在 max_length 内还能放多少个 token。
    remaining_steps = config.max_length - len(prefix)
    # current_depth 是当前准备填的节点深度，用于 max_depth 约束。
    current_depth = depth_stack[-1]
    # 当剩余 token 数刚好等于待填空位数时，后面必须全选 terminal，表达式才能闭合。
    force_terminal = remaining_steps == open_slots
    # mask 初始全 False，只有通过所有检查的 token 才会被设为 True。
    mask = torch.zeros(len(library.tokens), dtype=torch.bool, device=device)

    for token_id, token in enumerate(library.tokens):
        # arity 表示 token 会打开几个子节点：二元函数为 2，一元函数为 1，终端为 0。
        arity = library.arity(token)

        # 必须闭合时不能再选函数，否则会新增 open slot，导致 max_length 内闭合不了。
        if force_terminal and arity > 0:
            continue

        # 达到最大深度后，不能再选函数 token。
        if arity > 0 and config.max_depth is not None:
            if current_depth >= config.max_depth:
                continue

        # 达到常数数量上限后，不能再选 const。
        if token == "const" and config.max_const_count is not None:
            if const_count >= config.max_const_count:
                continue

        # 模拟选择该 token 后的 open slot 数量：填掉 1 个旧空位，再新增 arity 个子空位。
        new_open_slots = open_slots - 1 + arity
        # 选择该 token 后，剩余可用步数也减少 1。
        remaining_after = remaining_steps - 1

        # 如果新 open slot 数量超过剩余步数，就不可能在 max_length 内闭合。
        if new_open_slots < 0 or new_open_slots > remaining_after:
            continue

        # 如果选完这个 token 就闭合，但表达式长度还没达到 min_length，则不允许。
        next_length = len(prefix) + 1
        if new_open_slots == 0 and next_length < config.min_length:
            continue

        # forbid_const_only=True 时，最终闭合表达式里必须至少出现一个变量 x。
        next_variable_count = variable_count + (1 if token.startswith("x") else 0)
        if new_open_slots == 0 and config.forbid_const_only and next_variable_count == 0:
            continue

        # 通过所有检查后，当前 token 才允许被 Categorical 采样。
        mask[token_id] = True

    return mask


def program_satisfies_constraints(program: Program, config: RandomSamplerConfig) -> bool:
    """采样结束后对 Program 做最终整体复查。"""

    # 长度不能超过 max_length。
    if program.length > config.max_length:
        return False
    # 长度不能短于 min_length。
    if program.length < config.min_length:
        return False
    # 常数数量不能超过 max_const_count。
    if config.max_const_count is not None and program.const_count > config.max_const_count:
        return False
    # forbid_const_only=True 时，prefix 中必须至少有一个变量 token。
    if config.forbid_const_only and not any(token.startswith("x") for token in program.prefix):
        return False
    return True


def fallback_program(library: TokenLibrary) -> Program:
    """在采样失败时构造一个最简单的兜底 Program。

    正常动态 mask 下不应该频繁走到这里；它主要用于保证 SampleResult 的
    `program: Program` 字段总能有一个对象，失败原因则通过 success/message 表达。
    """

    # 优先选择第一个变量 token，例如 x1，这样能满足 forbid_const_only 的常见约束。
    for token in library.terminal_tokens:
        if token.startswith("x"):
            return Program.from_prefix((token,), library)

    # 如果 library 没有变量，就退而求其次选择第一个终端 token。
    for token in library.terminal_tokens:
        return Program.from_prefix((token,), library)

    # 如果连终端 token 都没有，说明 library 本身无法生成可闭合表达式。
    raise ValueError("TokenLibrary must contain at least one terminal token.")
