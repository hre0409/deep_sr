"""RandomProgramSampler：随机生成语法合法的前缀表达式。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .library import TokenLibrary
from .program import Program


# slots=True 固定配置对象的字段，避免写错 max_length 之类的名字时悄悄生成新属性。
@dataclass(slots=True)
class RandomSamplerConfig:
    # 表达式最多允许多少个 token。
    max_length: int = 30
    # 表达式最少允许多少个 token。
    min_length: int = 1
    # True 表示不接受只有 const、没有变量 x 的表达式。
    forbid_const_only: bool = True
    # 可选最大深度，用来限制表达式树不要太深。
    max_depth: int | None = None
    # 可选最大常数数量，用来控制常数优化维度。
    max_const_count: int | None = None


class RandomProgramSampler:
    """使用 open_slots 思想采样合法表达式。

    depth_stack 里每个元素代表一个“还没填的节点位置”。
    每采样一个 token，就填掉 1 个位置，再根据 arity 打开若干子节点位置。
    """

    def __init__(
        self,
        library: TokenLibrary | None = None,
        config: RandomSamplerConfig | None = None,
        seed: int = 0,
    ) -> None:
        # library 决定可选 token 集合；config 决定长度/深度/常数数量约束。
        self.library = library or TokenLibrary()
        self.config = config or RandomSamplerConfig()
        # 固定 seed 后，随机采样序列可以复现，方便测试和调试。
        self.rng = np.random.default_rng(seed)

    def sample(self, max_attempts: int = 1000) -> Program:
        # sample 是对外使用的主入口：调用一次，返回一个合法 Program。
        # 由于随机选择 token 时可能走到“无法闭合”的死路，所以这里允许多次尝试。
        for _ in range(max_attempts):
            # _sample_tokens_once 只负责生成一条 prefix token 序列，失败时返回 None。
            tokens = self._sample_tokens_once()
            if tokens is None:
                continue
            try:
                # Program.from_prefix 会做最终语法解析，确保输出真的是合法表达式。
                program = Program.from_prefix(tokens, self.library)
            except Exception:
                continue
            if self._accept_program(program):
                return program
        # 多次尝试仍失败，一般说明配置太严格或 token 空间无法闭合。
        raise RuntimeError("Failed to sample a valid program under the configured constraints.")

    def _sample_tokens_once(self) -> tuple[str, ...] | None:
        # prefix 按采样顺序保存最终的前缀表达式。
        # 例如依次采到 add、x1、const，最后就是 ("add", "x1", "const")。
        prefix: list[str] = []
        # depth_stack 保存“还没填的节点位置”的深度。
        # 一开始只有整棵树的根节点还没填，所以是 [1]。
        # 只要 depth_stack 不为空，就说明表达式还没有完全闭合。
        depth_stack = [1]
        # const_count 记录目前放了几个 const，用于限制常数优化维度。
        const_count = 0
        # variable_count 记录目前放了几个 x 变量，用于避免生成纯常数表达式。
        variable_count = 0

        while depth_stack:
            # 每轮循环填一个“空位”。
            # 先根据当前空位数量、剩余长度、深度、常数数量筛出当前能选的 token。
            candidates = self._valid_candidates(prefix, depth_stack, const_count, variable_count)
            if not candidates:
                # 没有候选 token 说明这条随机路径已经无法合法完成，放弃本次采样。
                return None

            # 从候选 token 中均匀随机选一个。
            token = str(self.rng.choice(candidates))
            # arity 是 token 需要几个子节点：
            # add/sub/mul/div 是 2，sin/cos/exp/log 是 1，const/x1 是 0。
            arity = self.library.arity(token)
            # 当前 token 填入最后一个待填位置；pop 出来的深度用于计算子节点深度。
            current_depth = depth_stack.pop()
            prefix.append(token)

            # 记录已经使用的常数和变量数量。
            if token == "const":
                const_count += 1
            if token.startswith("x"):
                variable_count += 1

            # 函数 token 会产生子节点空位：
            # 例如 add 的 arity=2，会新增两个孩子位置；sin 的 arity=1，会新增一个孩子位置。
            # 终端 token const/x1 的 arity=0，不会新增空位，表示这一支已经结束。
            for _ in range(arity):
                depth_stack.append(current_depth + 1)

            # 超过最大长度直接放弃这次采样。
            if len(prefix) > self.config.max_length:
                return None

        # depth_stack 为空说明所有打开过的节点位置都已经被填完，表达式闭合成功。
        return tuple(prefix)

    def _valid_candidates(
        self,
        prefix: list[str],
        depth_stack: list[int],
        const_count: int,
        variable_count: int,
    ) -> list[str]:
        # open_slots 是当前还需要填多少个节点，也就是 len(depth_stack)。
        # 例如采到 add 后会打开两个子节点，此时 open_slots 会变成 2。
        open_slots = len(depth_stack)
        # remaining_steps 是在 max_length 限制下还能放多少个 token。
        # 如果剩余步数不够填完所有 open_slots，这条路径就不合法。
        remaining_steps = self.config.max_length - len(prefix)
        # 当前要填的这个空位所在深度。
        current_depth = depth_stack[-1]
        # 如果剩余 token 数刚好等于空位数，后面每一步都只能填终端节点。
        # 否则一旦再选函数，就会打开新空位，导致表达式超过 max_length 仍闭合不了。
        force_terminal = remaining_steps == open_slots
        candidates: list[str] = []

        for token in self.library.tokens:
            arity = self.library.arity(token)
            # 必须闭合时，不能再选择 add/sin 这种会打开新空位的函数。
            if force_terminal and arity > 0:
                continue
            # 达到最大深度后，不再允许继续放函数节点。
            if arity > 0 and self.config.max_depth is not None:
                if current_depth >= self.config.max_depth:
                    continue
            # 达到常数数量上限后，不再允许选择 const。
            if token == "const" and self.config.max_const_count is not None:
                if const_count >= self.config.max_const_count:
                    continue

            # 模拟“如果现在选择这个 token，会发生什么”。
            # 选择后会填掉 1 个旧空位，并根据 arity 新增若干子空位。
            new_open_slots = open_slots - 1 + arity
            # 选择该 token 后，剩余可用 token 数也会减少 1。
            remaining_after = remaining_steps - 1
            # 如果新空位数量超过剩余 token 数，表达式无法在 max_length 内闭合。
            # 例如只剩 2 步却还有 3 个空位，就一定填不完。
            if new_open_slots < 0 or new_open_slots > remaining_after:
                continue

            next_length = len(prefix) + 1
            # 如果这个 token 是变量，就提前把变量数量 +1，用于判断纯常数表达式。
            next_variable_count = variable_count + (1 if token.startswith("x") else 0)
            # 如果选择该 token 后已经闭合，但长度还没达到 min_length，就不允许。
            if new_open_slots == 0 and next_length < self.config.min_length:
                continue
            # forbid_const_only=True 时，闭合表达式必须至少包含一个变量。
            if (
                new_open_slots == 0
                and self.config.forbid_const_only
                and next_variable_count == 0
            ):
                continue

            candidates.append(token)

        # 返回的 candidates 都满足：不会超长、能闭合、不超深、不超常数数量。
        return candidates

    def _accept_program(self, program: Program) -> bool:
        # 采样结束后再做一次整体过滤，作为最终保险。
        # _valid_candidates 是“边采样边约束”，这里是“采完后整体复查”。
        if program.length > self.config.max_length:
            return False
        if program.length < self.config.min_length:
            return False
        if self.config.max_const_count is not None:
            if program.const_count > self.config.max_const_count:
                return False
        if self.config.forbid_const_only:
            if not any(token.startswith("x") for token in program.prefix):
                return False
        return True
