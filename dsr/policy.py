"""任务 9：LSTM Program Sampler。

本文件实现正式 DSR 后续会使用的 LSTM policy 雏形。它的职责是：

1. 使用 START token 启动序列生成；
2. 用 token embedding 把上一步 token id 转成向量；
3. 用 LSTM hidden state 累积 prefix 上下文；
4. 每一步输出 token logits；
5. 用动态 mask 禁止会导致表达式非法的 token；
6. 通过 Categorical 采样下一个 token；
7. 累加 log_prob_sum 和 entropy_sum；
8. 最终返回 SampleResult。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical

from .library import TokenLibrary
from .program import Program
from .random_sampler import RandomSamplerConfig
from .sampler import (
    START_TOKEN,
    SampleResult,
    fallback_program,
    normalize_constraints,
    program_satisfies_constraints,
    valid_token_mask,
)


class LSTMPolicy(nn.Module):
    """用 LSTM 一步一步生成 prefix 表达式 token 的 policy。"""

    def __init__(
        self,
        vocab_size: int = 64,
        embedding_dim: int = 32,
        hidden_size: int = 64,
        seed: int | None = None,
    ) -> None:
        # 初始化 nn.Module，确保 PyTorch 能跟踪子模块和参数。
        super().__init__()
        # 如果传 seed，就在创建参数前固定随机种子，让初始化可复现。
        if seed is not None:
            torch.manual_seed(seed)

        # vocab_size 是最多支持多少个真实 token；默认 64 足够覆盖当前 TokenLibrary。
        self.vocab_size = vocab_size
        # START token 不是表达式 token，所以放在真实 token id 之后。
        self.start_token_id = vocab_size
        # embedding 多预留 1 个位置给 START token。
        self.embedding = nn.Embedding(vocab_size + 1, embedding_dim)
        # LSTM 用 batch_first=True，因此输入形状是 (batch, seq_len, embedding_dim)。
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True,
        )
        # output_layer 把 LSTM hidden state 转成每个 token 的 logits。
        self.output_layer = nn.Linear(hidden_size, vocab_size)

    def forward_step(
        self,
        input_token_id: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """根据上一个 token 和 hidden state 预测下一步 logits。"""

        # input_token_id 形状是 (1,)，表示 batch_size=1 的上一个 token。
        # embedding 后形状是 (1, embedding_dim)，再 unsqueeze(1) 变成 (1, 1, embedding_dim)。
        embedded = self.embedding(input_token_id).unsqueeze(1)
        # LSTM 输出 output 形状是 (1, 1, hidden_size)，hidden 保存下一步继续用的状态。
        output, next_hidden = self.lstm(embedded, hidden)
        # 取出唯一 batch、唯一时间步的 hidden 向量，映射成 vocab_size 个 logits。
        logits = self.output_layer(output[:, -1, :]).squeeze(0)
        return logits, next_hidden

    def sample_program(
        self,
        library: TokenLibrary,
        max_length: int,
        constraints: RandomSamplerConfig | dict | None = None,
    ) -> SampleResult:
        """从当前 LSTM policy 中采样一个合法 Program。"""

        # 当前实现要求 library 的 token 数不能超过 policy 初始化时的 vocab_size。
        if len(library.tokens) > self.vocab_size:
            raise ValueError(
                f"Library has {len(library.tokens)} tokens, but policy vocab_size is {self.vocab_size}."
            )

        # 统一采样约束，并让 max_length 以本次调用参数为准。
        config = normalize_constraints(max_length=max_length, constraints=constraints)
        # 取当前 policy 所在设备，后面新建 tensor 都放到同一设备上。
        device = next(self.parameters()).device

        # prefix 保存已经采样出来的真实表达式 token。
        prefix: list[str] = []
        # depth_stack 保存还没填的表达式树节点深度；初始只有根节点。
        depth_stack = [1]
        # const_count 用于 max_const_count 约束。
        const_count = 0
        # variable_count 用于 forbid_const_only 约束。
        variable_count = 0
        # hidden 是 LSTM 的记忆状态，第一步还没有历史，因此为 None。
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None
        # 第一步输入 START token，让 LSTM 知道“开始生成表达式”。
        input_token_id = torch.tensor([self.start_token_id], dtype=torch.long, device=device)
        # log_prob_sum 和 entropy_sum 都是标量 tensor，后续 risk-seeking update 要用。
        log_prob_sum = torch.zeros((), dtype=torch.float32, device=device)
        entropy_sum = torch.zeros((), dtype=torch.float32, device=device)

        # 最多生成 max_length 个真实 token；动态 mask 会尽量保证提前闭合。
        for _ in range(config.max_length):
            # 用上一步 token 和 hidden state 得到下一步所有 token 的 logits。
            logits, hidden = self.forward_step(input_token_id, hidden)
            # 只取当前 library 实际拥有的 token 部分，多余 vocab 位置不参与采样。
            logits = logits[: len(library.tokens)]
            # 根据 open_slots、remaining_steps、深度和常数数量生成动态 mask。
            mask = valid_token_mask(
                library=library,
                prefix=prefix,
                depth_stack=depth_stack,
                const_count=const_count,
                variable_count=variable_count,
                config=config,
                device=device,
            )

            # 如果没有任何合法 token，说明当前路径无法完成，返回失败结果。
            if not bool(mask.any()):
                return SampleResult(
                    program=fallback_program(library),
                    log_prob_sum=log_prob_sum,
                    entropy_sum=entropy_sum,
                    success=False,
                    message="No valid token candidates under the dynamic mask.",
                )

            # 把非法 token 的 logits 设成一个极小值，让 Categorical 几乎不可能采到它们。
            masked_logits = logits.masked_fill(~mask, -1e9)
            # Categorical 根据 masked logits 形成离散分布，用于采样下一个 token。
            dist = Categorical(logits=masked_logits)
            # 采样一个 token id。
            token_id = dist.sample()
            # 记录这一步实际采样 token 的 log_prob。
            log_prob_sum = log_prob_sum + dist.log_prob(token_id)
            # 记录这一步分布的 entropy，用于后续 entropy bonus。
            entropy_sum = entropy_sum + dist.entropy()

            # 把 token id 转回字符串 token，并写入 prefix。
            token = library.token_from_id(int(token_id.item()))
            prefix.append(token)
            # 当前 token 填掉一个 open slot，所以先 pop 出当前深度。
            current_depth = depth_stack.pop()
            # 维护常数和变量数量，供下一步 mask 使用。
            if token == "const":
                const_count += 1
            if token.startswith("x"):
                variable_count += 1

            # 函数 token 会打开 arity 个子节点；终端 token arity=0，不打开新节点。
            for _child in range(library.arity(token)):
                depth_stack.append(current_depth + 1)

            # 下一步 LSTM 的输入就是刚采样出的 token id。
            input_token_id = token_id.reshape(1)

            # depth_stack 为空表示表达式树已经闭合，可以停止生成。
            if not depth_stack:
                break

        # 如果循环结束后仍有 open slot，说明 max_length 内没能闭合表达式。
        if depth_stack:
            return SampleResult(
                program=fallback_program(library),
                log_prob_sum=log_prob_sum,
                entropy_sum=entropy_sum,
                success=False,
                message="Program did not close within max_length.",
            )

        # 用 Program.from_prefix 做最终 parser 校验，并生成结构化 Program。
        try:
            program = Program.from_prefix(tuple(prefix), library)
        except Exception as exc:
            return SampleResult(
                program=fallback_program(library),
                log_prob_sum=log_prob_sum,
                entropy_sum=entropy_sum,
                success=False,
                message=str(exc),
            )

        # 最后再检查长度、常数数量和纯常数约束，作为最终保险。
        success = program_satisfies_constraints(program, config)
        return SampleResult(
            program=program,
            log_prob_sum=log_prob_sum,
            entropy_sum=entropy_sum,
            success=success,
            message=None if success else "Program failed final constraints.",
        )
