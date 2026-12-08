# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .multiturn_types import LOSS_TOKENS


@dataclass
class MultiTurnSDPOConfig:
    r"""
    Configuration for [`MultiTurnSDPOTrainer`] (CarbonTeq fork): round-based, exact-token, multi-turn
    self-distillation with an EMA (or frozen) teacher LoRA adapter.

    The defaults are the CarbonTeq AutomationBench SDPO runner's values.

    Optimization:
        learning_rate: AdamW learning rate.
        weight_decay: AdamW weight decay.
        episodes_per_step: Episodes accumulated per optimizer step; the last step of a round may be smaller.
        max_grad_norm: Gradient-norm clip. A non-finite norm raises.
        teacher_update_rate: EMA rate after every optimizer step, `teacher += rate * (student - teacher)`. `0` keeps
            the teacher frozen (on-policy distillation from a fixed teacher adapter).
        shuffle_seed_base: Each round shuffles its episodes with `Random(shuffle_seed_base + seed)`.

    Loss:
        distillation_topk: Student top-k support of the divergence.
        distillation_add_tail: Add one bucket for the remaining probability mass on each side.
        distillation_alpha: `1` reverse KL(student||teacher), `0` forward KL, in between a generalized JSD.
        importance_ratio_cap: Per-token weight `min(exp(logp_now - logp_rollout), cap)`, detached.
        loss_chunk_size: Positions per fp32 vocabulary chunk; each chunk is checkpointed.
        extra_turn_weight: Weight of the separately averaged extra-turn term (see `TeacherContext.extra_turns`).
        extra_turn_tokens: `"all"` trains every extra-turn token, `"tail"` only those after their thinking block.
        extra_turns_pooled: Merge extra-turn tokens into the ordinary mean instead of their own term.
        decision_weight: Weight of the one-sided Bernoulli decision term (`loss_tokens="calls+anchor+decision"`).

    Token selection:
        loss_tokens: Token class trained: `"all"`, `"tail"` (after the thinking block), `"reasoning+calls"`,
            `"reasoning+calls+decision"`, `"calls"` (tool-call bodies), `"calls+anchor"` (plus a KL to the frozen
            start adapter on every other assistant token), `"calls+anchor+decision"`.
        untrained_call_parameters: Names of tool-call parameters whose values are never trained.
        train_marked_turns_only: Train only `last_turn` and the extra turns of each episode.
        think_close_token, tool_call_open_token, tool_call_close_token, end_of_turn_token: Marker tokens.
        enable_thinking: Passed to the chat template when not `None`.
        chat_template_kwargs: Other chat-template keyword arguments.

    Memory and kernels:
        compile_layers: `torch.compile(dynamic=True)` each decoder layer.
        checkpoint_min_tokens: Activation-checkpoint only episodes of at least this many tokens (`None`: as the
            model is configured).
        trainer_reserved_limit_gib: `release_training_memory` raises when more stays reserved.
        skip_oom_episodes: Skip (and count) an episode that runs out of GPU memory instead of failing the round.

    Adapters:
        student_adapter, teacher_adapter, anchor_adapter: PEFT adapter names.
    """

    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    episodes_per_step: int = 8
    max_grad_norm: float = 1.0
    teacher_update_rate: float = 0.01
    shuffle_seed_base: int = 20261119

    distillation_topk: int = 20
    distillation_add_tail: bool = True
    distillation_alpha: float = 1.0
    importance_ratio_cap: float = 2.0
    loss_chunk_size: int = 1024
    extra_turn_weight: float = 1.0
    extra_turn_tokens: Literal["all", "tail"] = "all"
    extra_turns_pooled: bool = False
    decision_weight: float = 1.0

    loss_tokens: str = "all"
    untrained_call_parameters: tuple[str, ...] = ()
    train_marked_turns_only: bool = False
    think_close_token: str = "</think>"
    tool_call_open_token: str = "<tool_call>"
    tool_call_close_token: str = "</tool_call>"
    end_of_turn_token: str = "<|im_end|>"
    enable_thinking: bool | None = None
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)

    compile_layers: bool = False
    checkpoint_min_tokens: int | None = None
    trainer_reserved_limit_gib: float = 4.0
    skip_oom_episodes: bool = True

    student_adapter: str = "default"
    teacher_adapter: str = "sdpo_teacher"
    anchor_adapter: str = "sdpo_anchor"

    def __post_init__(self) -> None:
        if self.loss_tokens not in LOSS_TOKENS:
            raise ValueError(f"loss_tokens must be one of {LOSS_TOKENS}, got {self.loss_tokens!r}")
        if self.extra_turn_tokens not in ("all", "tail"):
            raise ValueError("extra_turn_tokens must be 'all' or 'tail'")
        if not 0.0 <= self.teacher_update_rate <= 1.0:
            raise ValueError("teacher_update_rate must be in [0, 1]")
        if not 0.0 <= self.distillation_alpha <= 1.0:
            raise ValueError("distillation_alpha must be in [0, 1]")
        if self.episodes_per_step < 1 or self.loss_chunk_size < 1 or self.distillation_topk < 1:
            raise ValueError("episodes_per_step, loss_chunk_size and distillation_topk must be positive")
        if self.importance_ratio_cap <= 0:
            raise ValueError("importance_ratio_cap must be positive")
        self.untrained_call_parameters = tuple(self.untrained_call_parameters)

    @property
    def uses_anchor(self) -> bool:
        return self.loss_tokens in ("calls+anchor", "calls+anchor+decision")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["untrained_call_parameters"] = list(self.untrained_call_parameters)
        return value
