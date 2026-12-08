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

"""Loss, EMA teacher and update kernels for multi-turn self-distillation (CarbonTeq fork).

Ported from the CarbonTeq AutomationBench SDPO runner (`sdpo_ab_runner.py`: `episode_loss`, `chunk_loss`,
`decision_term`, `configure_update_kernels`; `sdpo_online.py`: the EMA). The student and the teacher are two LoRA
adapters of one PEFT model; an optional third adapter (the frozen start adapter) anchors untrained text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint

from .loss_utils import compute_topk_self_distillation_loss
from .multiturn_config import MultiTurnSDPOConfig
from .multiturn_types import AlignedEpisode, DecisionSequence


DECISION_MASK_LOGIT = -1.0e4  # finite, so a masked token has probability 0 without inf - inf in the KL


def _base(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _device(model) -> torch.device:
    return _base(model).get_input_embeddings().weight.device


def lm_head(model):
    base = _base(model)
    return base.lm_head if hasattr(base, "lm_head") else base.get_output_embeddings()


def inner_hidden(model, ids: list[int], positions: list[int]) -> torch.Tensor:
    """Final hidden states of the decoder at `positions` (no vocabulary projection)."""
    base = _base(model)
    decoder = base.model if hasattr(base, "model") else base.get_decoder()
    device = _device(model)
    tensor = torch.tensor([ids], device=device)
    output = decoder(input_ids=tensor, attention_mask=torch.ones_like(tensor), use_cache=False)
    hidden = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]
    index = torch.tensor(positions, device=device, dtype=torch.long)
    return hidden[0].index_select(0, index)


def _importance_ratio(selected: torch.Tensor, old: torch.Tensor, cap: float) -> torch.Tensor:
    return (selected.detach() - old).clamp(-20, 20).exp().clamp(max=cap)


def chunk_loss(head, hs, ht, target, old, topk, alpha, add_tail, cap, exclude=None, exclude_id=None):
    """Summed importance-weighted top-k divergence of one chunk, and its detached ratios.

    With `exclude`, the marked rows have token `exclude_id` masked out of both distributions (the decision term
    owns it there); the importance weight still comes from the unmasked student.
    """
    s = head(hs).float()
    with torch.no_grad():
        t = head(ht).float()
    s_kl, t_kl = s, t
    if exclude is not None and bool(exclude.any()):
        mask = torch.zeros_like(s, dtype=torch.bool)
        mask[:, exclude_id] = exclude
        s_kl, t_kl = s.masked_fill(mask, DECISION_MASK_LOGIT), t.masked_fill(mask, DECISION_MASK_LOGIT)
    per = compute_topk_self_distillation_loss(
        s_kl, t_kl, distillation_topk=topk, distillation_alpha=alpha, distillation_add_tail=add_tail
    )
    selected = s.log_softmax(-1).gather(-1, target[:, None]).flatten()
    ratio = _importance_ratio(selected, old, cap)
    return (per * ratio).sum(), ratio.detach()


def decision_term(head, hs, ht, decision: DecisionSequence, cap: float):
    """Mean over decision points of the importance-weighted, one-sided Bernoulli KL on P(opener).

    A point contributes only when the teacher sits on the side its sign allows (`+1`: teacher above the student,
    `-1`: below, `0`: always).
    """
    device = hs.device
    s = head(hs).float()
    with torch.no_grad():
        t = head(ht).float()
    opener = decision.opener
    log_s, log_t = s.log_softmax(-1), t.log_softmax(-1)
    lp_s, lp_t = log_s[:, opener], log_t[:, opener]
    column = torch.zeros(s.shape[-1], dtype=torch.bool, device=s.device)
    column[opener] = True
    masked_s, masked_t = s.masked_fill(column, DECISION_MASK_LOGIT), t.masked_fill(column, DECISION_MASK_LOGIT)
    l1_s = torch.logsumexp(masked_s, -1) - torch.logsumexp(s, -1)
    l1_t = torch.logsumexp(masked_t, -1) - torch.logsumexp(t, -1)
    kl = lp_s.exp() * (lp_s - lp_t) + l1_s.exp() * (l1_s - l1_t)
    signs = torch.tensor(decision.signs, device=device)
    with torch.no_grad():
        active = ((signs > 0) & (lp_t > lp_s)) | ((signs < 0) & (lp_t < lp_s)) | (signs == 0)
        target = torch.tensor(decision.targets, device=device)[:, None]
        old = torch.tensor(decision.old, device=device, dtype=torch.float32)
        ratio = (log_s.gather(-1, target).flatten() - old).clamp(-20, 20).exp().clamp(max=cap)
    per = kl * ratio * active.float()
    stats = {
        "points": len(decision.signs),
        "active": int(active.sum()),
        "active_points": active.tolist(),
        "ratio": ratio.tolist(),
        "p_student": lp_s.exp().detach().tolist(),
        "p_teacher": lp_t.exp().detach().tolist(),
        "kl": kl.detach().tolist(),
        "reasons": list(decision.reasons),
        "signs": list(decision.signs),
        "unmatched": decision.unmatched,
    }
    return per.sum() / len(decision.signs), stats


# ------------------------------------------------------------------ update kernels


def decoder_layers(model) -> list[torch.nn.Module]:
    from transformers.modeling_layers import GradientCheckpointingLayer

    return [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]


@dataclass
class UpdateKernels:
    """Per-layer compile and length-gated activation checkpointing for long episodes."""

    compiled: bool = False
    checkpoint_min_tokens: int | None = None
    layers: list[torch.nn.Module] = field(default_factory=list, repr=False)

    @classmethod
    def configure(cls, model, config: MultiTurnSDPOConfig) -> UpdateKernels:
        layers = decoder_layers(model)
        if config.compile_layers:
            import torch._dynamo.config as dynamo_config
            import torch._inductor.config as inductor_config

            # Each layer instance, adapter and grad mode is its own compiled entry: the default limit of 8 leaves
            # most layers eager and gives the teacher different log-probabilities from the student.
            dynamo_config.recompile_limit = 1024
            dynamo_config.accumulated_recompile_limit = 65536
            # Round intermediates to bf16 as eager does, so compiled log-probabilities match eager ones.
            inductor_config.emulate_precision_casts = True
            for layer in layers:
                layer.compile(dynamic=True)
        return cls(compiled=config.compile_layers, checkpoint_min_tokens=config.checkpoint_min_tokens, layers=layers)

    def for_episode(self, tokens: int) -> None:
        if self.checkpoint_min_tokens is None:
            return
        for layer in self.layers:
            if hasattr(layer, "_gradient_checkpointing_func"):
                layer.gradient_checkpointing = tokens >= self.checkpoint_min_tokens


# ------------------------------------------------------------------ episode loss


def episode_loss(
    model,
    episode: AlignedEpisode,
    config: MultiTurnSDPOConfig,
    kernels: UpdateKernels | None = None,
    parts: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Mean over trained tokens of the importance-weighted top-k divergence to the teacher, times the episode weight.

    Terms:
    - distillation: student tokens at `episode.student.positions` against the teacher adapter at
      `episode.teacher.positions` on the teacher's ids. Extra-turn tokens (`student.extra == 1`) form a separate
      mean weighted by `config.extra_turn_weight`.
    - anchor (`config.uses_anchor`): the same divergence against the frozen anchor adapter on the student's own
      context, averaged over the anchored tokens, weight 1.
    - decision (`episode.decision`): one-sided Bernoulli KL on P(opener), weight `config.decision_weight`; at those
      points the anchor holds only the distribution over the other tokens.

    Returns the loss (scalar, fp32) and the per-token importance ratios.
    """
    kernels = kernels or UpdateKernels()
    student, teacher, anchor, decision = episode.student, episode.teacher, episode.anchor, episode.decision
    if decision is not None and anchor is None:
        raise ValueError("the decision term needs the anchor (loss_tokens='calls+anchor+decision')")
    if any(p is None for p in teacher.positions):
        raise ValueError("every trained token needs a teacher position")
    device = _device(model)
    chunk = config.loss_chunk_size
    count = len(student.targets)
    ht = ht_decision = ha = None
    with torch.no_grad():
        model.set_adapter(config.teacher_adapter)
        # compiled layers compile train and eval mode differently; keep the teacher on the student's path
        model.train(kernels.compiled)
        if decision is not None:
            both = inner_hidden(model, teacher.ids, list(teacher.positions) + decision.teacher_positions).detach()
            ht, ht_decision = both[: len(teacher.positions)], both[len(teacher.positions) :]
        elif count:
            ht = inner_hidden(model, teacher.ids, list(teacher.positions)).detach()
        if anchor is not None:
            model.set_adapter(config.anchor_adapter)
            ha = inner_hidden(model, student.ids, list(anchor.positions)).detach()
    model.set_adapter(config.student_adapter)
    model.train()
    kernels.for_episode(len(student.ids))
    anchored = len(anchor.positions) if anchor is not None else 0
    hs = inner_hidden(model, student.ids, list(student.positions) + (list(anchor.positions) if anchor else []))
    head = lm_head(model)

    def mean_loss(hidden, reference, targets, old_values, exclude=None, exclude_id=None):
        if not targets:
            return hidden.new_zeros((), dtype=torch.float32), []
        target = torch.tensor(targets, device=device)
        old = torch.tensor(old_values, device=device, dtype=torch.float32)
        total, ratios = hidden.new_zeros((), dtype=torch.float32), []
        for start in range(0, len(targets), chunk):
            stop = start + chunk
            arguments = [
                head,
                hidden[start:stop],
                reference[start:stop],
                target[start:stop],
                old[start:stop],
                config.distillation_topk,
                config.distillation_alpha,
                config.distillation_add_tail,
                config.importance_ratio_cap,
            ]
            if exclude is not None:
                arguments += [exclude[start:stop], exclude_id]
            part, ratio = checkpoint(chunk_loss, *arguments, use_reentrant=False)
            total = total + part
            ratios += ratio.tolist()
        return total / len(targets), ratios

    flags = student.extra
    extra_rows = [i for i, f in enumerate(flags) if f] if flags else []
    if count and extra_rows:
        base_rows = [i for i, f in enumerate(flags) if not f]

        def rows(values, keep):
            return [values[i] for i in keep]

        if base_rows:
            loss, ratios = mean_loss(
                hs[base_rows], ht[base_rows], rows(student.targets, base_rows), rows(student.old, base_rows)
            )
        else:
            loss, ratios = hs.new_zeros((), dtype=torch.float32), []
        extra_loss, extra_ratios = mean_loss(
            hs[extra_rows], ht[extra_rows], rows(student.targets, extra_rows), rows(student.old, extra_rows)
        )
        loss = loss + config.extra_turn_weight * extra_loss
        ratios = ratios + extra_ratios
        if parts is not None:
            parts["extra_turns"] = float(extra_loss.detach())
    elif count:
        loss, ratios = mean_loss(hs[:count], ht, student.targets, student.old)
    else:
        loss, ratios = hs.new_zeros((), dtype=torch.float32), []
    if parts is not None:
        parts["distill"] = float(loss.detach())
    if anchor is not None:
        exclude = exclude_rows = None
        if decision is not None:
            index = {p: i for i, p in enumerate(anchor.positions)}
            if any(p not in index for p in decision.positions):
                raise ValueError("a decision point is not an anchored token")
            exclude_rows = [index[p] for p in decision.positions]
            exclude = torch.zeros(len(anchor.positions), dtype=torch.bool, device=hs.device)
            exclude[exclude_rows] = True
        held, _ = mean_loss(
            hs[count : count + anchored],
            ha,
            anchor.targets,
            anchor.old,
            exclude,
            decision.opener if decision is not None else None,
        )
        loss = loss + held
        if parts is not None:
            parts["anchor"] = float(held.detach())
        if decision is not None:
            term, stats = decision_term(
                head, hs[count:][exclude_rows], ht_decision, decision, config.importance_ratio_cap
            )
            loss = loss + config.decision_weight * term
            if parts is not None:
                parts["decision"], parts["decision_stats"] = float(term.detach()), stats
            if not count:
                ratios = stats["ratio"]
    loss = episode.weight * loss
    if parts is not None:
        parts["weight"] = episode.weight
    return loss, ratios


# ------------------------------------------------------------------ EMA teacher


@torch.no_grad()
def ema_update(model, rate: float, student: str = "default", teacher: str = "sdpo_teacher") -> None:
    """`teacher <- teacher + rate * (student - teacher)` over the LoRA state dicts; the student stays active."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    if rate == 0.0:
        return
    student_state = get_peft_model_state_dict(model, adapter_name=student)
    teacher_state = get_peft_model_state_dict(model, adapter_name=teacher)
    set_peft_model_state_dict(
        model,
        {k: v.lerp(student_state[k].to(v.device), rate) for k, v in teacher_state.items()},
        adapter_name=teacher,
    )
    model.set_adapter(student)
