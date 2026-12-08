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

"""Round-based multi-turn self-distillation trainer (CarbonTeq fork).

The trainer consumes episodes that were already collected by the current student (exact token chains), each with
a teacher context, and runs optimizer steps over them. It owns no inference engine: after a round the caller saves
the student (`save_student`) and loads it into its rollout engine (for example with
`trl.generation.lora_hot_swap.LoRAHotSwap`).
"""

from __future__ import annotations

import gc
import json
import logging
import random
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .multiturn_config import MultiTurnSDPOConfig
from .multiturn_loss import UpdateKernels, ema_update, episode_loss
from .multiturn_render import SpecialTokens, align_episode
from .multiturn_types import AlignedEpisode, TeacherContext, TokenChain


logger = logging.getLogger(__name__)

CHECKPOINT_FORMAT = "carbonteq-multiturn-sdpo/1"


@dataclass
class RoundResult:
    """What one `train_round` did."""

    round: int
    steps: list[dict[str, Any]] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    admission: list[dict[str, Any]] = field(default_factory=list)
    oom: int = 0
    peak_mib: int = 0
    seconds: float = 0.0

    @property
    def admitted(self) -> int:
        return sum(1 for a in self.admission if a["admitted"])

    def summary(self) -> dict[str, Any]:
        ratios = [s["ratio"] for s in self.steps if s.get("ratio") is not None]
        return {
            "round": self.round,
            "admitted": self.admitted,
            "excluded": dict(Counter(a["reason"] for a in self.admission if not a["admitted"])),
            "steps": len(self.steps),
            "oom": self.oom,
            "peak_mib": self.peak_mib,
            "first_loss": self.steps[0]["loss"] if self.steps else None,
            "last_loss": self.steps[-1]["loss"] if self.steps else None,
            "mean_ratio": sum(ratios) / len(ratios) if ratios else None,
            "trained_tokens": sum(a.get("tokens", 0) for a in self.admission if a["admitted"]),
            "seconds": self.seconds,
        }


def _peft_state(model, adapter: str) -> dict[str, torch.Tensor]:
    from peft import get_peft_model_state_dict

    return get_peft_model_state_dict(model, adapter_name=adapter)


def _set_peft_state(model, state: dict[str, torch.Tensor], adapter: str) -> None:
    from peft import set_peft_model_state_dict

    result = set_peft_model_state_dict(model, state, adapter_name=adapter)
    unexpected = getattr(result, "unexpected_keys", None)
    if unexpected:
        raise ValueError(f"adapter state for {adapter!r} has unexpected keys: {unexpected[:4]}")


def save_adapter(model, adapter: str, directory: str | Path) -> Path:
    """Save one LoRA adapter as a standard PEFT directory (`adapter_model.safetensors` + `adapter_config.json`)."""
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().contiguous().cpu() for k, v in _peft_state(model, adapter).items()}
    save_file(state, str(directory / "adapter_model.safetensors"), metadata={"format": "pt"})
    model.peft_config[adapter].save_pretrained(str(directory))
    return directory


class MultiTurnSDPOTrainer:
    """Multi-turn, exact-token self-distillation over externally collected episodes.

    Args:
        model: A PEFT model whose student adapter (`config.student_adapter`) is trainable.
        tokenizer: The tokenizer and chat template the episodes were rendered with.
        config: [`MultiTurnSDPOConfig`].
        start_adapter: Optional PEFT adapter directory loaded into the student (and, unless `teacher_adapter` is
            given, into the teacher). The anchor adapter, when used, is the student at construction.
        teacher_adapter: Optional PEFT adapter directory for the teacher. With `config.teacher_update_rate == 0`
            this is on-policy distillation from a frozen adapter teacher of the same base model.
        existing_adapters: `"reset"` (default) sets an already loaded teacher (and anchor) adapter to the student
            (or `teacher_adapter`); `"keep"` leaves adapters the caller already loaded untouched.

    Usage:
        ```python
        trainer = MultiTurnSDPOTrainer(model, tokenizer, MultiTurnSDPOConfig(loss_tokens="tail"))
        result = trainer.train_round([(chain, TeacherContext(first_message=..., thinking="muted"))])
        trainer.save_checkpoint("out/round-1")
        ```
    """

    def __init__(
        self,
        model,
        tokenizer,
        config: MultiTurnSDPOConfig | None = None,
        start_adapter: str | Path | None = None,
        teacher_adapter: str | Path | None = None,
        existing_adapters: str = "reset",
    ) -> None:
        from peft import load_peft_weights

        self.model, self.tokenizer = model, tokenizer
        self.config = config or MultiTurnSDPOConfig()
        config = self.config
        if existing_adapters not in ("reset", "keep"):
            raise ValueError("existing_adapters must be 'reset' or 'keep'")
        self._keep_existing = existing_adapters == "keep"
        if config.student_adapter not in model.peft_config:
            raise ValueError(f"the model has no student adapter {config.student_adapter!r}")
        if start_adapter is not None:
            _set_peft_state(model, load_peft_weights(str(start_adapter)), config.student_adapter)
        student_state = _peft_state(model, config.student_adapter)
        teacher_state = load_peft_weights(str(teacher_adapter)) if teacher_adapter is not None else student_state
        self._ensure_adapter(config.teacher_adapter, teacher_state)
        if config.uses_anchor:
            self._ensure_adapter(config.anchor_adapter, student_state)
        model.set_adapter(config.student_adapter)
        marker = f".{config.student_adapter}."
        self.parameters = [p for n, p in model.named_parameters() if marker in n and "lora_" in n]
        for name, parameter in model.named_parameters():
            if "lora_" in name and marker not in name:
                parameter.requires_grad_(False)
        if not self.parameters:
            raise ValueError("the student adapter has no LoRA parameters")
        for parameter in self.parameters:
            parameter.requires_grad_(True)
        self.optimizer = torch.optim.AdamW(self.parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
        self.kernels = UpdateKernels.configure(model, config)
        self.tokens = SpecialTokens.resolve(tokenizer, config)
        self.round_index = 0
        self.global_step = 0

    def _ensure_adapter(self, name: str, state: dict[str, torch.Tensor]) -> None:
        model, config = self.model, self.config
        if name not in model.peft_config:
            model.add_adapter(name, model.peft_config[config.student_adapter])
            _set_peft_state(model, {k: v.clone() for k, v in state.items()}, name)
        elif not self._keep_existing:
            _set_peft_state(model, {k: v.clone() for k, v in state.items()}, name)
        for parameter_name, parameter in model.named_parameters():
            if f".{name}." in parameter_name:
                parameter.requires_grad_(False)
        model.set_adapter(config.student_adapter)

    # ------------------------------------------------------------------ data

    def align(self, chain: TokenChain, context: TeacherContext) -> AlignedEpisode | str:
        """Render and select one episode (see `multiturn_render.align_episode`)."""
        return align_episode(self.tokenizer, chain, context, self.config, self.tokens)

    def prepare(self, episodes: Sequence[tuple[TokenChain, TeacherContext]]):
        prepared, admission = [], []
        for chain, context in episodes:
            entry = {"episode_id": chain.episode_id}
            if context.weight <= 0:
                admission.append({**entry, "admitted": False, "reason": "zero_weight"})
                continue
            aligned = self.align(chain, context)
            if isinstance(aligned, str):
                admission.append({**entry, "admitted": False, "reason": aligned})
                continue
            admission.append(
                {
                    **entry,
                    "admitted": True,
                    "tokens": aligned.trained_tokens,
                    "assistant_tokens": aligned.assistant_tokens,
                    "extra_turn_tokens": sum(aligned.student.extra or ()),
                    "anchor_tokens": len(aligned.anchor.targets) if aligned.anchor else 0,
                    "decision_points": len(aligned.decision.signs) if aligned.decision else 0,
                    "teacher_length": len(aligned.teacher.ids),
                    "student_length": len(aligned.student.ids),
                }
            )
            prepared.append(({**entry}, aligned))
        return prepared, admission

    # ------------------------------------------------------------------ training

    def train_round(
        self,
        episodes: Sequence[tuple[TokenChain, TeacherContext]],
        seed: int | None = None,
        log: Callable[[dict[str, Any]], None] | None = None,
        learning_rate: float | None = None,
    ) -> RoundResult:
        """Align, shuffle and train one round of episodes collected by the current student.

        Episodes are shuffled with `Random(config.shuffle_seed_base + seed)` (`seed` defaults to the 1-based round
        number). Every `config.episodes_per_step` episodes (and at the end) the gradients are clipped, the optimizer
        steps and the teacher takes an EMA step. An episode that runs out of GPU memory is skipped: the
        accumulated gradients of its step are discarded and the count is reported.
        """
        self.round_index += 1
        if learning_rate is not None:
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate
        prepared, admission = self.prepare(episodes)
        random.Random(self.config.shuffle_seed_base + (self.round_index if seed is None else seed)).shuffle(prepared)
        result = self._train_pass(prepared, log)
        result.admission = admission
        return result

    def train_aligned(self, prepared: list[tuple[dict[str, Any], AlignedEpisode]], log=None) -> RoundResult:
        """Train already aligned episodes in the given order (no shuffle)."""
        self.round_index += 1
        return self._train_pass(prepared, log)

    def _peak_mib(self) -> int:
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() // 2**20
        return 0

    def _train_pass(self, prepared, log) -> RoundResult:
        config, model, optimizer = self.config, self.model, self.optimizer
        batch = config.episodes_per_step
        result = RoundResult(round=self.round_index)
        losses, ratios = result.losses, []
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        for index, (entry, episode) in enumerate(prepared, start=1):
            try:
                loss, weights = episode_loss(model, episode, config, self.kernels)
                (loss / batch).backward()
                losses.append(float(loss.detach()))
                if weights:
                    ratios.append(sum(weights) / len(weights))
            except torch.OutOfMemoryError:
                if not config.skip_oom_episodes:
                    raise
                result.oom += 1
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if log is not None:
                    log({"stage": "sdpo_oom", **entry})
            result.peak_mib = max(result.peak_mib, self._peak_mib())
            if index % batch == 0 or index == len(prepared):
                norm = torch.nn.utils.clip_grad_norm_(self.parameters, config.max_grad_norm)
                if not torch.isfinite(norm):
                    raise ValueError("nonfinite gradient")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
                ema_update(model, config.teacher_update_rate, config.student_adapter, config.teacher_adapter)
                recent_losses, recent = losses[-batch:], ratios[-batch:]
                row = {
                    "step": len(result.steps) + 1,
                    "global_step": self.global_step,
                    "attempts": index,
                    "loss": sum(recent_losses) / max(1, len(recent_losses)),
                    "ratio": sum(recent) / len(recent) if recent else None,
                    "grad_norm": float(norm),
                    "oom": result.oom,
                    "peak_mib": result.peak_mib,
                    "seconds": round(time.monotonic() - started, 1),
                }
                result.steps.append(row)
                if log is not None:
                    log({"stage": "sdpo_step", **row})
        result.seconds = round(time.monotonic() - started, 1)
        model.set_adapter(config.student_adapter)
        return result

    # ------------------------------------------------------------------ adapters, memory, checkpoints

    def save_student(self, directory: str | Path) -> Path:
        """Save the student adapter as a PEFT directory a rollout engine can load."""
        return save_adapter(self.model, self.config.student_adapter, directory)

    def release_training_memory(self) -> float:
        """Free cached GPU blocks before the rollout engine wakes; raise if too much stays reserved.

        Returns the reserved GiB (0 without CUDA).
        """
        self.optimizer.zero_grad(set_to_none=True)
        gc.collect()
        if not torch.cuda.is_available():
            return 0.0
        torch.cuda.empty_cache()
        reserved = torch.cuda.memory_reserved() / 2**30
        if reserved > self.config.trainer_reserved_limit_gib:
            raise RuntimeError(
                f"trainer still holds {reserved:.1f} GiB after training (limit "
                f"{self.config.trainer_reserved_limit_gib}); the rollout engine could run out of memory"
            )
        return reserved

    def save_checkpoint(self, directory: str | Path) -> Path:
        """Save student, teacher (and anchor) adapters, optimizer state, RNG state and the round counters."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        config = self.config
        save_adapter(self.model, config.student_adapter, directory / "student")
        save_adapter(self.model, config.teacher_adapter, directory / "teacher")
        if config.uses_anchor:
            save_adapter(self.model, config.anchor_adapter, directory / "anchor")
        torch.save(self.optimizer.state_dict(), directory / "optimizer.pt")
        rng = {"python": random.getstate(), "torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            rng["cuda"] = torch.cuda.get_rng_state_all()
        torch.save(rng, directory / "rng_state.pt")
        state = {
            "format": CHECKPOINT_FORMAT,
            "round": self.round_index,
            "global_step": self.global_step,
            "config": config.to_dict(),
        }
        (directory / "trainer_state.json").write_text(json.dumps(state, indent=1))
        return directory

    @classmethod
    def from_checkpoint(cls, directory: str | Path, model, tokenizer, config: MultiTurnSDPOConfig | None = None):
        """Rebuild a trainer from `save_checkpoint` output; training continues exactly where it stopped."""
        from peft import load_peft_weights

        directory = Path(directory)
        state = json.loads((directory / "trainer_state.json").read_text())
        if state.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"{directory} is not a multi-turn SDPO checkpoint")
        config = config or MultiTurnSDPOConfig(**state["config"])
        trainer = cls(model, tokenizer, config, start_adapter=directory / "student")
        _set_peft_state(model, load_peft_weights(str(directory / "teacher")), config.teacher_adapter)
        if config.uses_anchor:
            if not (directory / "anchor").exists():
                raise ValueError("the checkpoint has no anchor adapter")
            _set_peft_state(model, load_peft_weights(str(directory / "anchor")), config.anchor_adapter)
        model.set_adapter(config.student_adapter)
        trainer.optimizer.load_state_dict(torch.load(directory / "optimizer.pt", weights_only=False))
        rng = torch.load(directory / "rng_state.pt", weights_only=False)
        random.setstate(rng["python"])
        torch.set_rng_state(rng["torch"])
        if "cuda" in rng and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        trainer.round_index, trainer.global_step = int(state["round"]), int(state["global_step"])
        return trainer
