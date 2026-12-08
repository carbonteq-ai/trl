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

"""Data types for multi-turn, exact-token self-distillation (CarbonTeq fork).

A *token chain* is the exact token sequence of one multi-turn episode as the rollout engine saw it, split into
*action* segments (what the student sampled in one turn, with sampling log-probabilities) and *context* segments
(the first prompt, tool results and other inserted messages, as rendered by the chat template). A *teacher
context* says how the teacher's view of the same episode differs from the student's: a replaced first user
message, notes inserted before given turns, and optionally an empty ("muted") thinking block on every turn. The
student's action tokens are identical in both views, so every trained token has a student and a teacher position.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


SegmentKind = Literal["action", "context"]
NoteRole = Literal["tool", "user"]
TeacherThinking = Literal["copy", "muted"]
LossTokens = Literal[
    "all", "tail", "reasoning+calls", "calls", "calls+anchor", "calls+anchor+decision", "reasoning+calls+decision"
]
LOSS_TOKENS: tuple[str, ...] = (
    "all",
    "tail",
    "reasoning+calls",
    "calls",
    "calls+anchor",
    "calls+anchor+decision",
    "reasoning+calls+decision",
)
ANCHORED_LOSS_TOKENS: tuple[str, ...] = ("calls+anchor", "calls+anchor+decision")


@dataclass(slots=True)
class ChainSegment:
    """One segment of a token chain.

    Args:
        kind: `"action"` for tokens the student sampled in one turn, `"context"` for everything else.
        token_ids: The exact token ids.
        logprobs: Sampling log-probabilities of `token_ids` (actions only; one per token).
        messages: For a context segment between two turns, the chat messages it rendered (tool results, user
            messages). Needed to re-render the segment with a teacher note. `None` for the first prompt and for
            template glue such as an end-of-turn token appended after a truncated reply.
    """

    kind: SegmentKind
    token_ids: list[int]
    logprobs: list[float] | None = None
    messages: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("action", "context"):
            raise ValueError(f"unknown segment kind {self.kind!r}")
        if self.kind == "action":
            if self.logprobs is None or len(self.logprobs) != len(self.token_ids):
                raise ValueError("an action segment needs one sampling log-probability per token")
        elif self.logprobs is not None:
            raise ValueError("a context segment carries no sampling log-probabilities")


@dataclass(slots=True)
class TokenChain:
    """The exact tokens of one multi-turn episode.

    Args:
        segments: Context and action segments in order. The first segment is the rendered first prompt.
        messages: The chat messages the first prompt was rendered from (system and first user message).
        tools: The tool schema passed to the chat template, or `None`.
        episode_id: Optional identity carried into statistics.
    """

    segments: list[ChainSegment]
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    episode_id: str | None = None

    def __post_init__(self) -> None:
        if not self.segments or self.segments[0].kind != "context":
            raise ValueError("a token chain starts with its rendered first prompt (a context segment)")
        if not any(m.get("role") == "user" for m in self.messages):
            raise ValueError("a token chain's first messages need a user message")

    @property
    def turns(self) -> int:
        return sum(segment.kind == "action" for segment in self.segments)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> TokenChain:
        """Build a chain from the JSON shape the CarbonTeq agent endpoint records.

        That shape is `{"segments": [{"kind", "ids", "logprobs"?, "messages"?}], "messages0": [...], "tools":
        [...], "id"|"episode_id": ...}`; extra keys are ignored.
        """
        segments = [
            ChainSegment(
                kind=segment["kind"],
                token_ids=list(segment["ids"]),
                logprobs=list(segment["logprobs"]) if segment["kind"] == "action" else None,
                messages=segment.get("messages") if segment["kind"] == "context" else None,
            )
            for segment in value["segments"]
        ]
        return cls(
            segments=segments,
            messages=list(value["messages0"]),
            tools=value.get("tools"),
            episode_id=value.get("episode_id") or value.get("id"),
        )


@dataclass(frozen=True, slots=True)
class DecisionPoint:
    """A token where only the act-or-not choice is distilled (one-sided Bernoulli KL on P(opener)).

    Args:
        turn: 1-based action turn.
        offset: Index of the token within that turn's action tokens.
        sign: `+1`: P(opener) may only rise; `-1`: it may only fall; `0`: two-sided.
        reason: Free-form label kept in statistics.
    """

    turn: int
    offset: int
    sign: int
    reason: str = "decision"

    def __post_init__(self) -> None:
        if self.turn < 1 or self.offset < 0 or self.sign not in (-1, 0, 1):
            raise ValueError(f"invalid decision point {self}")


@dataclass(slots=True)
class TeacherContext:
    """How the teacher's view of one episode differs from the student's, and which turns are trained.

    Args:
        first_message: Replaces the content of the first user message. `None` keeps the student's.
        notes: Turn -> text. A turn-1 note is appended to the first user message. A later turn's note is appended
            to the last tool (or user) message before that turn, or, with `note_role="user"`, added as its own user
            message after them.
        note_role: Where later-turn `notes` go.
        user_notes: Turn -> text, always added as its own user message (after any `notes` of the same turn).
        thinking: `"copy"`: the teacher reads the student's thinking. `"muted"`: every action's thinking is replaced
            by an empty thought, and thinking tokens have no teacher prediction (only post-thinking masks train).
        last_turn: Train only tokens of turns `<= last_turn` (plus `extra_turns`). `None` trains every turn.
        extra_turns: Turns after `last_turn` that are still trained, in their own loss term (see
            `MultiTurnSDPOConfig.extra_turn_weight`).
        stop_decision_turn: Of this turn, train only its decision token (the first token after the thinking block
            and its newlines).
        decision_points: Points for the optional decision term (`loss_tokens="calls+anchor+decision"`).
        weight: Scales this episode's whole loss (0 excludes it).
    """

    first_message: str | None = None
    notes: dict[int, str] = field(default_factory=dict)
    note_role: NoteRole = "tool"
    user_notes: dict[int, str] = field(default_factory=dict)
    thinking: TeacherThinking = "copy"
    last_turn: int | None = None
    extra_turns: tuple[int, ...] = ()
    stop_decision_turn: int | None = None
    decision_points: tuple[DecisionPoint, ...] = ()
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.note_role not in ("tool", "user"):
            raise ValueError(f"note_role must be 'tool' or 'user', got {self.note_role!r}")
        if self.thinking not in ("copy", "muted"):
            raise ValueError(f"thinking must be 'copy' or 'muted', got {self.thinking!r}")
        if any(turn < 1 for turn in (*self.notes, *self.user_notes)):
            raise ValueError("note turns are 1-based")
        if self.weight < 0:
            raise ValueError("episode weight must be non-negative")


@dataclass(slots=True)
class TokenSequence:
    """Trained tokens of one view: the full `ids` and, per trained target, the position that predicts it.

    `positions[i]` predicts `targets[i]`; a teacher position may be `None` (no teacher prediction: a muted thought).
    `old`, `turns` and `extra` are kept for the student view only. `source[i]` is the index of target `i` among all
    assistant tokens of the episode (before any selection).
    """

    ids: list[int]
    positions: list[int | None]
    targets: list[int]
    old: list[float] = field(default_factory=list)
    turns: list[int] = field(default_factory=list)
    extra: list[int] | None = None
    source: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.source:
            self.source = list(range(len(self.targets)))

    def pick(self, keep: list[int]) -> TokenSequence:
        return TokenSequence(
            ids=self.ids,
            positions=[self.positions[i] for i in keep],
            targets=[self.targets[i] for i in keep],
            old=[self.old[i] for i in keep] if self.old else [],
            turns=[self.turns[i] for i in keep] if self.turns else [],
            extra=[self.extra[i] for i in keep] if self.extra is not None else None,
            source=[self.source[i] for i in keep],
        )


@dataclass(slots=True)
class DecisionSequence:
    """Decision points resolved to student and teacher positions."""

    positions: list[int]
    teacher_positions: list[int]
    targets: list[int]
    old: list[float]
    signs: list[int]
    reasons: list[str]
    opener: int
    unmatched: int = 0


@dataclass(slots=True)
class AlignedEpisode:
    """One episode ready for the loss: aligned student and teacher sequences plus optional terms."""

    student: TokenSequence
    teacher: TokenSequence
    anchor: TokenSequence | None = None
    decision: DecisionSequence | None = None
    assistant_tokens: int = 0
    weight: float = 1.0
    episode_id: str | None = None

    @property
    def trained_tokens(self) -> int:
        return len(self.student.targets)
