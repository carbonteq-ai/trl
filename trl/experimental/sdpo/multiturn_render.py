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

"""Student and teacher sequence rendering and token selection for multi-turn self-distillation (CarbonTeq fork).

Ported from the CarbonTeq AutomationBench SDPO runner (`sdpo_ab_runner.py`: `student_sequence`, `teacher_sequence`,
the mask builders, `prepare_sequences`; `sdpo_online.py`: the truncation helpers). Behavior is kept token for token;
the task-specific parts (what the notes say, which turn is wrong) are inputs.
"""

from __future__ import annotations

import copy
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .multiturn_types import (
    ANCHORED_LOSS_TOKENS,
    LOSS_TOKENS,
    AlignedEpisode,
    DecisionSequence,
    TeacherContext,
    TokenChain,
    TokenSequence,
)


if TYPE_CHECKING:
    from .multiturn_config import MultiTurnSDPOConfig

_DUMMY = "§SDPO_MULTITURN_DUMMY§"
_PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


@dataclass(frozen=True, slots=True)
class SpecialTokens:
    """Single-token markers the masks need, resolved from the tokenizer."""

    think_close: int | None
    call_open: int | None
    call_close: int | None
    end_of_turn: int | None
    newlines: frozenset[int]

    @classmethod
    def resolve(cls, tokenizer, config: MultiTurnSDPOConfig) -> SpecialTokens:
        def single(text: str) -> int | None:
            token = tokenizer.convert_tokens_to_ids(text)
            if not isinstance(token, int) or token == tokenizer.unk_token_id:
                return None
            return token

        newlines = frozenset(
            tokenizer.encode("\n", add_special_tokens=False) + tokenizer.encode("\n\n", add_special_tokens=False)
        )
        return cls(
            think_close=single(config.think_close_token),
            call_open=single(config.tool_call_open_token),
            call_close=single(config.tool_call_close_token),
            end_of_turn=single(config.end_of_turn_token),
            newlines=newlines,
        )

    def require(self, *names: str) -> tuple[int, ...]:
        values = tuple(getattr(self, name) for name in names)
        if any(value is None for value in values):
            missing = [name for name, value in zip(names, values, strict=True) if value is None]
            raise ValueError(f"these marker tokens must be single tokens of the tokenizer: {missing}")
        return values  # type: ignore[return-value]


# ------------------------------------------------------------------ rendering


def _json_arguments(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI transports tool-call arguments as JSON strings; chat templates expect mappings."""
    messages = copy.deepcopy(list(messages))
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function", call)
            if isinstance(function.get("arguments"), str):
                function["arguments"] = json.loads(function["arguments"])
    return messages


def _template_kwargs(config: MultiTurnSDPOConfig) -> dict[str, Any]:
    kwargs = dict(config.chat_template_kwargs or {})
    if config.enable_thinking is not None:
        kwargs["enable_thinking"] = config.enable_thinking
    return kwargs


def render_first_prompt(tokenizer, messages, tools, config: MultiTurnSDPOConfig) -> list[int]:
    """The token ids of the first prompt (messages up to the generation prompt)."""
    encoded = tokenizer.apply_chat_template(
        _json_arguments(messages),
        tools=tools,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        **_template_kwargs(config),
    )
    ids = encoded["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    return list(ids[0] if ids and isinstance(ids[0], list) else ids)


def render_delta(tokenizer, new_messages, config: MultiTurnSDPOConfig) -> list[int]:
    """Tokens that follow an assistant turn's end-of-turn token: the new messages and the next generation prompt."""
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": _DUMMY},
    ] + _json_arguments(new_messages)
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **_template_kwargs(config)
    )
    anchor = _DUMMY + tokenizer.eos_token
    index = text.index(anchor) + len(anchor)
    return tokenizer.encode(text[index:], add_special_tokens=False)


def render_student(chain: TokenChain) -> TokenSequence:
    """The student's own episode: every action token is a target, predicted by the position before it."""
    ids: list[int] = []
    positions: list[int | None] = []
    targets: list[int] = []
    old: list[float] = []
    turns: list[int] = []
    turn = 0
    for segment in chain.segments:
        if segment.kind == "action":
            turn += 1
            for k, token in enumerate(segment.token_ids):
                positions.append(len(ids) + k - 1)
                targets.append(token)
                turns.append(turn)
            old += list(segment.logprobs or [])
        ids += segment.token_ids
    return TokenSequence(ids=ids, positions=positions, targets=targets, old=old, turns=turns)


def render_teacher(
    tokenizer, chain: TokenChain, context: TeacherContext, config: MultiTurnSDPOConfig
) -> TokenSequence:
    """The student's episode as the teacher reads it (see `TeacherContext`).

    Action tokens are copied unchanged, so `targets` equals the student's. In muted mode each action's thinking is
    replaced by an empty thought (the prompt's open thinking tag, a newline, then the student's own closing tag
    onward); those thinking targets keep their place with position `None`.
    """
    user_notes = context.user_notes
    first = copy.deepcopy(chain.messages)
    user_index = next(i for i, m in enumerate(first) if m["role"] == "user")
    changes_first = context.first_message is not None or 1 in context.notes or 1 in user_notes
    if changes_first:
        content = context.first_message if context.first_message is not None else first[user_index]["content"]
        if not isinstance(content, str):
            raise ValueError("teacher notes on turn 1 need a text first user message")
        if 1 in context.notes:
            content += "\n\n" + context.notes[1]
        if 1 in user_notes:
            content += "\n\n" + user_notes[1]
        first[user_index] = {"role": "user", "content": content}
        ids = render_first_prompt(tokenizer, first[: user_index + 1], chain.tools, config)
    else:
        ids = list(chain.segments[0].token_ids)
    muted = context.thinking == "muted"
    if muted:
        (think_close,) = SpecialTokens.resolve(tokenizer, config).require("think_close")
        blank = tokenizer.encode("\n", add_special_tokens=False)
    positions: list[int | None] = []
    targets: list[int] = []
    turn = 0
    for index, segment in enumerate(chain.segments):
        if index == 0:
            continue
        if segment.kind == "action":
            turn += 1
            action = segment.token_ids
            if muted:
                cut = action.index(think_close) if think_close in action else len(action)
                positions += [None] * cut
                targets += action[:cut]
                ids += blank
                action = action[cut:]
            for k, token in enumerate(action):
                positions.append(len(ids) + k - 1)
                targets.append(token)
            ids += action
        elif segment.messages is not None and ((turn + 1) in context.notes or (turn + 1) in user_notes):
            messages = copy.deepcopy(segment.messages)
            note = context.notes.get(turn + 1)
            if note is not None:
                if context.note_role == "user":
                    messages.append({"role": "user", "content": note})
                else:
                    target = max(i for i, m in enumerate(messages) if m["role"] in ("tool", "user"))
                    body = messages[target].get("content")
                    body = body if isinstance(body, str) else json.dumps(body)
                    messages[target]["content"] = body + "\n\n" + note
            if (turn + 1) in user_notes:
                messages.append({"role": "user", "content": user_notes[turn + 1]})
            ids += render_delta(tokenizer, messages, config)
        else:
            ids += segment.token_ids
    return TokenSequence(ids=ids, positions=positions, targets=targets)


# ------------------------------------------------------------------ token classes (indices into the targets)


def call_body_indices(student: TokenSequence, tokens: SpecialTokens) -> list[int]:
    """Tokens after a tool-call opener through its closer (the opener itself excluded)."""
    opener, closer = tokens.require("call_open", "call_close")
    keep, inside, turn = [], False, None
    for index, (token, t) in enumerate(zip(student.targets, student.turns, strict=True)):
        if t != turn:
            inside, turn = False, t
        if token == opener:
            inside = True
        elif inside:
            keep.append(index)
            inside = token != closer
    return keep


def reasoning_and_call_indices(student: TokenSequence, tokens: SpecialTokens) -> list[int]:
    """Thinking (through its closing tag) and tool calls (opener through closer); not visible text or newlines."""
    think_close, opener, closer = tokens.require("think_close", "call_open", "call_close")
    keep, turn, state = [], None, None
    for index, (token, t) in enumerate(zip(student.targets, student.turns, strict=True)):
        if t != turn:
            turn, state = t, "reasoning"
        if state == "reasoning":
            keep.append(index)
            if token == think_close:
                state = "await_decision"
            continue
        if state == "await_decision":
            if token in tokens.newlines:
                continue
            state = "call" if token == opener else "text"
        elif token == opener:
            state = "call"
        if state == "call":
            keep.append(index)
            if token == closer:
                state = "text"
    return keep


def reasoning_call_and_decision_indices(student: TokenSequence, tokens: SpecialTokens) -> list[int]:
    """`reasoning_and_call_indices` plus, in every turn, the decision token (first non-newline after thinking)."""
    think_close, opener, closer = tokens.require("think_close", "call_open", "call_close")
    keep, turn, state = [], None, None
    for index, (token, t) in enumerate(zip(student.targets, student.turns, strict=True)):
        if t != turn:
            turn, state = t, "reasoning"
        if state == "reasoning":
            keep.append(index)
            if token == think_close:
                state = "await_decision"
            continue
        if state == "await_decision":
            if token in tokens.newlines:
                continue
            keep.append(index)
            state = "call" if token == opener else "text"
            continue
        if token == opener:
            state = "call"
        if state == "call":
            keep.append(index)
            if token == closer:
                state = "text"
    return keep


def tail_indices(student: TokenSequence, tokens: SpecialTokens) -> list[int]:
    """Tokens after each turn's thinking block and the newlines after it (visible text, calls, end of turn)."""
    (think_close,) = tokens.require("think_close")
    keep, turn, state = [], None, None
    for index, (token, t) in enumerate(zip(student.targets, student.turns, strict=True)):
        if t != turn:
            turn, state = t, "reasoning"
        if state == "reasoning":
            if token == think_close:
                state = "gap"
            continue
        if state == "gap":
            if token in tokens.newlines:
                continue
            state = "tail"
        keep.append(index)
    return keep


def call_parameter_value_indices(
    tokenizer, student: TokenSequence, keys: frozenset[str], tokens: SpecialTokens
) -> set[int]:
    """Tokens inside the value of a named parameter of a tool call (Qwen XML `<parameter=name>` calls).

    A token counts when its text overlaps the value and holds no `<` or `>` (so the markup stays trained).
    """
    opener, closer = tokens.require("call_open", "call_close")
    targets, out = student.targets, set()

    def mark(region):
        pieces = [tokenizer.decode([targets[i]], skip_special_tokens=False) for i in region]
        starts, text = [], ""
        for piece in pieces:
            starts.append(len(text))
            text += piece
        for match in _PARAMETER.finditer(text):
            if match.group(1).strip() not in keys:
                continue
            a, b = match.span(2)
            for index, start, piece in zip(region, starts, pieces, strict=True):
                if start + len(piece) > a and start < b and "<" not in piece and ">" not in piece:
                    out.add(index)

    region, turn = None, None
    for index, (token, t) in enumerate(zip(targets, student.turns, strict=True)):
        if t != turn:
            if region:
                mark(region)
            region, turn = None, t
        if token == opener:
            if region:
                mark(region)
            region = [index]
            continue
        if region is not None:
            region.append(index)
            if token == closer:
                mark(region)
                region = None
    if region:
        mark(region)
    return out


# ------------------------------------------------------------------ turn selection


def truncate(student: TokenSequence, teacher: TokenSequence, last_turn: int | None, extra_turns=()):
    """Keep turns `<= last_turn`, plus `extra_turns` after it flagged in `student.extra` (1 = extra-turn token)."""
    if last_turn is None:
        return student, teacher
    extra = {t for t in extra_turns or () if t > last_turn}
    keep = [i for i, t in enumerate(student.turns) if t <= last_turn or t in extra]
    flags = [int(student.turns[i] > last_turn) for i in keep] if extra else None
    student, teacher = student.pick(keep), teacher.pick(keep)
    if flags is not None:
        student.extra = flags
    return student, teacher


def extra_turns_tail_and_pooling(student, teacher, tokens: SpecialTokens, tail_only: bool, pooled: bool):
    """Of extra-turn tokens keep only those after their turn's thinking close (`tail_only`); with `pooled`, merge
    them into the ordinary token mean (drop the flags)."""
    flags = student.extra
    if not flags or not any(flags):
        return student, teacher
    keep = list(range(len(student.targets)))
    if tail_only:
        (think_close,) = tokens.require("think_close")
        drop, seen_close = set(), {}
        for i, (flag, turn, token) in enumerate(zip(flags, student.turns, student.targets, strict=True)):
            if not flag:
                continue
            if not seen_close.get(turn):
                drop.add(i)
                seen_close[turn] = token == think_close
        keep = [i for i in keep if i not in drop]
    student, teacher = student.pick(keep), teacher.pick(keep)
    if pooled:
        student.extra = None
    return student, teacher


def stop_decision_only(student, teacher, tokens: SpecialTokens, final_turn: int):
    """Of `final_turn` keep only its decision token (first non-newline token after the thinking close)."""
    (think_close,) = tokens.require("think_close")
    final = [i for i, t in enumerate(student.turns) if t == final_turn]
    decision, after = None, False
    for i in final:
        token = student.targets[i]
        if after and token not in tokens.newlines:
            decision = i
            break
        if token == think_close:
            after = True
    drop = set(final) - ({decision} if decision is not None else set())
    keep = [i for i in range(len(student.targets)) if i not in drop]
    return student.pick(keep), teacher.pick(keep)


def marked_turns_only(student, teacher, last_turn: int | None, extra_turns):
    """Keep only `last_turn` and the extra turns."""
    wanted = set(extra_turns or ()) | ({last_turn} if last_turn is not None else set())
    keep = [i for i, t in enumerate(student.turns) if t in wanted]
    return student.pick(keep), teacher.pick(keep)


# ------------------------------------------------------------------ alignment


def _decision_sequence(student, teacher, context: TeacherContext, tokens: SpecialTokens) -> DecisionSequence | None:
    (opener,) = tokens.require("call_open")
    first_index: dict[int, int] = {}
    count: dict[int, int] = defaultdict(int)
    for index, turn in enumerate(student.turns):
        first_index.setdefault(turn, index)
        count[turn] += 1
    chosen: dict[int, tuple[int, str]] = {}
    unmatched = 0
    for point in context.decision_points:
        if point.turn not in first_index or point.offset >= count[point.turn]:
            unmatched += 1
            continue
        chosen.setdefault(first_index[point.turn] + point.offset, (point.sign, point.reason))
    if not chosen:
        return None
    order = sorted(chosen)
    teacher_positions = [teacher.positions[i] for i in order]
    if any(p is None for p in teacher_positions):
        raise ValueError("a decision point has no teacher position")
    return DecisionSequence(
        positions=[student.positions[i] for i in order],  # type: ignore[misc]
        teacher_positions=teacher_positions,  # type: ignore[arg-type]
        targets=[student.targets[i] for i in order],
        old=[student.old[i] for i in order],
        signs=[chosen[i][0] for i in order],
        reasons=[chosen[i][1] for i in order],
        opener=opener,
        unmatched=unmatched,
    )


def prepare_sequences(tokenizer, chain: TokenChain, context: TeacherContext, loss_tokens: str, config, tokens=None):
    """Render both views and select the `loss_tokens` class. Returns an `AlignedEpisode` or an exclusion reason."""
    if loss_tokens not in LOSS_TOKENS:
        raise ValueError(f"loss_tokens must be one of {LOSS_TOKENS}, got {loss_tokens!r}")
    tokens = tokens or SpecialTokens.resolve(tokenizer, config)
    student = render_student(chain)
    if not student.targets:
        return "no_assistant_tokens"
    teacher = render_teacher(tokenizer, chain, context, config)
    if teacher.targets != student.targets:
        raise ValueError("the teacher view changed the student's sampled target ids")
    assistant_tokens = len(student.targets)
    anchor = None
    if loss_tokens in ANCHORED_LOSS_TOKENS:
        calls = set(call_body_indices(student, tokens))
        keep = [i for i in range(len(student.targets)) if i not in calls]
        anchor = student.pick(keep) if keep else None
    if context.thinking == "muted" and loss_tokens != "tail":
        raise ValueError("the muted teacher has no thinking to compare: use loss_tokens='tail'")
    decision = None
    if loss_tokens == "calls+anchor+decision":
        decision = _decision_sequence(student, teacher, context, tokens)
    if loss_tokens == "tail":
        keep = tail_indices(student, tokens)
        if not keep:
            return "no_tail_tokens"
        student, teacher = student.pick(keep), teacher.pick(keep)
        if any(p is None for p in teacher.positions):
            raise ValueError("a tail token has no teacher position")
    elif loss_tokens == "reasoning+calls":
        keep = reasoning_and_call_indices(student, tokens)
        if not keep:
            return "no_reasoning_or_call_tokens"
        student, teacher = student.pick(keep), teacher.pick(keep)
    elif loss_tokens == "reasoning+calls+decision":
        keep = reasoning_call_and_decision_indices(student, tokens)
        student, teacher = student.pick(keep), teacher.pick(keep)
    elif loss_tokens in ("calls", *ANCHORED_LOSS_TOKENS):
        keep = call_body_indices(student, tokens)
        if not keep:
            if decision is None:
                return "no_call_tokens"
            keep = []
        student, teacher = student.pick(keep), teacher.pick(keep)
    return AlignedEpisode(
        student=student,
        teacher=teacher,
        anchor=anchor,
        decision=decision,
        assistant_tokens=assistant_tokens,
        weight=context.weight,
        episode_id=chain.episode_id,
    )


def align_episode(tokenizer, chain: TokenChain, context: TeacherContext, config, tokens=None):
    """The full selection of one episode for the loss, in the reference runner's order:

    token class (`config.loss_tokens`), untrained call-parameter values, truncation at `context.last_turn` with
    extra turns, the stop-decision turn, and `config.train_marked_turns_only`. Returns an `AlignedEpisode` or a
    string naming why the episode has nothing to train.
    """
    tokens = tokens or SpecialTokens.resolve(tokenizer, config)
    episode = prepare_sequences(tokenizer, chain, context, config.loss_tokens, config, tokens)
    if isinstance(episode, str):
        return episode
    student, teacher = episode.student, episode.teacher
    if config.untrained_call_parameters:
        # Found on all assistant tokens: a mask that drops the call opener (`calls`) must still find the values.
        keys = frozenset(config.untrained_call_parameters)
        drop = call_parameter_value_indices(tokenizer, render_student(chain), keys, tokens)
        if drop:
            keep = [i for i, source in enumerate(student.source) if source not in drop]
            student, teacher = student.pick(keep), teacher.pick(keep)
    student, teacher = truncate(student, teacher, context.last_turn, context.extra_turns)
    if student.extra is not None and (config.extra_turn_tokens == "tail" or config.extra_turns_pooled):
        student, teacher = extra_turns_tail_and_pooling(
            student, teacher, tokens, config.extra_turn_tokens == "tail", config.extra_turns_pooled
        )
    if context.stop_decision_turn is not None and student.turns:
        student, teacher = stop_decision_only(student, teacher, tokens, context.stop_decision_turn)
    if config.train_marked_turns_only:
        student, teacher = marked_turns_only(student, teacher, context.last_turn, context.extra_turns)
    if not student.targets:
        return "nothing_to_train"
    episode.student, episode.teacher = student, teacher
    return episode
