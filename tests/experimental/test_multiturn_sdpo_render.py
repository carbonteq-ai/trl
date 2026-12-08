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

import pytest
from transformers import AutoTokenizer

from trl.experimental.sdpo.multiturn_render import (
    SpecialTokens,
    align_episode,
    render_student,
    render_teacher,
)
from trl.experimental.sdpo.multiturn_types import ChainSegment, DecisionPoint, TeacherContext, TokenChain

from .multiturn_sdpo_helpers import MODEL_ID, config, make_chain


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID)


@pytest.fixture
def chain(tokenizer):
    return make_chain(tokenizer)


def _decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False)


def _assert_aligned(sequence):
    """Every target sits right after the position that predicts it."""
    for position, target in zip(sequence.positions, sequence.targets, strict=True):
        if position is not None:
            assert sequence.ids[position + 1] == target


class TestRendering:
    def test_identity_context_reproduces_student(self, tokenizer, chain):
        student = render_student(chain)
        teacher = render_teacher(tokenizer, chain, TeacherContext(), config())
        assert teacher.ids == student.ids
        assert teacher.positions == student.positions
        assert teacher.targets == student.targets
        assert student.turns[0] == 1 and student.turns[-1] == 3
        assert len(student.old) == len(student.targets)
        _assert_aligned(student)

    def test_first_message_rerender_matches_student_prompt(self, tokenizer, chain):
        user = chain.messages[1]["content"]
        teacher = render_teacher(tokenizer, chain, TeacherContext(first_message=user), config())
        assert teacher.ids == render_student(chain).ids

    def test_turn_two_note_changes_only_the_context_before_turn_two(self, tokenizer, chain):
        student = render_student(chain)
        teacher = render_teacher(tokenizer, chain, TeacherContext(notes={2: "NOTE-TWO"}), config())
        assert teacher.targets == student.targets
        _assert_aligned(teacher)
        first_turn_two = student.turns.index(2)
        shift = len(teacher.ids) - len(student.ids)
        assert shift > 0
        # turn 1 is untouched, turn 2 onward is shifted by the note length
        assert teacher.positions[:first_turn_two] == student.positions[:first_turn_two]
        assert all(
            t - s == shift
            for s, t in zip(student.positions[first_turn_two:], teacher.positions[first_turn_two:], strict=True)
        )
        text = _decode(tokenizer, teacher.ids)
        assert "result of turn 1\n\nNOTE-TWO" in text

    def test_note_role_user_adds_a_user_message(self, tokenizer, chain):
        teacher = render_teacher(
            tokenizer, chain, TeacherContext(notes={2: "NOTE-TWO"}, note_role="user", user_notes={3: "R3"}), config()
        )
        text = _decode(tokenizer, teacher.ids)
        assert "<|im_start|>user\nNOTE-TWO<|im_end|>" in text
        assert "<|im_start|>user\nR3<|im_end|>" in text
        _assert_aligned(teacher)

    def test_first_message_and_turn_one_note(self, tokenizer, chain):
        teacher = render_teacher(
            tokenizer,
            chain,
            TeacherContext(first_message="PRIVILEGED", notes={1: "N1"}, user_notes={1: "U1"}),
            config(),
        )
        text = _decode(tokenizer, teacher.ids)
        assert "PRIVILEGED\n\nN1\n\nU1<|im_end|>" in text
        assert "Send alice a greeting." not in text
        _assert_aligned(teacher)

    def test_muted_thinking(self, tokenizer, chain):
        tokens = SpecialTokens.resolve(tokenizer, config())
        student = render_student(chain)
        teacher = render_teacher(tokenizer, chain, TeacherContext(thinking="muted"), config())
        assert teacher.targets == student.targets
        assert "I should look up" not in _decode(tokenizer, teacher.ids)
        for turn in (1, 2, 3):
            indices = [i for i, t in enumerate(student.turns) if t == turn]
            close = next(i for i in indices if student.targets[i] == tokens.think_close)
            assert all(teacher.positions[i] is None for i in indices if i < close)
            assert all(teacher.positions[i] is not None for i in indices if i >= close)
        _assert_aligned(teacher)

    def test_from_dict(self, tokenizer, chain):
        value = {
            "id": "abc",
            "messages0": chain.messages,
            "tools": chain.tools,
            "segments": [
                {"kind": s.kind, "ids": s.token_ids, "logprobs": s.logprobs, "messages": s.messages, "raw": "x"}
                for s in chain.segments
            ],
        }
        rebuilt = TokenChain.from_dict(value)
        assert rebuilt.episode_id == "abc"
        assert render_student(rebuilt).ids == render_student(chain).ids

    def test_invalid_segments(self):
        with pytest.raises(ValueError):
            ChainSegment("action", [1, 2], [0.0])
        with pytest.raises(ValueError):
            ChainSegment("context", [1], [0.0])
        with pytest.raises(ValueError):
            TokenChain([ChainSegment("action", [1], [0.0])], [{"role": "user", "content": "u"}])


class TestMasks:
    def _texts(self, tokenizer, episode):
        by_turn = {}
        for token, turn in zip(episode.student.targets, episode.student.turns, strict=True):
            by_turn.setdefault(turn, []).append(token)
        return {turn: _decode(tokenizer, ids) for turn, ids in by_turn.items()}

    def test_all(self, tokenizer, chain):
        episode = align_episode(tokenizer, chain, TeacherContext(), config(loss_tokens="all"))
        assert episode.trained_tokens == episode.assistant_tokens == len(render_student(chain).targets)

    def test_tail(self, tokenizer, chain):
        episode = align_episode(tokenizer, chain, TeacherContext(thinking="muted"), config(loss_tokens="tail"))
        texts = self._texts(tokenizer, episode)
        assert texts[1].startswith("<tool_call>") and texts[1].endswith("</tool_call><|im_end|>")
        assert texts[2] == "All done, the message was sent.<|im_end|>"
        assert all(p is not None for p in episode.teacher.positions)

    def test_calls(self, tokenizer, chain):
        episode = align_episode(tokenizer, chain, TeacherContext(), config(loss_tokens="calls"))
        texts = self._texts(tokenizer, episode)
        assert set(texts) == {1, 3}
        assert texts[1].startswith("\n<function=send>") and texts[1].endswith("</tool_call>")

    def test_reasoning_and_calls(self, tokenizer, chain):
        episode = align_episode(tokenizer, chain, TeacherContext(), config(loss_tokens="reasoning+calls"))
        texts = self._texts(tokenizer, episode)
        assert texts[1].startswith("I should look up") and texts[1].endswith("</tool_call>")
        assert "<|im_end|>" not in texts[1]
        assert texts[2] == "The tool answered, so I reply now.\n</think>"

    def test_reasoning_calls_and_decision(self, tokenizer, chain):
        episode = align_episode(tokenizer, chain, TeacherContext(), config(loss_tokens="reasoning+calls+decision"))
        texts = self._texts(tokenizer, episode)
        assert texts[2] == "The tool answered, so I reply now.\n</think>All"

    def test_calls_with_anchor_and_decision(self, tokenizer, chain):
        context = TeacherContext(decision_points=(DecisionPoint(2, 0, 1, "final_start"), DecisionPoint(9, 0, 1)))
        episode = align_episode(tokenizer, chain, context, config(loss_tokens="calls+anchor+decision"))
        student = render_student(chain)
        assert episode.anchor is not None
        assert len(episode.anchor.targets) + episode.trained_tokens == len(student.targets)
        assert episode.decision.unmatched == 1
        assert episode.decision.positions == [student.positions[student.turns.index(2)]]
        assert episode.decision.positions[0] in episode.anchor.positions

    def test_untrained_call_parameters(self, tokenizer, chain):
        episode = align_episode(
            tokenizer, chain, TeacherContext(), config(loss_tokens="calls", untrained_call_parameters=("body",))
        )
        text = _decode(tokenizer, episode.student.targets)
        assert "hello" not in text and "friend" not in text and "second note" not in text
        assert "alice" in text and "<parameter=body>" in text

    def test_muted_needs_tail(self, tokenizer, chain):
        with pytest.raises(ValueError, match="muted"):
            align_episode(tokenizer, chain, TeacherContext(thinking="muted"), config(loss_tokens="all"))


class TestTurnSelection:
    def test_truncation(self, tokenizer, chain):
        episode = align_episode(tokenizer, chain, TeacherContext(last_turn=1), config())
        assert set(episode.student.turns) == {1}
        assert episode.student.extra is None

    def test_extra_turns_are_flagged(self, tokenizer, chain):
        episode = align_episode(tokenizer, chain, TeacherContext(last_turn=1, extra_turns=(3,)), config())
        assert set(episode.student.turns) == {1, 3}
        assert episode.student.extra == [int(t == 3) for t in episode.student.turns]

    def test_extra_turn_tail_pooled(self, tokenizer, chain):
        cfg = config(extra_turn_tokens="tail", extra_turns_pooled=True)
        episode = align_episode(tokenizer, chain, TeacherContext(last_turn=1, extra_turns=(3,)), cfg)
        assert episode.student.extra is None
        third = [tok for tok, t in zip(episode.student.targets, episode.student.turns, strict=True) if t == 3]
        assert _decode(tokenizer, third).startswith("\n\n<tool_call>")

    def test_stop_decision_turn(self, tokenizer, chain):
        episode = align_episode(tokenizer, chain, TeacherContext(stop_decision_turn=2), config())
        second = [tok for tok, t in zip(episode.student.targets, episode.student.turns, strict=True) if t == 2]
        assert _decode(tokenizer, second) == "All"

    def test_marked_turns_only(self, tokenizer, chain):
        cfg = config(train_marked_turns_only=True)
        episode = align_episode(tokenizer, chain, TeacherContext(last_turn=2, extra_turns=(3,)), cfg)
        assert set(episode.student.turns) == {2, 3}

    def test_nothing_to_train(self, tokenizer, chain):
        cfg = config(train_marked_turns_only=True)
        assert align_episode(tokenizer, chain, TeacherContext(), cfg) == "nothing_to_train"
        assert (
            align_episode(
                tokenizer,
                make_chain(tokenizer, replies=["Just text.<|im_end|>"]),
                TeacherContext(),
                config(loss_tokens="calls"),
            )
            == "no_call_tokens"
        )
