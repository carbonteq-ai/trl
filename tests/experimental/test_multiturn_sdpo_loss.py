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

import math

import pytest
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from trl.experimental.sdpo.loss_utils import compute_topk_self_distillation_loss
from trl.experimental.sdpo.multiturn_loss import decision_term, ema_update, episode_loss
from trl.experimental.sdpo.multiturn_render import align_episode
from trl.experimental.sdpo.multiturn_types import DecisionPoint, DecisionSequence, TeacherContext

from ..testing_utils import require_peft
from .multiturn_sdpo_helpers import MODEL_ID, config, make_chain


def build_model(seed=0):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    base = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.float32)
    lora = LoraConfig(
        r=4, lora_alpha=8, target_modules="all-linear", exclude_modules=r".*visual.*", init_lora_weights=False
    )
    model = get_peft_model(base, lora)
    for name in ("sdpo_teacher", "sdpo_anchor"):
        model.add_adapter(name, lora)
    model.set_adapter("default")
    return model


def perturb(model, adapter, scale, seed):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if f".{adapter}." in name:
                parameter.add_(scale * torch.randn(parameter.shape, generator=generator))


def logits(model, adapter, ids, grad):
    model.set_adapter(adapter)
    with torch.set_grad_enabled(grad):
        out = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float()
    model.set_adapter("default")
    return out


def reference_loss(model, episode, cfg):
    """The same loss from full-model logits, without chunks, checkpoints or hidden-state indexing."""
    student, teacher = episode.student, episode.teacher
    s_all = logits(model, "default", student.ids, True)
    t_all = logits(model, cfg.teacher_adapter, teacher.ids, False).detach()
    s, t = s_all[student.positions], t_all[teacher.positions]
    per = compute_topk_self_distillation_loss(
        s,
        t,
        distillation_topk=cfg.distillation_topk,
        distillation_alpha=cfg.distillation_alpha,
        distillation_add_tail=True,
    )
    logp = s.log_softmax(-1).gather(-1, torch.tensor(student.targets)[:, None]).flatten()
    ratio = (logp.detach() - torch.tensor(student.old)).clamp(-20, 20).exp().clamp(max=cfg.importance_ratio_cap)
    weighted = per * ratio
    flags = student.extra or [0] * len(student.targets)
    base = [i for i, f in enumerate(flags) if not f]
    extra = [i for i, f in enumerate(flags) if f]
    loss = weighted[base].mean() if base else s.new_zeros(())
    if extra:
        loss = loss + cfg.extra_turn_weight * weighted[extra].mean()
    if episode.anchor is not None:
        a_all = logits(model, cfg.anchor_adapter, student.ids, False).detach()
        a_s, a_t = s_all[episode.anchor.positions], a_all[episode.anchor.positions]
        per = compute_topk_self_distillation_loss(
            a_s,
            a_t,
            distillation_topk=cfg.distillation_topk,
            distillation_alpha=cfg.distillation_alpha,
            distillation_add_tail=True,
        )
        logp = a_s.log_softmax(-1).gather(-1, torch.tensor(episode.anchor.targets)[:, None]).flatten()
        ratio = (logp.detach() - torch.tensor(episode.anchor.old)).clamp(-20, 20).exp().clamp(max=2.0)
        loss = loss + (per * ratio).mean()
    return episode.weight * loss


def grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID)


@require_peft
class TestEpisodeLoss:
    @pytest.fixture
    def model(self):
        model = build_model()
        perturb(model, "sdpo_teacher", 0.05, 1)
        return model

    @pytest.mark.parametrize(
        "loss_tokens,context",
        [
            ("all", TeacherContext(first_message="Privileged task.", notes={2: "note"})),
            ("tail", TeacherContext(notes={3: "note"}, thinking="muted", weight=0.5)),
            ("all", TeacherContext(last_turn=1, extra_turns=(3,))),
            ("calls+anchor", TeacherContext(notes={2: "note"}, note_role="user")),
        ],
    )
    def test_matches_reference(self, model, tokenizer, loss_tokens, context):
        cfg = config(loss_tokens=loss_tokens, loss_chunk_size=5, extra_turn_weight=0.25)
        if cfg.uses_anchor:
            perturb(model, "sdpo_anchor", 0.05, 2)
        episode = align_episode(tokenizer, make_chain(tokenizer), context, cfg)
        model.zero_grad(set_to_none=True)
        loss, ratios = episode_loss(model, episode, cfg)
        loss.backward()
        mine = grads(model)
        model.zero_grad(set_to_none=True)
        expected = reference_loss(model, episode, cfg)
        expected.backward()
        theirs = grads(model)
        assert len(ratios) == len(episode.student.targets)
        torch.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-5)
        assert mine.keys() == theirs.keys() and mine
        assert all(".default." in name for name in mine)
        for name in mine:
            torch.testing.assert_close(mine[name], theirs[name], atol=1e-6, rtol=1e-4)

    def test_chunk_size_does_not_change_loss(self, model, tokenizer):
        episode = align_episode(tokenizer, make_chain(tokenizer), TeacherContext(notes={2: "n"}), config())
        small, _ = episode_loss(model, episode, config(loss_chunk_size=3))
        large, _ = episode_loss(model, episode, config(loss_chunk_size=4096))
        torch.testing.assert_close(small, large, atol=1e-6, rtol=1e-6)

    def test_importance_ratio_is_capped(self, model, tokenizer):
        cfg = config(importance_ratio_cap=1.5)
        episode = align_episode(tokenizer, make_chain(tokenizer), TeacherContext(), cfg)
        episode.student.old = [-100.0] * len(episode.student.old)
        _, ratios = episode_loss(model, episode, cfg)
        assert ratios and all(r == pytest.approx(1.5) for r in ratios)

    def test_same_adapter_same_context_has_zero_loss(self, tokenizer):
        model = build_model()
        ema_update(model, 1.0, "default", "sdpo_teacher")
        episode = align_episode(tokenizer, make_chain(tokenizer), TeacherContext(), config())
        loss, _ = episode_loss(model, episode, config())
        assert abs(float(loss)) < 1e-6

    def test_decision_term_against_float_reference(self):
        generator = torch.Generator().manual_seed(20261027)
        linear = torch.nn.Linear(16, 50, bias=False)
        hs, ht = torch.randn(9, 16, generator=generator), torch.randn(9, 16, generator=generator)
        targets = torch.randint(0, 50, (9,), generator=generator).tolist()
        shifts = [0.0, 0.5, 2.0] * 3
        with torch.no_grad():
            current = linear(hs).log_softmax(-1).gather(-1, torch.tensor(targets)[:, None]).flatten().tolist()
            log_s, log_t = linear(hs).log_softmax(-1)[:, 7].tolist(), linear(ht).log_softmax(-1)[:, 7].tolist()
        signs = [0, 0, 0, 1, 1, 1, -1, -1, -1]
        decision = DecisionSequence(
            positions=list(range(9)),
            teacher_positions=list(range(9)),
            targets=targets,
            old=[c - s for c, s in zip(current, shifts, strict=True)],
            signs=signs,
            reasons=["r"] * 9,
            opener=7,
        )
        term, stats = decision_term(linear, hs, ht, decision, 2.0)

        def bernoulli_kl(lp, lq):
            p, q = math.exp(lp), math.exp(lq)
            return p * (lp - lq) + (1 - p) * (math.log(1 - p) - math.log(1 - q))

        def active(sign, ps, pt):
            return pt > ps if sign > 0 else pt < ps if sign < 0 else True

        reference = (
            sum(
                bernoulli_kl(ps, pt) * min(math.exp(sh), 2.0)
                for sg, ps, pt, sh in zip(signs, log_s, log_t, shifts, strict=True)
                if active(sg, ps, pt)
            )
            / 9
        )
        assert abs(float(term) - reference) < 1e-5
        assert stats["points"] == 9

    def test_decision_term_in_episode_loss(self, model, tokenizer):
        perturb(model, "sdpo_anchor", 0.05, 2)
        cfg = config(loss_tokens="calls+anchor+decision", decision_weight=0.5)
        context = TeacherContext(notes={2: "n"}, decision_points=(DecisionPoint(2, 0, 0),))
        episode = align_episode(tokenizer, make_chain(tokenizer), context, cfg)
        assert episode.decision is not None
        parts = {}
        loss, _ = episode_loss(model, episode, cfg, parts=parts)
        assert parts["decision_stats"]["points"] == 1
        expected = parts["distill"] + parts["anchor"] + 0.5 * parts["decision"]
        assert float(loss) == pytest.approx(expected, rel=1e-5)
        loss.backward()


@require_peft
class TestEMA:
    def _state(self, model, adapter):
        from peft import get_peft_model_state_dict

        return {k: v.clone() for k, v in get_peft_model_state_dict(model, adapter_name=adapter).items()}

    def test_rate_one_copies_and_zero_keeps(self):
        model = build_model()
        perturb(model, "sdpo_teacher", 0.1, 3)
        teacher = self._state(model, "sdpo_teacher")
        ema_update(model, 0.0)
        assert all(torch.equal(v, teacher[k]) for k, v in self._state(model, "sdpo_teacher").items())
        ema_update(model, 1.0)
        student = self._state(model, "default")
        assert all(torch.equal(v, student[k]) for k, v in self._state(model, "sdpo_teacher").items())
        assert model.active_adapter == "default"

    def test_rate_interpolates(self):
        model = build_model()
        perturb(model, "sdpo_teacher", 0.1, 3)
        teacher, student = self._state(model, "sdpo_teacher"), self._state(model, "default")
        ema_update(model, 0.25)
        for key, value in self._state(model, "sdpo_teacher").items():
            torch.testing.assert_close(value, teacher[key] + 0.25 * (student[key] - teacher[key]))
