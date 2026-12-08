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

import asyncio
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

from trl.experimental.sdpo import MultiTurnSDPOTrainer, TeacherContext
from trl.experimental.sdpo.multiturn_trainer import save_adapter
from trl.generation.lora_hot_swap import LoRAHotSwap, LoRARolloutEngine

from ..testing_utils import require_peft
from .multiturn_sdpo_helpers import MODEL_ID, REPLIES, config, make_chain
from .test_multiturn_sdpo_loss import build_model


def episodes(tokenizer, round_number):
    out = []
    for k in range(3):
        replies = REPLIES[: 2 + (k + round_number) % 2]
        chain = make_chain(tokenizer, replies=replies, seed=10 * round_number + k, episode_id=f"r{round_number}-{k}")
        out.append((chain, TeacherContext(first_message="Privileged.", notes={2: f"note {k}"})))
    out.append((make_chain(tokenizer, replies=["No tool.<|im_end|>"], episode_id="empty"), TeacherContext(weight=0)))
    return out


def adapter_state(model, adapter):
    from peft import get_peft_model_state_dict

    return {k: v.detach().clone() for k, v in get_peft_model_state_dict(model, adapter_name=adapter).items()}


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID)


@require_peft
class TestMultiTurnSDPOTrainer:
    def test_round_trains_student_and_moves_teacher(self, tokenizer):
        model = build_model()
        trainer = MultiTurnSDPOTrainer(
            model, tokenizer, config(episodes_per_step=2, teacher_update_rate=0.5, learning_rate=1e-3)
        )
        start = adapter_state(model, "default")
        assert all(torch.equal(v, start[k]) for k, v in adapter_state(model, "sdpo_teacher").items())
        logged = []
        result = trainer.train_round(episodes(tokenizer, 1), log=logged.append)
        assert len(result.steps) == 2 and result.admitted == 3
        assert result.summary()["excluded"] == {"zero_weight": 1}
        assert [row["global_step"] for row in result.steps] == [1, 2]
        assert len(logged) == 2 and logged[0]["stage"] == "sdpo_step"
        student, teacher = adapter_state(model, "default"), adapter_state(model, "sdpo_teacher")
        assert any(not torch.equal(student[k], start[k]) for k in student)
        assert any(not torch.equal(teacher[k], start[k]) for k in teacher)
        assert any(not torch.equal(teacher[k], student[k]) for k in teacher)
        assert all(not p.requires_grad for n, p in model.named_parameters() if ".sdpo_teacher." in n)

    def test_frozen_adapter_teacher(self, tokenizer, tmp_path):
        model = build_model()
        teacher_dir = save_adapter(model, "sdpo_anchor", tmp_path / "teacher")
        trainer = MultiTurnSDPOTrainer(model, tokenizer, config(teacher_update_rate=0.0), teacher_adapter=teacher_dir)
        teacher = adapter_state(model, "sdpo_teacher")
        trainer.train_round(episodes(tokenizer, 1))
        assert all(torch.equal(v, teacher[k]) for k, v in adapter_state(model, "sdpo_teacher").items())

    def test_checkpoint_resume_is_exact(self, tokenizer, tmp_path):
        cfg = config(episodes_per_step=2, teacher_update_rate=0.1, learning_rate=1e-3, loss_tokens="calls+anchor")
        reference = MultiTurnSDPOTrainer(build_model(), tokenizer, cfg)
        reference.train_round(episodes(tokenizer, 1))
        second = reference.train_round(episodes(tokenizer, 2))

        first = MultiTurnSDPOTrainer(build_model(), tokenizer, cfg)
        first.train_round(episodes(tokenizer, 1))
        checkpoint = first.save_checkpoint(tmp_path / "round-1")
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        assert state["round"] == 1 and state["global_step"] == 2
        assert (checkpoint / "student" / "adapter_model.safetensors").exists()
        assert (checkpoint / "anchor" / "adapter_config.json").exists()

        resumed = MultiTurnSDPOTrainer.from_checkpoint(checkpoint, build_model(seed=123), tokenizer)
        assert resumed.config.loss_tokens == "calls+anchor"
        again = resumed.train_round(episodes(tokenizer, 2))
        assert [s["loss"] for s in again.steps] == [s["loss"] for s in second.steps]
        for adapter in ("default", "sdpo_teacher", "sdpo_anchor"):
            expected, actual = adapter_state(reference.model, adapter), adapter_state(resumed.model, adapter)
            assert all(torch.equal(actual[k], expected[k]) for k in expected), adapter

    def test_save_student_and_hot_swap(self, tokenizer, tmp_path, monkeypatch):
        trainer = MultiTurnSDPOTrainer(build_model(), tokenizer, config())
        directory = trainer.save_student(tmp_path / "v1")
        assert (directory / "adapter_model.safetensors").exists()
        assert trainer.release_training_memory() >= 0.0

        class Engine:
            def __init__(self):
                self.calls = []

            async def add_lora(self, request):
                self.calls.append(("add", request.lora_int_id))
                return True

            async def remove_lora(self, lora_id):
                self.calls.append(("remove", lora_id))
                return True

            async def reset_prefix_cache(self):
                self.calls.append(("reset",))
                return True

        module = ModuleType("vllm.lora.request")
        module.LoRARequest = lambda name, lora_int_id, path: SimpleNamespace(
            lora_name=name, lora_int_id=lora_int_id, lora_path=path
        )
        monkeypatch.setitem(sys.modules, "vllm.lora.request", module)
        engine = Engine()
        swap = LoRAHotSwap(engine)
        for _ in range(2):
            swap.stage(directory)
            asyncio.run(swap())
        assert engine.calls == [("add", 2), ("reset",), ("remove", 2), ("add", 3), ("reset",)]
        assert swap.version == 2 and len(swap.history) == 2

    def test_rejects_missing_student_adapter(self, tokenizer):
        with pytest.raises(ValueError, match="student adapter"):
            MultiTurnSDPOTrainer(build_model(), tokenizer, config(student_adapter="missing"))

    def test_hot_swap_requires_a_staged_adapter(self, tmp_path):
        swap = LoRAHotSwap(SimpleNamespace())
        with pytest.raises(FileNotFoundError):
            swap.stage(tmp_path)


def _fake_vllm(monkeypatch):
    lora = ModuleType("vllm.lora.request")
    lora.LoRARequest = lambda name, lora_int_id, path: SimpleNamespace(
        lora_name=name, lora_int_id=lora_int_id, lora_path=path
    )
    vllm = ModuleType("vllm")
    vllm.SamplingParams = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", lora)


class FakeAsyncLLM:
    def __init__(self):
        self.calls, self.requests = [], []

    async def add_lora(self, request):
        self.calls.append(("add", request.lora_int_id))
        return True

    async def remove_lora(self, lora_id):
        self.calls.append(("remove", lora_id))
        return True

    async def reset_prefix_cache(self):
        self.calls.append(("reset",))
        return True

    async def sleep(self, level=1):
        self.calls.append(("sleep", level))

    async def wake_up(self, tags=None):
        self.calls.append(("wake", tuple(tags or ())))

    async def abort(self, request_id):
        self.calls.append(("abort", request_id))

    def shutdown(self):
        self.calls.append(("shutdown",))

    async def generate(self, prompt, sampling_params, request_id, lora_request=None):
        self.requests.append((prompt["prompt_token_ids"], sampling_params, lora_request))
        ids = [t + 100 for t in prompt["prompt_token_ids"]][:2]
        logprobs = [{token: SimpleNamespace(logprob=-0.5)} for token in ids]
        yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=ids, logprobs=logprobs)])


def test_lora_rollout_engine_round_trip(tmp_path, monkeypatch):
    _fake_vllm(monkeypatch)
    adapter = tmp_path / "v0"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"x")
    fake = FakeAsyncLLM()
    engine = LoRARolloutEngine({"model": "m"}, name_prefix="sd", engine=fake)
    try:
        assert engine.engine_kwargs["enable_lora"] and engine.engine_kwargs["enable_sleep_mode"]
        assert engine.load_adapter(adapter) == "sd-v1"
        results = engine.generate([[1, 2, 3], [4]], {"temperature": 1.0, "max_tokens": 2})
        assert results == [([101, 102], [-0.5, -0.5]), ([104], [-0.5])]
        prompt, params, lora = fake.requests[0]
        assert prompt == [1, 2, 3] and params.logprobs == 0 and params.n == 1 and lora.lora_int_id == 2
        engine.suspend()
        assert engine.load_adapter(adapter) == "sd-v2"
        assert engine.version == 2 and len(engine.history) == 2
    finally:
        engine.close()
    assert fake.calls[:2] == [("add", 2), ("reset",)]
    assert ("sleep", 1) in fake.calls and ("wake", ("weights",)) in fake.calls and fake.calls[-1] == ("shutdown",)


@require_peft
def test_keep_existing_adapters(tokenizer):
    model = build_model()
    teacher = adapter_state(model, "sdpo_teacher")
    MultiTurnSDPOTrainer(model, tokenizer, config(), existing_adapters="keep")
    assert all(torch.equal(v, teacher[k]) for k, v in adapter_state(model, "sdpo_teacher").items())
    MultiTurnSDPOTrainer(model, tokenizer, config())
    student = adapter_state(model, "default")
    assert all(torch.equal(v, student[k]) for k, v in adapter_state(model, "sdpo_teacher").items())
