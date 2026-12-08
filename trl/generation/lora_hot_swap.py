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

"""Load a saved LoRA adapter into an in-process vLLM `AsyncLLM` between rounds (CarbonTeq fork).

`LoRAHotSwap` is a policy synchronizer for `AsyncVllmSession`: stage an adapter directory, then let the session
call it while generation is fenced. It removes the previous adapter, adds the new one, and resets the prefix
cache (cached KV of the old policy must not be reused). `LoRARolloutEngine` owns a colocated `AsyncLLM` on its own
event-loop thread for synchronous round-based trainers: load an adapter, generate token ids with their sampled
log-probabilities, then sleep while the trainer holds the GPU. vLLM is imported lazily.
"""

from __future__ import annotations

import asyncio
import hashlib
import threading
import uuid
from collections.abc import Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar


_T = TypeVar("_T")


@dataclass
class LoRAHotSwap:
    """Swap the engine's policy adapter to the staged directory.

    Args:
        engine: A vLLM `AsyncLLM` (needs `add_lora`, `remove_lora`, `reset_prefix_cache`).
        name_prefix: Prefix of the `LoRARequest` names.
    """

    engine: Any
    name_prefix: str = "policy"
    lora_request: Any | None = None
    version: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    _staged: Path | None = None

    def stage(self, adapter_dir: str | Path) -> str:
        """Stage `adapter_dir` (a PEFT directory) and return the version string to synchronize."""
        directory = Path(adapter_dir)
        if not (directory / "adapter_model.safetensors").exists():
            raise FileNotFoundError(f"{directory} has no adapter_model.safetensors")
        self._staged = directory
        return f"{self.name_prefix}-v{self.version + 1}"

    async def __call__(self, version: str | None = None) -> None:
        from vllm.lora.request import LoRARequest

        if self._staged is None:
            raise RuntimeError("stage an adapter directory before synchronizing")
        number = self.version + 1
        if self.lora_request is not None and not await self.engine.remove_lora(self.lora_request.lora_int_id):
            raise RuntimeError("the engine did not remove the previous policy adapter")
        request = LoRARequest(f"{self.name_prefix}-v{number}", number + 1, str(self._staged))
        if not await self.engine.add_lora(request):
            raise RuntimeError("the engine did not acknowledge the policy adapter")
        if not await self.engine.reset_prefix_cache():
            raise RuntimeError("the engine did not acknowledge prefix-cache invalidation")
        digest = hashlib.sha256((self._staged / "adapter_model.safetensors").read_bytes()).hexdigest()
        self.lora_request, self.version = request, number
        self.history.append({"policy_version": number, "weights_sha256": digest, "path": str(self._staged)})
        self._staged = None


async def load_adapter(session, swap: LoRAHotSwap, adapter_dir: str | Path) -> str:
    """Stage `adapter_dir`, synchronize `session` (an `AsyncVllmSession` built with `swap` as its synchronizer)
    and open admission for the new version. Returns the version string."""
    version = swap.stage(adapter_dir)
    await session.synchronize_policy(version)
    await session.open_policy(version)
    return version


class _EngineLoop:
    """One owned thread running the event loop the `AsyncLLM` belongs to."""

    def __init__(self, name: str) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, name=name, daemon=True)
        self._thread.start()

    def run(self, coroutine: Coroutine[Any, Any, _T]) -> _T:
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result()

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=30)


class LoRARolloutEngine:
    """A colocated vLLM `AsyncLLM` serving one hot-swapped LoRA policy, driven from synchronous code.

    Requests are continuously batched; `generate` blocks the caller (run it in a worker thread from async code).
    Between rounds call `suspend` (drain, then sleep level 1) before training and `load_adapter` after.

    Args:
        engine_kwargs: `vllm.AsyncEngineArgs` keyword arguments. `enable_lora=True` and `enable_sleep_mode=True` are
            forced.
        name_prefix: Prefix of the adapter request names.
        engine: An already constructed engine (tests); `engine_kwargs` is then ignored.
    """

    def __init__(self, engine_kwargs: Mapping[str, Any], name_prefix: str = "policy", engine: Any = None) -> None:
        from .async_vllm_session import AsyncGenerationRequest, AsyncVllmSession

        self._request_type = AsyncGenerationRequest
        self._loop = _EngineLoop(f"{name_prefix}-vllm")
        self.engine_kwargs = {**dict(engine_kwargs), "enable_lora": True, "enable_sleep_mode": True}

        async def start() -> tuple[Any, LoRAHotSwap, AsyncVllmSession]:
            instance = engine
            if instance is None:
                from vllm import AsyncEngineArgs
                from vllm.v1.engine.async_llm import AsyncLLM

                instance = AsyncLLM.from_engine_args(AsyncEngineArgs(**self.engine_kwargs))
            swap = LoRAHotSwap(instance, name_prefix=name_prefix)
            return instance, swap, AsyncVllmSession(instance, swap, sleep_level=1)

        try:
            self.engine, self.swap, self.session = self._loop.run(start())
        except BaseException:
            self._loop.close()
            raise

    @property
    def version(self) -> int:
        return self.swap.version

    @property
    def history(self) -> list[dict[str, Any]]:
        return list(self.swap.history)

    def load_adapter(self, adapter_dir: str | Path) -> str:
        """Wake, load `adapter_dir`, reset the prefix cache and open admission; returns the policy version."""

        async def load() -> str:
            version = self.swap.stage(adapter_dir)
            await self.session.synchronize_policy(version)
            await self.session.open_policy(version)
            return version

        return self._loop.run(load())

    def suspend(self) -> None:
        """Drain admitted requests and sleep (level 1) so the trainer can use the GPU."""
        self._loop.run(self.session.suspend_for_update())

    def generate(
        self, prompts: Sequence[Sequence[int]], sampling: Mapping[str, Any]
    ) -> list[tuple[list[int], list[float]]]:
        """Sample one completion per prompt with the loaded adapter; returns token ids and sampled log-probs.

        `sampling` holds `vllm.SamplingParams` keyword arguments; `logprobs=0` is forced so the sampled token's
        log-probability is returned.
        """
        from vllm import SamplingParams

        params = SamplingParams(**{**dict(sampling), "n": 1, "logprobs": 0})

        async def one(prompt: Sequence[int]) -> tuple[list[int], list[float]]:
            output = await self.session.generate(
                self._request_type(
                    request_id=f"{self.swap.name_prefix}-{uuid.uuid4().hex}",
                    prompt_token_ids=tuple(prompt),
                    sampling_params=params,
                    lora_request=self.swap.lora_request,
                )
            )
            completion = output.outputs[0]
            ids = list(completion.token_ids)
            logprobs = [float(step[token].logprob) for step, token in zip(completion.logprobs or [], ids, strict=True)]
            if len(logprobs) != len(ids):
                raise RuntimeError("vLLM returned fewer sampled log-probabilities than tokens")
            return ids, logprobs

        async def batch() -> list[tuple[list[int], list[float]]]:
            return list(await asyncio.gather(*(one(prompt) for prompt in prompts)))

        return self._loop.run(batch())

    def close(self) -> None:
        try:
            self._loop.run(self.session.aclose())
        finally:
            self._loop.close()
