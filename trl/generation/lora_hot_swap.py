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
cache (cached KV of the old policy must not be reused). vLLM is imported lazily.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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
