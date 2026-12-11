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

"""CarbonTeq fork: colocated asynchronous and native-LoRA vLLM generation.

Upstream `VLLMGeneration` generates a colocated batch with one blocking `LLM.generate` call and synchronizes PEFT
policies by merging adapters into the base weights. Multi-turn agent rollouts then wait for the slowest sequence of
every turn. `CarbonTeqVLLMGeneration` keeps upstream's code paths and overrides only its colocated-engine hooks to add:

- `request_mode="async"`: an in-process vLLM `AsyncLLM`, built lazily on the caller's serving loop by
  `create_async_session()` and owned by `AsyncVllmSession` (continuous batching of per-turn requests within one
  fixed-policy collection; the trainer still decides when collection and optimization run);
- `weight_sync_mode="lora"`: native vLLM LoRA reload (`add_lora`/`remove_lora` and a prefix-cache reset) over an
  immutable, optionally bitsandbytes-quantized base, with level-1 sleep;
- full-weight IPC synchronization with an exact weight-version check for the asynchronous engine;
- trainer-configured speculative decoding (not Uno, dropped with vLLM's Model Runner V1), non-conflicting engine kwargs,
  weight-name prefixes, bounded request waves, runtime metrics and a raw-logprob parity probe.

See `CARBONTEQ_FORK.md` for the delta ledger.
"""

import asyncio
import math
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from accelerate.utils import broadcast_object_list, gather_object, is_peft_model
from transformers import is_bitsandbytes_available

from ..extras.profiling import ProfilingContext
from ..import_utils import is_vllm_available
from .carbonteq_vllm_metrics import (
    _KV_CACHE_CAPACITY_METRIC,
    _SPEC_DECODE_COUNTERS,
    _compute_spec_decode_counter_delta,
    _merge_runtime_metrics,
    _VllmRuntimeMetricsTracker,
)
from .vllm_generation import VLLMGeneration, empty_cache


if is_vllm_available():
    from vllm import LLM, AsyncEngineArgs, RequestOutput, SamplingParams
    from vllm.lora.request import LoRARequest
    from vllm.v1.engine.async_llm import AsyncLLM

if is_bitsandbytes_available():
    import bitsandbytes as bnb

if TYPE_CHECKING:
    from accelerate import Accelerator


class _AsyncLLMWeightSyncClient:
    """Drive an ``AsyncLLM`` weight update from a trainer worker thread.

    The async engine is owned by the persistent serving loop. The IPC trainer
    engine is synchronous, so its control-plane calls are submitted back to
    that loop and blocked only on the worker thread running ``send_weights``.
    """

    def __init__(self, engine: Any, owner_loop: asyncio.AbstractEventLoop) -> None:
        self._engine = engine
        self._owner_loop = owner_loop
        self._next_weight_version: str | None = None

    def set_next_weight_version(self, version: str) -> None:
        if not version.strip():
            raise ValueError("weight version cannot be empty")
        self._next_weight_version = version

    def _run(self, awaitable: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(awaitable, self._owner_loop).result()

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        self._run(
            self._engine.collective_rpc(
                "init_weight_transfer_engine",
                kwargs={"init_info": init_info},
            )
        )

    def start_weight_update(self) -> None:
        self._run(self._engine.collective_rpc("start_weight_update"))

    def update_weights(self, update_info: Any) -> None:
        self._run(
            self._engine.collective_rpc(
                "update_weights",
                kwargs={"update_info": update_info},
            )
        )

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        version = weight_version or self._next_weight_version
        self._run(self._engine.collective_rpc("finish_weight_update"))
        if version is not None:
            self._run(self._engine.update_weight_version(version))
        self._next_weight_version = None


def _create_ipc_trainer_engine(generation: Any, client: Any) -> Any:
    """Construct the IPC producer over TRL's merged-policy weight iterator."""

    from vllm.distributed.weight_transfer import (
        WeightTransferTrainerFactory,
    )
    from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource
    from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo

    class TrlPolicySource(WeightSource):
        """Replay full target weights, merging a trainable PEFT delta per sync."""

        def __init__(self) -> None:
            self._metadata = []
            self.max_tensor_nbytes = 0
            for name, tensor in generation._iter_named_params():
                self._metadata.append(ParamMeta(name, tensor.dtype, tuple(tensor.shape)))
                self.max_tensor_nbytes = max(
                    self.max_tensor_nbytes,
                    tensor.numel() * tensor.element_size(),
                )

        def metadata(self) -> list[Any]:
            return self._metadata

        def __iter__(self) -> Any:
            yield from generation._iter_named_params()

    source = TrlPolicySource()
    # Packed IPC cannot split one parameter across buffers. Large-vocabulary
    # embeddings can exceed the default by gigabytes, so size this from the
    # exact synchronized tensors rather than a model-family guess.
    packed_buffer_size = max(256 * 1024 * 1024, source.max_tensor_nbytes)
    return WeightTransferTrainerFactory.trainer_init(
        init_info=IPCTrainerInitInfo(
            rank=0,
            packed=True,
            packed_buffer_size_bytes=packed_buffer_size,
        ),
        client=client,
        source=source,
    )


def _prefix_lora_adapter_weights(directory: str | Path, prefix: str) -> None:
    """Rewrite a disposable PEFT adapter for a composite vLLM model namespace."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    adapter_root = Path(directory)
    weight_files = tuple(sorted(adapter_root.glob("adapter_model*.safetensors")))
    if not weight_files:
        raise FileNotFoundError(f"LoRA synchronization exported no safetensors weights under {adapter_root}")

    peft_envelope = "base_model.model."
    prefixed_envelope = f"{peft_envelope}{prefix}"
    for weight_file in weight_files:
        with safe_open(weight_file, framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
            tensor_names = handle.keys()
            tensors = {name: handle.get_tensor(name) for name in tensor_names}

        remapped = {}
        for name, tensor in tensors.items():
            if name.startswith((prefixed_envelope, prefix)):
                remapped_name = name
            elif name.startswith(peft_envelope):
                remapped_name = f"{peft_envelope}{prefix}{name.removeprefix(peft_envelope)}"
            else:
                remapped_name = f"{prefix}{name}"
            if remapped_name in remapped:
                raise ValueError(f"LoRA weight prefix creates duplicate tensor name {remapped_name!r}")
            remapped[remapped_name] = tensor

        temporary = weight_file.with_name(f".{weight_file.name}.tmp")
        save_file(remapped, temporary, metadata=metadata)
        temporary.replace(weight_file)


def _apply_turboquant_compatibility_patch() -> tuple[str, ...]:
    """Preserve TurboQuant's quantized cache marker in affected vLLM builds."""
    from vllm.v1.kv_cache_interface import KVQuantMode, TQFullAttentionSpec, get_kv_quant_mode

    if get_kv_quant_mode("turboquant_k8v4") != KVQuantMode.NONE:
        return ()
    if getattr(TQFullAttentionSpec, "_trl_quant_marker_patch", False):
        return ("turboquant-quant-marker",)

    inherited_post_init: Any = TQFullAttentionSpec.__post_init__

    def tq_post_init(self: Any) -> None:
        inherited_post_init(self)
        if self.kv_quant_mode == KVQuantMode.NONE:
            object.__setattr__(self, "kv_quant_mode", KVQuantMode.FP8_PER_TENSOR)

    spec_class: Any = TQFullAttentionSpec
    spec_class.__post_init__ = tq_post_init
    spec_class._trl_quant_marker_patch = True
    return ("turboquant-quant-marker",)


def extract_actual_prompt_logprobs(all_outputs: list["RequestOutput"], prompt_lengths: list[int]) -> list[list[float]]:
    """Extract raw log-probabilities for the observed completion tokens in teacher-forced requests.

    vLLM does not apply sampling processors to ``prompt_logprobs``. This makes a full
    prompt+completion request suitable for comparing model weights even when generation used
    temperature, top-k/top-p, or repetition/presence penalties.
    """
    if len(all_outputs) != len(prompt_lengths):
        raise ValueError("vLLM prompt-logprob outputs must align with prompt lengths")

    rows: list[list[float]] = []
    for output, prompt_length in zip(all_outputs, prompt_lengths, strict=True):
        prompt_logprobs = output.prompt_logprobs
        prompt_token_ids = output.prompt_token_ids
        if prompt_logprobs is None:
            raise RuntimeError("vLLM did not return prompt log-probabilities for the parity probe")
        if len(prompt_logprobs) != len(prompt_token_ids):
            raise RuntimeError("vLLM prompt tokens and prompt log-probabilities are misaligned")

        row: list[float] = []
        for position in range(prompt_length, len(prompt_token_ids)):
            token_logprobs = prompt_logprobs[position]
            token_id = prompt_token_ids[position]
            if token_logprobs is None or token_id not in token_logprobs:
                raise RuntimeError("vLLM prompt log-probabilities did not include the observed completion token")
            value = float(token_logprobs[token_id].logprob)
            if not math.isfinite(value):
                raise RuntimeError("vLLM returned a non-finite prompt log-probability")
            row.append(value)
        rows.append(row)
    return rows


class CarbonTeqVLLMGeneration(VLLMGeneration):
    """`VLLMGeneration` with the CarbonTeq colocated asynchronous and native-LoRA paths.

    Args (in addition to [`VLLMGeneration`]):
        request_mode (`str`, *optional*, defaults to `"batch"`):
            `"batch"` keeps upstream's blocking colocated generate. `"async"` defers engine construction to
            `create_async_session()`; requires colocated mode and one trainer process.
        speculative_config (`dict`, *optional*):
            Engine-level speculative decoding configuration for colocated vLLM. Ignored in server mode.
        engine_kwargs (`dict`, *optional*):
            Additional non-conflicting colocated engine arguments. `max_num_seqs` and `max_num_batched_tokens` are
            accepted as bounded overrides; other keys controlled by TRL cannot be overridden.
        weight_name_prefix (`str`, *optional*):
            Prefix added to synchronized parameter names (for example `"language_model."`), ending with `"."`.
        weight_sync_mode (`str`, *optional*, defaults to `"full"`):
            `"full"` synchronizes merged parameters (upstream path, or IPC in async mode). `"lora"` reloads the active
            PEFT LoRA adapter through vLLM's dynamic-LoRA path and keeps the (possibly 4-bit) base immutable.
    """

    def __init__(
        self,
        model,
        accelerator: "Accelerator",
        processing_class,
        *,
        request_mode: str = "batch",
        speculative_config: dict | None = None,
        engine_kwargs: dict | None = None,
        weight_name_prefix: str | None = None,
        weight_sync_mode: str = "full",
        **kwargs: Any,
    ):
        mode = kwargs.get("mode", "colocate")
        if request_mode not in {"batch", "async"}:
            raise ValueError("vLLM request_mode must be either 'batch' or 'async'")
        if request_mode == "async" and mode != "colocate":
            raise ValueError("asynchronous vLLM request admission currently requires colocated mode")
        if request_mode == "async" and accelerator.num_processes != 1:
            raise ValueError("asynchronous colocated vLLM request admission currently requires one trainer process")
        self.request_mode = request_mode
        if isinstance(speculative_config, dict) and speculative_config.get("method") == "uno":
            raise ValueError(
                "Uno speculative decoding is not supported: it depended on vLLM's Model Runner V1, which vLLM 0.35 "
                "removed, and was dropped from the CarbonTeq fork (see CARBONTEQ_FORK.md)."
            )
        self.speculative_config = speculative_config
        self.engine_kwargs = dict(engine_kwargs or {})
        # A consumer may cap the resident sequence count so a large logical batch is processed in bounded waves.
        requested_max_num_seqs = self.engine_kwargs.pop("max_num_seqs", None)
        if requested_max_num_seqs is not None:
            if (
                isinstance(requested_max_num_seqs, bool)
                or not isinstance(requested_max_num_seqs, int)
                or requested_max_num_seqs < 1
            ):
                raise ValueError("vLLM max_num_seqs must be a positive integer")
            kwargs["max_num_seqs"] = requested_max_num_seqs
        requested_max_num_batched_tokens = self.engine_kwargs.pop("max_num_batched_tokens", None)
        if requested_max_num_batched_tokens is not None and (
            isinstance(requested_max_num_batched_tokens, bool)
            or not isinstance(requested_max_num_batched_tokens, int)
            or requested_max_num_batched_tokens < 1
        ):
            raise ValueError("vLLM max_num_batched_tokens must be a positive integer")
        self._requested_max_num_batched_tokens = requested_max_num_batched_tokens
        if weight_name_prefix is not None and (not weight_name_prefix or not weight_name_prefix.endswith(".")):
            raise ValueError("weight_name_prefix must be a non-empty module prefix ending with `.`")
        self.weight_name_prefix = weight_name_prefix
        if weight_sync_mode not in {"full", "lora"}:
            raise ValueError("weight_sync_mode must be either `full` or `lora`")
        if weight_sync_mode == "lora":
            if mode != "colocate":
                raise ValueError("LoRA weight synchronization is supported only in colocated vLLM mode")
            if not is_peft_model(model):
                raise ValueError("LoRA weight synchronization requires a PEFT model")
            from ..trainer.async_grpo_trainer import validate_lora_for_vllm_sync

            validate_lora_for_vllm_sync(model)
        self.weight_sync_mode = weight_sync_mode
        self._lora_directory = None
        # `_lora_request` refreshes the adapter in place after a weight sync; `_serving_lora_request` names the same
        # adapter on generation requests. vLLM reloads a `load_inplace` adapter every time it activates it, i.e. on
        # every model step whose batch carries it, so generation must not carry `load_inplace`.
        self._lora_request = None
        self._serving_lora_request = None
        self._lora_refresh_pending = False
        self._async_engine_args = None
        self._async_session = None
        self._observe_runtime_metrics = True
        self.last_generation_metrics: dict[str, float] = {}
        self._spec_decode_counter_snapshot: dict[str, float] = {}
        self._kv_cache_capacity_tokens: float | None = None
        self._kv_cache_peak_tracker: _VllmRuntimeMetricsTracker | None = None
        super().__init__(model, accelerator, processing_class, **kwargs)

    # ---------------------------------------------------------------- engine construction

    def _create_colocated_engine(self, llm_kwargs: dict) -> None:
        model = self.model
        if self._requested_max_num_batched_tokens is not None:
            llm_kwargs["max_num_batched_tokens"] = self._requested_max_num_batched_tokens
        llm_kwargs["speculative_config"] = self.speculative_config
        if self.weight_sync_mode == "lora":
            self._lora_directory = tempfile.TemporaryDirectory(prefix="trl-vllm-lora-")
            self._lora_request = LoRARequest("trl-training-policy", 1, self._lora_directory.name, load_inplace=True)
            self._serving_lora_request = LoRARequest(
                "trl-training-policy", 1, self._lora_directory.name, load_inplace=False
            )
            from ..trainer.async_grpo_trainer import round_lora_rank

            max_rank = max(config.r for config in model.peft_config.values())
            llm_kwargs.update(
                {
                    "enable_lora": True,
                    "max_loras": 1,
                    "max_lora_rank": round_lora_rank(max_rank),
                }
            )
            # The immutable base stays quantized in vLLM; upstream's merged sync would serve it dequantized instead.
            if is_bitsandbytes_available() and any(isinstance(m, bnb.nn.Linear4bit) for m in model.modules()):
                llm_kwargs["quantization"] = "bitsandbytes"
        elif self.request_mode == "async":
            # The async engine runs in its own process, so full-policy updates use vLLM's same-GPU CUDA IPC transfer.
            llm_kwargs["weight_transfer_config"] = {"backend": "ipc"}
        # Prefix-cache, KV-cache and speculative-decoding evidence for every colocated rollout.
        requested_log_stats = self.engine_kwargs.get("disable_log_stats")
        if requested_log_stats is True:
            raise ValueError("runtime metric collection requires vLLM disable_log_stats=False")
        if requested_log_stats is None:
            llm_kwargs["disable_log_stats"] = False
        conflicts = sorted(set(llm_kwargs).intersection(self.engine_kwargs) - {"disable_log_stats"})
        if conflicts:
            raise ValueError(f"vLLM engine kwargs cannot override TRL-controlled arguments: {', '.join(conflicts)}")
        if str(self.engine_kwargs.get("kv_cache_dtype", "")).startswith("turboquant_"):
            _apply_turboquant_compatibility_patch()
        llm_kwargs.update(self.engine_kwargs)
        if self.request_mode == "async":
            # Built lazily on the collection runtime's persistent event loop (see `create_async_session`):
            # constructing it here would bind its output handler to the trainer thread.
            self.llm = None
            self._async_engine_args = AsyncEngineArgs(**llm_kwargs)
            self._llm_weights_sleeping = False
            return
        self.llm = LLM(**llm_kwargs)
        llm_engine = getattr(self.llm, "llm_engine", None)
        if llm_engine is not None:
            capacity = getattr(llm_engine.vllm_config.cache_config, "kv_cache_size_tokens", None)
            if isinstance(capacity, int) and capacity > 0:
                self._kv_cache_capacity_tokens = float(capacity)
            logger_manager = getattr(llm_engine, "logger_manager", None)
            if logger_manager is not None:
                self._kv_cache_peak_tracker = _VllmRuntimeMetricsTracker()
                logger_manager.stat_loggers.append(self._kv_cache_peak_tracker)
        self._llm_weights_sleeping = False
        self._sleep_colocated_engine()

    def _fix_param_name_to_vllm(self, name: str, extra_prefixes: list[str] | None = None) -> str:
        name = super()._fix_param_name_to_vllm(name, extra_prefixes)
        if self.weight_name_prefix is not None and not name.startswith(self.weight_name_prefix):
            name = f"{self.weight_name_prefix}{name}"
        return name

    # ---------------------------------------------------------------- weight synchronization

    def sync_weights(self):
        if self.weight_sync_mode == "lora":
            self.model.save_pretrained(self._lora_directory.name, safe_serialization=True)
            if self.weight_name_prefix is not None:
                _prefix_lora_adapter_weights(self._lora_directory.name, self.weight_name_prefix)
            # Batch generation reloads the adapter once, before its next generation call.
            self._lora_refresh_pending = True
            return
        if self.request_mode == "async":
            raise RuntimeError("asynchronous full-weight synchronization runs through the session's IPC transfer")
        super().sync_weights()

    async def create_async_session(self) -> Any:
        """Create the single continuous-batching owner on its serving loop.

        The synchronous trainer still decides when collection starts and when optimization may run. Only request
        admission within that fixed-policy collection is asynchronous.
        """
        if self.request_mode != "async" or self.mode != "colocate":
            raise RuntimeError("this vLLM generation backend does not select asynchronous request admission")
        if self._async_session is not None:
            return self._async_session
        if self._async_engine_args is None:
            raise RuntimeError("asynchronous vLLM engine configuration is incomplete")

        from .async_vllm_session import AsyncVllmSession

        runtime_trackers: list[_VllmRuntimeMetricsTracker] = []

        def runtime_tracker_factory(_vllm_config: Any, _engine_idx: int) -> _VllmRuntimeMetricsTracker:
            tracker = _VllmRuntimeMetricsTracker()
            runtime_trackers.append(tracker)
            return tracker

        engine = AsyncLLM.from_engine_args(
            self._async_engine_args,
            stat_loggers=[runtime_tracker_factory] if self._observe_runtime_metrics else None,
        )
        vllm_config = getattr(engine, "vllm_config", None)
        capacity = getattr(getattr(vllm_config, "cache_config", None), "kv_cache_size_tokens", None)
        if isinstance(capacity, int) and capacity > 0:
            self._kv_cache_capacity_tokens = float(capacity)

        def reset_runtime_metrics() -> None:
            for tracker in runtime_trackers:
                tracker.reset()

        def collect_runtime_metrics() -> None:
            self.last_generation_metrics = {}
            if self._kv_cache_capacity_tokens is not None:
                self.last_generation_metrics[_KV_CACHE_CAPACITY_METRIC] = self._kv_cache_capacity_tokens
            for tracker in runtime_trackers:
                _merge_runtime_metrics(self.last_generation_metrics, tracker.metrics())

        if self.weight_sync_mode == "lora":
            if self._lora_request is None:
                raise RuntimeError("asynchronous LoRA synchronization is incomplete")

            async def synchronize_policy(_version: str) -> None:
                await asyncio.to_thread(self.sync_weights)
                loaded = await engine.list_loras()
                if self._lora_request.lora_int_id in loaded:
                    await engine.remove_lora(self._lora_request.lora_int_id)
                if not await engine.add_lora(self._lora_request):
                    raise RuntimeError("vLLM did not acknowledge the refreshed training LoRA adapter")
                await engine.reset_prefix_cache()

            sleep_level = 1
            # synchronize_policy reloads the adapter in place once per policy version; requests only name it.
            default_lora_request = self._serving_lora_request
        else:
            owner_loop = asyncio.get_running_loop()
            client = _AsyncLLMWeightSyncClient(engine, owner_loop)
            transfer = await asyncio.to_thread(_create_ipc_trainer_engine, self, client)

            async def synchronize_policy(version: str) -> None:
                client.set_next_weight_version(version)
                await asyncio.to_thread(transfer.send_weights)
                observed = await engine.get_weight_version()
                if observed != version:
                    raise RuntimeError(f"vLLM committed weight version {observed!r}, expected {version!r}")
                await engine.reset_prefix_cache()

            sleep_level = 2
            default_lora_request = None

        self._async_session = AsyncVllmSession(
            engine,
            synchronize_policy,
            sleep_level=sleep_level,
            default_lora_request=default_lora_request,
            reset_runtime_metrics=reset_runtime_metrics,
            collect_runtime_metrics=collect_runtime_metrics,
        )
        return self._async_session

    # ---------------------------------------------------------------- colocated batch generation hooks

    def _wake_weights_for_generation(self) -> None:
        """Restore colocated weights without reloading an immutable LoRA base model."""
        if self.mode != "colocate" or not self.enable_sleep_mode:
            return
        empty_cache()  # required to avoid OOM in some cases
        self.llm.wake_up(tags=["weights"])
        if self.weight_sync_mode == "lora":
            # Level-1 sleep restores the CPU-backed base on wake; the adapter is refreshed once per sync through
            # `_colocated_lora_request`. reload_weights is unnecessary and unsupported by the bitsandbytes loader.
            return
        # Level 2 discards weights. Restore the trained actor, not the initial checkpoint.
        if self._llm_weights_sleeping:
            self.sync_weights()
            self._llm_weights_sleeping = False

    def _sleep_colocated_engine(self) -> None:
        """Release colocated memory using the level compatible with the synchronization strategy."""
        if self.mode != "colocate" or not self.enable_sleep_mode:
            return
        # Native LoRA keeps the quantized base immutable; level 1 keeps a CPU backup because vLLM cannot reload a
        # bitsandbytes checkpoint after level 2 discards it.
        level = 1 if self.weight_sync_mode == "lora" else 2
        self.llm.sleep(level=level)
        self._llm_weights_sleeping = level == 2

    def _generate_colocated(self, vllm_prompts: list[dict], sampling_params: "SamplingParams") -> list:
        """Generate a colocated batch in bounded request waves, applying the session LoRA.

        `max_num_seqs` limits the sequences vLLM schedules at once, but a larger list passed to `LLM.generate` still
        queues every request in one call. Bound the call as well as the engine capacity, preserving prompt order.
        """
        if self._kv_cache_peak_tracker is not None:
            self._kv_cache_peak_tracker.reset()
        if not vllm_prompts:
            return []
        wave_size = self.max_num_seqs or len(vllm_prompts)
        outputs = []
        for start in range(0, len(vllm_prompts), wave_size):
            outputs.extend(
                self.llm.generate(
                    vllm_prompts[start : start + wave_size],
                    sampling_params=sampling_params,
                    use_tqdm=False,
                    lora_request=self._colocated_lora_request(),
                )
            )
        return outputs

    def _colocated_lora_request(self) -> Any:
        """The adapter for batch generation, reloaded in place once after each weight sync."""
        if self._lora_request is None:
            return None
        if self._lora_refresh_pending:
            engine = getattr(self.llm, "llm_engine", None)
            if engine is None or not hasattr(engine, "add_lora"):
                # Without an engine handle, keep the in-place request (one reload per model step).
                return self._lora_request
            if not engine.add_lora(self._lora_request):
                raise RuntimeError("vLLM did not acknowledge the refreshed training LoRA adapter")
            self._lora_refresh_pending = False
        return self._serving_lora_request

    def _finish_colocated_generation(self) -> None:
        self._collect_generation_metrics()
        self._sleep_colocated_engine()

    def _collect_generation_metrics(self) -> None:
        """Snapshot speculative-decoding and KV-cache runtime metrics before the engine sleeps."""
        self.last_generation_metrics = {}
        if self.mode != "colocate":
            return
        if self.speculative_config is not None and hasattr(self.llm, "get_metrics"):
            current: dict[str, float] = {}
            for metric in self.llm.get_metrics():
                normalized_name = _SPEC_DECODE_COUNTERS.get(getattr(metric, "name", ""))
                value = getattr(metric, "value", None)
                if normalized_name is not None and isinstance(value, (int, float)):
                    current[normalized_name] = current.get(normalized_name, 0.0) + float(value)
            spec_metrics, self._spec_decode_counter_snapshot = _compute_spec_decode_counter_delta(
                current, self._spec_decode_counter_snapshot
            )
            self.last_generation_metrics.update(spec_metrics)
        if self._kv_cache_capacity_tokens is not None:
            self.last_generation_metrics[_KV_CACHE_CAPACITY_METRIC] = self._kv_cache_capacity_tokens
        if self._kv_cache_peak_tracker is not None:
            self.last_generation_metrics.update(self._kv_cache_peak_tracker.metrics())

    def generate(self, *args, **kwargs):
        if self.request_mode == "async":
            raise RuntimeError(
                "asynchronous vLLM request mode must be consumed through create_async_session(); "
                "the synchronous batch generate API is unavailable"
            )
        return super().generate(*args, **kwargs)

    def score_completion_logprobs(
        self,
        prompt_ids: list[list[int]],
        completion_ids: list[list[int]],
        profiler: ProfilingContext | None = None,
    ) -> list[list[float]]:
        """Teacher-force completions through vLLM and return raw observed-token log-probabilities.

        Generation log-probabilities intentionally reflect the behavior policy after sampling
        processors and remain the authority for importance sampling. This separate, bounded probe
        is for actor/sampler *weight parity* only.
        """
        if len(prompt_ids) != len(completion_ids):
            raise ValueError("parity prompt and completion batches must have the same length")

        profiler = profiler or nullcontext()
        accelerator = self.accelerator
        local_sequences = [prompt + completion for prompt, completion in zip(prompt_ids, completion_ids, strict=True)]
        local_prompt_lengths = [len(prompt) for prompt in prompt_ids]

        if self.mode == "server":
            all_sequences = gather_object(local_sequences)
            all_prompt_lengths = gather_object(local_prompt_lengths)
            process_counts = gather_object([len(local_sequences)])
            if accelerator.is_main_process:
                with profiler:
                    response = self.vllm_client.get_sequence_logprobs(
                        all_sequences,
                        all_prompt_lengths,
                        top_logprobs=1,
                        temperature=1.0,
                    )
                payload = [[token[0] for token in row] for row in response["actual_logprobs"]]
            else:
                payload = None
            obj_list = [payload]
            broadcast_object_list(obj_list, from_process=0)
            all_logprobs = obj_list[0]
            process_start = sum(process_counts[: accelerator.process_index])
            process_slice = slice(process_start, process_start + len(local_sequences))
            return all_logprobs[process_slice]

        if self.mode != "colocate":
            raise ValueError(f"vllm_mode must be either 'server' or 'colocate', got {self.mode!r}")

        if self.tensor_parallel_size > 1:
            local_size = len(local_sequences)
            gathered_sequences: list[list[list[int]]] = [[] for _ in range(self.tensor_parallel_size)]
            gathered_prompt_lengths: list[list[int]] = [[] for _ in range(self.tensor_parallel_size)]
            gathered_counts: list[int] = [0 for _ in range(self.tensor_parallel_size)]
            torch.distributed.all_gather_object(gathered_sequences, local_sequences, group=self.tp_group)
            torch.distributed.all_gather_object(gathered_prompt_lengths, local_prompt_lengths, group=self.tp_group)
            torch.distributed.all_gather_object(gathered_counts, local_size, group=self.tp_group)
            all_sequences = [row for batch in gathered_sequences for row in batch]
            all_prompt_lengths = [length for batch in gathered_prompt_lengths for length in batch]
        else:
            all_sequences = local_sequences
            all_prompt_lengths = local_prompt_lengths

        sampling_params = SamplingParams(
            max_tokens=1,
            temperature=1.0,
            prompt_logprobs=1,
            detokenize=False,
        )
        if self.request_mode == "async":
            if self._async_session is None:
                raise RuntimeError("asynchronous vLLM parity scoring requires an initialized serving session")
            from .async_vllm_session import AsyncGenerationRequest

            probe_index = getattr(self, "_async_probe_index", 0)
            self._async_probe_index = probe_index + 1
            requests = [
                AsyncGenerationRequest(
                    request_id=f"trl-parity-{probe_index}-{index}",
                    prompt_token_ids=tuple(sequence),
                    sampling_params=sampling_params,
                )
                for index, sequence in enumerate(all_sequences)
            ]
            with profiler:
                all_outputs = self._async_session.generate_suspended_batch_blocking(requests)
            all_logprobs = extract_actual_prompt_logprobs(all_outputs, all_prompt_lengths)
            if self.tensor_parallel_size > 1:  # guarded by async-mode construction validation
                local_rank = torch.distributed.get_rank(group=self.tp_group)
                local_start = sum(gathered_counts[:local_rank])
                return all_logprobs[local_start : local_start + local_size]
            return all_logprobs

        self._wake_weights_for_generation()
        if self.enable_sleep_mode:
            self.llm.wake_up(tags=["kv_cache"])
        prompts = [{"prompt_token_ids": sequence} for sequence in all_sequences]
        with profiler:
            all_outputs = self._generate_colocated(prompts, sampling_params)
        all_logprobs = extract_actual_prompt_logprobs(all_outputs, all_prompt_lengths)
        self._sleep_colocated_engine()

        if self.tensor_parallel_size > 1:
            local_rank = torch.distributed.get_rank(group=self.tp_group)
            local_start = sum(gathered_counts[:local_rank])
            return all_logprobs[local_start : local_start + local_size]
        return all_logprobs
