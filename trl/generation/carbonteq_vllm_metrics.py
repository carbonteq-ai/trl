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

"""CarbonTeq fork: vLLM rollout runtime metrics (speculative decoding, KV cache, prefix cache).

This module has no dependency on vLLM or on `VLLMGeneration`, so trainers and external consumers can import the metric
helpers without constructing an engine. See `CARBONTEQ_FORK.md`.
"""

from collections.abc import MutableMapping


_SPEC_DECODE_COUNTERS = {
    "vllm:spec_decode_num_drafts": "drafts",
    "vllm:spec_decode_num_draft_tokens": "draft_tokens",
    "vllm:spec_decode_num_accepted_tokens": "accepted_tokens",
}

_KV_CACHE_CAPACITY_METRIC = "rollout/kv_cache_capacity_tokens"
_KV_CACHE_PEAK_USAGE_METRIC = "rollout/kv_cache_peak_usage_ratio"
_PREFIX_CACHE_QUERY_TOKENS_METRIC = "rollout/prefix_cache_query_tokens"
_PREFIX_CACHE_HIT_TOKENS_METRIC = "rollout/prefix_cache_hit_tokens"
_PREFIX_CACHE_HIT_RATE_METRIC = "rollout/prefix_cache_hit_rate"


class _VllmRuntimeMetricsTracker:
    """Retain scheduler deltas for exactly one rollout collection."""

    def __init__(self) -> None:
        self.reset()

    def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0) -> None:
        del iteration_stats, mm_cache_stats, engine_idx
        if scheduler_stats is None:
            return
        self.peak_usage_ratio = max(self.peak_usage_ratio, float(scheduler_stats.kv_cache_usage))
        prefix_stats = getattr(scheduler_stats, "prefix_cache_stats", None)
        if prefix_stats is not None:
            self.prefix_query_tokens += float(getattr(prefix_stats, "queries", 0))
            self.prefix_hit_tokens += float(getattr(prefix_stats, "hits", 0))
        spec_stats = getattr(scheduler_stats, "spec_decoding_stats", None)
        if spec_stats is not None:
            self.spec_drafts += float(getattr(spec_stats, "num_drafts", 0))
            self.spec_draft_tokens += float(getattr(spec_stats, "num_draft_tokens", 0))
            self.spec_accepted_tokens += float(getattr(spec_stats, "num_accepted_tokens", 0))

    def reset(self) -> None:
        self.peak_usage_ratio = 0.0
        self.prefix_query_tokens = 0.0
        self.prefix_hit_tokens = 0.0
        self.spec_drafts = 0.0
        self.spec_draft_tokens = 0.0
        self.spec_accepted_tokens = 0.0

    def metrics(self) -> dict[str, float]:
        metrics = {
            _KV_CACHE_PEAK_USAGE_METRIC: self.peak_usage_ratio,
            _PREFIX_CACHE_QUERY_TOKENS_METRIC: self.prefix_query_tokens,
            _PREFIX_CACHE_HIT_TOKENS_METRIC: self.prefix_hit_tokens,
            _PREFIX_CACHE_HIT_RATE_METRIC: (
                self.prefix_hit_tokens / self.prefix_query_tokens if self.prefix_query_tokens > 0 else 0.0
            ),
        }
        if self.spec_drafts or self.spec_draft_tokens or self.spec_accepted_tokens:
            metrics.update(
                {
                    "rollout/spec_num_drafts": self.spec_drafts,
                    "rollout/spec_num_draft_tokens": self.spec_draft_tokens,
                    "rollout/spec_num_accepted_tokens": self.spec_accepted_tokens,
                    "rollout/spec_accept_rate": (
                        self.spec_accepted_tokens / self.spec_draft_tokens if self.spec_draft_tokens > 0 else 0.0
                    ),
                    "rollout/spec_accept_length": (
                        1.0 + self.spec_accepted_tokens / self.spec_drafts if self.spec_drafts > 0 else 0.0
                    ),
                }
            )
        return metrics

    def log(self) -> None:
        pass

    def log_engine_initialized(self) -> None:
        pass

    def record_sleep_state(self, sleep=0, level=0) -> None:
        del sleep, level


def _compute_spec_decode_counter_delta(
    current: dict[str, float], previous: dict[str, float]
) -> tuple[dict[str, float], dict[str, float]]:
    """Convert vLLM process-lifetime counters into metrics for one generation call."""
    if not current:
        return {}, previous
    delta = {
        name: value - previous.get(name, 0.0) if value >= previous.get(name, 0.0) else value
        for name, value in current.items()
    }
    drafts = delta.get("drafts", 0.0)
    draft_tokens = delta.get("draft_tokens", 0.0)
    accepted_tokens = delta.get("accepted_tokens", 0.0)
    return (
        {
            "rollout/spec_num_drafts": drafts,
            "rollout/spec_num_draft_tokens": draft_tokens,
            "rollout/spec_num_accepted_tokens": accepted_tokens,
            "rollout/spec_accept_rate": accepted_tokens / draft_tokens if draft_tokens > 0 else 0.0,
            "rollout/spec_accept_length": 1.0 + accepted_tokens / drafts if drafts > 0 else 0.0,
        },
        current,
    )


def _merge_runtime_metrics(target: dict[str, float], metrics: dict[str, float]) -> None:
    """Merge independent engine trackers before deriving weighted rates."""
    additive = (
        "rollout/spec_num_drafts",
        "rollout/spec_num_draft_tokens",
        "rollout/spec_num_accepted_tokens",
        _PREFIX_CACHE_QUERY_TOKENS_METRIC,
        _PREFIX_CACHE_HIT_TOKENS_METRIC,
    )
    for name in additive:
        if name in metrics:
            target[name] = target.get(name, 0.0) + metrics[name]
    if _KV_CACHE_PEAK_USAGE_METRIC in metrics:
        target[_KV_CACHE_PEAK_USAGE_METRIC] = max(
            target.get(_KV_CACHE_PEAK_USAGE_METRIC, 0.0), metrics[_KV_CACHE_PEAK_USAGE_METRIC]
        )
    drafts = target.get("rollout/spec_num_drafts", 0.0)
    draft_tokens = target.get("rollout/spec_num_draft_tokens", 0.0)
    accepted_tokens = target.get("rollout/spec_num_accepted_tokens", 0.0)
    if drafts or draft_tokens or accepted_tokens:
        target["rollout/spec_accept_rate"] = accepted_tokens / draft_tokens if draft_tokens > 0 else 0.0
        target["rollout/spec_accept_length"] = 1.0 + accepted_tokens / drafts if drafts > 0 else 0.0
    prefix_queries = target.get(_PREFIX_CACHE_QUERY_TOKENS_METRIC, 0.0)
    prefix_hits = target.get(_PREFIX_CACHE_HIT_TOKENS_METRIC, 0.0)
    if _PREFIX_CACHE_QUERY_TOKENS_METRIC in target or _PREFIX_CACHE_HIT_TOKENS_METRIC in target:
        target[_PREFIX_CACHE_HIT_RATE_METRIC] = prefix_hits / prefix_queries if prefix_queries > 0 else 0.0


def _accumulate_spec_decode_metrics(buffer: MutableMapping[str, list[float]], metrics: dict[str, float]) -> None:
    """Accumulate turn-local counters into one step total with weighted rates."""
    if not metrics:
        return
    counter_names = (
        "rollout/spec_num_drafts",
        "rollout/spec_num_draft_tokens",
        "rollout/spec_num_accepted_tokens",
    )
    if any(name in metrics for name in counter_names):
        totals = {
            name: (buffer.get(name, [0.0])[-1] if buffer.get(name) else 0.0) + metrics.get(name, 0.0)
            for name in counter_names
        }
        for name, value in totals.items():
            buffer[name] = [value]
        drafts = totals["rollout/spec_num_drafts"]
        draft_tokens = totals["rollout/spec_num_draft_tokens"]
        accepted_tokens = totals["rollout/spec_num_accepted_tokens"]
        buffer["rollout/spec_accept_rate"] = [accepted_tokens / draft_tokens if draft_tokens > 0 else 0.0]
        buffer["rollout/spec_accept_length"] = [1.0 + accepted_tokens / drafts if drafts > 0 else 0.0]

    if _KV_CACHE_CAPACITY_METRIC in metrics:
        buffer[_KV_CACHE_CAPACITY_METRIC] = [metrics[_KV_CACHE_CAPACITY_METRIC]]
    if _KV_CACHE_PEAK_USAGE_METRIC in metrics:
        prior_peak = buffer.get(_KV_CACHE_PEAK_USAGE_METRIC, [0.0])[-1]
        buffer[_KV_CACHE_PEAK_USAGE_METRIC] = [max(prior_peak, metrics[_KV_CACHE_PEAK_USAGE_METRIC])]
    prefix_queries = metrics.get(_PREFIX_CACHE_QUERY_TOKENS_METRIC)
    prefix_hits = metrics.get(_PREFIX_CACHE_HIT_TOKENS_METRIC)
    if prefix_queries is not None or prefix_hits is not None:
        total_queries = buffer.get(_PREFIX_CACHE_QUERY_TOKENS_METRIC, [0.0])[-1] + (prefix_queries or 0.0)
        total_hits = buffer.get(_PREFIX_CACHE_HIT_TOKENS_METRIC, [0.0])[-1] + (prefix_hits or 0.0)
        buffer[_PREFIX_CACHE_QUERY_TOKENS_METRIC] = [total_queries]
        buffer[_PREFIX_CACHE_HIT_TOKENS_METRIC] = [total_hits]
        buffer[_PREFIX_CACHE_HIT_RATE_METRIC] = [total_hits / total_queries if total_queries > 0 else 0.0]
