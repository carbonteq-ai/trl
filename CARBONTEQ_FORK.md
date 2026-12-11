# CarbonTeq TRL fork ledger

## Fix: serve the training LoRA without reloading it every model step (2026-12-11, 1.20.0.dev4)

Branch `codex/carbonteq-v1.20-sdpo`, on top of `carbonteq-v1.20.0.dev3` (`d0f6fa30`).

Native LoRA weight sync (`weight_sync_mode="lora"`, `trl/generation/carbonteq_vllm.py`) put one
`LoRARequest(..., load_inplace=True)` on every generation request. vLLM's LRU worker LoRA manager reloads a
`load_inplace` adapter whenever it is activated (`add_adapter`: `lora_int_id not in list_adapters() or
load_inplace`), and adapters are activated on every model step, so the adapter was re-read from disk and
re-installed continuously during collection. A py-spy profile of the vLLM EngineCore during a Posttrain
Qwen3.5-4B GRPO collection (32 episodes in flight, RTX PRO 6000) showed 45-89% of the busy loop in
`LoRAModel.from_local_checkpoint`, `from_lora_tensors`, `remove_adapter` and `set_lora`.

Now `_lora_request` (with `load_inplace=True`) is used only to refresh the adapter once per policy version:
the async session's `synchronize_policy` already removes and re-adds it, and batch generation calls the
engine's `add_lora` once after each `sync_weights` (`_colocated_lora_request`). Generation requests carry
`_serving_lora_request`, the same adapter id and path without `load_inplace`. Regression tests in
`tests/test_vllm_generation.py` (`test_async_lora_requests_name_the_adapter_and_only_the_refresh_reloads_it`,
`test_batch_lora_generation_reloads_once_per_sync`) fail on dev3 and pass here. Upstream TRL uses merged or
NCCL weight sync for vLLM, so this delta stays with the fork's native LoRA path.

## Fix: colocated parity scoring after the 1.20 port (2026-12-09, 1.20.0.dev3)

Branch `codex/carbonteq-v1.20-sdpo`, on top of `carbonteq-v1.20.0.dev2` (`ef3e0375`).

`VLLMGeneration.score_completion_logprobs` (`trl/generation/carbonteq_vllm.py`) still
called `_generate_colocated_waves`, which the 1.20 port folded into
`_generate_colocated` (same bounded request waves with the session LoRA). Every
colocated GRPO step that runs the actor/sampler parity probe therefore failed with
`AttributeError`. Found by Posttrain's first 0.5.0 TRL GRPO qualification
(LFM2.5-1.2B with DFlash rollouts on an RTX 3070 Ti 8 GB). The probe now calls
`_generate_colocated`; `tests/test_vllm_generation.py` patches that name, so the test
fails if the probe calls a method the class does not define.

## Candidate: multi-turn self-distillation trainer (2026-12-08, 1.20.0.dev2)

Status: local candidate on branch `codex/carbonteq-v1.20-sdpo` (worktree `../trl-sdpo`),
on top of the published `carbonteq-v1.20.0.dev1` (`6acc3e16`). Not tagged, pushed or
published yet; the Posttrain 0.5.0 release session owns tag, push and index upload.
Posttrain plan: `docs/plan/sdpo-into-trl-fork.md` (Milestones 1-3).

What it adds (new files only; upstream `SDPOTrainer`, `loss_utils` and `teacher_sync`
are unchanged and reused):

- `trl/experimental/sdpo/multiturn_types.py`: `TokenChain`/`ChainSegment` (exact action
  tokens with sampling log-probabilities, rendered context with its messages),
  `TeacherContext` (privileged first message, per-turn notes as tool-result suffix or
  user message, extra user notes, copy or muted teacher thinking, truncation at a turn
  with separately weighted extra turns, stop-decision turn, decision points, weight),
  `AlignedEpisode`.
- `multiturn_render.py`: student and teacher sequences with aligned prediction
  positions; token classes `all`, `tail`, `reasoning+calls`,
  `reasoning+calls+decision`, `calls`, `calls+anchor`, `calls+anchor+decision`;
  untrained tool-call parameter values; turn selection. Ported from the AutomationBench
  SDPO runner (`sdpo_ab_runner.py`, `sdpo_online.py`, payload-v2 of 2026-12-07).
- `multiturn_loss.py`: chunked, checkpointed top-k (+ tail) divergence with the clamped
  importance ratio `min(exp(logp - logp_rollout), cap)`, extra-turn, anchor and
  one-sided Bernoulli decision terms, per-layer compile and length-gated checkpointing,
  and `ema_update` over PEFT adapter state.
- `multiturn_trainer.py`: `MultiTurnSDPOTrainer` — rounds of externally collected
  episodes, accumulation, clip, EMA after every optimizer step, OOM skip, frozen adapter
  teacher (`teacher_update_rate=0`, `teacher_adapter=`), `existing_adapters="keep"`;
  `save_checkpoint`/`from_checkpoint` with student, teacher, anchor, AdamW and RNG state.
- `trl/generation/lora_hot_swap.py`: `LoRAHotSwap` (an `AsyncVllmSession` policy
  synchronizer: remove, add, prefix-cache reset) and `LoRARolloutEngine` (colocated
  `AsyncLLM` on its own loop thread with sleep level 1, for synchronous round trainers).

Deliberate difference from the reference runner: the free-text tool-call parameter
skip is found on all assistant tokens. The runner computed it after a `calls` mask had
already dropped the `<tool_call>` opener, so under `calls` masks it never matched.

Tests (CPU, tiny Qwen3.5 Think model): `tests/experimental/test_multiturn_sdpo_render.py`,
`test_multiturn_sdpo_loss.py` (loss and gradients against a full-logit reference within
1e-6), `test_multiturn_sdpo_trainer.py` (rounds, frozen teacher, bit-exact checkpoint
resume, hot swap and rollout engine with fake engines). With `tests/experimental/test_sdpo_trainer.py`
and `tests/test_async_vllm_session.py`: 71 passed (torch 2.14.1 CPU).

Parity against the payload (scripts and results kept outside the repositories, in the
Posttrain session notes `sdpo-parity/`): rendering and selection equal on 1,376 cases from
two recorded 0.8B rounds; on Qwen3.5-0.8B bf16 (RTX 3070 Ti) per-episode losses and
importance ratios are bit-identical, gradients differ only by the payload's own bf16
run-to-run noise, and two rounds give step losses equal to 4 significant digits and an
adapter max-abs difference of 8.0e-5 against 7.9e-5 payload-vs-payload.

Consumer GPU smoke (Posttrain `train.self_distill`, RTX 3070 Ti 8 GB, vLLM 0.35 fork,
Qwen3.5-0.8B LoRA r8): two rounds of 4 two-turn episodes through `LoRARolloutEngine`
(adapter v0 then v1 hot-swapped), 8/8 episodes admitted as exact chains, 4 optimizer
steps, importance ratios 1.0006 and 1.0016, peak 5.2 GiB, checkpoint and adapter exported.

## Candidate in progress: carry the fork onto upstream main (2026-12-07)

Status: published development release `carbonteq-v1.20.0.dev1` from branch
`codex/carbonteq-v1.20-candidate` (worktree `../trl-next`). Version `1.20.0.dev1`: the base is upstream
main (`1.20.0.dev0`), not a release, so the fork takes the next dev number, as the
vLLM fork does (`0.29.1.dev4`); it is served only from CarbonTeq's index. The
`vllm` extra points at the vLLM fork release `carbonteq-v0.35.0.post1` (`e7fc2e7b`), and
`is_vllm_available` accepts vLLM 0.35.x (upstream main still stops at 0.34.x).

Base. Upstream main `b1e22ad6` (6 Dec 2026, `1.20.0.dev0`) is merged into
`carbonteq-v1.12.0.post15` (`290c03d8`), the same pattern as the 1.12.0 update
(`6a5532e2`). This deviates from the rebase procedure below ("from the intended
stable tag"): upstream `v1.19.0` caps `vllm<0.35` and lacks the December SDPO
PEFT-EMA fix (#6829), and the consumer is moving to a vLLM 0.35-based fork. Open
decision: re-target the merge to upstream `v1.20.0` once tagged (rerere keeps the
resolutions), or amend the procedure for a pinned main commit.

Rule applied to every conflict: keep the CarbonTeq behavior unless upstream now
provides the same or better behavior; superseded changes are listed here.

Asynchronous generation (decision D8 in Posttrain `docs/plan/sdpo-into-trl-fork.md`).
Upstream `AsyncGRPOTrainer` (stable since #8288) is server-only ("There is no
colocate mode"), needs separate GPUs, has no reference model/KL and is
staleness-bounded off-policy; upstream `GRPOTrainer` still generates multi-turn
rollouts in lock-step batches. The fork's colocated async path is therefore kept,
repackaged as a slim layer instead of the former ~1000-line rewrite of
`trl/generation/vllm_generation.py`:

- `trl/generation/vllm_generation.py` is upstream plus four overridable hooks
  (`_create_colocated_engine`, `_wake_weights_for_generation`,
  `_generate_colocated`, `_finish_colocated_generation`) whose defaults are the
  upstream behavior, and a re-export of `_accumulate_spec_decode_metrics`
  (+37/-14 lines against upstream).
- `trl/generation/carbonteq_vllm.py` (new): `CarbonTeqVLLMGeneration` with
  `request_mode="async"` (lazy in-process `AsyncLLM` via `create_async_session`,
  owned by `AsyncVllmSession`), native LoRA sync (`weight_sync_mode="lora"`,
  bitsandbytes base kept quantized, level-1 sleep), IPC full-weight sync with a
  weight-version check, speculative config,
  non-conflicting engine kwargs, weight-name prefix, bounded request waves,
  runtime metrics, raw-logprob parity probe (`score_completion_logprobs`). It
  adopts upstream's `validate_lora_for_vllm_sync` and `round_lora_rank`.
- `trl/generation/carbonteq_vllm_metrics.py` (new): metric trackers/helpers with
  no vLLM import.
- `trl/generation/async_vllm_session.py` unchanged. GRPO and IW-OPD construct
  `CarbonTeqVLLMGeneration`; other trainers keep upstream `VLLMGeneration`.

Kept (GRPO): `rollout_func(..., inputs=)` (now passed only when the function
accepts `inputs`, so upstream-style `rollout_func(prompts, trainer)` still works),
group-atomic admission (`retained_input_indices`, `admission_loss_scale`),
rollout `is_truncated`, dynamic/active sampling and oversampling, precomputed
advantages, `peft_reference`, vLLM policy-parity probe (scored with the plain
forward at temperature 1, since the fused head is bound to the training
temperature), per-micro-batch padding trim (adapted to the fused head and the
new `sampling_mask`), long-episode-only checkpointing and per-layer compile,
opt-in Transformers sampled-score receipts, `expm1` KL with masked log-ratios,
all fork GRPO config fields. RLOO `peft_reference`; IW-OPD `rollout_func`.

Superseded by upstream (dropped):
- GRPO chunked log-prob path (`logits_chunk_size`, `_get_last_hidden_state`) and
  float16-to-float32 scoring in GRPO/RLOO: upstream's fused LM head
  (`add_fused_lm_head`, `trl/kernels/chunked_logprob.py`) never materializes the
  logits, accumulates in float32 and differentiates the entropy. The config
  field is accepted and ignored with a `FutureWarning`.
- Deferred vLLM importance sampling from training log-probs
  (`vllm_importance_sampling_from_training_logps`): upstream computes the ratio
  in the loss from the detached training log-probs. Field accepted, ignored,
  `FutureWarning`. The auto-merge had kept both paths (double correction); the
  fork path was removed.
- MoE aux-loss detection (`num_experts_per_tok`) in SFT/DPO/KTO/RLOO/GRPO:
  upstream detects `output_router_logits` and defaults `router_aux_loss_coef` to
  the model config's coefficient (consumer-visible default change).
- post15 DPO `sft` loss from gathered log-probabilities: upstream does the same.
- LoRA-merge unmerge-on-failure in the vLLM weight iterator: upstream merges
  out of place (#8269).
- `datasets<4.7` cap: the Verifiers fork now allows `datasets<6`, and upstream
  uses the 4.7 API at runtime (consumer must raise its pin).
- Liger GRPO/JSD paths: upstream deprecated Liger in GRPO and removed it from the
  experimental distillation trainers.

Dropped by decision (user, 2026-12-07): Uno speculative decoding. vLLM 0.35 removed
Model Runner V1, on which the vLLM fork's Uno proposer depended; Uno is not ported
to Model Runner V2 for now. The policy-plus-Uno composite LoRA
(`_compose_lora_adapters`) and its tests are removed, and
`CarbonTeqVLLMGeneration` rejects `speculative_config={"method": "uno"}`.
DFlash and MTP remain available through `vllm_speculative_config`.

Dropped (unused by Posttrain; re-add if needed): the fork delta to
`trl/experimental/async_grpo/*` (upstream moved the trainer to
`trl/trainer/async_grpo_trainer.py`; `RolloutSample` and `RolloutQueueDataset`
live there now) and the drain-before-update admission gate in
`trl/experimental/async_distillation/*` (upstream rewrote its weight sync).

Release gates still open: assign the version; point the `vllm` extra at the new
CarbonTeq vLLM fork release (still `f09e4479`); focused CPU tests; a GPU smoke on
the 8 GB card with Qwen3.5-0.8B covering colocated async LoRA sync and sleep;
Posttrain contract tests after the consumer changes (`datasets>=4.7`,
`trl.trainer.async_grpo_trainer` imports, `router_aux_loss_coef` default).

Candidate distribution version `1.12.0.post15` is post14 plus one change: a
memory-efficient DPO `sft` loss term (below). Branch `codex/dpo-sft-logps`
starts at `092a8a01` (the post14 ledger record on top of the immutable post14
source `09312dd1d96603587d1a24c3b714836cf67400f1`); its release commit, tag
`carbonteq-v1.12.0.post15` and retained asset digests are recorded in the
GitHub release. The maintainer checkout's `codex/bounded-vllm-waves` branch was
inspected for post15 (2026-10-12): it is clean, does not descend from post14,
and its three commits beyond their merge base (upstream #6439, #6024, #6380)
are already contained in post14, so it contributes no additional delta.

Previous release: candidate distribution version `1.12.0.post14` is published as the GitHub
prerelease `carbonteq-v1.12.0.post14`, immutable source commit
`09312dd1d96603587d1a24c3b714836cf67400f1` (2026-10-02). R129 qualifies
the corrected Posttrain provenance contract and this candidate version together.
Posttrain-owned development-index publication is a separate gate; no stable
promotion or consumer-pin adoption is claimed. Retained GitHub asset digests:
wheel `ef77a1f07154d3958d9f32eb90d2ce01e16048ff5d7e33bbf5be9e215666dc40`,
sdist `ed6a99c71f950af7147367ec582fda65f7cf22933460c86b73b7aadeabbac2dd`.
The release tag and retained assets must not be rewritten; subsequent fixes use
a new version. Later historical candidate entries describe their original state.

## Candidate: memory-efficient DPO `sft` loss term (2026-10-12, post15)

`DPOTrainer._compute_loss`'s `sft` branch (used alone, or combined with
`sigmoid` as RPO, or in MPO) computed `F.cross_entropy` over
`chosen_logits[chosen_mask.bool()]`. Boolean indexing copies the chosen
completion's full-vocabulary logits, and autograd keeps that copy plus its
gradient. On a Posttrain LFM2.5-2.6B LoRA DPO run with pairs up to ~27K
tokens on a 96 GB RTX PRO 6000, `loss_type=["sigmoid", "sft"]` failed in the
first backward ("Tried to allocate 10.88 GiB") while plain `sigmoid` at the
same lengths fit.

The branch now reuses `per_token_logps`, which `selective_log_softmax` already
gathered for the DPO log-ratios and whose non-completion tokens are already
zeroed: `-(chosen_per_token_logps.sum() / chosen_mask.sum().clamp_min(1))`.
This is the same mean-token negative log-likelihood over chosen completion
tokens, with the same gradient, and allocates no vocabulary-sized tensor beyond
what the DPO term already does. `ld_alpha` only reweights the summed sequence
log-probabilities, not `per_token_logps`, so the SFT term is unaffected by it
(as before). The scalar is still expanded to a per-sequence tensor, so
`use_weighting` (WPO) and loss weights behave as before. One edge case differs:
a batch with no chosen completion tokens now yields `0` instead of
cross-entropy's `NaN`. The Liger path is unchanged: it supports one loss type
only and has no `sft` branch.

`tests/test_dpo_sft_loss.py` drives `_compute_loss` with fixed random logits
and checks: loss and logits gradient equal the previous cross-entropy formula
(float32/float64 exactly to rounding; bfloat16 within tolerance); prompt,
padding and rejected positions receive zero gradient and do not affect the
loss; `["sigmoid", "sft"]` with weights `[1.0, 0.25]` equals sigmoid plus the
weighted reference NLL; and, using a dispatch-mode counter, adding the `sft`
term creates no additional vocabulary-sized tensors (this last check fails on
post14: 58,793 vs 44,141 vocabulary elements). Retire the change when upstream
computes the DPO SFT term from gathered log-probabilities.

## Candidate: mixed PEFT checkpoint restoration (2026-10-02)

The same unpublished `codex/hf-sampled-policy-scores` checkout now supplements
native Transformers5.14 checkpoint loading for PEFT's mixed layout: `default`
at the root plus named adapters such as `ref/` in subdirectories. The native
loader scans subdirectories and skips the root when any subadapter exists.
`trl/trainer/base_trainer.py::_load_from_checkpoint` retains native loading and
then restores the root default adapter, preserving active/trainable selection.
It does not intervene in FSDP, DeepSpeed or full-model checkpoint loading.
`tests/test_peft_checkpoint_layout.py` reproduces saved policy/reference state
with an offline tiny GPT2 model and verifies exact weights and trainability.
The CPU regression passes in Torch2.13cu130, Transformers5.14.1, PEFT0.19.1.
GPU continuation and final immutable consumer adoption remain separate gates.
This is a generic checkpoint-layout fix, not a loss or recipe change. Retire
the supplement when the supported Transformers loader restores both locations.
R126 native BF16 LFM2.5-2.6B continuation now exits0 with132 tensors (policy,
optimizer, scheduler, RNG, frozen scores) and retained native evidence/credit/
correction exactly matching the uninterrupted second update. This is a bounded
diagnostic against a historical identity; final Posttrain qualification must use
the strengthened inherited-source fingerprint. No fork commit, distribution
publication or dependency-pin update is claimed.
All5 focused fork regressions subsequently pass using pytest in the exact
qualification image (offline CPU container,6.18s):
`python -m pytest -c /dev/null tests/test_grpo_generation_logprobs.py
tests/test_peft_checkpoint_layout.py -q`. Final post14 rerun passes5 tests in5.77s.
R129's strengthened-identity native precision/packing/schedule/recovery suite
exits0 over retained informative2.6B evidence. All four branches pass two applied
updates, independent objective/gradient/clipping references and exact full-state
continuation. BF16 records1/records2 saved adapters match exactly at both update
boundaries; the full-population continuation compares164 tensors exactly.
This does not qualify fresh all-FP16 collection, distributed execution or active
SAMPO. R128's sampler-provenance rejection remains retained negative evidence.

## Candidate: opt-in Transformers sampled-score receipts (2026-10-02)

Unpublished branch `codex/hf-sampled-policy-scores`, based on maintained commit
`d97a2cf619f94c7076a720116d75f85dfd62382b`; upstream ancestry and remotes remain
those recorded below. The clean candidate worktree is
`/home/hammad/projects/trl-engine-generation`. Current upstream GRPO source also
returns `None` for regular Transformers generation log probabilities; a source
and issue/PR search found no directly reusable opt-in receipt path.

`trl/trainer/grpo_trainer.py::_generate_single_turn` accepts the keyword-only
`return_generation_logprobs=False`. Opting in retains processed generation
scores and gathers the actual sampled token's FP32 log-softmax value after
temperature/processors/warpers, with the same EOS mask as token IDs. The default
path preserves its tensor generation result and returns no scores. Continuous
batching rejects the unsupported receipt request. vLLM keeps its existing native
receipts. This is a trace transport capability, not an objective or recipe change.

`tests/test_grpo_generation_logprobs.py` covers unequal EOS lengths, masked-out
vocabulary logits, independent score normalization in BF16/FP16/FP32, default
behavior and continuous-batching rejection. Focused command from this checkout:
`python -m pytest tests/test_grpo_generation_logprobs.py -q` (four pass in the
isolated Posttrain native runtime). Fresh real-model GPU generation/training and
native-trace integration remain release gates. Score retention temporarily holds
one vocabulary score tensor per generation step; qualify bounded token/batch
budgets before production use. Rebase this opt-in against the regular generation
and EOS extraction boundary, and retire it when upstream exposes equivalent
aligned processed-score receipts. No dependency pin or published release changes.

Fresh GPU transport qualification subsequently passes in Posttrain revision 36:
ordinary candidate TRL jobs collect native AutomationBench episodes, execute
three optimizer slots and save three verified checkpoints each. BF16 uses
LFM2.5 Thinking commit 95053d21d8e0b7ca99421a2127ae39c64f685ff3; FP16 uses
LFM2.5 Instruct df58c174f05ff733f83f8cae10ea9298224c8006, LoRA rank 8/alpha 16,
two-episode groups and 256 tokens per turn. Thinking truncates all episodes;
Instruct succeeds on all episodes. Thus all GRPO advantages/gradients are zero:
generation/trace/checkpoint transport passes, productive learning and resume
remain open. These are different variants, not a precision-parity comparison.
Receipts and exact source archives live outside Git under Posttrain's
fresh-trl-job-r36 qualification directory; the consumer plan records hashes.

This ledger records the maintained, generally reusable delta between
`carbonteq-ai/trl` and `huggingface/trl`. Model selections, environment policy,
job configuration, and qualification evidence remain in the consuming
Posttrain framework.

Fork status: `candidate`, version `1.12.0.post13`.
Post13 preserves token-local credit when sequence importance sampling is
combined with token-aligned advantages. Previously, differentiating the shared
sequence ratio averaged all advantages in the trajectory: opposite turn credit
could cancel completely. The corrected path keeps the same geometric sequence
ratio and clipping bounds, but differentiates each sampled action through its
own log-probability, as in GSPO-token. Scalar episode advantages retain their
existing behavior. This is an objective correction, not a change to rollout
grouping, optimizer scheduling, KL strength, or inference weight refresh.
Branch `codex/sampo-local-credit` starts at the immutable post12 release
`c4d0db051a7839fe1b1d587185fac33ba88c784f`. Regression gate:
`python -m pytest tests/test_sampo_precomputed_advantages.py tests/test_grpo_float16_loss.py`.
The focused tests cover opposing credit, masked tool tokens, signed clipping,
gradient accumulation, scalar compatibility, and the retained float16 behavior.
The shared GRPO loss also excludes masked tool/padding reference ratios before
KL exponentiation, preventing masked float32 overflow from producing NaN.
`expm1(delta) - delta` preserves small positive k3 values that direct subtraction
rounded to zero. These are numerically equivalent on scored tokens in exact
arithmetic; no KL estimator or coefficient is changed. The regression includes
112-nat masked gaps across sequence GRPO, DAPO, and CISPO, and small-gap KL
values and gradients. These guards do not clamp a genuinely large scored-token KL.
After active or dynamic sampling refills, the retained batch's token normalizer
now counts `completion_mask * tool_mask`, matching initial collection and the
loss numerator. Previously, tool-output tokens enlarged the denominator and
diluted token-normalized objectives. `tests/test_dapo_dynamic_sampling.py`
checks both refill strategies with sampled and excluded tokens; ordinary
single-turn counts stay unchanged.
Development publication and installed-wheel verification must complete before
the consumer pin changes; stable and live training qualification remain open.
Post12 makes float16 training safe for GRPO and RLOO: float16 logits are
scored in float32 on GRPO's full and chunked-logits paths and RLOO's, and the
GRPO loss takes float16 log-probabilities and entropies to float32 before its
KL, importance-ratio and masked-sum arithmetic, which overflowed to NaN on
masked multi-turn tokens. bfloat16 and float32 behavior is unchanged, and the
`vllm` extra is unchanged from post11. Branch `codex/fp16-loss-fp32`, on the
post11 release commit `3135b502d69956200d1c030a514470c351d2ee9f`.
Post11 adds optional oversampling to active sampling
(`active_sampling_oversample`, `active_sampling_oversample_refill`) so a long
multi-turn rollout round absorbs its usual share of zero-spread prompt groups
instead of paying for another serial refill round. Both default to `0`, which
keeps post10 behavior. It also adds `peft_reference` to GRPO and RLOO, so a run
that continues a trained LoRA adapter can keep the base model as its KL
reference instead of a frozen copy of the starting adapter. Its `vllm` extra is
unchanged from post10.
Post10 makes the single-process GRPO actor update cheaper for long agentic
episodes: each micro-batch is scored at its own real extent instead of the
generation batch's padding, decoder layers can be compiled individually,
gradient checkpointing can be limited to long micro-batches, and the vLLM
importance-sampling ratio can come from the training forward instead of a
separate no-grad pass. Its `vllm` extra pins CarbonTeq vLLM
`f09e4479123d348cee87d217c695a22f9b2daacc`, released as
`carbonteq-v0.29.1.dev4`, which carries the Uno integration and LFM2 DSpark.
Post9 packages native Uno policy-LoRA refresh, MoE-safe chunked GRPO scoring,
and rollout cache/speculation observability. Its `vllm` extra pins the exact
CarbonTeq Uno source-overlay commit
`37706e7d920abc97c705ffecee0919d64ef31485`, released as
`carbonteq-v0.26.1.dev1`; a generic upstream vLLM installation is not an
equivalent runtime dependency.
Post8 publishes the continuous-batched colocated request mode, session-owned
LoRA refresh, and async parity-probe routing described below. Its functional
implementation is `3cb133fd8ed685d2ddad5d729cbc4f894b9e1209`; the immutable
release commit and retained artifact digests are recorded after the build.
Post7 adds padding-free parity scoring for heterogeneous hybrid-model rows and
documents the native LFM LoRA namespace. The functional implementation is
`e3f49dc796d1013ff735bc383103ca552be51a34`; immutable release commit
`69012155b4a3fb2d8296692d0962a821273e650a` is tagged
`carbonteq-v1.12.0.post7`. Wheel SHA-256:
`6ba30192638c3d30cdd933558aa1684f5946684d1f5d843e88ead39fbf9a1efd`;
sdist SHA-256:
`6cae6e84014d45e458e48966ec121efede6173ef29b34cf8dd8e66f55d804b52`.
Posttrain retained-asset publisher `34361897003` passed exact-byte development
readback and clean installation.
Post6 consolidates the asynchronous rollout-session lifecycle, changed-weight
transfer fencing, checkpointed custom rollout scheduling, bounded agent
collection, and complete-group acknowledgement described below. Its immutable
release commit is `526e284922a0e4d92d7920916398d8be8d36aa85`, tagged
`carbonteq-v1.12.0.post6`. Wheel SHA-256:
`57aef51b31fa6e0bfbcd942bddd62bf995f5c2f82e3107bb91cdba7436a1366c`;
sdist SHA-256:
`68365d87107b1df3b2fe8227ab64afaceb37a9ce5fd3a8b3c5b6894d5e49d13e`.
Posttrain retained-asset publisher `34334889582` passed exact-byte
development-channel readback and clean installation. The test extras now
declare `pytest-asyncio`, so a clean contributor environment can execute the
async session regressions without an undeclared local dependency.

The last published development candidate is post5, source
`b9f3a09369d9cfa21950feef3e110e1fdf779c54`,
tag `carbonteq-v1.12.0.post5`. Retained-asset publisher `34224729623` passed
clean installation and exact-byte readback. Wheel SHA-256:
`1f42571c28e178bb292eb7b904940f0d0e4b0ccdf936b23b8bec9704190b6ecb`;
sdist: `ceb581cc5a3d7a4a8a34cbc1b7fbc64e7aba9e3c55a6508b4a14ce257d341bc9`.
Stable promotion remains pending GPU qualification.
Post5 consumes validated `retained_input_indices` from external rollouts before
reward calculation, preserving source identity and whole groups. Ordinary
single-process GRPO pads only scored tensors to its scheduled accumulation
window with zero credit and retained-row sequence-mean normalization. Active
sampling accepts partial/empty candidate rounds within its existing bound.
No rewards or native episodes are invented. Partial multi-process, multimodal,
fixed alternate objectives, fused loss, entropy bonus and auxiliary loss paths
remain unsupported. Files: `trl/trainer/rollout_admission.py`,
`trl/trainer/grpo_trainer.py`, `tests/test_rollout_admission.py`. Regression
coverage includes two actual trainer updates for GRPO and active sampling,
source-row identity, empty candidate rounds and gradients at microbatch 1/2/4.
Run `python -m pytest tests/test_rollout_admission.py tests/test_olmo3_grpo_config.py`.
Post11 adds `tests/test_dapo_dynamic_sampling.py` and
`tests/test_grpo_peft_reference.py` to that gate; post12 adds
`tests/test_grpo_float16_loss.py`.
The consuming GPU qualification remains open; do not infer throughput fixes.
Previous post4 commit: `19e6c89a18617f1bd6e6385212705a67f5434962`.
Post4 source branch: `codex/trl-parity-probe-bound`. It includes the trainer
initializer plumbing required by the post3 configuration surface; publication
and live GPU qualification remain open. Previous post3/post2 releases follow.
Post2 release commit: `95a787b6c04f91a5d485fd827d31b1e1fb67ae8e`.
Tag: `carbonteq-v1.12.0.post2` (retained GitHub prerelease).
Wheel SHA-256: `8b19cd7fad5a28cf9ced4a7fac93bfaaedaac154faf019a3d3dd6abeaaa45c26`.
Source SHA-256: `0f6407d8280d59b433ef28ed5d007ddde95bb064cd28f12661fa8e59ef2e67c9`.
GitHub asset digests match both build-once artifacts. Installed post2 wheel
passes CUDA native IW-OPD train/resume/export at accumulation 1 and 2.
Development publication: Posttrain run `34007394648` succeeded, including
clean installation and retained-byte readback. Stable promotion remains open.
Sixty-six IW-OPD tests passed before expanding the skip matrix; the expanded
map/streaming x accumulation 1/2/3 x generations 1/2 matrix passes all 12 cases.

Previous development candidate (not promoted): `1.12.0.post1`.
Release commit: `6a5532e2f51e4e1cdc8a891582514a50f68a775a`.
Tag: `carbonteq-v1.12.0.post1`.
Wheel SHA-256: `cf242fafdfe476b7b8a250b300d6cbd52f502410a4053f4a9bac3366287727c5`.
Source SHA-256: `1e7bae5ee846972be7763e66dbd0b1149d99fb44c51125e2499adf4773d2e127`.
Both hashes match GitHub's asset digests. Forty-five retained-feature tests pass
against the installed wheel, independent of source-checkout imports.
Development publisher: Posttrain Actions run `34006220244`; stable promotion
and runtime-image qualification remain open. The maintained
features from consumer pin `69cf80a7319079ec5523841553467e119ebc1cec` are integrated
on upstream v1.12.0. Current branch: `codex/trl-1.12-retained-features`.
Historical publication record: `trl==1.9.2.post8` was a published CarbonTeq
build, tagged at commit `9a219ce5a593d85fe6058025de211ce42267e6b6` as
`carbonteq-v1.9.2.post8`. Its exact wheel SHA-256 is
`9933755547f3d09e5abef195607e5d8b682d277a4fc1febce6bd2cd053140ca5` and its
source-distribution SHA-256 is
`c6e167ffafae776e5c9514e9a8777058c0c05835afe568caf4e063df962bb06c`.

## Upstream base

- Upstream repository: `https://github.com/huggingface/trl`
- Upstream base: `59c4a8e104413fa9f4ca1a54eaf2ff93c0f299be` (`v1.12.0`)
- CarbonTeq repository: `https://github.com/carbonteq-ai/trl`
- Historical release branch: `v1.9.2.post5-release` (published `1.9.2.post11`; the
  already-reserved `carbonteq-v1.9.2.post5` through `post7` tags name
  unrelated commits)
- Historical package release: `trl==1.9.2.post8`
- Historical release commit: `9a219ce5a593d85fe6058025de211ce42267e6b6`

The Posttrain dependency declaration and lockfile are the executable consumer
authority. A candidate capability is not published until its fork commit,
immutable release tag, package hashes, and clean-install verification exist.

## Maintained delta

### Float32 scoring and loss for float16 training (2026-09-29, post12)

Under float16 mixed precision the policy's logits are float16, and GRPO and
RLOO computed the per-token log-probabilities and entropies, and every loss
term derived from them, in that dtype. GRPO's chunked-logits path
(`logits_chunk_size`) calls the backbone and LM head directly, outside the
autocast wrapper of the model forward, and the full path applies the
log-softmax outside it, so neither returned float32. In `_compute_loss` the k3
KL term `exp(ref - logp) - (ref - logp) - 1` is then a float16 `exp`, infinite
once the log-ratio exceeds ln(65504) ~= 11.09. The completion or tool mask of a
multi-turn completion zeroes tool and environment tokens that the policy never
sampled, and whose log-ratio against the reference is unbounded, and an
infinite term times the zero mask is NaN, so the loss and all gradients were
NaN and the loss scaler skipped every step. A Posttrain LFM2.5-2.6B SAMPO run
continued from a trained adapter with the base model as KL reference skipped
all five fp16 updates this way. bfloat16 has float32's exponent range and never
overflowed.

GRPO now takes float16 logits to float32 before the log-softmax and entropy in
both scoring paths, and `_compute_loss` takes float16 policy, old and reference
log-probabilities and entropies to float32 before any loss arithmetic, so a
subclass or external scorer that still returns float16 is also safe (KL
estimators, token and sequence importance ratios, vLLM importance weights,
clipped policy term, masked sums, entropy bonus). RLOO's scorer does the same.
bfloat16 and float32 are unchanged. The float32 copy costs one chunk of
`logits_chunk_size` x vocabulary on the chunked path and one completion's
logits on the full path, only under float16. The fused Liger loss already
computes in float32 and is unchanged.

Files: `trl/trainer/grpo_trainer.py` (`_float32_if_half`),
`trl/trainer/rloo_trainer.py`. Regression test:
`tests/test_grpo_float16_loss.py` scores a tiny float16 Qwen3 through GRPO's
full and chunked paths and RLOO's (float32, equal to the float32 log-softmax of
the model's logits; bfloat16 unchanged), and runs the real GRPO `_compute_loss`
on float16 scores of a completion with a masked tool token whose reference
log-probability is 12 nats above the policy's, for the sequence-level (SAMPO)
and token-level (DAPO, CISPO) objectives: NaN on post11, finite float32 with
this change.

### Base-model KL reference for a trained adapter (2026-09-28, post11)

When `GRPOTrainer` (with `beta != 0`) or `RLOOTrainer` receives a model that
already carries a trained PEFT adapter, upstream adds a frozen `"ref"` adapter
copied from it, so the KL penalty and the logged `kl` measure distance from the
starting checkpoint. Posttrain continues runs from an earlier run's adapter
(`PeftModel.from_pretrained(base, adapter, is_trainable=True)`); each restart
reset the anchor to an already drifted policy.

`GRPOConfig.peft_reference` and `RLOOConfig.peft_reference` take
`"adapter_copy"` (default, upstream behavior) or `"base"`. With `"base"` no
`"ref"` adapter is created, and the existing reference path,
`use_adapter(model, adapter_name="ref" if "ref" in model.peft_config else None)`,
disables adapters, so reference log-probabilities come from the base model. A
new adapter created from `peft_config` starts at zero, so both values give the
base model there. Models without PEFT use `ref_model`, loaded from the policy's
own `name_or_path`, and ignore the setting; the vLLM importance-sampling ratio
compares the sampler with the current policy and never used the reference.
DPO and KTO keep their own reference-adapter options and are unchanged.

Files: `trl/trainer/grpo_config.py`, `trl/trainer/grpo_trainer.py`,
`trl/trainer/rloo_config.py`, `trl/trainer/rloo_trainer.py`,
`docs/source/peft_integration.md`. Regression test:
`tests/test_grpo_peft_reference.py` loads a non-zero LoRA adapter on a tiny
GPT-2 with `PeftModel.from_pretrained(..., is_trainable=True)` and shows that
`"base"` creates no `"ref"` adapter and yields reference log-probabilities equal
to the base model's, while the default still equals the starting adapter's.

### Active-sampling oversampling (2026-09-28, post11)

`GRPOTrainer._prepare_active_sampling_inputs` generates the target rows in the
first round, drops prompt groups whose rewards have no spread, and refills only
the synchronized number of missing rows. Every refill is a serial round; with
multi-turn agent episodes each one is a full episode wave for a few groups
while the inference engine idles. Measured on Posttrain's LFM2.5-2.6B SAMPO run
(24 prompts x 6 generations, about 88% of groups retained per round), most
updates needed two rounds and some three.

Two `GRPOConfig` fields, both counts of complete prompt groups per process and
both requiring `active_sampling=True`:

- `active_sampling_oversample`: the first round requests the target plus this
  many groups;
- `active_sampling_oversample_refill`: each refill round requests the missing
  groups plus this many, but never more than the first round (target plus
  `active_sampling_oversample`), so the first-round size is the largest
  concurrent rollout load.

Every round draws from the same bounded candidate pool
(`active_sampling_max_batches` target batches) and is cut to what remains of
it. Only a round that cannot even cover its missing rows fails, naming the pool;
the max-round limit and its error are unchanged. The cursor still advances by
synchronized amounts, so all processes request the same round size.
`NoAdmittedRollouts` rounds still count as generated. The batch is assembled
exactly as before, keeping the first target retained rows in candidate order;
surplus retained groups are discarded, never carried into a later update.
Oversampling therefore changes rollout cost and wall time, not which groups
are trained on. With both fields at `0` no request, metric, or error path
changes. When either is set, the trainer also records
`active_sampling/oversampled_groups` (groups generated beyond what each round
was missing), `active_sampling/discarded_groups`, and per round
`active_sampling/round_<n>_{requested,generated,retained}_groups`. These count
prompt groups; the older `candidate_groups_*` counters count rows.

Files: `trl/trainer/grpo_config.py`, `trl/trainer/grpo_trainer.py`,
`docs/source/grpo_trainer.md`. Regression tests in
`tests/test_dapo_dynamic_sampling.py` use fake generation and scoring (no GPU):
unchanged exact refill for three retention patterns, a first round that fills
the target, refills of missing plus `oversample_refill`, the first-round cap on
refills, pool cut and exhaustion, a round without admitted rollouts, metrics,
and configuration validation. `tests/test_rollout_admission.py` runs two real
trainer updates with `active_sampling_oversample=1` and checks each update
needs one round. The consumer must size its rollout concurrency (for colocated
vLLM, `max_num_seqs` through `vllm_engine_kwargs`) for the oversampled first
round; Posttrain checks this at job planning and trainer start.

### Actor-update cost for long agentic episodes (2026-09-26, post10)

Four independent, default-off-or-equivalent changes to `GRPOTrainer`:

- Real-extent micro-batch scoring. `_get_per_token_logps_and_entropies` trims
  each micro-batch to the longest real prompt and completion it contains
  (`_trim_to_real_tokens`) and pads the resulting per-token values back to the
  batch width (`_pad_completion`). Micro-batches previously inherited the whole
  generation batch's padding; on LFM2.5-2.6B VORTEX episodes that was a ~25K
  token row for ~9.7K real tokens. Masked positions are unchanged, so losses
  and metrics are identical.
- `GRPOConfig.compile_decoder_layers` compiles each gradient-checkpointing
  decoder layer with `torch.compile(dynamic=True)` at trainer construction.
  Measured on LFM2.5-2.6B LoRA at 9.7K tokens: 0.961 to 0.672 seconds per
  episode with unchanged peak memory.
- `GRPOConfig.gradient_checkpointing_min_tokens` disables checkpointing for
  micro-batches shorter than the threshold and re-enables it for longer ones.
  `None` keeps checkpointing everywhere.
- `GRPOConfig.vllm_importance_sampling_from_training_logps` defers the vLLM
  importance-sampling ratio to the training forward when the old policy equals
  the current one (a single optimizer step per generation batch). The no-grad
  old-log-prob pass is skipped; the ratio is computed from detached training
  log-probabilities, and its statistics are flushed once per accumulation
  boundary. Evaluation still computes the ratio eagerly.

Regression tests: `tests/test_grpo_trim_padding.py`,
`tests/test_grpo_deferred_importance_sampling.py`, and
`test_sampling_logps_none_yields_neutral_importance_ratio` in
`tests/test_grpo_trainer.py`, which now runs through both old-log-prob paths.
Live evidence: Posttrain VORTEX v5 LFM2.5-2.6B updates went from an 823-second
average (optimizer 373 seconds) to 278 seconds (optimizer 112 seconds) with
these options, per-layer compile, and DSpark rollout.

### Async full-policy and native Uno policy-LoRA refresh (2026-09-18, post9)

The candidate continuous-batched session supports full-policy CUDA-IPC refresh
and native policy-LoRA reload. When Uno is selected with policy LoRA, TRL
atomically rebuilds a rank-concatenated adapter whose low-rank delta equals the
current policy delta plus the fixed Uno delta. vLLM applies policy LoRA on
target and seed rows and the composite only on draft-noise rows.

The live K2 LoRA gate passed on RTX PRO across one real optimizer update:
policy version `0` to `1`, finite loss, nonzero trainable delta, 32/32 finite
sampled logprobs, stable tokens, and maximum logprob movement `0.0655067`.
Merged-bfloat16 LoRA materialization was rejected because realistic updates
quantized away. Full-policy changed-weight qualification remains open. This
capability is included in the post9 candidate and was not in post8.

### Rollout runtime metrics (2026-09-18, post9)

Both synchronous and continuous-batched colocated rollout paths retain
per-collection KV-cache peak usage, prefix-cache query/hit token counts and
their weighted hit rate, plus speculative draft and acceptance counters. The
async session resets metrics when admission opens and collects them after drain
but before sleep, so optimizer/update time cannot leak into rollout evidence.

### Continuous-batched colocated request mode (2026-09-09)

`GRPOConfig.vllm_request_mode="async"` now selects a lazily constructed
`AsyncLLM` for colocated LoRA rollouts. The engine is created on the owning
serving event loop and exposes the existing `AsyncVllmSession`; independently
arriving agent turns therefore enter vLLM's continuous scheduler instead of
waiting for a complete synchronous `LLM.generate()` wave. The ordinary
`"batch"` mode remains the compatibility default, and its synchronous API
fails clearly if a consumer selects async mode but does not use the session.

This mode deliberately supports only one trainer process, colocated inference,
and native LoRA synchronization. The trainer still saves the current adapter
before each collection. The session removes and reloads that adapter, resets
the prefix cache, fences the policy version, drains every admitted request, and
sleeps the engine before the optimizer can mutate actor state. It does not
define environment concurrency, rewards, group admission, or asynchronous
optimizer semantics; those remain consumer concerns.

Focused tests in `tests/test_vllm_generation.py` and
`tests/test_async_vllm_session.py` prove lazy loop ownership, LoRA refresh,
session reuse, admission/drain/sleep ordering, and rejection of the batch API.
Post8 packages this mode for Posttrain development qualification. A
changed-weight GRPO GPU update through the consumer path remains the stable
promotion gate.

### Asynchronous rollout session foundation (2026-09-08)

`trl/generation/async_vllm_session.py` introduces a narrow, trainer-owned
per-request vLLM session. It fences one synchronized policy version, admits
independent asynchronous requests, explicitly aborts and drains them, and only
then allows inference residency to sleep for an optimizer update. The session
does not own environments, rewards, worker processes, or actor computation.
It is the lifecycle foundation now selected by the unpublished continuous-
batched colocated request mode above.
`tests/test_async_vllm_session.py` proves independent completion,
policy-version fencing, abort, drain, sleep/wake ordering, and idempotent
shutdown with a deterministic async engine double. The selected vLLM 0.25.1
surface is checked by `tests/test_async_vllm_runtime_contract.py`.
`scripts/qualify_async_vllm_lifecycle.py` is the bounded real-engine gate. On
2026-09-08 it passed locally with `Qwen/Qwen2.5-0.5B-Instruct`, two resident
sequences, a 512-token context, and vLLM 0.25.1: one request was explicitly
cancelled, two collection rounds completed with sampled-token logprobs, and
the engine drained, slept, restored weights and KV cache in separate stages,
and shut down cleanly. This exposed and fixed two native lifecycle details:
the initial resident engine must not be woken, and a weights-only wake leaves
request scheduling paused until the KV cache is restored. Actor-to-engine
changed-weight parity remains open, so the consumer must retain the existing
actor/sampler parity gate before this can be promoted.

### Async trainer model-request drain (2026-09-08)

The experimental async GRPO and async distillation trainers now use a
two-phase rollout-worker notification around weight publication. Before vLLM
is paused, `prepare_model_update(next_version)` atomically closes admission for
new model requests and waits for already-admitted requests to finish. An
episode executing a tool is not cancelled or replayed; its next model request
waits at the closed gate. After weight transfer and vLLM resume,
`update_model_version(version)` publishes the new version and reopens request
admission. Top-level group admission is closed over the same interval.

The shared active-request counter and admission condition make the drain
acknowledged rather than a best-effort event check: a request cannot race from
the child process into vLLM after the trainer has observed a completed drain.
The trainer continues to own update timing and stale-sample policy. The worker
does not abort tool calls, discard samples, compute importance weights, or
change reward semantics. Equivalent lifecycle changes are retained in both
experimental trainers to avoid divergent update behavior.

`tests/experimental/test_async_grpo_trainer.py` proves the exact
prepare/pause/transfer/resume/publish order and that preparation blocks until
an admitted model request acknowledges completion. It also proves that a
weight-transfer exception leaves the prior model version authoritative and
never resumes inference or publishes/reopens the pending version; the error is
run-fatal and propagates to the trainer. The broader experimental
trainer suite remains subject to its optional Flash Attention `kernels`
runtime dependency. This local candidate is not part of the published post5
package; the changed-weight gate below qualifies its transfer boundary but not
a complete optimizer update or package publication.

### Async changed-weight parity gate (2026-09-09)

`scripts/qualify_async_vllm_changed_weight.py` is the bounded native NCCL
release gate left open by the lifecycle probe. It runs on a trainer GPU against
a separately launched `vllm serve` process, teacher-forces one actor-selected
token before and after changing the final normalization weight, sends the
changed tensor through async GRPO's production HTTP/NCCL clients, resets the
prefix cache, and requires the changed server log probability to match the
reference actor within an explicit tolerance. The server may be on another
host when both hosts expose mutually routable addresses. The accompanying
dstack task describes a two-node on-demand shape without embedding a local
checkout or machine-specific path.

The async control client now checks every HTTP response and uses explicit
timeouts. A rejected pause, resume, introspection, or weight-update request is
an exception rather than a false acknowledgement; focused client tests cover
this fail-closed boundary. The clients use ordinary Python logging so they can
run in a standalone qualification process without first initializing
Accelerate state. The shared vLLM control client also accepts a successful
empty response body, as returned by the server's prefix-cache reset endpoint,
instead of attempting to decode it as JSON.

Two exploratory single-GPU attempts on the local RTX 3070 Ti were rejected and
are not qualification evidence. The first confirmed that AsyncLLM's process
boundary does not support sending an arbitrary callable through the frontend;
the second used the supported NCCL transfer API and NCCL rejected assigning
both ranks to one device. The obsolete in-process topology was then replaced
by the production external-server topology. A two-node RunPod plan parsed
successfully on 2026-09-09 but had no matching clustered offer and was not
submitted, so it incurred no cloud workload.

The external-server gate passed on 2026-09-09 with the candidate source at
`2308ab41aeedc082e154734f33cfe44809b1fdea`. The actor ran on an RTX 3070 Ti
and the server ran on an RTX PRO 6000 Blackwell Workstation Edition using
`registry.carbonteq.com/carbonteq/posttrain-kind-online-rl-trl-py312@sha256:8230413ea572158e59e3f4099b218474d339869fb3eb1676ebaf23e35d35d03d`
with vLLM 0.25.1, Torch 2.11.0+cu130, and Transformers 5.14.1. Base
actor/server log-probability delta was `0.0022419691`; after transferring the
changed `model.norm.weight` tensor the delta was exactly `0.0`, while the
server log probability itself moved by `10.6749088764`. This proves both
numerical parity and that the server used the transferred weight rather than
returning an unchanged cached result.

The immutable slim runtime has no CUDA compiler. Its server therefore sets
`VLLM_USE_FLASHINFER_SAMPLER=0` explicitly. This does not disable FlashInfer
attention or NCCL transfer, and vLLM 0.25.1 already requires the native sampler
for this gate's `processed_logprobs` mode because FlashInfer sampling cannot
return post-top-k/top-p log probabilities. Production rollout-only sampling
must still benchmark the FlashInfer path in a runtime with its kernels
available; this qualification result is not evidence that disabling the
sampler is throughput-neutral for other modes.

`scripts/qualify_async_vllm_failure_boundary.py` exercises the corresponding
live fail-closed path against the same external server. After initializing the
real NCCL group, it deliberately requests `finish_weight_update` before
`start_weight_update`. On 2026-09-09 vLLM rejected the transition with HTTP
500; TRL prepared version 1 but published no version, its authoritative model
version remained 0, and the server's selected-token log probability was
exactly unchanged at `-1.2563054562` after explicit qualification cleanup.
This closes the single-rank live control-failure gate. It does not qualify
distributed multi-rank failure propagation, an optimizer update, or resume.

The qualification server is disposable. vLLM 0.25.1 retains an initialized
NCCL transfer group for the server lifetime, so a new probe process must use a
fresh server process. A failed harness attempt also showed that the native
client's server-initialization request runs in a background thread while the
trainer joins the NCCL store; if the server rejects initialization immediately,
the trainer can wait until the store timeout. Production initializes this group
once per server, but bounded initialization-failure propagation remains an
explicit distributed-runtime gate rather than a claimed result.

### Custom async worker consumption and recovery seam (2026-09-09)

The experimental async GRPO trainer now offers optional, backend-neutral hooks
for custom rollout workers to receive the group identity of every sample
actually dispatched to `training_step` and to save or restore JSON scheduling
state with the trainer checkpoint. The collator only transports group IDs:
Hugging Face dataloaders may prefetch and collate a later microbatch before the
learner uses it, so acknowledging in the collator incorrectly advances an
external task cursor. Duplicate group identities are preserved because one
microbatch may consume multiple siblings.

The trainer persists only the custom worker's declared scheduling metadata.
It does not serialize queues, environments, model requests, subprocesses, or
other live runtime state. Existing `AsyncRolloutWorker` prompt-index recovery
remains unchanged, and workers that do not implement the optional hooks retain
their prior behavior. Focused tests cover per-sample acknowledgement and custom
state save/load ordering. The Posttrain consumer must still enforce whole-group
checkpoint boundaries for algorithms whose replay cannot tolerate a partially
consumed group; this generic hook does not invent that algorithm policy.

### Native async agent rollout qualification (2026-09-09)

`scripts/qualify_async_agent_rollouts.py` exercises the original
`AsyncRolloutWorker` rather than Posttrain's custom producer. A local
Qwen3.5-2B vLLM server completed 16 groups of four trajectories with 64/64
successful `record_choice` tool calls and zero tool failures. With the same
model, prompt set, sampling controls, and 128-token cap, producer/server
concurrency 32 completed in 18.7395 seconds (3.4152 samples/s), versus 46.7045
seconds (1.3703 samples/s) at concurrency one: a 2.49x throughput increase and
27.965 seconds, or 59.9%, less wall time for this bounded workload.

The first live attempt exposed two standalone-lifecycle defects now covered by
regressions: parent worker logging depended on pre-existing Accelerate state,
and normal shutdown reported deliberately cancelled generation tasks as worker
failures under Python 3.13. Worker lifecycle logging is now independent of the
trainer and cancellation is suppressed only when the stop event is set; an
unexpected cancellation still propagates. This gate establishes tool-capable
async rollout behavior and concurrency benefit on one RTX 3070 Ti. It does not
establish a 2B learner optimizer update or linear scaling to 32 requests.

### Stable-base integration (2026-09-06)

The post1 CUDA lifecycle gate exposed a checkpoint recovery failure in the
upstream IW-OPD `_RepeatBatchDataLoader` optimization: Accelerate reconstructs
an ordinary CPU loader, losing both prepared-device placement and accumulation
repetition. Post2 keeps repetition in `RepeatSampler` or the existing iterable
dataset helper and returns the native prepared loader, matching the maintained
DistillationTrainer pattern. This trades repeated collation for correct resume;
generation still happens once per optimizer window. Map and streaming loader
regressions cover accumulation 1/2/3 and checkpoint skipping. Native tiny-model
CUDA IW-OPD at accumulation 1 and 2 completes two nonzero-gradient updates,
resumes checkpoint 1 to matching final weights, and exports/reloads/generates.
This is not a vLLM, LoRA, multi-rank GPU, or model-quality qualification.

The upstream generation-window correction supersedes our Liger 0.8.0 adaptation
at `7fe16760`. The new candidate requires Liger >=0.8.2 and passes the full
window count through the native kernel API. It does not normalize twice.
The same numerical and two-rank gradient regressions are retained; only their
mock kernel follows the new argument contract.

The new upstream vLLM weight-transfer iterator/packed server API remains intact.
Weight namespace prefixes are applied before metadata and tensor iteration;
LoRA-only sync still exports only the adapter. Full-weight level-2 wake restores
the current actor, never the initial checkpoint through `reload_weights`.
Bounded request waves, raw parity probes, exact-token IW-OPD, sampling controls,
active sampling, memory-bounded projection, and MTP/KV metrics remain maintained.
The obsolete `use_binary` server argument was removed from the raw parity probe.

Upstream's NaN sampling-logprob exclusion is combined with our globally
token-weighted metrics. Upstream's differentiable entropy bonus must remain
differentiable in both chunked and ordinary scoring. Consumer state is in
`docs/tooling/trl/README.md` and `docs/plan/gdpo-capo-dual-backend-support.md`.

The fork keeps the following behavior on top of upstream 1.12.0:

- vLLM request waves and explicit resident sequence/token caps so a large
  logical rollout batch does not become an unbounded scheduler burst;
- native MTP and guarded vLLM engine configuration, with per-generation
  speculative-decoding counters accumulated into trainer metrics;
- TurboQuant KV-cache compatibility at the vLLM boundary without changing
  trainable actor weights;
- composite model weight-name prefixes and native LoRA-only synchronization,
  including compatible sleep/wake behavior for colocated vLLM;
- a mandatory first-rollout actor/sampler log-probability parity gate, with a
  globally token-weighted tolerance;
- separate raw actor/sampler parity and processed behavior-policy evidence:
  vLLM teacher-forces a bounded prompt/completion probe for the synchronization
  gate, while sampled post-processor log probabilities remain available to
  token-level TIS;
- bounded DAPO dynamic sampling, configurable reward scaling, correct exclusion
  of truncated completions from group statistics, and advantage diagnostics;
- bounded active sampling that requests only the synchronized number of missing
  prompt groups, plus a first-class `Olmo3GRPOConfig` for the published
  model-agnostic OlmoRL recipe with immutable objective-defining settings;
- optional token-aligned precomputed advantages for agentic estimators without
  moving environment ownership into TRL;
- exact-token external rollout hooks and source-row preservation for
  `IWOPDTrainer`;
- IW-OPD support for sparse environment masks, cached rollout log-probabilities,
  LoRA-only vLLM synchronization, speculative configuration, and engine kwargs;
- complete behavior-policy sampling for IW-OPD: top-p, top-k, min-p,
  repetition penalty, and additional transformers/vLLM generation arguments
  such as presence penalty are represented by `IWOPDConfig`, retained by
  `IWOPDTrainer`, and forwarded to both generation engines;
- IW-OPD validates required student, teacher, and externally supplied
  behavior-policy log probabilities before constructing an importance weight,
  so an invalid rollout or actor state fails at the owning numerical boundary
  with the affected-token count rather than surfacing later as an opaque
  aggregate non-finite loss;
- IW-OPD validates the token loss after combining those finite inputs and
  reports the student, teacher, behavior-policy, advantage, and weight ranges
  when float32 reduction overflows;
- IW-OPD recomputes `num_items_in_batch` from buffered completion labels after
  on-policy generation. The base Trainer count observes the prompt-only raw
  batch and is zero for a fully on-policy window; carrying the post-generation
  count prevents a finite token-loss sum from being divided by zero;
- memory-bounded log-probability projection for GRPO policy/reference scoring;
- compatibility with the Posttrain runtime's `datasets>=4.6.1,<4.7` constraint.

Upstream 1.9.2 already contains the corrected DAPO loss normalizer,
truncated-completion normalization, cross-rank metric aggregation, and the
IW-OPD trainer split. Those behaviors are not duplicated as fork patches.

## Ownership and semantics

`GRPOTrainer` owns GRPO-family policy updates, including the fork's DAPO
controls. `IWOPDTrainer` owns Posttrain's verifier-driven on-policy
distillation. The stable upstream `DistillationTrainer` remains the
full-vocabulary distillation API and is not extended with environment rollout
semantics.

The external IW-OPD rollout callback returns exact prompt/completion token IDs,
sampling log-probabilities, a completion loss mask, and optional unique rollout
IDs. Tool and environment tokens may remain in the completion sequence for
causal context while the mask excludes them from the update. Returned sampling
log-probabilities are stored at full sequence width so IW-OPD advantages remain
aligned after prompt slicing.

Native MTP accelerates rollout generation through a model-provided draft head;
it does not add an MTP auxiliary training loss. TurboQuant applies only to the
rollout KV cache. LoRA-only synchronization requires colocated vLLM and a PEFT
student; the base model remains immutable while the active adapter is refreshed.

DAPO dynamic sampling remains opt-in, bounded, and group-preserving. Truncated
completions may be masked from the update and are excluded from the group mean
and standard deviation when configured. Scalar verifier components remain a
single reward before DAPO normalization; component metrics are diagnostic, not
independent objectives.

The actor/sampler gate compares like with like. Sampling temperature, top-p,
top-k, repetition, and presence processors intentionally alter behavior-policy
log probabilities, so those values are not compared directly with raw actor
logits. `VLLMGeneration.score_completion_logprobs` teacher-forces a
deterministic, token-bounded probe through vLLM prompt-logprob collection;
`GRPOTrainer` recomputes the same raw actor values at temperature 1. The
existing processed delta remains the TIS input and diagnostic. Truncated or
masked rows are excluded from the parity probe.

The one-time raw-parity probe also has an independent prompt-plus-completion
sequence bound. It left-truncates only the probe prompt and sends that exact
bounded context to both vLLM and the actor. Actor recomputation runs only over
the selected probe rows, rather than the full padded rollout batch. Each probe
row is scored independently without synthetic padding. Padding prompts and
completions to separate batch maxima can nearly double the actor sequence width
and changes recurrent/convolutional model state even when the attention mask is
zero. A retained LFM2.5 AutomationBench trajectory measured `0.00658` mean
selected-token delta unpadded and `0.06207` after 2,700 leading pad tokens,
which falsely exceeded the `0.05` weight-parity limit. This keeps
the synchronization gate meaningful while preventing a safety check from
materializing an unrelated production-sized actor forward; rollout and update
sequences are unchanged.

## Compatibility constraints

- Package baseline: Python 3.10+, Transformers as declared by upstream 1.12.0,
  and vLLM `>=0.19.0,<=0.27.1`. Broader upstream support does not extend
  Posttrain's model/runtime qualification beyond its selected 0.25.1 runtime.
- Posttrain qualification target: Python 3.13, Torch 2.11, Transformers 5.14,
  vLLM 0.25.1, PEFT 0.19, Liger >=0.8.2, and `datasets>=4.6.1,<4.7`.
- External vLLM server mode must receive equivalent engine settings at server
  launch; colocated-only settings are rejected where equivalence is impossible.
- `vllm_weight_sync_mode="lora"` is colocated-only.
- `distillation_objective="iw_opd"` is fully on-policy and requires fresh
  rollout log-probabilities aligned to the exact sampled tokens.
- `IWOPDConfig.generation_kwargs` may override its declared generation controls
  on both local transformers and vLLM paths. A consumer that selects a control
  must use a compatible engine; unsupported engine parameters fail at the
  engine boundary rather than being silently discarded.
- TurboQuant and MTP are configured and qualified independently before their
  combination is promoted.

## Regression tests

Stable-base candidate evidence (2026-09-06): 106 tests passed across
`test_liger_window_normalization.py`, `test_vllm_generation.py`,
`test_dapo_dynamic_sampling.py`, `test_sampo_precomputed_advantages.py`, and
`experimental/test_iw_opd_trainer.py`. The latter includes native trainer
execution and post-generation item-count/finite-loss regressions. Fourteen
additional GRPO parity/projection/truncation tests passed. Twenty config,
version-boundary, and client parsing tests are retained. Framework adapter
checks: 26 passed against this source. These do not replace the real colocated
vLLM/runtime-image qualification gate or establish publication.

Run the focused maintained-delta suite from this repository:

    uv run pytest -q \
      tests/test_vllm_generation.py \
      tests/test_dapo_dynamic_sampling.py \
      tests/test_sampo_precomputed_advantages.py \
      tests/experimental/test_iw_opd_trainer.py

Float16 scoring and loss arithmetic (post12) are covered by:

    uv run pytest -q tests/test_grpo_float16_loss.py

Active sampling, including post11 oversampling, is covered by:

    uv run pytest -q \
      tests/test_dapo_dynamic_sampling.py \
      tests/test_rollout_admission.py \
      tests/test_olmo3_grpo_config.py

Run the GRPO selections that cover synchronization, parity, truncation,
advantages, and projection:

    uv run pytest -q tests/test_grpo_trainer.py \
      -k 'policy_parity or importance_sampling or truncated or advantage or logits_chunking'

The Uno/K2 candidate also carries MoE router auxiliary loss through the
chunked-logit path. The backbone returns hidden states and router logits once;
the LM head is still evaluated in bounded chunks, while the standard
Transformers load-balancing function derives the auxiliary loss. The focused
`test_logits_chunking_preserves_router_aux_loss` regression compares chunked
and unchunked policy log-probabilities and auxiliary loss. MoE detection uses a
positive `num_experts_per_tok`, not the mere presence of an
`output_router_logits` config field. This matters for K2-Horizon: the pinned 7B
checkpoint declares zero experts but exposes that generic field, and therefore
must not receive a nonexistent router objective.

The raw-parity candidate specifically changes
`trl/generation/vllm_generation.py`, `trl/trainer/grpo_config.py`, and
`trl/trainer/grpo_trainer.py`; its regression coverage is in
`tests/test_vllm_generation.py`, `tests/test_vllm_client_server.py`, and
`tests/test_grpo_trainer.py`. Run:

    uv run pytest -q \
      tests/test_grpo_trainer.py \
      tests/test_vllm_generation.py \
      tests/test_vllm_client_server.py \
      -k 'policy_parity or extract_actual_prompt_logprobs or score_completion_logprobs'

Before publication, the exact candidate wheel must also pass a real colocated
LoRA canary that records finite raw parity below the configured tolerance,
independent processed TIS evidence, one optimizer update, and adapter-only
artifacts.

The bounded-sequence parity correction is covered by
`test_vllm_policy_parity_probe_bounds_each_sequence_and_left_truncates_prompt`
and the associated configuration validation in `tests/test_grpo_trainer.py`.

Launch a vLLM server on one GPU:

    VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen2.5-0.5B-Instruct \
      --host 0.0.0.0 --port 8000 --dtype half --enforce-eager \
      --max-model-len 512 --max-num-seqs 2 \
      --weight-transfer-config '{"backend":"nccl"}' \
      --logprobs-mode processed_logprobs

Then run the gate on a distinct trainer GPU that can reach the server and can
itself be reached by the server's NCCL rank:

    python scripts/qualify_async_vllm_changed_weight.py \
      --model Qwen/Qwen2.5-0.5B-Instruct \
      --server-url http://SERVER_IP:8000 --trainer-device cuda:0

Use a fresh server process, then run the live fail-closed gate from the trainer
GPU:

    python scripts/qualify_async_vllm_failure_boundary.py \
      --model Qwen/Qwen2.5-0.5B-Instruct \
      --server-url http://SERVER_IP:8000 --trainer-device cuda:0

Then run Ruff, the complete TRL test suite, and the Posttrain adapter contract
tests. Publication is manual from Posttrain's repository-scoped retained-asset
candidate workflow: it downloads the immutable GitHub Release assets, verifies
their supplied SHA-256 values, uploads the exact bytes only to
`carbonteq/dev`, proves development-channel readback, and retains a clean
install receipt. After Posttrain candidate qualification, its separate
repository-owned promotion workflow re-verifies those same bytes and transfers
them server-side to `carbonteq/stable`. Forks do not receive release runners
or execute fork-controlled publication workflows.

## Rebase procedure

1. Fetch `upstream` and create a fresh `codex/` branch from the intended stable
   tag, never from an unreleased moving branch.
2. Inventory each maintained behavior against upstream and drop any patch whose
   semantics and regression coverage are now upstream.
3. Reapply shared vLLM lifecycle changes before trainer-specific hooks.
4. Port on-policy distillation behavior to the current upstream trainer owner;
   do not restore removed APIs merely to avoid adapting the consumer.
5. Run focused tests after each behavior group, then the full suite and
   Posttrain contract tests.
6. Update this base, constraints, release tag, and consumer documentation before
   publication.

## Publication checklist

Before updating Posttrain:

1. finish the clean fork commit and push it;
2. build the candidate TRL version from the immutable release commit;
3. record wheel and source hashes;
4. create and verify the immutable CarbonTeq tag and release;
5. use Posttrain's manual retained-asset candidate workflow to upload the
   exact artifacts only to `carbonteq/dev` and prove their readback;
6. verify a clean development-index install imports the expected version and
   IW-OPD API;
7. materialize the Posttrain candidate lock and run its CPU contracts and
   selected GPU canaries;
8. use Posttrain's separate promotion workflow to move the unchanged,
   hash-verified artifacts to `carbonteq/stable`;
9. update the Posttrain stable dependency, lockfile, fork consumer page, and
   release receipt.
