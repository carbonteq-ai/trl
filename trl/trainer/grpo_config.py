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
import warnings
from dataclasses import dataclass, field
from typing import Any

import torch

from .base_config import _BaseConfig


@dataclass
class GRPOConfig(_BaseConfig):
    r"""
    Configuration class for the [`GRPOTrainer`].

    This class includes only the parameters that are specific to GRPO training. For a full list of training arguments,
    please refer to the [`~transformers.TrainingArguments`] documentation. Note that default values in this class may
    differ from those in [`~transformers.TrainingArguments`].

    Using [`~transformers.HfArgumentParser`] we can turn this class into
    [argparse](https://docs.python.org/3/library/argparse#module-argparse) arguments that can be specified on the
    command line.

    Parameters:
        > Parameters that control the model and reference model

        model_init_kwargs (`str` or `dict[str, Any]`, *optional*):
            Keyword arguments for [`~transformers.AutoModelForCausalLM.from_pretrained`], used when the `model`
            argument of the [`GRPOTrainer`] is provided as a string. The `revision` value is also used when loading the
            processing class.
        trust_remote_code (`bool`, *optional*, defaults to `False`):
            Whether to allow loading models and tokenizers that ship custom Python code from the Hub. Forwarded to
            [`~transformers.AutoModelForCausalLM.from_pretrained`] and [`~transformers.AutoProcessor.from_pretrained`].
            Also applied to reward-model and reward-tokenizer loads.
        router_aux_loss_coef (`float`, *optional*):
            Coefficient of the load-balancing auxiliary loss for Mixture-of-Experts (MoE) models, added to the training
            loss with this weight. When not set, the value declared by the model config is used. Set to `0.0` to
            disable it. Fails when used with a non-MoE model.
        disable_dropout (`bool`, *optional*, defaults to `False`):
            Whether to disable dropout in the model. This is useful for training with a reference model, as it prevents
            the model from generating different logprobs for the same input.
        cast_lm_head_to_fp32 (`bool`, *optional*, defaults to `False`):
            Whether to cast the language modeling head of the policy and reference models to float32. As recommended by
            the [ScaleRL](https://huggingface.co/papers/2510.13786) recipe. This flag is only supported when the model
            has untied word embedding and language modeling head layers i.e. `tie_word_embeddings` in the model config
            is False.

        > Parameters that control the data preprocessing

        remove_unused_columns (`bool`, *optional*, defaults to `False`):
            Whether to only keep the columns `"prompt"` and `"environment"` in the dataset. If you use a custom reward
            function that requires any column other than `"prompts"` and `"completions"`, you should keep this to
            `False`.
        num_generations (`int`, *optional*, defaults to `8`):
            Number of generations per prompt to sample. The effective batch size (num_processes * per_device_batch_size
            * gradient_accumulation_steps) must be evenly divisible by this value.
        num_generations_eval (`int`, *optional*):
            Number of generations to sample during evaluation. This allows using fewer generations during evaluation to
            save computation. If `None`, uses the value of `num_generations`.
        max_completion_length (`int` or `None`, *optional*, defaults to `512`):
            Maximum length of the generated completion. With `tools` or `environment_factory`, it caps the whole
            multi-turn completion after the prompt (all model turns plus tool results), unlike [`AsyncGRPOConfig`],
            where it caps each turn.
        ds3_gather_for_generation (`bool`, *optional*, defaults to `True`):
            This setting applies to DeepSpeed ZeRO-3. If enabled, the policy model weights are gathered for generation,
            improving generation speed. However, disabling this option allows training models that exceed the VRAM
            capacity of a single GPU, albeit at the cost of slower generation. Disabling this option is not compatible
            with vLLM generation.
        shuffle_dataset (`bool`, *optional*, defaults to `True`):
            Whether to shuffle the training dataset.
        pad_to_multiple_of (`int` or `str`, *optional*, defaults to `"auto"`):
            If set, the prompts ids and completions ids will be padded to a multiple of this value. `"auto"` pads to a
            multiple of 128 on Neuron (AWS Trainium), which compiles once per input shape, and with SDPA attention on
            NVIDIA GPUs of compute capability 9.x or 10.x (H100, B200), where cuDNN keeps a graph per input shape in
            host memory. It does not pad elsewhere.

        > Parameters that control generation

        generation_batch_size (`int`, *optional*):
            Batch size to use for generation. If `None`, it defaults to the effective training batch size:
            `per_device_train_batch_size * num_processes * steps_per_generation`. In other words, there is one
            generation batch processed per optimization step. Mutually exclusive with `steps_per_generation`.
        steps_per_generation (`int`, *optional*):
            Number of steps per generation. If `None`, it defaults to `gradient_accumulation_steps`. Mutually exclusive
            with `generation_batch_size`.
        temperature (`float`, *optional*, defaults to `1.0`):
            Temperature for sampling. The higher the temperature, the more random the completions.
        top_p (`float`, *optional*, defaults to `1.0`):
            Float that controls the cumulative probability of the top tokens to consider. Must be in (0, 1]. Set to
            `1.0` to consider all tokens.
        top_k (`int`, *optional*, defaults to `0`):
            Number of highest probability vocabulary tokens to keep for top-k-filtering. If `0`, top-k-filtering is
            disabled and all tokens are considered.
        min_p (`float`, *optional*):
            Minimum token probability, which will be scaled by the probability of the most likely token. It must be a
            value between `0.0` and `1.0`. Typical values are in the `0.01-0.2` range.
        generation_kwargs (`dict[str, Any]`, *optional*):
            Additional keyword arguments to pass to [`~transformers.GenerationConfig`] (if using transformers) or
            `SamplingParams` (if using vLLM) when sampling completions. This can be used to further customize the
            generation behavior, such as setting `suppress_tokens`, `num_beams`, etc. If it contains keys that conflict
            with the other generation parameters (like `min_p`, `top_p`, etc.), they will override them.
        chat_template_kwargs (`dict[str, Any]`, *optional*):
            Additional keyword arguments to pass to the `apply_chat_template` function when generating completions.
        repetition_penalty (`float`, *optional*, defaults to `1.0`):
            Float that penalizes new tokens based on whether they appear in the prompt and the generated text so far.
            Values > `1.0` encourage the model to use new tokens, while values < `1.0` encourage the model to repeat
            tokens.
        cache_implementation (`str`, *optional*):
            Implementation of the cache method for faster generation when `use_vllm` is set to `False`.

        > Parameters that control generation acceleration powered by vLLM

        use_vllm (`bool`, *optional*, defaults to `False`):
            Whether to use vLLM for generating completions. If set to `True`, the trainer will use vLLM for generation
            instead of the default model.generate(). Requires `vllm` to be installed.
        vllm_mode (`str`, *optional*, defaults to `"colocate"`):
            Mode to use for vLLM integration when `use_vllm` is set to `True`. Must be one of `"server"` or
            `"colocate"`.

            - `"server"`: The trainer will send generation requests to a separate vLLM server. Make sure a vLLM server
              is running (start with `vllm serve`).
            - `"colocate"`: vLLM will run in the same process and share the training GPUs. This avoids the need for a
              separate server but may cause resource contention with training.
        vllm_model_impl (`str`, *optional*, defaults to `"vllm"`):
            Model implementation to use for vLLM. Must be one of `"transformers"` or `"vllm"`. `"transformers"`: Use
            the `transformers` backend for model implementation. `"vllm"`: Use the `vllm` library for model
            implementation.
        vllm_enable_sleep_mode (`bool`, *optional*, defaults to `False`):
            Enable vLLM sleep mode to offload weights/cache during the optimizer step. Keeps GPU memory usage low, but
            waking the engine adds host–device transfer latency.
        vllm_speculative_config (`dict`, *optional*):
            Engine-level speculative decoding configuration for colocated vLLM. For example,
            `{"method": "qwen3_next_mtp", "num_speculative_tokens": 2}` enables native MTP on a compatible Qwen
            model. This is ignored in server mode, where speculative decoding belongs to the separately launched
            server.
        vllm_engine_kwargs (`dict`, *optional*):
            Additional colocated vLLM `LLM` engine arguments that TRL does not expose directly, such as
            `{"skip_mm_profiling": True}` for a text-only run of a multimodal model. Keys already controlled by TRL
            cannot be overridden. This is ignored in server mode, where engine arguments belong to the server.
        vllm_weight_name_prefix (`str`, *optional*):
            Prefix added to every training-model parameter name before synchronizing weights into vLLM. This supports
            text-only training models whose vLLM implementation retains a composite-model namespace, such as
            `"language_model."`. The prefix must end with `"."`.
        vllm_weight_sync_mode (`str`, *optional*, defaults to `"full"`):
            Colocated weight synchronization mode. `"full"` synchronizes merged model parameters. `"lora"` keeps
            vLLM's base weights unchanged and dynamically reloads the active PEFT LoRA adapter. Use `"lora"` for
            QLoRA policies because packed 4-bit parameter storage is not a full-precision weight tensor.
        vllm_structured_outputs_regex (`str`, *optional*):
            Regex for vLLM structured outputs. If `None` (default), structured outputs is disabled.

        > Parameters that control the vLLM server (only used when `vllm_mode` is `"server"`)

        vllm_server_base_url (`str`, *optional*):
            Base URL for the vLLM server (e.g., `"http://localhost:8000"`). If provided, `vllm_server_host` and
            `vllm_server_port` are ignored.
        vllm_server_host (`str`, *optional*, defaults to `"0.0.0.0"`):
            Host of the vLLM server to connect to. Ignored if `vllm_server_base_url` is provided.
        vllm_server_port (`int`, *optional*, defaults to `8000`):
            Port of the vLLM server to connect to. Ignored if `vllm_server_base_url` is provided.
        vllm_server_timeout (`float`, *optional*, defaults to `240.0`):
            Total timeout duration in seconds to wait for the vLLM server to be up. If the server is not up after the
            timeout, a `ConnectionError` is raised.
        vllm_group_port (`int`, *optional*, defaults to `51216`):
            Port number for the weight update group. This is used to communicate with the vLLM server. Unless the port
            is occupied, there is no need to change it.

        > Parameters that control colocated vLLM execution (only used when `vllm_mode` is `"colocate"`)

        vllm_gpu_memory_utilization (`float`, *optional*, defaults to `0.3`):
            Control the GPU memory utilization for vLLM. This setting only applies when `vllm_mode` is set to
            `"colocate"`. If you are using `vllm_mode="server"`, this parameter must be passed separately when
            launching the vLLM server via the `--vllm_gpu_memory_utilization` flag.
        vllm_max_model_length (`int`, *optional*):
            Context window for vLLM. Set it to at least the maximum prompt length in the dataset plus
            `max_completion_length`; if omitted, it is inferred from the model config.
        vllm_tensor_parallel_size (`int`, *optional*, defaults to `1`):
            Control the tensor parallel size for vLLM. This setting only applies when `vllm_mode` is set to
            `"colocate"`. If you are using `vllm_mode="server"`, this parameter must be passed separately when
            launching the vLLM server via the `--vllm_tensor_parallel_size` flag.

        > Parameters that control the training

        beta (`float`, *optional*, defaults to `0.0`):
            KL coefficient. If `0.0` (default), the reference model is not loaded, reducing memory usage and improving
            training speed. [DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement
            learning](https://huggingface.co/papers/2501.12948) use a value of `0.001`.
        peft_reference (`str`, *optional*, defaults to `"adapter_copy"`):
            Reference policy for the KL penalty when the trainer receives a model that already carries a trained PEFT
            adapter (for example one loaded with `PeftModel.from_pretrained(..., is_trainable=True)`) and `beta` is
            non-zero. `"adapter_copy"` freezes a copy of the starting adapter as a `"ref"` adapter, so the penalty and
            the logged `kl` measure distance from the starting checkpoint. `"base"` creates no `"ref"` adapter and
            computes reference log-probabilities with adapters disabled, so they measure distance from the base model.
            A new adapter created from `peft_config` starts at zero, so both choices give the base model there. Models
            without PEFT use `ref_model` and ignore this setting.
        num_iterations (`int`, *optional*, defaults to `1`):
            Number of iterations per batch (denoted as μ in the algorithm).
        epsilon (`float`, *optional*, defaults to `0.2`):
            Epsilon value for clipping.
        delta (`float`, *optional*):
            Enables the upper clipping bound in two-sided GRPO loss when set to a float. If `None` (default), standard
            GRPO clipping is used. Recommended to be greater than `1 + ε` when enabled. This method is introduced in
            the [INTELLECT-2 tech report](https://huggingface.co/papers/2505.07291).
        epsilon_high (`float`, *optional*):
            Upper-bound epsilon value for clipping. If not specified, it defaults to the same value as the lower-bound
            specified in argument `epsilon`. Paper [DAPO](https://huggingface.co/papers/2503.14476) recommends `0.28`.
            When used with `loss_type='cispo'`, this corresponds to the ε_max param specified in the [ScaleRL
            paper](https://huggingface.co/papers/2510.13786) and it defaults to the recommended value `5.0`.
        sapo_temperature_neg (`float`, *optional*, defaults to `1.05`):
            Temperature for tokens with non-positive advantage scores used in the `sapo` loss function. This parameter
            is introduced in the [Soft Adaptive Policy Optimization paper](https://huggingface.co/papers/2511.20347).
        sapo_temperature_pos (`float`, *optional*, defaults to `1.0`):
            Temperature for tokens with positive advantage scores used in the `sapo` loss function. This parameter is
            introduced in the [Soft Adaptive Policy Optimization paper](https://huggingface.co/papers/2511.20347).
        vespo_k_pos (`float`, *optional*, defaults to `2.0`):
            k parameter for positive advantages, it is the power exponent in the VESPO loss. Controls how aggressively
            we down-weight samples with low importance weights (when the importance sampling ratio < 1).
        vespo_lambda_pos (`float`, *optional*, defaults to `3.0`):
            lambda parameter for positive advantages, it is the decay factor in the VESPO loss. Controls how
            aggressively we down-weight samples with high importance weights (when the importance sampling ratio > 1).
        vespo_k_neg (`float`, *optional*, defaults to `3.0`):
            k parameter for negative advantages, it is the power exponent in the VESPO loss. Controls how aggressively
            we down-weight samples with low importance weights (when the importance sampling ratio < 1).
        vespo_lambda_neg (`float`, *optional*, defaults to `2.0`):
            lambda parameter for negative advantages, it is the exponential decay factor in the VESPO loss. Controls
            how aggressively we down-weight samples with high importance weights (when the importance sampling ratio >
            1).
        importance_sampling_level (`str`, *optional*, defaults to `"token"`):
            Controls whether importance sampling ratios are computed at the `"token"` or `"sequence"` level. `"token"`
            keeps the raw per-token log-probability ratios (one weight per token). `"sequence"` averages the
            log-probability ratios across valid tokens to produce a single ratio per sequence. The [GSPO
            paper](https://huggingface.co/papers/2507.18071) shows that sequence-level sampling often yields more
            stable training and better alignment with sequence-level rewards.
        reward_weights (`list[float]`, *optional*):
            Weights for each reward function. Must match the number of reward functions. If `None`, all rewards are
            weighted equally with weight `1.0`.
        multi_objective_aggregation (`str`, *optional*, defaults to `"sum_then_normalize"`):
            Method to aggregate multiple reward functions. Supported values are:

            - `"sum_then_normalize"` (default): First sums the weighted rewards from each reward function, then applies
              reward scaling/normalization as specified by `scale_rewards` (see `scale_rewards` for details).
            - `"normalize_then_sum"`: First normalizes/scales each reward function across generations (within each
              group), then sums the normalized rewards using the specified weights. The aggregated reward is then
              normalized at the batch level when forming advantages. This is the suggested approach from the paper
              [GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL
              Optimization](https://huggingface.co/papers/2601.05242).
        scale_rewards (`str` or `bool`, *optional*, defaults to `"group"`):
            Specifies the scaling strategy for rewards. Supported values are:

            - `True` or `"group"` (default): rewards are scaled by the standard deviation within each group, ensuring
              unit variance within a group.
            - `"batch"`: rewards are scaled by the standard deviation across the entire batch, as recommended in the
              [PPO Lite paper](https://huggingface.co/papers/2508.08221).
            - `False` or `"none"`: no scaling is applied. The [Dr. GRPO
              paper](https://huggingface.co/papers/2503.20783) recommends not scaling rewards, as scaling by the
              standard deviation introduces a question-level difficulty bias.
        loss_type (`str`, *optional*, defaults to `"dapo"`):
            Specifies the loss formulation to use. Supported values are:

            - `"grpo"`: Aggregates token-level losses by normalizing over sequence length. Not recommended due to
              length bias—this approach tends to prefer shorter completions with positive advantages and longer ones
              with negative advantages.
            - `"dr_grpo"`: Aggregates token-level losses by normalizing with a global constant. This method was
              introduced in the [Dr. GRPO paper](https://huggingface.co/papers/2503.20783) to eliminate length bias.
              The value of the constant corresponds to `max_completion_length`.
            - `"dapo"` (default): Aggregates token-level losses by normalizing with the number of active token in the
              global accumulated batch. This method was introduced in the [DAPO
              paper](https://huggingface.co/papers/2503.14476) to eliminate length bias.
            - `"bnpo"`: Aggregates token-level losses by normalizing with the number of active token in the local
              batch. Note that normalization is performed over the local batch only, so results may slightly vary
              depending on the local batch size, despite a constant effective batch size. When using
              `per_device_train_batch_size==1`, the loss is equivalent to the GRPO loss.
            - `"cispo"`: Clips the importance sampling weights instead of the advantage scaled importance weights. The
              clipped weights are then multiplied with the advantages and policy model's log probs. Individual token
              losses are aggregated by normalizing with the number of active tokens in the global accumulated batch.
              This method was introduced in the [MiniMax-M1 paper](https://huggingface.co/papers/2506.13585).
            - `"sapo"`: Soft Adaptive Policy Optimization loss, as introduced in the [Soft Adaptive Policy Optimization
              paper](https://huggingface.co/papers/2511.20347). Replaces hard clipping with a smooth,
              temperature-controlled gate that adaptively attenuates off-policy updates while preserving useful
              learning signals.
            - `"luspo"`: Length-Unbiased Sequence Policy Optimization loss. A sequence-level loss that scales each
              sequence's loss by its length. This is a modification of GSPO and requires
              `importance_sampling_level="sequence"`. Introduced in the [LUSPO
              paper](https://huggingface.co/papers/2602.05261).
            - `"vespo"`: Variational Sequence-Level Soft Policy Optimization. Replaces hard clipping with a smooth,
              asymmetric Gamma weighting function applied directly to sequence-level importance weights. Introduced in
              the [VESPO paper](https://huggingface.co/papers/2602.10693).
        dynamic_sampling (`bool`, *optional*, defaults to `False`):
            Whether to keep only prompt groups whose rewards have non-zero variance and draw replacement prompt groups
            until the generation batch is full. This is the dynamic sampling component of
            [DAPO](https://huggingface.co/papers/2503.14476). Valid prompt groups are retained while bounded full-size
            candidate batches are generated until the target is met.
        dynamic_sampling_max_batches (`int`, *optional*, defaults to `10`):
            Maximum number of candidate generation batches evaluated for one optimizer generation batch when dynamic
            sampling is enabled. Training raises an error instead of silently using a partial batch when this limit is
            exhausted.
        dynamic_sampling_reward_std_epsilon (`float`, *optional*, defaults to `0.0`):
            Minimum within-group reward standard deviation required to retain a prompt group during dynamic sampling.
        active_sampling (`bool`, *optional*, defaults to `False`):
            Filter prompt groups with zero reward spread and refill only the synchronized number of missing rows.
            This preserves a full informative batch without regenerating an entire candidate batch on each refill,
            following the active-sampling acceptance semantics published with OLMo 3.
        active_sampling_max_batches (`int`, *optional*, defaults to `10`):
            Maximum generation rounds used to fill one active-sampling training batch.
        active_sampling_reward_std_epsilon (`float`, *optional*, defaults to `0.0`):
            Minimum within-group reward standard deviation retained by active sampling.
        active_sampling_oversample (`int`, *optional*, defaults to `0`):
            Complete prompt groups each process generates in the first active-sampling round beyond its target. Size it
            to the rollout engine's spare concurrency so that typical zero-spread losses are absorbed inside the first
            round instead of by a serial refill round.
        active_sampling_oversample_refill (`int`, *optional*, defaults to `0`):
            Complete prompt groups each process generates in every refill round beyond the groups it is still missing.
            A refill round never exceeds the first round (target plus `active_sampling_oversample` groups), so the
            first-round size is the largest concurrent rollout load active sampling creates.

            Both oversampling controls draw from the same bounded candidate pool and are cut to what remains of it;
            only the missing groups themselves must fit. The batch is assembled by the same rule as exact refill, the
            first target retained rows in candidate order, and surplus retained groups are discarded, never carried
            into a later update. Oversampling therefore changes rollout cost and wall time, not which groups are
            trained on. `0` for both keeps exact refill.
        mask_truncated_completions (`bool`, *optional*, defaults to `False`):
            When enabled, truncated completions are excluded from the loss calculation, preventing them from being
            incorrectly penalized and introducing noise during training. According to the
            [DAPO](https://huggingface.co/papers/2503.14476) paper, this is a good practice for training stability.
        sync_ref_model (`bool`, *optional*, defaults to `False`):
            Whether to synchronize the reference model with the active model every `ref_model_sync_steps` steps, using
            the `ref_model_mixup_alpha` parameter. This synchronization originates from the
            [TR-DPO](https://huggingface.co/papers/2404.09656) paper.
        ref_model_mixup_alpha (`float`, *optional*, defaults to `0.6`):
            α parameter from the [TR-DPO](https://huggingface.co/papers/2404.09656) paper, which controls the mix
            between the current policy and the previous reference policy during updates. The reference policy is
            updated according to the equation: `π_ref = α * π_θ + (1 - α) * π_ref_prev`. To use this parameter, you
            must set `sync_ref_model=True`.
        ref_model_sync_steps (`int`, *optional*, defaults to `512`):
            τ parameter from the [TR-DPO](https://huggingface.co/papers/2404.09656) paper, which determines how
            frequently the current policy is synchronized with the reference policy. To use this parameter, you must
            set `sync_ref_model=True`.
        top_entropy_quantile (`float`, *optional*, defaults to `1.0`):
            ρ parameter from [Beyond the 80/20 Rule](https://huggingface.co/papers/2506.01939). Keeps in the policy
            loss term only the top-ρ quantile of tokens by entropy of the probability distribution at each sequence
            position, improving results. Range: `[0.0-1.0]`. A value of `0.0` masks all but the highest entropy token;
            `1.0` keeps all tokens. The paper recommends a value of `0.2`. If used with
            `mask_truncated_completions=True`, only tokens from non-truncated completions are considered.
        entropy_coef (`float`, *optional*, defaults to `0.0`):
            Coefficient of the entropy regularization term in the loss. A positive value adds an entropy bonus that
            encourages exploration by keeping the policy from collapsing to near-deterministic outputs. The bonus is
            always the mean per-token entropy regardless of `loss_type`; it is not rescaled to match a loss type's
            policy normalization, so `entropy_coef` has the same meaning for every loss type. When
            `use_adaptive_entropy=True`, this serves as the initial coefficient and is updated each optimizer step. Has
            no effect when set to `0.0` (default).
        use_adaptive_entropy (`bool`, *optional*, defaults to `False`):
            Whether to use adaptive entropy control, introduced in
            [Skywork-OR1](https://huggingface.co/papers/2505.22312). When enabled, the entropy coefficient
            `entropy_coef` is updated each optimizer step: incremented by `entropy_coef_delta` when the current entropy
            is below `entropy_target`, and decremented otherwise. The coefficient is only applied when entropy is at or
            below `entropy_target`.
        entropy_coef_min (`float`, *optional*, defaults to `0.0`):
            Lower bound for the entropy coefficient when using adaptive entropy control.
        entropy_coef_max (`float`, *optional*, defaults to `1.0`):
            Upper bound for the entropy coefficient when using adaptive entropy control.
        entropy_coef_delta (`float`, *optional*, defaults to `0.005`):
            Step size for adjusting the entropy coefficient at each optimizer step during adaptive entropy control.
        entropy_target (`float`, *optional*, defaults to `0.2`):
            Target mean per-token entropy (in nats) used by adaptive entropy control. The coefficient is only applied
            when the current entropy falls at or below this value. Measured over the same token set as the policy loss:
            all completion tokens by default, or only the high-entropy subset when `top_entropy_quantile < 1.0`.
            Typical language models have per-token entropies in the range 2–10 nats, so the default of `0.2` almost
            never triggers regularization (only on near-complete entropy collapse); set it close to the entropy you
            observe early in training (logged as the `entropy` metric) so the bonus engages before the policy collapses
            (and account for the token subset when using `top_entropy_quantile`).
        max_tool_calling_iterations (`int`, *optional*):
            Maximum number of tool-calling turns when training an agent. If `None`, there is no limit and generation
            stops when the model generates a response turn with no tool calls, when the completion (all turns and tool
            results) reaches `max_completion_length` tokens, or when the full sequence reaches the model's maximum
            length (`vllm_max_model_length` with `vllm_mode="colocate"`, the model's `max_position_embeddings`
            otherwise). When the limit is reached, the tool calls of the last generated turn are not executed and the
            completion ends with that turn, so a final tool call (for example one that submits an answer) is never
            executed.
        logits_chunk_size (`int`, *optional*):
            Maximum number of sequence positions projected through the language-model head at once when computing
            per-token log probabilities. This reduces peak memory for long completions with large vocabularies without
            changing the resulting log probabilities. If `None`, all requested positions are projected together.
        vllm_importance_sampling_correction (`bool`, *optional*, defaults to `True`):
            Whether to apply Importance Sampling (IS) to correct for the mismatch between vLLM completion logprobs and
            recomputed training logprobs. If set to `False`, no IS is applied regardless of
            `vllm_importance_sampling_mode`. When `True`, the selected mode determines how the IS ratios are computed
            and constrained. With `top_p < 1`, `top_k > 0` or `min_p > 0`, the recomputed logprobs are normalized over
            the candidate set each token was sampled from, which requires vLLM 0.28 or later and, in server mode, a
            server started with `--return-sampling-mask` (and `--enable-scale-out` from vLLM 0.30); otherwise, the IS
            ratios are biased. vLLM bounds that candidate set with `top_k`, so `top_p < 1`, `min_p > 0` and structured
            outputs, which restrict it to the tokens the grammar allows, require `top_k > 0` (e.g. `top_k=512`).
            Structured outputs, which would otherwise stall training, also require that candidate set. vLLM also
            applies `repetition_penalty` to the logprobs it returns, so `repetition_penalty != 1.0` requires
            `vllm_importance_sampling_correction=False`.
        vllm_importance_sampling_mode (`str`, *optional*, defaults to `"sequence_mask"`):
            Specifies how Importance Sampling is performed when `vllm_importance_sampling_correction=True`. Possible
            values are:

                - `"token_truncate"`: Token-level truncated IS. Per-token ratios are clipped to [C_min, C_max].
                - `"token_mask"`: Token-level masked IS. Per-token ratios outside [C_min, C_max] are set to zero.
                - `"sequence_truncate"`: Sequence-level truncated IS. A single sequence ratio is clipped to
                [C_min, C_max] and applied to all tokens in the sequence.
                - `"sequence_mask"`: Sequence-level masked IS. Sequences with ratios outside [C_min, C_max] are masked
                out.
        vllm_importance_sampling_clip_max (`float`, *optional*, defaults to `3.0`):
            Importance sampling upper bound C_max used by `vllm_importance_sampling_mode`. For `*_truncate` modes,
            importance ratios are clipped from above at C_max. For `*_mask` modes, ratios larger than C_max are set to
            zero.
        vllm_importance_sampling_clip_min (`float`, *optional*):
            Importance sampling lower bound C_min used by `vllm_importance_sampling_mode`. For `*_truncate` modes,
            ratios are clipped from below at C_min. For `*_mask` modes, ratios below C_min are set to zero. To strictly
            mask ratios below C_min without upper bound, set `vllm_importance_sampling_clip_max=None`.
        off_policy_mask_threshold (`float`, *optional*):
            Threshold for off-policy sequence masking. If `None`, off-policy sequence masking is disabled. When set,
            sequences with negative advantages and high KL divergence are masked out to stabilize training. This
            parameter corresponds to the `delta` threshold in Equation 9 of the [DeepSeek-V3.2
            paper](https://huggingface.co/papers/2512.02556). It expects a positive value (e.g., 0.5).
        use_bias_correction_kl (`bool`, *optional*, defaults to `True`):
            Whether to multiply the KL term by the per-token importance sampling ratio, so that the KL gradient becomes
            the unbiased reverse-KL gradient, as described in the [DeepSeek-V3.2
            paper](https://huggingface.co/papers/2512.02556). The per-token ratio is used whatever the value of
            `importance_sampling_level`. This changes the KL gradient whenever `beta != 0`, including on-policy: the
            ratio is differentiable, so it affects the gradient even where its value is exactly 1.

        > Parameters that control the logging

        log_completions (`bool`, *optional*, defaults to `False`):
            Whether to log a sample of (prompt, completion) pairs every `logging_steps` steps. If `rich` is installed,
            it prints the sample. If `wandb` and/or `trackio` logging is enabled, it logs it to `wandb` and/or
            `trackio`.
        log_multimodal (`bool`, *optional*, defaults to `True`):
            Whether to log multimodal content (images, videos, etc.) together with completions. Disable this to reduce
            log size when using high-resolution multimodal data.
        num_completions_to_print (`int`, *optional*):
            Number of completions to print with `rich`. If `None`, all completions are logged.
        log_unique_prompts (`bool`, *optional*, defaults to `False`):
            Whether to log unique prompts. If `True`, only unique prompts are logged. If `False`, all prompts are
            logged.
        log_completions_hub_repo (`str`, *optional*):
            Hugging Face Hub repository to save the completions. Should be a complete repository name like
            `'username/reponame'` or `'orgname/reponame'`, or just `'reponame'` in which case the repository will be
            created in the currently-logged-in Hugging Face user's namespace. Note that this repository will be public
            unless you set `hub_private_repo=True` or your organization's default is to create private repositories.

        > Parameters that control generation acceleration powered by transformers continuous batching

        use_transformers_continuous_batching (`bool`, *optional*, defaults to `False`):
            Whether to use transformers' continuous batching engine for generating completions. Requires
            `transformers>=5.8.0`.
        transformers_continuous_batching_config (`dict`, *optional*):
            Keyword arguments for [`~transformers.generation.ContinuousBatchingConfig`].

        > Deprecated parameters

        use_transformers_paged:

            <Deprecated version="1.2.0">

            Parameter `use_transformers_paged` is deprecated and will be removed in v2.0.0. Use
            `use_transformers_continuous_batching` instead.

            </Deprecated>

        vllm_importance_sampling_cap:

            <Deprecated version="1.6.0">

            Parameter `vllm_importance_sampling_cap` is deprecated and will be removed in v2.0.0. Use
            `vllm_importance_sampling_clip_max` instead.

            </Deprecated>

    > [!NOTE]
    > These parameters have default values different from [`~transformers.TrainingArguments`]:
    > - `logging_steps`: Defaults to `10` instead of `500`.
    > - `gradient_checkpointing`: Defaults to `True` instead of `False`.
    > - `bf16`: Defaults to `True` if `fp16` is not set, instead of `False`.
    > - `learning_rate`: Defaults to `1e-6` instead of `5e-5`.
    """

    _VALID_DICT_FIELDS = _BaseConfig._VALID_DICT_FIELDS + [
        "model_init_kwargs",
        "transformers_continuous_batching_config",
        "generation_kwargs",
        "chat_template_kwargs",
    ]

    # Parameters whose default values are overridden from TrainingArguments
    learning_rate: float = field(
        default=1e-6,
        metadata={"help": "The initial learning rate for AdamW."},
    )

    # Parameters that control the model and reference model
    model_init_kwargs: dict[str, Any] | str | None = field(
        default=None,
        metadata={
            "help": "Keyword arguments for `transformers.AutoModelForCausalLM.from_pretrained`, used when the `model` "
            "argument of the `GRPOTrainer` is provided as a string. The `revision` value is also used when loading "
            "the processing class."
        },
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={
            "help": "Whether to allow loading models and tokenizers that ship custom Python code from the Hub. "
            "Forwarded to `AutoModelForCausalLM.from_pretrained` and `AutoProcessor.from_pretrained`. Also applied to "
            "reward-model and reward-tokenizer loads."
        },
    )
    router_aux_loss_coef: float | None = field(
        default=None,
        metadata={
            "help": "Coefficient of the load-balancing auxiliary loss for Mixture-of-Experts (MoE) models, added to "
            "the training loss with this weight. When not set, the value declared by the model config is used. Set "
            "to `0.0` to disable it. Fails when used with a non-MoE model."
        },
    )
    disable_dropout: bool = field(
        default=False,
        metadata={
            "help": "Whether to disable dropout in the model. This is useful for training with a reference model, as "
            "it prevents the model from generating different logprobs for the same input."
        },
    )
    cast_lm_head_to_fp32: bool = field(
        default=False,
        metadata={
            "help": "Whether to cast the language modeling head of the policy and reference models to float32. "
            "As recommended by the [ScaleRL](https://huggingface.co/papers/2510.13786) recipe. This flag is only "
            "supported when the model has untied word embedding and language modeling head layers i.e. "
            "`tie_word_embeddings` in the model config is False."
        },
    )

    # Parameters that control the data preprocessing
    # The default value remove_unused_columns is overwritten from the parent class, because in GRPO we usually rely on
    # additional columns to compute the reward
    remove_unused_columns: bool | None = field(
        default=False,
        metadata={
            "help": "Whether to only keep the columns 'prompt' and 'environment' in the dataset. If you use a custom "
            "reward function that requires any column other than 'prompts' and 'completions', you should keep this to "
            "`False`."
        },
    )
    num_generations: int | None = field(
        default=8,
        metadata={
            "help": "Number of generations per prompt to sample. The effective batch size (num_processes * "
            "per_device_batch_size * gradient_accumulation_steps) must be evenly divisible by this value."
        },
    )
    num_generations_eval: int | None = field(
        default=None,
        metadata={
            "help": "Number of generations to sample during evaluation. This allows using fewer generations during "
            "evaluation to save computation. If `None`, uses the value of `num_generations`."
        },
    )
    max_completion_length: int | None = field(
        default=512,
        metadata={
            "help": "Maximum length of the generated completion. With `tools` or `environment_factory`, it caps the "
            "whole multi-turn completion after the prompt (all model turns plus tool results), unlike "
            "`AsyncGRPOConfig`, where it caps each turn."
        },
    )
    ds3_gather_for_generation: bool = field(
        default=True,
        metadata={
            "help": "This setting applies to DeepSpeed ZeRO-3. If enabled, the policy model weights are gathered for "
            "generation, improving generation speed. However, disabling this option allows training models that "
            "exceed the VRAM capacity of a single GPU, albeit at the cost of slower generation. Disabling this option "
            "is not compatible with vLLM generation."
        },
    )
    shuffle_dataset: bool | None = field(
        default=True,
        metadata={"help": "Whether to shuffle the training dataset."},
    )
    pad_to_multiple_of: int | str | None = field(
        default="auto",
        metadata={
            "help": "If set, the prompts ids and completions ids will be padded to a multiple of this value. "
            "`'auto'` pads to a multiple of 128 on Neuron (AWS Trainium), which compiles once per input shape, and "
            "with SDPA attention on NVIDIA GPUs of compute capability 9.x or 10.x (H100, B200), where cuDNN keeps a "
            "graph per input shape in host memory. It does not pad elsewhere."
        },
    )

    # Parameters that control generation
    generation_batch_size: int | None = field(
        default=None,
        metadata={
            "help": "Batch size to use for generation. If `None`, it defaults to the effective training batch size: "
            "`per_device_train_batch_size * num_processes * steps_per_generation`. In other words, there is one "
            "generation batch processed per optimization step. Mutually exclusive with `steps_per_generation`."
        },
    )
    steps_per_generation: int | None = field(
        default=None,
        metadata={
            "help": "Number of steps per generation. If `None`, it defaults to `gradient_accumulation_steps`. "
            "Mutually exclusive with `generation_batch_size`."
        },
    )
    temperature: float = field(
        default=1.0,
        metadata={"help": "Temperature for sampling. The higher the temperature, the more random the completions."},
    )
    top_p: float = field(
        default=1.0,
        metadata={
            "help": "Float that controls the cumulative probability of the top tokens to consider. Must be in (0, 1]. "
            "Set to 1.0 to consider all tokens."
        },
    )
    top_k: int = field(
        default=0,
        metadata={
            "help": "Number of highest probability vocabulary tokens to keep for top-k-filtering. If `0`, "
            "top-k-filtering is disabled and all tokens are considered."
        },
    )
    min_p: float | None = field(
        default=None,
        metadata={
            "help": "Minimum token probability, which will be scaled by the probability of the most likely token. It "
            "must be a value between 0.0 and 1.0. Typical values are in the 0.01-0.2 range."
        },
    )
    generation_kwargs: dict | str | None = field(
        default=None,
        metadata={
            "help": "Additional keyword arguments to pass to `GenerationConfig` (if using transformers) or "
            "`SamplingParams` (if using vLLM) when sampling completions. This can be used to further customize the "
            "generation behavior, such as setting `suppress_tokens`, `num_beams`, etc. If it contains keys that "
            "conflict with the other generation parameters (like `min_p`, `top_p`, etc.), they will override them."
        },
    )
    chat_template_kwargs: dict | str | None = field(
        default=None,
        metadata={
            "help": "Additional keyword arguments to pass to the `apply_chat_template` function when generating "
            "completions."
        },
    )
    repetition_penalty: float = field(
        default=1.0,
        metadata={
            "help": "Float that penalizes new tokens based on whether they appear in the prompt and the generated "
            "text so far. Values > 1.0 encourage the model to use new tokens, while values < 1.0 encourage the model "
            "to repeat tokens."
        },
    )
    cache_implementation: str | None = field(
        default=None,
        metadata={"help": "Implementation of the cache method for faster generation when use_vllm is set to False."},
    )

    # Parameters that control generation acceleration powered by vLLM
    use_vllm: bool = field(
        default=False,
        metadata={
            "help": "Whether to use vLLM for generating completions. If set to `True`, the trainer will use vLLM for "
            "generation instead of the default model.generate(). Requires `vllm` to be installed."
        },
    )
    vllm_mode: str = field(
        default="colocate",
        metadata={
            "help": "Mode to use for vLLM integration when `use_vllm` is set to `True`. Must be one of `'server'` or "
            "`'colocate'`. `'server'`: The trainer will send generation requests to a separate vLLM server. Make sure "
            "a vLLM server is running (start with `vllm serve`). `'colocate'`: vLLM will run in the same "
            "process and share the training GPUs. This avoids the need for a separate server but may cause resource "
            "contention with training."
        },
    )
    vllm_request_mode: str = field(
        default="batch",
        metadata={
            "help": "How requests are submitted to a colocated vLLM engine. 'batch' uses the synchronous offline "
            "LLM API. 'async' exposes one long-lived AsyncLLM session for independently arriving agent turns while "
            "the trainer retains synchronous collection/update barriers."
        },
    )
    vllm_model_impl: str = field(
        default="vllm",
        metadata={
            "help": "Model implementation to use for vLLM. Must be one of `transformers` or `vllm`. `transformers`: "
            "Use the `transformers` backend for model implementation. `vllm`: Use the `vllm` library for "
            "model implementation."
        },
    )
    vllm_enable_sleep_mode: bool = field(
        default=False,
        metadata={
            "help": "Enable vLLM sleep mode to offload weights/cache during the optimizer step. Keeps GPU memory "
            "usage low, but waking the engine adds host–device transfer latency."
        },
    )
    vllm_speculative_config: dict | None = field(
        default=None,
        metadata={
            "help": "Engine-level speculative decoding configuration for colocated vLLM. In server mode this must "
            "be configured on the server instead."
        },
    )
    vllm_engine_kwargs: dict | None = field(
        default=None,
        metadata={
            "help": "Additional non-conflicting LLM engine arguments for colocated vLLM. In server mode these must "
            "be configured on the server instead."
        },
    )
    vllm_weight_name_prefix: str | None = field(
        default=None,
        metadata={
            "help": "Prefix added to training parameter names before vLLM weight synchronization. If provided, it "
            "must end with `.`."
        },
    )
    vllm_weight_sync_mode: str = field(
        default="full",
        metadata={
            "help": "Colocated vLLM weight synchronization mode: `full` for model parameters or `lora` for the "
            "active PEFT LoRA adapter. With sleep mode enabled, `lora` uses level-1 sleep so an immutable quantized "
            "base can be restored without unsupported checkpoint reloading."
        },
    )
    vllm_structured_outputs_regex: str | None = field(
        default=None,
        metadata={"help": "Regex for vLLM structured outputs. If `None` (default), structured outputs is disabled."},
    )

    # Parameters that control the vLLM server (only used when `vllm_mode` is `"server"`)
    vllm_server_base_url: str | None = field(
        default=None,
        metadata={
            "help": "Base URL for the vLLM server (e.g., 'http://localhost:8000'). If provided, `vllm_server_host` "
            "and `vllm_server_port` are ignored."
        },
    )
    vllm_server_host: str = field(
        default="0.0.0.0",
        metadata={"help": "Host of the vLLM server to connect to. Ignored if vllm_server_base_url is provided."},
    )
    vllm_server_port: int = field(
        default=8000,
        metadata={"help": "Port of the vLLM server to connect to. Ignored if vllm_server_base_url is provided."},
    )
    vllm_server_timeout: float = field(
        default=240.0,
        metadata={
            "help": "Total timeout duration in seconds to wait for the vLLM server to be up. If the server is not up "
            "after the timeout, a `ConnectionError` is raised."
        },
    )
    vllm_group_port: int = field(
        default=51216,
        metadata={
            "help": "Port number for the weight update group. This is used to communicate with the vLLM server. "
            "Unless the port is occupied, there is no need to change it.",
        },
    )

    # Parameters that control colocated vLLM execution (only used when `vllm_mode` is `"colocate"`)
    vllm_gpu_memory_utilization: float = field(
        default=0.3,
        metadata={
            "help": "Control the GPU memory utilization for vLLM. This setting only applies when `vllm_mode` is set "
            "to `'colocate'`. If you are using `vllm_mode='server'`, this parameter must be passed separately when "
            "launching the vLLM server via the `--vllm_gpu_memory_utilization` flag."
        },
    )
    vllm_max_model_length: int | None = field(
        default=None,
        metadata={
            "help": "Context window for vLLM. Set it to at least the maximum prompt length in the dataset plus "
            "`max_completion_length`; if omitted, it is inferred from the model config."
        },
    )
    vllm_tensor_parallel_size: int = field(
        default=1,
        metadata={
            "help": "Control the tensor parallel size for vLLM. This setting only applies when `vllm_mode` is set "
            "to `'colocate'`. If you are using `vllm_mode='server'`, this parameter must be passed separately when "
            "launching the vLLM server via the `--vllm_tensor_parallel_size` flag."
        },
    )

    # Parameters that control the training
    beta: float = field(
        default=0.0,
        metadata={
            "help": "KL coefficient. If `0.0` (default), the reference model is not loaded, reducing memory usage and "
            "improving training speed. [DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement "
            "learning](https://huggingface.co/papers/2501.12948) use a value of `0.001`."
        },
    )
    peft_reference: str = field(
        default="adapter_copy",
        metadata={
            "help": "KL reference for a model passed with a trained PEFT adapter: 'adapter_copy' freezes a copy of the "
            "starting adapter, 'base' uses the base model (adapters disabled).",
            "choices": ["adapter_copy", "base"],
        },
    )
    num_iterations: int = field(
        default=1,
        metadata={"help": "Number of iterations per batch (denoted as μ in the algorithm)."},
    )
    epsilon: float = field(
        default=0.2,
        metadata={"help": "Epsilon value for clipping."},
    )
    delta: float | None = field(
        default=None,
        metadata={
            "help": "Enables the upper clipping bound in two-sided GRPO loss when set to a float. If `None` "
            "(default), standard GRPO clipping is used. Recommended to be greater than `1 + ε` when enabled. This "
            "method is introduced in the [INTELLECT-2 tech report](https://huggingface.co/papers/2505.07291)."
        },
    )
    epsilon_high: float | None = field(
        default=None,
        metadata={
            "help": "Upper-bound epsilon value for clipping. If not specified, it defaults to the same value as the "
            "lower-bound specified in argument `epsilon`. Paper DAPO recommends `0.28`. "
            "When used with `loss_type='cispo'`, this corresponds to the ε_max param specified in the "
            "[ScaleRL paper](https://huggingface.co/papers/2510.13786) and it defaults to the recommended value `5.0`."
        },
    )
    sapo_temperature_neg: float = field(
        default=1.05,
        metadata={
            "help": "Temperature for tokens with non-positive advantage scores used in the `sapo` loss function. "
            "This parameter is introduced in the [Soft Adaptive Policy Optimization "
            "paper](https://huggingface.co/papers/2511.20347)."
        },
    )
    sapo_temperature_pos: float = field(
        default=1.0,
        metadata={
            "help": "Temperature for tokens with positive advantage scores used in the `sapo` loss function. "
            "This parameter is introduced in the [Soft Adaptive Policy Optimization "
            "paper](https://huggingface.co/papers/2511.20347)."
        },
    )
    vespo_k_pos: float = field(
        default=2.0,
        metadata={
            "help": "k parameter for positive advantages, it is the power exponent in the VESPO loss. Controls how "
            "aggressively we down-weight samples with low importance weights (when the importance sampling ratio < 1)."
        },
    )
    vespo_lambda_pos: float = field(
        default=3.0,
        metadata={
            "help": "lambda parameter for positive advantages, it is the decay factor in the VESPO loss. Controls "
            "how aggressively we down-weight samples with high importance weights (when the importance sampling ratio "
            "> 1)."
        },
    )
    vespo_k_neg: float = field(
        default=3.0,
        metadata={
            "help": "k parameter for negative advantages, it is the power exponent in the VESPO loss. Controls how "
            "aggressively we down-weight samples with low importance weights (when the importance sampling ratio < 1)."
        },
    )
    vespo_lambda_neg: float = field(
        default=2.0,
        metadata={
            "help": "lambda parameter for negative advantages, it is the exponential decay factor in the VESPO loss. "
            "Controls how aggressively we down-weight samples with high importance weights (when the importance "
            "sampling ratio > 1)."
        },
    )
    importance_sampling_level: str = field(
        default="token",
        metadata={
            "help": "Controls whether importance sampling ratios are computed at the `'token'` or `'sequence'` level. "
            "`'token'` keeps the raw per-token log-probability ratios (one weight per token). `'sequence'` averages "
            "the log-probability ratios across valid tokens to produce a single ratio per sequence. The GSPO paper "
            "shows that sequence-level sampling often yields more stable training and better alignment with "
            "sequence-level rewards."
        },
    )
    reward_weights: list[float] | None = field(
        default=None,
        metadata={
            "help": "Weights for each reward function. Must match the number of reward functions. If `None`, all "
            "rewards are weighted equally with weight `1.0`."
        },
    )
    multi_objective_aggregation: str = field(
        default="sum_then_normalize",
        metadata={
            "help": "Method to aggregate multiple reward functions. Supported values are: "
            "`'sum_then_normalize'` (default): First sums the weighted rewards from each reward function, then "
            "applies reward scaling/normalization as specified by `scale_rewards` (see `scale_rewards` for details). "
            "`'normalize_then_sum'`: First normalizes/scales each reward function across generations (within each "
            "group), then sums the normalized rewards using the specified weights. The aggregated reward is then "
            "normalized at the batch level when forming advantages. This is the suggested approach from the paper "
            "GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization."
        },
    )
    scale_rewards: str = field(
        default="group",
        metadata={
            "help": "Specifies the scaling strategy for rewards. Supported values are: "
            "`True` or `group'` (default): rewards are scaled by the standard deviation within each group, ensuring "
            "unit variance within a group. "
            "`'batch'`: rewards are scaled by the standard deviation across the entire batch, as recommended in the "
            "PPO Lite paper. "
            "`False` or `'none'`: no scaling is applied. The Dr. GRPO paper recommends not scaling rewards, as "
            "scaling by the standard deviation introduces a question-level difficulty bias."
        },
    )
    loss_type: str = field(
        default="dapo",
        metadata={
            "help": "Specifies the loss formulation to use. Supported values are: `'grpo'`: Aggregates token-level "
            "losses by normalizing over sequence length. Not recommended due to length bias—this approach tends to "
            "prefer shorter completions with positive advantages and longer ones with negative advantages. "
            "`'dr_grpo'`: Aggregates token-level losses by normalizing with a global constant. This method was "
            "introduced in the [Dr. GRPO paper](https://huggingface.co/papers/2503.20783) to eliminate length bias. "
            "The value of the constant corresponds to `max_completion_length`. `'dapo'` (default): Aggregates "
            "token-level losses by normalizing with the number of active token in the global accumulated batch. This "
            "method was introduced in the [DAPO paper](https://huggingface.co/papers/2503.14476) to eliminate length "
            "bias. `'bnpo'`: Aggregates token-level losses by normalizing with the number of active token in the "
            "local batch. Note that normalization is performed over the local batch only, so results may slightly "
            "vary depending on the local batch size, despite a constant effective batch size. When using "
            "`per_device_train_batch_size==1`, the loss is equivalent to the GRPO loss. `'cispo'`: Clips the "
            "importance sampling weights instead of the advantage scaled importance weights. The clipped weights are "
            "then multiplied with the advantages and policy model's log probs. Individual token losses are aggregated "
            "by normalizing with the number of active tokens in the global accumulated batch. This method was "
            "introduced in the [MiniMax-M1 paper](https://huggingface.co/papers/2506.13585). `'sapo'`: Soft Adaptive "
            "Policy Optimization loss, as introduced in the [Soft Adaptive Policy Optimization "
            "paper](https://huggingface.co/papers/2511.20347). Replaces hard clipping with a smooth, "
            "temperature-controlled gate that adaptively attenuates off-policy updates while preserving useful "
            "learning signals. `'luspo'`: Length-Unbiased Sequence Policy Optimization loss. A sequence-level loss "
            "that scales each sequence's loss by its length. This is a modification of GSPO and requires "
            "`importance_sampling_level='sequence'`. Introduced in the [LUSPO "
            "paper](https://huggingface.co/papers/2602.05261). `'vespo'`: Variational Sequence-Level Soft Policy "
            "Optimization. Replaces hard clipping with a smooth, asymmetric Gamma weighting function applied directly "
            "to sequence-level importance weights. Introduced in the [VESPO "
            "paper](https://huggingface.co/papers/2602.10693)."
        },
    )
    dynamic_sampling: bool = field(
        default=False,
        metadata={
            "help": "Keep prompt groups with non-zero reward variance and generate bounded full-size candidate "
            "batches until the target is met, as introduced by DAPO."
        },
    )
    dynamic_sampling_max_batches: int = field(
        default=10,
        metadata={"help": "Maximum candidate generation batches used to fill one dynamic-sampling training batch."},
    )
    dynamic_sampling_reward_std_epsilon: float = field(
        default=0.0,
        metadata={"help": "Minimum within-group reward standard deviation retained by dynamic sampling."},
    )
    active_sampling: bool = field(
        default=False,
        metadata={
            "help": "Keep prompt groups with non-zero reward variance and refill only the synchronized number of "
            "missing rows, following the active-sampling acceptance semantics published with OLMo 3."
        },
    )
    active_sampling_max_batches: int = field(
        default=10,
        metadata={"help": "Maximum generation rounds used to fill one active-sampling training batch."},
    )
    active_sampling_reward_std_epsilon: float = field(
        default=0.0,
        metadata={"help": "Minimum within-group reward standard deviation retained by active sampling."},
    )
    active_sampling_oversample: int = field(
        default=0,
        metadata={
            "help": "Prompt groups each process generates in the first active-sampling round beyond its target, cut "
            "to the remaining candidate pool. Surplus retained groups are discarded."
        },
    )
    active_sampling_oversample_refill: int = field(
        default=0,
        metadata={
            "help": "Prompt groups each process generates in every active-sampling refill round beyond the groups it "
            "is still missing, capped at the first-round size and the remaining candidate pool. Surplus retained "
            "groups are discarded."
        },
    )
    use_precomputed_advantages: bool = field(
        default=False,
        metadata={
            "help": "Use token-aligned advantages returned by rollout_func instead of trainer-computed scalar "
            "group advantages. Intended for hierarchical agentic objectives such as SAMPO."
        },
    )
    mask_truncated_completions: bool = field(
        default=False,
        metadata={
            "help": "When enabled, truncated completions are excluded from the loss calculation, preventing them from "
            "being incorrectly penalized and introducing noise during training. According to the DAPO paper, this is "
            "a good practice for training stability."
        },
    )
    sync_ref_model: bool = field(
        default=False,
        metadata={
            "help": "Whether to synchronize the reference model with the active model every `ref_model_sync_steps` "
            "steps, using the `ref_model_mixup_alpha` parameter. This synchronization originates from the "
            "[TR-DPO](https://huggingface.co/papers/2404.09656) paper."
        },
    )
    ref_model_mixup_alpha: float = field(
        default=0.6,
        metadata={
            "help": "α parameter from the TR-DPO paper, which controls the mix between the current policy and the "
            "previous reference policy during updates. The reference policy is updated according to the equation: "
            "`π_ref = α * π_θ + (1 - α) * π_ref_prev`. To use this parameter, you must set `sync_ref_model=True`."
        },
    )
    ref_model_sync_steps: int = field(
        default=512,
        metadata={
            "help": "τ parameter from the TR-DPO paper, which determines how frequently the current policy is "
            "synchronized with the reference policy. To use this parameter, you must set `sync_ref_model=True`."
        },
    )
    top_entropy_quantile: float = field(
        default=1.0,
        metadata={
            "help": "ρ parameter from Beyond the 80/20 Rule. Keeps in the policy loss term only the top-ρ quantile of "
            "tokens by entropy of the probability distribution at each sequence position, improving results. Range: "
            "[0.0-1.0]. A value of `0.0` masks all but the highest entropy token; `1.0` keeps all tokens. The paper "
            "recommends a value of `0.2`. If used with `mask_truncated_completions=True`, only tokens from "
            "non-truncated completions are considered."
        },
    )
    entropy_coef: float = field(
        default=0.0,
        metadata={
            "help": "Coefficient of the entropy regularization term in the loss. A positive value adds an entropy "
            "bonus that encourages exploration by keeping the policy from collapsing to near-deterministic outputs. "
            "The bonus is always the mean per-token entropy regardless of `loss_type`; it is not rescaled to match a "
            "loss type's policy normalization, so `entropy_coef` has the same meaning for every loss type. When "
            "`use_adaptive_entropy=True`, this serves as the initial coefficient and is updated each optimizer step. "
            "Has no effect when set to `0.0` (default)."
        },
    )
    use_adaptive_entropy: bool = field(
        default=False,
        metadata={
            "help": "Whether to use adaptive entropy control, introduced in "
            "[Skywork-OR1](https://huggingface.co/papers/2505.22312). When enabled, the entropy coefficient "
            "`entropy_coef` is updated each optimizer step: incremented by `entropy_coef_delta` when the current "
            "entropy is below `entropy_target`, and decremented otherwise. The coefficient is only applied when "
            "entropy is at or below `entropy_target`."
        },
    )
    entropy_coef_min: float = field(
        default=0.0,
        metadata={"help": "Lower bound for the entropy coefficient when using adaptive entropy control."},
    )
    entropy_coef_max: float = field(
        default=1.0,
        metadata={"help": "Upper bound for the entropy coefficient when using adaptive entropy control."},
    )
    entropy_coef_delta: float = field(
        default=0.005,
        metadata={
            "help": "Step size for adjusting the entropy coefficient at each optimizer step during adaptive entropy "
            "control."
        },
    )
    entropy_target: float = field(
        default=0.2,
        metadata={
            "help": "Target mean per-token entropy (in nats) used by adaptive entropy control. The coefficient is "
            "only applied when the current entropy falls at or below this value. Measured over the same token set as "
            "the policy loss: all completion tokens by default, or only the high-entropy subset when "
            "`top_entropy_quantile < 1.0`. Typical language models have per-token entropies in the range 2–10 nats, "
            "so the default of `0.2` almost never triggers regularization (only on near-complete entropy collapse); "
            "set it close to the entropy you observe early in training (logged as the `entropy` metric) so the bonus "
            "engages before the policy collapses (and account for the token subset when using "
            "`top_entropy_quantile`)."
        },
    )
    max_tool_calling_iterations: int | None = field(
        default=None,
        metadata={
            "help": "Maximum number of tool-calling turns when training an agent. If `None`, there is no limit and "
            "generation stops when the model generates a response turn with no tool calls, when the completion "
            "(all turns and tool results) reaches `max_completion_length` tokens, or when the full sequence reaches "
            "the model's maximum length (`vllm_max_model_length` with `vllm_mode=\"colocate\"`, the model's "
            "`max_position_embeddings` otherwise). When the limit is reached, the tool calls of the last generated "
            "turn are not executed and the completion ends with that turn, so a final tool call (for example one "
            "that submits an answer) is never executed."
        },
    )
    logits_chunk_size: int | None = field(
        default=None,
        metadata={
            "help": "Deprecated and ignored (CarbonTeq fork): the fused LM head always computes per-token log "
            "probabilities in chunks without materializing the logits."
        },
    )
    gradient_checkpointing_min_tokens: int | None = field(
        default=None,
        metadata={
            "help": "With gradient checkpointing enabled, checkpoint only micro-batches whose unpadded sequence "
            "is at least this many tokens. Shorter micro-batches keep their activations and skip the recomputed "
            "forward pass. `None` checkpoints every micro-batch."
        },
    )
    compile_decoder_layers: bool = field(
        default=False,
        metadata={
            "help": "Compile each decoder layer with `torch.compile(dynamic=True)` to fuse its elementwise work. "
            "Compilation happens on the first training step."
        },
    )
    vllm_importance_sampling_from_training_logps: bool = False
    """Deprecated and ignored (CarbonTeq fork): the vLLM importance-sampling ratio is always computed in the loss from
    the training forward's detached log-probs when no old log-probs were precomputed."""
    vllm_importance_sampling_correction: bool = field(
        default=True,
        metadata={
            "help": "Whether to apply Importance Sampling (IS) to correct for the mismatch between vLLM completion "
            "logprobs and recomputed training logprobs. If set to `False`, no IS is applied regardless of "
            "`vllm_importance_sampling_mode`. When `True`, the selected mode determines how the IS ratios are "
            "computed and constrained. With `top_p < 1`, `top_k > 0` or `min_p > 0`, the recomputed logprobs are "
            "normalized over the candidate set each token was sampled from, which requires vLLM 0.28 or later and, in "
            "server mode, a server started with `--return-sampling-mask` (and `--enable-scale-out` from vLLM 0.30); "
            "otherwise, the IS ratios are biased. vLLM bounds that candidate set with `top_k`, so `top_p < 1`, `min_p "
            "> 0` and structured outputs, which restrict it to the tokens the grammar allows, require `top_k > 0` "
            "(e.g. `top_k=512`). Structured outputs, which would otherwise stall training, also require that "
            "candidate set. vLLM also applies `repetition_penalty` to the logprobs it returns, so `repetition_penalty "
            "!= 1.0` requires `vllm_importance_sampling_correction=False`."
        },
    )
    vllm_policy_parity_max_mean_logp_delta: float | None = field(
        default=0.05,
        metadata={
            "help": "Maximum allowed mean absolute per-token raw log-probability difference between a teacher-forced "
            "vLLM parity probe and the training actor on the first training rollout. The trainer fails before "
            "optimization when the difference exceeds this value. Behavior-policy log-probabilities after sampling "
            "processors remain separate and are used for importance sampling. Set to `None` only to opt out for "
            "deliberately off-policy research."
        },
    )
    vllm_policy_parity_max_tokens: int = field(
        default=16384,
        metadata={
            "help": "Maximum selected completion tokens per process in the first-rollout vLLM weight-parity probe. "
            "This bounds the one-time teacher-forced prefill without weakening the configured delta threshold."
        },
    )
    vllm_policy_parity_max_sequence_tokens: int = field(
        default=4096,
        metadata={
            "help": "Maximum prompt-plus-completion length of each teacher-forced vLLM policy-parity sample. "
            "The probe left-truncates its prompt only; rollout and training sequences are unchanged."
        },
    )
    vllm_importance_sampling_mode: str = field(
        default="sequence_mask",
        metadata={
            "help": "Specifies how Importance Sampling is performed when `vllm_importance_sampling_correction=True`. "
            "Possible values are: `'token_truncate'`: Token-level truncated IS. Per-token ratios are clipped to "
            "[C_min, C_max]. `'token_mask'`: Token-level masked IS. Per-token ratios outside [C_min, C_max] are set "
            "to zero. `'sequence_truncate'`: Sequence-level truncated IS. A single sequence ratio is clipped to "
            "[C_min, C_max] and applied to all tokens in the sequence. `'sequence_mask'`: Sequence-level masked IS. "
            "Sequences with ratios outside [C_min, C_max] are masked out."
        },
    )
    vllm_importance_sampling_clip_max: float | None = field(
        default=3.0,
        metadata={
            "help": "Importance sampling upper bound C_max used by `vllm_importance_sampling_mode`. For `*_truncate` "
            "modes, importance ratios are clipped from above at C_max. For `*_mask` modes, ratios larger than C_max "
            "are set to zero."
        },
    )
    vllm_importance_sampling_clip_min: float | None = field(
        default=None,
        metadata={
            "help": "Importance sampling lower bound C_min used by `vllm_importance_sampling_mode`. For `*_truncate` "
            "modes, ratios are clipped from below at C_min. For `*_mask` modes, ratios below C_min are set to "
            "zero. To strictly mask ratios below C_min without upper bound, set `vllm_importance_sampling_clip_max=None`."
        },
    )
    off_policy_mask_threshold: float | None = field(
        default=None,
        metadata={
            "help": "Threshold for off-policy sequence masking. If `None`, off-policy sequence masking is disabled. "
            "When set, sequences with negative advantages and high KL divergence are masked out to stabilize "
            "training. This parameter corresponds to the `delta` threshold in Equation 9 of the [DeepSeek-V3.2 "
            "paper](https://huggingface.co/papers/2512.02556). It expects a positive value (e.g., 0.5)."
        },
    )
    use_bias_correction_kl: bool = field(
        default=True,
        metadata={
            "help": "Whether to multiply the KL term by the per-token importance sampling ratio, so that the KL "
            "gradient becomes the unbiased reverse-KL gradient, as described in the [DeepSeek-V3.2 "
            "paper](https://huggingface.co/papers/2512.02556). The per-token ratio is used whatever the value of "
            "`importance_sampling_level`. This changes the KL gradient whenever `beta != 0`, including on-policy: "
            "the ratio is differentiable, so it affects the gradient even where its value is exactly 1."
        },
    )

    # Parameters that control the logging
    log_completions: bool = field(
        default=False,
        metadata={
            "help": "Whether to log a sample of (prompt, completion) pairs every `logging_steps` steps. If `rich` is "
            "installed, it prints the sample. If `wandb` and/or `trackio` logging is enabled, it logs it to `wandb` "
            "and/or `trackio`."
        },
    )
    log_multimodal: bool = field(
        default=True,
        metadata={
            "help": "Whether to log multimodal content (images, videos, etc.) together with completions. Disable this "
            "to reduce log size when using high-resolution multimodal data."
        },
    )
    num_completions_to_print: int | None = field(
        default=None,
        metadata={"help": "Number of completions to print with `rich`. If `None`, all completions are logged."},
    )
    log_unique_prompts: bool = field(
        default=False,
        metadata={
            "help": "Whether to log unique prompts. If `True`, only unique prompts are logged. If `False`, all "
            "prompts are logged."
        },
    )
    log_completions_hub_repo: str | None = field(
        default=None,
        metadata={
            "help": "Hugging Face Hub repository to save the completions. Should be a complete repository name like "
            "`'username/reponame'` or `'orgname/reponame'`, or just `'reponame'` in which case the repository will "
            "be created in the currently-logged-in Hugging Face user's namespace. Note that this repository will be "
            "public unless you set `hub_private_repo=True` or your organization's default is to create private "
            "repositories."
        },
    )

    # Parameters that control generation acceleration powered by transformers continuous batching
    use_transformers_continuous_batching: bool = field(
        default=False,
        metadata={
            "help": "Whether to use transformers' continuous batching engine for generating completions. Requires "
            "transformers>=5.8.0."
        },
    )
    transformers_continuous_batching_config: dict | str | None = field(
        default=None,
        metadata={"help": "Keyword arguments for `transformers.generation.ContinuousBatchingConfig`."},
    )

    # Deprecated parameters
    use_transformers_paged: bool = field(
        default=False,
        metadata={"help": "Deprecated. Use `use_transformers_continuous_batching` instead."},
    )
    vllm_importance_sampling_cap: float | None = field(
        default=None,
        metadata={
            "help": "Deprecated, use `vllm_importance_sampling_clip_max` instead. "
            "Importance sampling cap C used by `vllm_importance_sampling_mode`. For '*_truncate' modes, "
            "ratios are clipped from above at C. For '*_mask' modes, ratios larger than C are set to zero."
        },
    )

    def __post_init__(self):
        super().__post_init__()
        if self.peft_reference not in ("adapter_copy", "base"):
            raise ValueError(f"peft_reference must be 'adapter_copy' or 'base', got {self.peft_reference!r}")
        # The CLI passes the value as a string
        if isinstance(self.pad_to_multiple_of, str) and self.pad_to_multiple_of != "auto":
            self.pad_to_multiple_of = (
                None if self.pad_to_multiple_of.lower() in ("none", "null") else int(self.pad_to_multiple_of)
            )
        # Neuron compiles once per input shape, so padding bounds the number of compilations. On GPUs where SDPA uses
        # cuDNN, the trainer resolves "auto" once it knows the model's attention implementation (#8439)
        cudnn_sdpa_gpu = (
            torch.version.cuda is not None
            and self.device.type == "cuda"
            and torch.cuda.get_device_capability(self.device)[0] in (9, 10)
        )
        if self.pad_to_multiple_of == "auto" and not cudnn_sdpa_gpu:
            self.pad_to_multiple_of = 128 if self.device.type == "neuron" else None

        if self.use_transformers_paged:
            warnings.warn(
                "`use_transformers_paged` is deprecated and will be removed in v2.0.0. Use "
                "`use_transformers_continuous_batching` instead.",
                FutureWarning,
                stacklevel=3,
            )
            self.use_transformers_continuous_batching = True

        if self.parallelism_config is not None and (
            self.parallelism_config.cp_enabled or self.parallelism_config.sp_enabled
        ):
            raise ValueError(
                "GRPOTrainer does not support sequence-dim parallelism (`parallelism_config.cp_size > 1` or "
                "`parallelism_config.sp_size > 1`) yet. GRPO builds model inputs after generation inside the trainer, "
                "so Transformers' context-parallel / Ulysses sequence-parallel input sharding cannot be applied to the "
                "raw generation batch. Set both `cp_size=1` and `sp_size=1`, or disable `parallelism_config`."
            )

        structured_outputs = self.vllm_structured_outputs_regex is not None or "structured_outputs" in (
            self.generation_kwargs or {}
        )
        if (
            self.use_vllm
            and self.vllm_importance_sampling_correction
            and self.top_k == 0
            and (self.top_p < 1.0 or (self.min_p or 0.0) > 0.0 or structured_outputs)
        ):
            raise ValueError(
                "`top_p < 1.0`, `min_p > 0.0` or structured outputs need `top_k > 0`: vLLM bounds the candidate set "
                "it returns for each sampled token with `top_k` (e.g. `top_k=512`). Alternatively, set "
                "`vllm_importance_sampling_correction=False`."
            )

        if self.use_vllm and self.vllm_importance_sampling_correction and self.repetition_penalty != 1.0:
            raise ValueError(
                "`repetition_penalty != 1.0` needs `vllm_importance_sampling_correction=False`: vLLM applies the "
                "penalty to the log-probs it returns and the trainer does not, so the importance sampling ratios are "
                "biased."
            )

        self.scale_rewards = {True: "group", False: "none"}.get(self.scale_rewards, self.scale_rewards)

        if self.log_completions_hub_repo is not None and not self.log_completions:
            raise ValueError(
                "log_completions_hub_repo is set, but log_completions is False. Enable log_completions to upload "
                "completions to the Hub, or unset log_completions_hub_repo."
            )

        # `auto_find_batch_size` halves the train batch size on OOM, and the generation batch is derived from it. The
        # reduced batch is no longer guaranteed to hold full prompt groups, which breaks grouping the rewards by
        # prompt. There's no way to preserve the invariant while shrinking the batch, so reject it up front.
        if self.auto_find_batch_size:
            raise ValueError(
                "auto_find_batch_size is not supported by GRPO, because the generation batch must contain full "
                "prompt groups of num_generations completions, and reducing the batch size on out-of-memory breaks "
                "this invariant. Set auto_find_batch_size=False and lower per_device_train_batch_size instead."
            )

        num_processes = self.world_size
        # The current default effective batch size
        if self.generation_batch_size is None and self.steps_per_generation is None:
            self.steps_per_generation = self.gradient_accumulation_steps
            self.generation_batch_size = self.per_device_train_batch_size * num_processes * self.steps_per_generation
        elif self.generation_batch_size is not None and self.steps_per_generation is None:
            # Just ensure the value is divisible by the global batch size
            if self.generation_batch_size % (self.per_device_train_batch_size * num_processes) != 0:
                raise ValueError(
                    f"generation_batch_size ({self.generation_batch_size}) must be divisible by the global batch size "
                    f"({self.per_device_train_batch_size * num_processes})."
                )
            self.steps_per_generation = self.generation_batch_size // (
                self.per_device_train_batch_size * num_processes
            )
        elif self.generation_batch_size is None and self.steps_per_generation is not None:
            self.generation_batch_size = self.per_device_train_batch_size * num_processes * self.steps_per_generation
        else:
            raise ValueError(
                "'generation_batch_size' and 'steps_per_generation' can not be both configured at the same time"
            )

        if self.do_eval and self.eval_strategy != "no":
            # Determine the number of generations to use for evaluation
            num_generations = self.num_generations_eval or self.num_generations

            # Just ensure the value is divisible by the global batch size
            if (self.per_device_eval_batch_size * num_processes) % num_generations != 0:
                raise ValueError(
                    f"The global eval batch size ({self.per_device_eval_batch_size} * {num_processes}) must be "
                    f"divisible by the number of generations used for evaluation ({num_generations})."
                )

        # The generation batch must contain full prompt groups (no partials), so it must be divisible by
        # num_generations.
        if self.generation_batch_size % self.num_generations != 0:
            raise ValueError(
                f"generation_batch_size ({self.generation_batch_size}) must be divisible by num_generations "
                f"({self.num_generations})."
            )

        if self.num_generations < 2:
            raise ValueError(
                "GRPO requires at least 2 generations per prompt to calculate the advantages. You provided "
                f"{self.num_generations}, which is less than the minimum required."
            )

        # CISPO bounds the importance weight itself, not its distance to 1, so falling back to `epsilon` would clip every
        # weight
        if self.loss_type == "cispo" and self.epsilon_high is None:
            self.epsilon_high = 5.0
        if self.dynamic_sampling:
            if self.loss_type != "dapo" and not self.use_precomputed_advantages:
                raise ValueError(
                    "dynamic_sampling requires loss_type='dapo' unless rollout_func supplies precomputed advantages"
                )
            if self.multi_objective_aggregation != "sum_then_normalize" or self.scale_rewards not in ["group", "none"]:
                raise ValueError(
                    "dynamic_sampling requires sum_then_normalize aggregation and group-local reward statistics"
                )
            if self.dynamic_sampling_max_batches < 1:
                raise ValueError("dynamic_sampling_max_batches must be a positive integer")
            if (
                not math.isfinite(self.dynamic_sampling_reward_std_epsilon)
                or self.dynamic_sampling_reward_std_epsilon < 0
            ):
                raise ValueError("dynamic_sampling_reward_std_epsilon must be a finite non-negative number")
            local_generation_batch_size = self.generation_batch_size // num_processes
            if local_generation_batch_size % self.num_generations != 0:
                raise ValueError(
                    "dynamic_sampling requires each process's generation batch to contain complete prompt groups; "
                    f"generation_batch_size / world_size ({local_generation_batch_size}) must be divisible by "
                    f"num_generations ({self.num_generations})"
                )
        if self.active_sampling:
            if self.dynamic_sampling:
                raise ValueError(
                    "active_sampling and dynamic_sampling are separate refill strategies; enable only one"
                )
            if self.loss_type != "dapo" and not self.use_precomputed_advantages:
                raise ValueError(
                    "active_sampling requires loss_type='dapo' unless rollout_func supplies precomputed advantages"
                )
            if self.multi_objective_aggregation != "sum_then_normalize" or self.scale_rewards not in ["group", "none"]:
                raise ValueError(
                    "active_sampling requires sum_then_normalize aggregation and group-local reward statistics"
                )
            if self.active_sampling_max_batches < 1:
                raise ValueError("active_sampling_max_batches must be a positive integer")
            if (
                not math.isfinite(self.active_sampling_reward_std_epsilon)
                or self.active_sampling_reward_std_epsilon < 0
            ):
                raise ValueError("active_sampling_reward_std_epsilon must be a finite non-negative number")
            local_generation_batch_size = self.generation_batch_size // num_processes
            if local_generation_batch_size % self.num_generations != 0:
                raise ValueError(
                    "active_sampling requires each process's generation batch to contain complete prompt groups; "
                    f"generation_batch_size / world_size ({local_generation_batch_size}) must be divisible by "
                    f"num_generations ({self.num_generations})"
                )
        if self.active_sampling_oversample < 0 or self.active_sampling_oversample_refill < 0:
            raise ValueError("active_sampling_oversample and active_sampling_oversample_refill must be non-negative")
        if (self.active_sampling_oversample or self.active_sampling_oversample_refill) and not self.active_sampling:
            raise ValueError(
                "active_sampling_oversample and active_sampling_oversample_refill require active_sampling=True"
            )

        if self.gradient_checkpointing_min_tokens is not None and self.gradient_checkpointing_min_tokens < 1:
            raise ValueError("gradient_checkpointing_min_tokens must be a positive integer when provided.")
        if self.logits_chunk_size is not None and self.logits_chunk_size < 1:
            raise ValueError("logits_chunk_size must be a positive integer when provided.")
        if self.logits_chunk_size is not None:
            warnings.warn(
                "`logits_chunk_size` is deprecated and ignored: the fused LM head scores log-probabilities in chunks.",
                FutureWarning,
                stacklevel=2,
            )
        if self.vllm_importance_sampling_from_training_logps:
            warnings.warn(
                "`vllm_importance_sampling_from_training_logps` is deprecated and ignored: the importance-sampling "
                "ratio is computed in the loss from the training log-probs whenever none were precomputed.",
                FutureWarning,
                stacklevel=2,
            )

        if self.vllm_policy_parity_max_mean_logp_delta is not None and (
            not math.isfinite(self.vllm_policy_parity_max_mean_logp_delta)
            or self.vllm_policy_parity_max_mean_logp_delta <= 0
        ):
            raise ValueError("vllm_policy_parity_max_mean_logp_delta must be a finite positive number or None")
        if (
            isinstance(self.vllm_policy_parity_max_tokens, bool)
            or not isinstance(self.vllm_policy_parity_max_tokens, int)
            or self.vllm_policy_parity_max_tokens < 1
        ):
            raise ValueError("vllm_policy_parity_max_tokens must be a positive integer")
        if (
            isinstance(self.vllm_policy_parity_max_sequence_tokens, bool)
            or not isinstance(self.vllm_policy_parity_max_sequence_tokens, int)
            or self.vllm_policy_parity_max_sequence_tokens < 2
        ):
            raise ValueError("vllm_policy_parity_max_sequence_tokens must be an integer greater than one")

        if self.vllm_importance_sampling_cap is not None:
            warnings.warn(
                "`vllm_importance_sampling_cap` is deprecated and will be removed in v2.0.0. "
                "Use `vllm_importance_sampling_clip_max` instead.",
                FutureWarning,
                stacklevel=2,
            )
            self.vllm_importance_sampling_clip_max = self.vllm_importance_sampling_cap

        if (
            self.vllm_importance_sampling_clip_min is not None
            and self.vllm_importance_sampling_clip_max is not None
            and self.vllm_importance_sampling_clip_min >= self.vllm_importance_sampling_clip_max
        ):
            raise ValueError(
                f"vllm_importance_sampling_clip_min ({self.vllm_importance_sampling_clip_min}) must be less than "
                f"vllm_importance_sampling_clip_max ({self.vllm_importance_sampling_clip_max})."
            )

        if (
            self.vllm_importance_sampling_correction
            and self.vllm_importance_sampling_mode in ("token_truncate", "sequence_truncate")
            and self.vllm_importance_sampling_clip_min is None
            and self.vllm_importance_sampling_clip_max is None
        ):
            raise ValueError(
                "At least one of `vllm_importance_sampling_clip_min` or `vllm_importance_sampling_clip_max` "
                "must be set when `vllm_importance_sampling_mode` is a `*_truncate` mode."
            )
