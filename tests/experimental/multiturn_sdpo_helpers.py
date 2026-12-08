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

"""Hand-built multi-turn token chains for the CarbonTeq multi-turn SDPO tests."""

import random

from trl.experimental.sdpo.multiturn_config import MultiTurnSDPOConfig
from trl.experimental.sdpo.multiturn_render import render_delta, render_first_prompt
from trl.experimental.sdpo.multiturn_types import ChainSegment, TokenChain


MODEL_ID = "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-Think"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "send",
            "description": "Send a message.",
            "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "body": {"type": "string"}}},
        },
    }
]

REPLIES = [
    "I should look up the record first.\n</think>\n\n<tool_call>\n<function=send>\n<parameter=to>\nalice\n"
    "</parameter>\n<parameter=body>\nhello there friend\n</parameter>\n</function>\n</tool_call><|im_end|>",
    "The tool answered, so I reply now.\n</think>\n\nAll done, the message was sent.<|im_end|>",
    "One more check before finishing.\n</think>\n\n<tool_call>\n<function=send>\n<parameter=to>\nbob\n"
    "</parameter>\n<parameter=body>\nsecond note\n</parameter>\n</function>\n</tool_call><|im_end|>",
]


def config(**kwargs) -> MultiTurnSDPOConfig:
    return MultiTurnSDPOConfig(enable_thinking=True, **kwargs)


def make_chain(tokenizer, replies=REPLIES, seed=0, episode_id="episode-0", user="Send alice a greeting."):
    """A chain of len(replies) turns: first prompt, then (action, tool result) pairs; the last action ends it."""
    rng = random.Random(seed)
    cfg = config()
    messages = [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": user}]
    segments = [ChainSegment("context", render_first_prompt(tokenizer, messages, TOOLS, cfg))]
    for turn, reply in enumerate(replies, start=1):
        ids = tokenizer.encode(reply, add_special_tokens=False)
        segments.append(ChainSegment("action", ids, [-rng.uniform(0.01, 2.0) for _ in ids]))
        if turn < len(replies):
            new = [{"role": "tool", "content": f"result of turn {turn}"}]
            segments.append(ChainSegment("context", render_delta(tokenizer, new, cfg), messages=new))
    return TokenChain(segments=segments, messages=messages, tools=TOOLS, episode_id=episode_id)
