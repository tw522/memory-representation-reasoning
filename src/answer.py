"""Shared Qwen answer generation with preflight and postflight checks."""
from memory_generation import MODEL, OPTIONS
from prepare_dataset import require

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
PROMPT_VERSION = "legacy-qa-v1"


def user_prompt(question, context):
    return f"""
Answer the question using only the provided memory.

Rules:
1. Use only information supported by the memory.
2. Do not invent information.
3. If the memory does not contain the answer,
   respond with "I don't know".
4. Keep the answer short and direct.

Memory:
{context}

Question:
{question}

Answer:
"""


def request(question, block, count, reserve):
    require(type(reserve) is int and reserve > 0, "Invalid generation reserve")
    prompt = user_prompt(question, block)
    require("<|im_" not in prompt and "<|endoftext|>" not in prompt, "Embedded chat control token")
    rendered = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
                f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
    tokens = count(rendered)
    require(tokens + reserve <= OPTIONS["num_ctx"],
            f"Unsafe context: {tokens} prompt + {reserve} generation > {OPTIONS['num_ctx']}")
    return dict(user_prompt=prompt, prompt_tokens_estimate=tokens, user_tokens=count(prompt),
                reserved_generation=reserve, options={**OPTIONS,"num_predict":reserve})


def answer(row, chat):
    response = chat(model=MODEL, messages=[dict(role="system",content=SYSTEM),
                                         dict(role="user",content=row["user_prompt"])],
                    options=row["options"].copy())
    row.update(prompt_eval_count=response.prompt_eval_count, eval_count=response.eval_count,
               done_reason=response.done_reason, raw_response=response.message.content)
    require(response.prompt_eval_count == row["prompt_tokens_estimate"],
            "Prompt length mismatch or missing model count. Check template and truncation.")
    require(response.done and response.done_reason=="stop" and
            isinstance(response.eval_count,int) and 0 < response.eval_count <= row["reserved_generation"],
            "Incomplete or oversized generation")
    require(isinstance(response.message.content,str) and response.message.content.strip(),
            "Empty answer")
    row["generated_answer"] = response.message.content.strip()
