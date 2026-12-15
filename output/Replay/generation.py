"""Local DeepSeek inference and short-answer decoding."""

import re
import time

ANSWER_PROMPT = (
    "Answer the question from the supplied evidence. Return exactly one line, "
    "starting with ANSWER: followed by a short answer, without explanation. "
    "If the evidence does not support an answer, end with ANSWER: ABSTAIN."
)
ANSWER_LINE = re.compile(r"(?im)^\s*(?:\*\*)?ANSWER\s*:(?:\*\*)?\s*(.+?)\s*$")


def response_body(raw):
    return raw.rsplit("</think>", 1)[-1].strip()


def parse_answer(raw):
    body = response_body(raw)
    if not body:
        return None, "empty_answer"
    lines = ANSWER_LINE.findall(body)
    if len(lines) != 1:
        return None, "answer_parse_failed"
    answer = lines[0].strip().strip("`*").strip()
    if not answer or len(answer.split()) > 40:
        return None, "answer_parse_failed"
    if answer.rstrip(".").upper() == "ABSTAIN":
        return None, "generator_abstained"
    return answer, None


class LocalDeepSeek:
    def __init__(self, snapshot, backend):
        self.backend = backend
        if backend == "mlx":
            from mlx_lm import load

            self.model, self.tokenizer = load(str(snapshot), tokenizer_config={"trust_remote_code": False})
            self.device = "apple-gpu"
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                snapshot, local_files_only=True, use_safetensors=True, torch_dtype=dtype,
            ).to(self.device).eval()

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def render(self, text):
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
        )
        if prompt.endswith("<think>\n"):
            prompt += "</think>\n\n"
        return prompt

    def infer(self, prompt, seed, max_tokens, temperature, top_p):
        start = time.monotonic()
        if self.backend == "mlx":
            import mlx.core as mx
            from mlx_lm import stream_generate
            from mlx_lm.sample_utils import make_sampler

            mx.random.seed(seed)
            chunks = []
            for chunk in stream_generate(
                self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens,
                sampler=make_sampler(temp=temperature, top_p=top_p),
            ):
                chunks.append(chunk.text)
            return {
                "raw": "".join(chunks),
                "seconds": time.monotonic() - start,
                "input_tokens": chunk.prompt_tokens,
                "output_tokens": chunk.generation_tokens,
                "peak_memory_gb": chunk.peak_memory,
                "finish_reason": chunk.finish_reason,
            }
        import torch

        torch.manual_seed(seed)
        inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            result = self.model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=True, temperature=temperature,
                top_p=top_p, pad_token_id=self.tokenizer.eos_token_id,
            )
        length = inputs.input_ids.shape[1]
        tokens = result[0, length:]
        raw = self.tokenizer.decode(tokens, skip_special_tokens=False)
        eos = self.tokenizer.eos_token
        return {
            "raw": raw.removesuffix(eos) if eos else raw,
            "seconds": time.monotonic() - start,
            "input_tokens": length,
            "output_tokens": len(tokens),
        }
