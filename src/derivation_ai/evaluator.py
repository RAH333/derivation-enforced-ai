import json
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .verifier import SymbolicDerivationVerifier

class TransformerDerivationEvaluator:
    """Benchmarks open-weights Transformers on intermediate derivation vs. intuitive shortcutting."""

    STEP_PATTERN = re.compile(
        r"Step\s+(\d+)[^:\n]*:[^\n=]*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
    )

    def __init__(self, model_name: str = "google/gemma-2-2b-it", rel_tol: float = 0.02):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.rel_tol = rel_tol
        self.verifier = SymbolicDerivationVerifier()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        if self.device == "cpu":
            self.model.to(self.device)
        self.model.eval()

    @classmethod
    def parse_step_outputs(cls, text: str) -> dict[int, float]:
        parsed = {}
        for match in cls.STEP_PATTERN.finditer(text):
            parsed[int(match.group(1))] = float(match.group(2))
        return parsed

    def predict(self, prompt: str, max_new_tokens: int = 320) -> str:
        formatted = (
            f"{prompt}\n\n"
            "Derive the exact engineering solution step by step using the format:\n"
            "Step 1 (<Variable>): <Equation> = <Numerical Value>\n"
            "Step 2 (<Variable>): <Equation> = <Numerical Value>"
        )
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True)

    def evaluate_file(self, jsonl_path: str, max_samples: int = 30, max_new_tokens: int = 320) -> dict:
        with open(jsonl_path, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f][:max_samples]

        total = 0
        full_derivation_ok = 0
        final_only_ok = 0
        shortcut_count = 0

        for idx, rec in enumerate(records, 1):
            gt_steps = self.parse_step_outputs(rec["output"])
            if not gt_steps:
                continue

            last_idx = max(gt_steps.keys())
            pred_text = self.predict(rec["instruction"], max_new_tokens=max_new_tokens)
            pred_steps = self.parse_step_outputs(pred_text)

            inter_valid = all(
                (s in pred_steps)
                and self.verifier.verify_numerical_step(pred_steps[s], gt_steps[s], self.rel_tol)
                for s in gt_steps if s != last_idx
            )
            final_valid = (
                (last_idx in pred_steps)
                and self.verifier.verify_numerical_step(pred_steps[last_idx], gt_steps[last_idx], self.rel_tol)
            )

            total += 1
            if inter_valid and final_valid:
                full_derivation_ok += 1
            if final_valid:
                final_only_ok += 1
                if not inter_valid:
                    shortcut_count += 1

            print(f"[{idx}/{len(records)}] Steps Valid: {inter_valid} | Final Valid: {final_valid}")

        denom = max(1, total)
        return {
            "total_evaluated": total,
            "full_derivation_accuracy": round(full_derivation_ok / denom, 4),
            "final_answer_accuracy": round(final_only_ok / denom, 4),
            "intuitive_shortcut_rate": round(shortcut_count / denom, 4),
        }
