import argparse
import json
import yaml
from derivation_ai.evaluator import TransformerDerivationEvaluator

def main():
    parser = argparse.ArgumentParser(description="Run Derivation-Enforced Transformer Benchmark.")
    parser.add_argument("--config", default="configs/benchmark_config.yaml")
    parser.add_argument("--model", default=None, help="Hugging Face model ID override")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    eval_cfg = full_cfg["evaluation"]
    data_cfg = full_cfg["dataset"]
    model_id = args.model or eval_cfg["model_name"]

    evaluator = TransformerDerivationEvaluator(
        model_name=model_id,
        rel_tol=eval_cfg["relative_tolerance"],
    )
    summary = evaluator.evaluate_file(
        jsonl_path=data_cfg["derivation_output_path"],
        max_samples=eval_cfg["max_samples"],
        max_new_tokens=eval_cfg["max_new_tokens"],
    )
    print("\n=== Benchmark Results ===")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
