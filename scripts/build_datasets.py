import argparse
import yaml
from derivation_ai.dataset_generator import MultiDomainEngineeringGenerator

def main():
    parser = argparse.ArgumentParser(description="Build SymPy-verified engineering datasets.")
    parser.add_argument("--config", default="configs/benchmark_config.yaml")
    parser.add_argument("--samples", type=int, default=None, help="Override samples per domain")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["dataset"]

    n_samples = args.samples if args.samples is not None else cfg["samples_per_domain"]
    gen = MultiDomainEngineeringGenerator()
    total = gen.export_jsonl(
        samples_per_domain=n_samples,
        intuitive_path=cfg["intuitive_output_path"],
        derivation_path=cfg["derivation_output_path"],
        seed=cfg["seed"],
    )
    print(f"Generated {total} verified samples -> {cfg['derivation_output_path']}")

if __name__ == "__main__":
    main()
  
