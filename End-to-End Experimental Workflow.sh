# 1. Generate 600 SymPy-verified engineering problems (200 per domain)
PYTHONPATH=src python scripts/build_datasets.py --samples 200

# 2. Train the Intuitive Baseline LoRA adapter (X -> Y)
PYTHONPATH=src python scripts/train_lora.py --mode intuitive

# 3. Train the Derivation-Enforced LoRA adapter (X -> S1 -> S2 -> S3 -> Y)
PYTHONPATH=src python scripts/train_lora.py --mode derivation

# 4. Benchmark step-by-step derivation accuracy vs. shortcut rate
PYTHONPATH=src python scripts/run_benchmark.py --model checkpoints/derivation-lora/derivation
