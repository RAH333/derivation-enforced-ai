# Derivation-Enforced Scientific AI (`derivation-enforced-ai`)

[![DOI](https://zenodo.org)](https://doi.org)
[![License: MIT](https://shields.io)](LICENSE)

Official reference implementation, symbolic verification engine, and synthetic engineering dataset generator accompanying the working paper:  
**"Beyond Intuitive Surface Mapping: Enforcing Intermediate Mathematical and Scientific Derivation in Self-Developing Transformer Architectures"**  
*Author: Rahul Saini (TecX / Independent Researcher, Sikar, Rajasthan, India)*

---

## Core Architecture

When neural networks and self-developing Transformer models are trained solely on direct input–output pairs $(X, Y)$, gradient descent over weights ($W$) and biases ($b$) constructs shallow statistical shortcuts analogous to biological intuition—bypassing the true intermediate equations and causal state transitions ($X \rightarrow S_1 \rightarrow S_2 \rightarrow \dots \rightarrow S_n \rightarrow Y$).

This repository provides:
* **`src/derivation_ai/verifier.py`:** A deterministic **SymPy** verification gate enforcing algebraic equivalence and numerical consistency across intermediate derivation steps.
* **`src/derivation_ai/dataset_generator.py`:** A multi-domain engineering problem generator (**Solid Mechanics**, **Thermodynamics**, and **Fluid Mechanics**) outputting paired `intuitive_baseline.jsonl` and `derivation_enforced.jsonl` datasets.
* **`src/derivation_ai/evaluator.py`:** A PyTorch + Hugging Face evaluation harness measuring **Full Derivation Accuracy** vs. **Intuitive Shortcut Rate**.

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Verified Engineering Datasets
```bash
PYTHONPATH=src python scripts/build_datasets.py --samples 200
```

### 3. Run Unit Tests
```bash
PYTHONPATH=src pytest -v
```

### 4. Benchmark a Transformer Model
```bash
PYTHONPATH=src python scripts/run_benchmark.py --model google/gemma-2-2b-it
```

---

## Citation

```bibtex
@misc{saini2026beyond,
  author       = {Saini, Rahul},
  title        = {{Beyond Intuitive Surface Mapping: Enforcing Intermediate Mathematical and Scientific Derivation in Self-Developing Transformer Architectures}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1},
  doi          = {10.5281/zenodo.25437457},
  url          = {https://doi.org},
  note         = {Working paper, TecX / Independent Researcher, Sikar, Rajasthan, India}
}
```



# derivation-enforced-ai


```
derivation-enforced-ai/
├── .github/
│   └── workflows/
│       └── ci.yml
├── configs/
│   └── benchmark_config.yaml
├── data/
│   └── .gitkeep
├── paper/
│   └── CITATION.bib
├── src/
│   └── derivation_ai/
│       ├── __init__.py
│       ├── verifier.py
│       ├── dataset_generator.py
│       └── evaluator.py
├── scripts/
│   ├── build_datasets.py
│   └── run_benchmark.py
├── tests/
│   └── test_verifier.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```
