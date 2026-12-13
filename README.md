# Bingham Plastic Fluid (BPF) for Graph-Based Semi-Supervised Node Classification

This repository contains the official Python implementation, preprocessed benchmark networks, and five-fold cross-validation scripts for the Bingham Plastic Fluid (BPF) label propagation model.

BPF formulates graph-based semi-supervised node classification as the steady-state flow of a viscoplastic fluid on a graph. Operating as a deterministic, hyperparameter-free three-stage pipeline, BPF combines symmetric degree normalization and zero-sum seed centering, a closed-form regularized discrete Poisson potential anchor, and an exact sparse linear program enforcing a canonical yield-stress threshold.

## Repository Structure

```text
BPFClassifier/
├── Code/
│   ├── bpf_solver.py           # Core BPF solver and all seven baseline implementations
│   ├── evaluate_metrics.py     # Macro-F1, Accuracy, P@k, Macro-PRA, and runtime evaluators
│   ├── run_ckm.py              # Reproduces the CKM-Physicians five-fold benchmark
│   ├── run_lazega.py           # Reproduces the Lazega-Law-Firm five-fold benchmark
│   ├── run_aucs.py             # Reproduces the AUCS multiplex five-fold benchmark
│   ├── run_polblogs.py         # Reproduces the PolBlogs five-fold benchmark
│   ├── run_ppi.py              # Reproduces the PPI-Disease five-fold benchmark
│   └── run_all_benchmarks.py   # Runs all five networks and outputs summary tables
├── Datasets/
│   ├── CKM-Physicians/         # Multi-relational social network and 5-fold splits
│   ├── Lazega-Law-Firm/        # Organizational multi-relational network and 5-fold splits
│   ├── AUCS/                   # Five-layer multiplex social network and 5-fold splits
│   ├── PolBlogs/               # Political blogosphere network and 5-fold splits
│   └── PPI-Disease/            # Scale-free biological network and 5-fold splits
├── results/
│   └── summary_table4.csv      # Reference benchmark results reported in the paper
├── requirements.txt            # Required Python packages and versions
├── LICENSE                     # MIT License
└── README.md                   # Repository documentation
```

## Installation and Dependencies

The codebase requires Python 3.9 or newer. Follow the steps below to clone the repository and install all required dependencies.

```bash
git clone https://github.com/your-username/BPFClassifier.git
cd BPFClassifier
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
```

Core dependencies include `numpy`, `scipy`, `networkx`, `scikit-learn`, and `pandas`.

## Reproducing Paper Results

Each benchmark script loads the exact stratified five-fold cross-validation splits stored in `Datasets/` and evaluates BPF alongside seven baseline methods (HMN, LGC, PL, BHD, Rand-Mincuts, MTV, and GSSL) across Macro-F1, Accuracy, Precision at $k$ ($\mathrm{P@}k$), Macro-PRA, and wall-clock runtime.

### Run Individual Datasets

```bash
python Code/run_ckm.py
python Code/run_lazega.py
python Code/run_aucs.py
python Code/run_polblogs.py
python Code/run_ppi.py
```

### Run All Five Benchmarks

To reproduce the complete experimental tables (Table 3 and Table 4) across all five networks in a single command, run:

```bash
python Code/run_all_benchmarks.py
```

The generated summary metrics will print to the console and save automatically to `results/reproduced_summary.csv`.

## Quick Usage Example

You can call the deterministic BPF solver directly on any sparse adjacency matrix `W` and binary seed matrix `Y_seed` (with shape `n x C`, where unlabeled rows contain zeros):

```python
import numpy as np
from scipy import sparse
from Code.bpf_solver import solve_bpf

# W: (n, n) symmetric sparse adjacency matrix
# Y_seed: (n, C) one-hot seed matrix for labeled nodes, zeros for unlabeled nodes
probabilities, predicted_labels, runtime_sec = solve_bpf(W, Y_seed)
```

## Citation

If you use this codebase or benchmark splits in your research, please cite our paper:

```bibtex
@article{bpf_ssl_2026,
  title   = {Bingham Plastic Fluid Model for Graph-Based Semi-Supervised Node Classification},
  author  = {Kumar, Sumit and Garg, Ruchi},
  journal = {},
  year    = {2027}
}
```

## License

This project is released under the MIT License. See the `LICENSE` file for details.
