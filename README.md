# Bingham Plastic Fluid (BPF) for Graph-Based Semi-Supervised Node Classification

This repository contains the official Python implementation, preprocessed benchmark networks, five-fold cross-validation scripts, and summary results workbook for the Bingham Plastic Fluid (BPF) label propagation model.

BPF formulates graph-based semi-supervised node classification as the steady-state flow of a viscoplastic fluid on a graph. Operating as a deterministic, hyperparameter-free three-stage pipeline, BPF combines symmetric degree normalization and zero-sum seed centering, a closed-form regularized discrete Poisson potential anchor, and an exact sparse linear program enforcing a canonical yield-stress threshold.

## Where the BPF Model Is Implemented

* **Main Paper Implementation (`Code/run_paper_benchmark.py` → `get_bpf_score_clean`):**  
  The complete, self-contained **three-stage Poisson-anchored Bingham Plastic Fluid (BPF) solver** reported in the paper—comprising the closed-form zero-gauge Poisson pressure anchor, the sparse $L_1$ Bingham plug-flow linear program solved via HiGHS, and the $\frac{1}{n}P$ tie-breaking residual and simplex normalization—is implemented inside `Code/run_paper_benchmark.py` as `get_bpf_score_clean(graph_matx, train_nodes, labs, n_classes)`.

* **Legacy Boundary-Clamped Variant (`Code/gbssl.py` → `class BPF`):**  
  A simpler boundary-clamped $L_1$ total-variation linear programming class (`BPF`) without the Stage 1 Poisson anchor is also included in `Code/gbssl.py` alongside the classic diffusion and random-walk baselines (`LGC`, `HMN`, `PARW`, `OMNIProp`, and `CAMLP`).

## Repository Structure

```text
BPFClassifier/
├── Code/
│   ├── CKM_Physicans.py         # CKM-Physicians script (available at timilsinamohan/BHDClassifier)
│   ├── baselines_cut_2024.py    # Cut and TV baselines: PL (2020), Rand-Mincuts (2004), MTV (2013), and GSSL (2024)
│   ├── dataset_loaders.py       # Loaders and preprocessing routines for all five benchmark networks
│   ├── gbssl.py                 # Legacy GBSSL baselines (LGC, HMN, PARW, OMNIProp, CAMLP) and boundary-clamped BPF class
│   ├── multi_layer_benchmark.py # Multi-layer benchmark script (available at timilsinamohan/BHDClassifier)
│   └── run_paper_benchmark.py   # Main 5-fold benchmark + exact 3-stage BPF solver (get_bpf_score_clean) & L2 baselines (HMN, LGC, BHD)
├── Datasets/
│   ├── aucs/                    # AUCS five-layer multiplex social network
│   ├── ckm/                     # CKM-Physicians multi-relational social network
│   ├── lazega/                  # Lazega-Law-Firm multi-relational organizational network
│   ├── polblogs/                # PolBlogs political blogosphere network
│   └── ppi/                     # PPI-Disease scale-free biological network
├── Results/
│   └── results.xlsx             # Reference benchmark results and figures reported in the paper
├── LICENSE                      # MIT License
├── README.md                    # Repository documentation
└── requirements.txt             # Required Python packages and versions
```

## Installation and Dependencies

The codebase requires Python 3.9 or newer. Follow the steps below to clone the repository and install all required dependencies.

```bash
git clone https://github.com/drsumitkumar/BPFClassifier.git
cd BPFClassifier
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
```

Core dependencies include `numpy`, `scipy`, `networkx`, `scikit-learn`, `pandas`, and `openpyxl` (for reading and writing `.xlsx` workbooks).

## Reproducing Paper Results

The main script loads all five networks from `Datasets/`, runs stratified five-fold cross-validation across all eight models (`BPF`, `BHD`, `HMN`, `LGC`, `PL`, `Rand-Mincuts`, `MTV`, and `GSSL`), and evaluates Macro-F1, Accuracy, Precision at $k$ ($\mathrm{P@}k$), Macro-AUROC/PRA, and wall-clock runtime.

### Run the Full Benchmark Suite

From the repository root, run:

```bash
python Code/run_paper_benchmark.py
```

Raw per-fold metrics are saved to `results/all_folds_raw_results.csv`. All aggregated reference tables, statistical tests, and figures reported in the paper are stored in:

```text
Results/results.xlsx
```

## Quick Usage Example

To run the exact three-stage BPF solver directly on any sparse symmetric adjacency matrix `W` and labeled seed indices:

```python
import sys
sys.path.append("Code")
from run_paper_benchmark import get_bpf_score_clean

# W: (n, n) symmetric sparse adjacency matrix
# train_nodes: 1D array of labeled node indices
# labs: 1D array of integer class labels (0..n_classes-1) for train_nodes
probs, pred_labels = get_bpf_score_clean(W, train_nodes, labs, n_classes)
```

## Acknowledgments

The Boundary Heat Diffusion (BHD) baseline comparison and dataset setup reference `CKM_Physicans.py` and `multi_layer_benchmark.py` from [timilsinamohan/BHDClassifier](https://github.com/timilsinamohan/BHDClassifier) (Timilsina et al., *Neural Networks*, 2022). Both scripts originate from that repository; please visit the original repository for their source and updates.

The legacy diffusion and random-walk baselines in `Code/gbssl.py` retain their original author credit and MIT license header (Yuto Yamaguchi).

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
