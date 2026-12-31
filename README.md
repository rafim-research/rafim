# RAFIM: Role-Aware and Fair Influence Maximization

Research artifact for **RAFIM** (Role-Aware and Fair Influence Maximization), an influence maximization framework that integrates role-awareness and fairness into a unified pipeline.

---

## Repository Structure

```text
rafim/
├── LICENSE
├── README.md
├── requirements.txt
├── STRUCTURE.md       # Full file-by-file directory listing
├── experiments/       # Per-dataset pipelines (karate, netscience, facebook, lastfm)
│   ├── <dataset>/     # struc2vec -> role-discovery -> rclt -> drl -> baseline-evaluation
│   │   │              # (covers RAFIM vs. baselines, diffusion robustness, and ablation analysis)
│   │   └── ablations/ # node2vec -> vanilla, role_only, fair_only, rafim-std-lt
│   └── execution-time-analysis.ipynb  # Seed-generation runtime benchmarks
├── scripts/           # generate-node-threshold-files, baseline-evaluation-plots,
│                      # execution-time-analysis-plots
└── results/           # Saved baseline evaluation CSVs (6 metrics across 4 datasets)
```

For exact filenames across all datasets, see [`STRUCTURE.md`](STRUCTURE.md).

---

## Environment & Dependencies

- **Python:** 3.10
- **Core Libraries:** `networkx==3.6.1`, `gensim==4.4.0`, `fastdtw==0.3.4`, `hdbscan==0.8.41`, `numpy==2.0.2`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `matplotlib==3.10.0`, `torch==2.10.0`, `torch-geometric==2.7.0` (pinned in `requirements.txt`)
- **External Dependency:** Python 3 implementation of `struc2vec` (`https://github.com/sebkaz/struc2vec`) with optimizations `OPT1`–`OPT3` enabled

> `requirements.txt` reflects the primary imports verified across the notebooks; notebook runtimes (such as Kaggle) may also include additional pre-installed utilities.

To install Python dependencies:

```bash
pip install -r requirements.txt
```

If you are running on GPU hardware, install the CUDA-compatible wheels for `torch` and `torch-geometric` matching your driver/toolkit before or alongside the requirements file.

### Hardware & Execution Environments

Experiments were split across Kaggle environments:

- **Role discovery and diffusion graph construction:** Intel Xeon CPU (4 virtual CPUs), 30 GB RAM
- **Double DQN (DDQN) training:** 2 × NVIDIA Tesla T4 GPUs (16 GB VRAM each), 29 GB RAM
  
---

## Datasets

| Folder | Dataset | Nodes | Edges | Source |
| :--- | :--- | ---: | ---: | :--- |
| `karate/` | Mirrored Karate Club | 68 | 155 | [`struc2vec` Repo](https://github.com/sebkaz/struc2vec) |
| `netscience/` | NetScience (LCC) | 379 | 914 | [Newman NetData](https://websites.umich.edu/~mejn/netdata/) |
| `facebook/` | Facebook Ego | 4,039 | 88,234 | [SNAP](https://snap.stanford.edu/data/ego-Facebook.html) |
| `lastfm/` | LastFM Asia | 7,624 | 27,806 | [SNAP](https://snap.stanford.edu/data/feather-lastfm-social.html) |

---

## Execution Order

> **Before running:** Notebooks use placeholder paths for input datasets and artifacts, and output paths were adjusted in a couple of notebooks. Please review and update all input/output paths in each notebook to match your environment.
> - **Kaggle:** Upload the notebook along with the required input files (referenced inside each notebook) and run it.
> - **Local machine:** Set up Python 3.10, install dependencies (`pip install -r requirements.txt`) and the external `struc2vec` implementation, prepare the required input files (referenced inside each notebook), and execute the notebooks in order.

1. **Threshold Realizations**
   - `scripts/generate-node-threshold-files.ipynb` — Generates 100 pre-computed node threshold realizations sampled from `Beta(3, 2)` (mean 0.6).

2. **Per-Dataset Pipeline** (`karate`, `netscience`, `facebook`, `lastfm` under `experiments/<dataset>/`)
   - `struc2vec_<dataset>.ipynb` — Computes `struc2vec` embeddings.
   - `role-discovery_<dataset>.ipynb` — Runs HDBSCAN clustering and maps roles (`R1`–`R7`) using an adaptive Guimerà & Amaral role taxonomy.
   - `rclt_<dataset>.ipynb` — Builds the role-conditioned Linear Threshold (RCLT) diffusion graph.
   - `drl_<dataset>.ipynb` — Trains the Double DQN agent and retains the highest-reward checkpoint along with the seed set for the maximum budget.
   - `baseline-evaluation-<dataset>.ipynb` — Evaluates RAFIM against baselines (`Random`, `Degree`, `CELF`) and writes CSV outputs to `results/`.
   - `ablations/` — Computes `node2vec` embeddings and trains the ablation variants (`vanilla_ablation`, `role_only_ablation`, `fair_only_ablation`, `rafim-std-lt-ablation`) with a Double DQN agent, retaining the highest-reward checkpoint along with the seed set for the maximum budget.

3. **Timing & Plotting**
   - `experiments/execution-time-analysis.ipynb` — Benchmarks seed-generation runtime.
   - `scripts/baseline-evaluation-plots.ipynb` — Generates evaluation plots from `results/*.csv`.
   - `scripts/execution-time-analysis-plots.ipynb` — Generates runtime comparison figures.

---

## Included Results

Each CSV contains the evaluation results comparing RAFIM against baselines (`Random`, `Degree`, `CELF`), diffusion robustness analysis, and the ablation study for the corresponding dataset:

- `results/ego-facebook-baseline-evaluation-results.csv`
- `results/karate-club-mirrored-baseline-evaluation-results.csv`
- `results/lastfm-asia-baseline-evaluation-results.csv`
- `results/netscience-lcc-baseline-evaluation-results.csv`

---

## License

Released under the [MIT License](LICENSE) (Copyright (c) 2026 RAFIM Research Project).
