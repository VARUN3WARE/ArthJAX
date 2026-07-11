# Notebooks

| Notebook | Where to run | Description |
|----------|--------------|-------------|
| [**Kaggle (live)**](https://www.kaggle.com/code/varunraosfanlkan/arthjax-gpu-macro-abm-world-model) | Kaggle GPU | Published demo — Run All, download charts |
| [`kaggle.ipynb`](kaggle.ipynb) | Kaggle GPU | Source notebook (v1.3: sim + policy CF + WM) |
| [`demo.ipynb`](demo.ipynb) | Local | Thin wrapper after `pip install -e .` |

## Run on Kaggle

**Live kernel:** https://www.kaggle.com/code/varunraosfanlkan/arthjax-gpu-macro-abm-world-model

Open → **Run All** → download PNGs from **Output** (`macro_evolution_v2.png`, `policy_counterfactual.png`, `real_vs_learned_v2.png`, …).

To republish from this repo (after pulling latest `kaggle.ipynb`):

```bash
# requires kaggle CLI + API token
kaggle kernels push -p notebooks/
```

Or upload [`kaggle.ipynb`](kaggle.ipynb) in the Kaggle UI. **Accelerator: GPU** · **Internet: On**.

## Local demo

```bash
pip install -e .
jupyter notebook notebooks/demo.ipynb
```

Legacy mega-notebook (`improved_synthetic_economy.ipynb`) stays local until retired.
