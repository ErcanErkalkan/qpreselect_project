# qpreselect — Reproducibility project

This repository reproduces the **model-based** results and figures in your manuscript
“Towards quantum advantage with Shor and Grover: a noise-aware hybrid pipeline …”.

It generates:
- Factoring micro-instances (N ∈ {33, 77, 91}): marked fraction, k*, and speedup ratios vs baselines.
- Max-Cut (10 nodes): k*, p(k*), expected oracle calls vs uniform baseline.
- Figures: `pipeline.pdf`, `psucc_curve.pdf`, `speedup_curve.pdf`.
- CSV + LaTeX tables for direct inclusion in the paper.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python scripts/run_all.py --config config/config.yaml
```

Outputs:
- `outputs/tables/`  (CSV + .tex)
- `outputs/figures/` (PDF)
- `outputs/manifests/run_manifest.json`

## LaTeX usage

Copy generated PDFs and table-tex files into your LaTeX folder (where `main.tex` is):

```bash
cp outputs/figures/*.pdf /path/to/latex/
cp outputs/tables/*.tex  /path/to/latex/
```
