# SAUCIS Reproducibility Package — Grover–Shor Preselection (Micro-Instances)

This folder contains a **complete, self-contained Python pipeline** that generates:
- all main-text **tables** as LaTeX `tabular` fragments under `tables/`
- all main-text **figures** as PDF files under `figs/`
- a `run_manifest.csv` audit log under `artifacts/`

The code is designed for the SAUCIS two-column format and produces LaTeX fragments compatible with:

- `\SafeInput{tables/compiled_budget_factoring.tex}`
- `\SafeInput{tables/compiled_budget_maxcut.tex}`
- `\SafeInput{tables/qaoa_maxcut_main.tex}`
- `\SafeInput{tables/epsilon_calibration.tex}`

> Note: Qiskit is optional. If Qiskit is unavailable, the compilation-budget tables are produced via **documented depth/gate proxies**.

## Quick start

```bash
python -m scripts.make_all
```

Outputs:
- `tables/factoring_results.tex`
- `tables/maxcut_results.tex`
- `tables/compiled_budget_factoring.tex`
- `tables/compiled_budget_maxcut.tex`
- `tables/qaoa_maxcut_main.tex`
- `tables/epsilon_calibration.tex`
- `figs/fig_pipeline_overview.pdf`
- `figs/epsilon_calibration_curve.pdf`
- `artifacts/run_manifest.csv`

## Requirements

- Python 3.10+
- numpy, pandas, matplotlib

Optional:
- qiskit (for real post-compilation metrics, else proxies are used)

Install (minimal):
```bash
pip install numpy pandas matplotlib
```

## Reproducibility notes

- Factoring micro-instances are enumerated exactly to obtain:
  - candidate set `A`
  - filter set `S_{rmax}`
  - verified-good set `G_{rmax}`
  - `q = |G|/|S|` and `P_good`
- Grover hit-probabilities `p_k` follow the effective model (paper Eq. pk_eff).
- `k*` selection follows a cost-aware scan of the feasible set under depth budget.

## File map

- `scripts/factoring.py` — enumerations + factoring table
- `scripts/maxcut.py` — Max-Cut instance + Grover/UQ metrics + QAOA proxy/simulator
- `scripts/epsilon_calibration.py` — depth-sweep calibration + fit + plot
- `scripts/compiled_budget.py` — compiled-budget evidence tables (Qiskit optional)
- `scripts/latex.py` — LaTeX table writers
- `scripts/make_all.py` — runs everything end-to-end


## Real post-compilation metrics with Qiskit (IBM backend / Fake backend)

This package includes a **Qiskit-based compilation path** to extract:

- scheduled cycle depth `D_cyc` (from `QuantumCircuit.duration` in backend `dt` units),
- native 2-qubit gate count `G2` (based on the backend `Target`),
- circuit duration `T_dur` (seconds if backend provides `dt`).

### Install optional dependencies

```bash
pip install qiskit qiskit-aer qiskit-ibm-runtime
```

### Run compilation evidence (same files used by the paper)

```bash
python -m scripts.compile_and_report \
  --track maxcut \
  --backend fake:manila \
  --seed_transpiler 42 \
  --out_dir tables/
```

Supported `--backend` values:
- `fake:<name>` e.g. `fake:manila`, `fake:jakarta`, `fake:perth` (depends on Qiskit version)
- `ibm:<backend-name>` e.g. `ibm:ibm_brisbane` (requires IBM Runtime credentials)

IBM credentials (one of the following):
- Environment variable: `QISKIT_IBM_TOKEN`
- Or stored account (depending on Qiskit version)

If Qiskit is not installed or a backend cannot be initialized, the code falls back to documented proxies.
