from __future__ import annotations
from pathlib import Path
import pandas as pd
import time

from .config import FactoringConfig, MaxCutConfig
from .factoring import compute_factoring_table, write_factoring_results_tex
from .maxcut import generate_instance, compute_maxcut_table, write_maxcut_results_tex
from .epsilon_calibration import run_calibration
from .compiled_budget import compiled_budget_factoring, compiled_budget_maxcut, qaoa_maxcut_main
from .fig_pipeline import draw_pipeline

def main() -> None:
    root = Path(__file__).resolve().parents[1]
    tables = root / "tables"
    figs = root / "figs"
    artifacts = root / "artifacts"

    t0 = time.time()

    # 1) Factoring results (LaTeX table)
    fac_cfg = FactoringConfig()
    df_fac = compute_factoring_table(fac_cfg)
    write_factoring_results_tex(df_fac, tables / "factoring_results.tex")

    # 2) Max-Cut results (LaTeX table)
    mc_cfg = MaxCutConfig()
    inst = generate_instance(mc_cfg)
    df_mc = compute_maxcut_table(mc_cfg, inst)
    write_maxcut_results_tex(df_mc, tables / "maxcut_results.tex")

    # 3) Calibration table + curve
    run_calibration(tables, figs)

    # 4) Proxy "compiled budget" evidence tables
    compiled_budget_factoring(fac_cfg, tables / "compiled_budget_factoring.tex")
    compiled_budget_maxcut(mc_cfg, tables / "compiled_budget_maxcut.tex")
    qaoa_maxcut_main(mc_cfg, tables / "qaoa_maxcut_main.tex")

    # 5) Pipeline overview figure
    draw_pipeline(figs / "fig_pipeline_overview.pdf")

    # 6) Run manifest
    manifest = []
    manifest.append(dict(
        artifact="factoring_results",
        path=str((tables / "factoring_results.tex").relative_to(root)),
        rows=len(df_fac),
    ))
    manifest.append(dict(
        artifact="maxcut_results",
        path=str((tables / "maxcut_results.tex").relative_to(root)),
        rows=len(df_mc),
        rho=float(df_mc["rho"].iloc[0]),
        M=int(df_mc["M"].iloc[0]),
        N_state=int(df_mc["N_state"].iloc[0]),
        C_star=int(df_mc["C_star"].iloc[0]),
    ))
    manifest.append(dict(
        artifact="epsilon_calibration_table",
        path=str((tables / "epsilon_calibration.tex").relative_to(root)),
    ))
    manifest.append(dict(
        artifact="epsilon_calibration_curve",
        path=str((figs / "epsilon_calibration_curve.pdf").relative_to(root)),
    ))
    manifest.append(dict(
        artifact="compiled_budget_factoring",
        path=str((tables / "compiled_budget_factoring.tex").relative_to(root)),
    ))
    manifest.append(dict(
        artifact="compiled_budget_maxcut",
        path=str((tables / "compiled_budget_maxcut.tex").relative_to(root)),
    ))
    manifest.append(dict(
        artifact="qaoa_maxcut_main",
        path=str((tables / "qaoa_maxcut_main.tex").relative_to(root)),
    ))
    manifest.append(dict(
        artifact="pipeline_overview",
        path=str((figs / "fig_pipeline_overview.pdf").relative_to(root)),
    ))
    manifest.append(dict(
        artifact="elapsed_seconds",
        value=round(time.time() - t0, 3),
    ))

    artifacts.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest).to_csv(artifacts / "run_manifest.csv", index=False)

if __name__ == "__main__":
    main()
