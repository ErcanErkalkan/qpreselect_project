from __future__ import annotations

# Allow running this script without installing the package:
import sys
from pathlib import Path as _Path
_THIS_DIR = _Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import argparse
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from qpreselect.io import load_yaml, save_json
from qpreselect.grover import GroverParams
from qpreselect.factoring import expected_times, ShorProxyParams
from qpreselect.maxcut import maxcut_results, load_maxcut_instance, brute_force_optimum
from qpreselect.plots import plot_pipeline_figure, plot_psucc_curve, plot_speedup_curve
from qpreselect.tables import write_table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/config.yaml")
    args = ap.parse_args()

    cfg = load_yaml(args.config)

    out_dir = Path(cfg["paths"]["outputs_dir"]).resolve()
    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"
    man_dir = out_dir / "manifests"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    man_dir.mkdir(parents=True, exist_ok=True)

    gcfg = cfg["grover"]
    gp = GroverParams(
        tau=float(gcfg["tau"]),
        D_prep=int(gcfg["D_prep"]),
        D_iter=int(gcfg["D_iter"]),
        D_max=int(gcfg["D_max"]),
        T_oracle_frac=float(gcfg.get("T_oracle_frac", 0.5)),
    )

    # Figure: pipeline
    plot_pipeline_figure(fig_dir / "pipeline.pdf")

    # ---------------- Factoring ----------------
    fcfg = cfg["factoring"]
    Ns = list(map(int, fcfg["Ns"]))
    r_max = int(fcfg["r_max"])
    eps_table = float(fcfg["eps_eff_for_tables"])
    T_verify_fac = float(fcfg["T_verify"])
    conditional_shor = bool(fcfg.get("conditional_shor", True))
    sp = ShorProxyParams(delta=float(fcfg["shor"]["delta"]))

    fac_rows: List[Dict[str, Any]] = []
    for N in Ns:
        fac_rows.append(expected_times(
            N=N,
            r_max=r_max,
            eps_eff=eps_table,
            gp=gp,
            T_verify=T_verify_fac,
            sp=sp,
            conditional_shor=conditional_shor,
        ))

    df_fac = pd.DataFrame(fac_rows)[
        ["N", "n", "A_size", "G_size", "M_over_N", "P_good", "k_star", "ratio_fac_over_base", "ratio_fac_over_B2"]
    ].copy()
    write_table(df_fac, tab_dir / "factoring_results.csv", tab_dir / "factoring_results.tex", floatfmt="%.3f")

    # ---------------- MaxCut ----------------
    mcfg = cfg["maxcut"]
    instance_path = str(Path(mcfg["instance_path"]).resolve())
    eps_sweep = [float(x) for x in mcfg["eps_eff_sweep"]]
    T_verify_mc = float(mcfg["T_verify"])

    rows_mc = maxcut_results(instance_path=instance_path, eps_list=eps_sweep, gp=gp, T_verify=T_verify_mc)
    df_mc = pd.DataFrame(rows_mc)[["eps_eff", "k_star", "p_k", "E_oracles_grover", "E_oracles_uniform"]].copy()
    write_table(df_mc, tab_dir / "maxcut_results.csv", tab_dir / "maxcut_results.tex", floatfmt="%.3f")

    # Figures from instance
    G = load_maxcut_instance(instance_path)
    opt = brute_force_optimum(G)
    marked_fraction = float(opt["marked_fraction"])

    plot_psucc_curve(
        out_pdf=fig_dir / "psucc_curve.pdf",
        gp=gp,
        marked_fraction=marked_fraction,
        eps_list=eps_sweep,
        k_max_cap=int(cfg["plots"]["psucc_curve"].get("k_max_cap", 25)),
    )

    scfg = cfg["plots"]["speedup_curve"]
    plot_speedup_curve(
        out_pdf=fig_dir / "speedup_curve.pdf",
        N=int(scfg["N_for_curve"]),
        r_max=r_max,
        gp=gp,
        T_verify=T_verify_fac,
        sp=sp,
        conditional_shor=conditional_shor,
        eps_min=float(scfg["eps_min"]),
        eps_max=float(scfg["eps_max"]),
        eps_points=int(scfg["eps_points"]),
    )

    manifest = {
        "project": cfg["project"],
        "config_path": args.config,
        "outputs": {
            "tables": [str(p) for p in sorted(tab_dir.glob("*"))],
            "figures": [str(p) for p in sorted(fig_dir.glob("*"))],
        },
        "notes": [
            "Model-based reproduction (no hardware).",
            "Copy outputs/figures/*.pdf and outputs/tables/*.tex into your LaTeX folder.",
        ],
    }
    save_json(man_dir / "run_manifest.json", manifest)

    print("Done.")
    print("Tables :", tab_dir)
    print("Figures:", fig_dir)
    print("Manifest:", man_dir / "run_manifest.json")


if __name__ == "__main__":
    main()
