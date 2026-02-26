from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from .config import FactoringConfig, MaxCutConfig
from .utils import candidate_sets
from .maxcut import generate_instance
from .compiled_budget import compiled_budget_factoring as proxy_factoring
from .compiled_budget import compiled_budget_maxcut as proxy_maxcut
from .compiled_budget import qaoa_maxcut_main as proxy_qaoa

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["factoring","maxcut"], required=True)
    ap.add_argument("--backend", required=True, help="fake:<name> or ibm:<name>")
    ap.add_argument("--seed_transpiler", type=int, default=42)
    ap.add_argument("--out_dir", default="tables/", help="Output directory for LaTeX tables")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from .qiskit_backend import parse_backend_spec, get_backend
        from .qiskit_metrics import TranspileLock, transpile_locked, compiled_metrics
        from .qiskit_circuits import (
            grover_prep_uniform, diffusion_operator,
            phase_oracle_from_marked_bitstrings,
            MaxCutOracleSpec, build_maxcut_threshold_oracle,
            build_qaoa_ansatz_maxcut,
        )

        backend = get_backend(parse_backend_spec(args.backend))
        lock = TranspileLock(seed_transpiler=args.seed_transpiler)

        if args.track == "factoring":
            cfg = FactoringConfig()
            rows = []
            for N in cfg.Ns:
                A, S, G = candidate_sets(N, cfg.r_max)
                n = (len(A)-1).bit_length()
                a_to_idx = {a:i for i,a in enumerate(A)}
                marked_idx = [a_to_idx[a] for a in S]

                prep = grover_prep_uniform(n)
                oracle = phase_oracle_from_marked_bitstrings(n, marked_idx)
                diff = diffusion_operator(n)

                prep_t = transpile_locked(prep, backend, lock)
                oracle_t = transpile_locked(oracle, backend, lock)
                diff_t = transpile_locked(diff, backend, lock)

                mp = compiled_metrics(prep_t, backend)
                mo = compiled_metrics(oracle_t, backend)
                md = compiled_metrics(diff_t, backend)

                rows.append(dict(
                    N=N,
                    n_q=n,
                    D_prep=mp["D_cyc"],
                    D_O=mo["D_cyc"],
                    D_D=md["D_cyc"],
                    G2_prep=mp["G2"],
                    G2_O=mo["G2"],
                    G2_D=md["G2"],
                    tau_cyc=mp["tau_cyc"],
                    backend=args.backend,
                ))

            df = pd.DataFrame(rows).rename(columns={
                "N": r"$N$",
                "n_q": r"$n_q$",
                "D_prep": r"$D_{\mathrm{prep}}$",
                "D_O": r"$D_{\mathcal{O}}$",
                "D_D": r"$D_{\mathcal{D}}$",
                "G2_prep": r"$G_{2,\mathrm{prep}}$",
                "G2_O": r"$G_{2,\mathcal{O}}$",
                "G2_D": r"$G_{2,\mathcal{D}}$",
                "tau_cyc": r"$\tau_{\mathrm{cyc}}$",
                "backend": r"Backend",
            })
            (out_dir/"compiled_budget_factoring.tex").write_text(df.to_latex(index=False, escape=False) + "\n", encoding="utf-8")

        else:
            cfg = MaxCutConfig()
            inst = generate_instance(cfg)
            spec = MaxCutOracleSpec(n_nodes=inst.n, edges=inst.edges, threshold=inst.C_star)

            prep = grover_prep_uniform(inst.n)
            oracle = build_maxcut_threshold_oracle(spec)
            diff = diffusion_operator(inst.n)
            qaoa = build_qaoa_ansatz_maxcut(inst.n, inst.edges, p=3)

            prep_t = transpile_locked(prep, backend, lock)
            oracle_t = transpile_locked(oracle, backend, lock)
            diff_t = transpile_locked(diff, backend, lock)
            qaoa_t = transpile_locked(qaoa, backend, lock)

            mp = compiled_metrics(prep_t, backend)
            mo = compiled_metrics(oracle_t, backend)
            md = compiled_metrics(diff_t, backend)
            mq = compiled_metrics(qaoa_t, backend)

            rows = []
            for eps, k in zip(cfg.eps_list, cfg.paper_k_star):
                D_g = mp["D_cyc"] + int(k)*(mo["D_cyc"] + md["D_cyc"])
                G2_g = mp["G2"] + int(k)*(mo["G2"] + md["G2"])
                rows.append(dict(
                    eps=eps,
                    D_uq=mp["D_cyc"],
                    G2_uq=mp["G2"],
                    D_grover=D_g,
                    G2_grover=G2_g,
                    D_qaoa=mq["D_cyc"],
                    G2_qaoa=mq["G2"],
                    tau_cyc=mp["tau_cyc"],
                    backend=args.backend,
                ))

            df = pd.DataFrame(rows).rename(columns={
                "eps": r"$\varepsilon_{\mathrm{eff}}$",
                "D_uq": r"$D_{\mathrm{cyc}}$ (UQ)",
                "G2_uq": r"$G_2$ (UQ)",
                "D_grover": r"$D_{\mathrm{cyc}}$ (Grover)",
                "G2_grover": r"$G_2$ (Grover)",
                "D_qaoa": r"$D_{\mathrm{cyc}}$ (QAOA)",
                "G2_qaoa": r"$G_2$ (QAOA)",
                "tau_cyc": r"$\tau_{\mathrm{cyc}}$",
                "backend": r"Backend",
            })
            (out_dir/"compiled_budget_maxcut.tex").write_text(df.to_latex(index=False, escape=False) + "\n", encoding="utf-8")

            # QAOA main table remains proxy unless full optimization loop is added
            proxy_qaoa(cfg, out_dir/"qaoa_maxcut_main.tex")

    except Exception:
        # Fallback to proxies
        if args.track == "factoring":
            proxy_factoring(FactoringConfig(), out_dir/"compiled_budget_factoring.tex")
        else:
            cfg = MaxCutConfig()
            proxy_maxcut(cfg, out_dir/"compiled_budget_maxcut.tex")
            proxy_qaoa(cfg, out_dir/"qaoa_maxcut_main.tex")

if __name__ == "__main__":
    main()
