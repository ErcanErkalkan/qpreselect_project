from __future__ import annotations

from typing import Dict, List

import networkx as nx

from .grover import GroverParams, k_star, survival
from .io import load_json


def load_maxcut_instance(path: str) -> nx.Graph:
    obj = load_json(path)
    G = nx.Graph()
    G.add_nodes_from(obj["nodes"])
    for (u, v, w) in obj["edges"]:
        G.add_edge(int(u), int(v), weight=float(w))
    return G


def cut_value(G: nx.Graph, x_bits: List[int]) -> float:
    val = 0.0
    for u, v, d in G.edges(data=True):
        if x_bits[u] != x_bits[v]:
            val += float(d.get("weight", 1.0))
    return val


def brute_force_optimum(G: nx.Graph) -> Dict[str, float]:
    n = G.number_of_nodes()
    best = float("-inf")
    count = 0
    for mask in range(1 << n):
        x = [(mask >> i) & 1 for i in range(n)]
        v = cut_value(G, x)
        if v > best + 1e-12:
            best = v
            count = 1
        elif abs(v - best) <= 1e-12:
            count += 1
    return {"opt_value": best, "opt_count": count, "N_total": 2 ** n, "marked_fraction": count / (2 ** n)}


def maxcut_results(
    *,
    instance_path: str,
    eps_list: List[float],
    gp: GroverParams,
    T_verify: float,
) -> List[Dict[str, float]]:
    G = load_maxcut_instance(instance_path)
    opt = brute_force_optimum(G)
    mfrac = float(opt["marked_fraction"])

    rows = []
    for eps in eps_list:
        ks = k_star(mfrac, float(eps), gp, T_verify)
        k = int(ks["k"])
        pk = float(ks["p_k"])

        exp_oracles_g = (k / pk) if pk > 0 else float("inf")
        p_hit_uni = survival(float(eps), gp.D_prep) * mfrac
        exp_oracles_u = (1.0 / p_hit_uni) if p_hit_uni > 0 else float("inf")

        rows.append({
            "eps_eff": float(eps),
            "k_star": k,
            "p_k": pk,
            "E_oracles_grover": exp_oracles_g,
            "E_oracles_uniform": exp_oracles_u,
            "marked_fraction": mfrac,
            "opt_count": int(opt["opt_count"]),
            "N_total": int(opt["N_total"]),
            "opt_value": float(opt["opt_value"]),
        })
    return rows
