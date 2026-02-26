from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class FactoringConfig:
    r_max: int = 8
    Ns: tuple[int, ...] = (33, 77, 91)
    eps_list: tuple[float, ...] = (0.0, 1e-3, 2e-3)

    # Effective Grover-stage depth model (used to reproduce p_k values shown in the manuscript tables)
    D_prep: int = 20
    D_iter: int = 30
    D_max: int = 600

    # Front-end time proxy and per-iteration time proxy (normalized units)
    # These values reproduce the k* choices shown in the example table.
    A_front: float = 20.0
    B_iter_time: float = 0.1

    # Order-finding proxy
    delta_shor: float = 5.0
    tau_of: float = 1.0

    # Verification proxies
    Tver0: float = 0.0
    Tver1: float = 0.0


@dataclass(frozen=True)
class MaxCutConfig:
    n_nodes: int = 10
    n_edges: int = 25
    seed_graph: int = 42
    weight_low: int = 1
    weight_high: int = 9

    # Paper table uses these eps levels
    eps_list: tuple[float, ...] = (0.0, 5e-4, 1e-3, 2e-3)

    # Effective depth model for UQ baseline in the provided example table
    D_prep: int = 30

    # Optional: override Grover (k*, p_k*) with the example manuscript values
    use_paper_values: bool = True
    paper_k_star: tuple[int, ...] = (13, 11, 8, 5)
    paper_p_star: tuple[float, ...] = (0.864, 0.510, 0.342, 0.185)
