from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any

from .qiskit_backend import two_qubit_gate_names, backend_dt

def _require_qiskit():
    try:
        from qiskit import transpile
        return transpile
    except Exception as e:
        raise RuntimeError("Qiskit is required. Install: pip install qiskit") from e

@dataclass(frozen=True)
class TranspileLock:
    optimization_level: int = 2
    seed_transpiler: int = 42
    layout_method: str = "sabre"
    routing_method: str = "sabre"
    scheduling_method: str = "alap"

def transpile_locked(qc, backend, lock: TranspileLock):
    transpile = _require_qiskit()
    kwargs = dict(
        backend=backend,
        optimization_level=lock.optimization_level,
        seed_transpiler=lock.seed_transpiler,
        layout_method=lock.layout_method,
        routing_method=lock.routing_method,
    )
    try:
        return transpile(qc, **kwargs, scheduling_method=lock.scheduling_method)
    except TypeError:
        return transpile(qc, **kwargs)
    except Exception:
        return transpile(qc, **kwargs)

def compiled_metrics(qc_t, backend) -> Dict[str, Any]:
    counts = qc_t.count_ops()
    twoq = two_qubit_gate_names(backend)
    G2 = sum(int(counts.get(g, 0)) for g in twoq)

    # 1Q heuristic (exclude non-unitary)
    G1 = 0
    for name, c in counts.items():
        if name in twoq or name in ("measure", "barrier", "delay", "reset"):
            continue
        G1 += int(c)

    dt = backend_dt(backend)
    dur = getattr(qc_t, "duration", None)
    unit = getattr(qc_t, "unit", None)

    if dur is not None:
        if unit == "dt" and dt is not None:
            D_cyc = int(round(float(dur)))
            T_dur = float(dur) * float(dt)
        elif unit == "s":
            T_dur = float(dur)
            D_cyc = int(round(T_dur / dt)) if dt else int(round(qc_t.depth()))
        else:
            D_cyc = int(round(qc_t.depth()))
            T_dur = None
    else:
        D_cyc = int(round(qc_t.depth()))
        T_dur = None

    return dict(
        D_cyc=D_cyc,
        G2=G2,
        G1=G1,
        T_dur=T_dur,
        tau_cyc=dt,
        n_qubits=qc_t.num_qubits,
        ops=dict(counts),
    )
