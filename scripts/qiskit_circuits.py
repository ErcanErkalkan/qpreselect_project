from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import math

def _require_qiskit():
    try:
        from qiskit import QuantumCircuit
        from qiskit.circuit import QuantumRegister
        return QuantumCircuit, QuantumRegister
    except Exception as e:
        raise RuntimeError("Qiskit is required. Install: pip install qiskit") from e

@dataclass(frozen=True)
class FactoringOracleSpec:
    marked_indices: List[int]  # indices in 0..2^n-1 to mark

@dataclass(frozen=True)
class MaxCutOracleSpec:
    n_nodes: int
    edges: List[Tuple[int,int,int]]  # (i,j,w)
    threshold: int

def grover_prep_uniform(n: int):
    QuantumCircuit, QuantumRegister = _require_qiskit()
    q = QuantumRegister(n, "q")
    qc = QuantumCircuit(q, name="prep")
    qc.h(q)
    return qc

def diffusion_operator(n: int):
    QuantumCircuit, QuantumRegister = _require_qiskit()
    q = QuantumRegister(n, "q")
    qc = QuantumCircuit(q, name="diffusion")
    qc.h(q)
    qc.x(q)
    qc.h(q[n-1])
    if n == 1:
        qc.z(q[0])
    else:
        qc.mcx(list(q[0:n-1]), q[n-1], mode="noancilla")
    qc.h(q[n-1])
    qc.x(q)
    qc.h(q)
    return qc

def phase_oracle_from_marked_bitstrings(n: int, marked: List[int]):
    QuantumCircuit, QuantumRegister = _require_qiskit()
    q = QuantumRegister(n, "q")
    anc = QuantumRegister(1, "anc")
    qc = QuantumCircuit(q, anc, name="oracle_qrom")
    controls = list(q)
    for idx in marked:
        bits = [(idx >> i) & 1 for i in range(n)]
        for i, b in enumerate(bits):
            if b == 0:
                qc.x(q[i])
        mode = "noancilla" if n <= 5 else "recursion"
        qc.mcx(controls, anc[0], mode=mode)
        qc.z(anc[0])
        qc.mcx(controls, anc[0], mode=mode)
        for i, b in enumerate(bits):
            if b == 0:
                qc.x(q[i])
    return qc

def build_maxcut_threshold_oracle(spec: MaxCutOracleSpec):
    QuantumCircuit, QuantumRegister = _require_qiskit()
    from qiskit.circuit.library import WeightedAdder, IntegerComparator

    n = spec.n_nodes
    m = len(spec.edges)
    weights = [w for (_, _, w) in spec.edges]
    max_sum = sum(weights)
    sum_bits = int(math.ceil(math.log2(max_sum + 1)))

    x = QuantumRegister(n, "x")
    b = QuantumRegister(m, "b")
    s = QuantumRegister(sum_bits, "s")
    flag = QuantumRegister(1, "f")

    qc = QuantumCircuit(x, b, s, flag, name="oracle_maxcut")

    # XORs
    for e, (i, j, _) in enumerate(spec.edges):
        qc.cx(x[i], b[e])
        qc.cx(x[j], b[e])

    adder = WeightedAdder(num_state_qubits=m, weights=weights)
    qc.append(adder, list(b) + list(s) + list(adder.ancillas))

    comp = IntegerComparator(num_state_qubits=sum_bits, value=spec.threshold, geq=True)
    qc.append(comp, list(s) + list(flag) + list(comp.ancillas))

    qc.z(flag[0])

    qc.append(comp.inverse(), list(s) + list(flag) + list(comp.ancillas))
    qc.append(adder.inverse(), list(b) + list(s) + list(adder.ancillas))

    for e, (i, j, _) in reversed(list(enumerate(spec.edges))):
        qc.cx(x[j], b[e])
        qc.cx(x[i], b[e])

    return qc

def build_qaoa_ansatz_maxcut(n: int, edges: List[Tuple[int,int,int]], p: int):
    QuantumCircuit, QuantumRegister = _require_qiskit()
    from qiskit.circuit import Parameter

    q = QuantumRegister(n, "x")
    qc = QuantumCircuit(q, name=f"qaoa_p{p}")
    qc.h(q)
    gammas = [Parameter(f"gamma_{i}") for i in range(p)]
    betas = [Parameter(f"beta_{i}") for i in range(p)]
    for layer in range(p):
        gamma = gammas[layer]
        beta = betas[layer]
        for (i, j, w) in edges:
            qc.rzz(2.0 * w * gamma, q[i], q[j])
        for i in range(n):
            qc.rx(2.0 * beta, q[i])
    return qc
