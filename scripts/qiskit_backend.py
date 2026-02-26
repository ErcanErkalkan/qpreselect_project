from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Set
import os
import importlib

def qiskit_available() -> bool:
    try:
        import qiskit  # noqa: F401
        return True
    except Exception:
        return False

@dataclass(frozen=True)
class BackendSpec:
    kind: str   # "fake" or "ibm"
    name: str   # e.g. "manila" or "ibm_brisbane"

def parse_backend_spec(spec: str) -> BackendSpec:
    if ":" not in spec:
        raise ValueError("backend spec must be fake:<name> or ibm:<name>")
    kind, name = spec.split(":", 1)
    kind = kind.strip().lower()
    name = name.strip()
    if kind not in ("fake", "ibm"):
        raise ValueError("backend kind must be 'fake' or 'ibm'")
    return BackendSpec(kind=kind, name=name)

def get_backend(spec: BackendSpec):
    if spec.kind == "fake":
        fake_mod = importlib.import_module("qiskit.providers.fake_provider")
        cname = "Fake" + "".join(part.capitalize() for part in spec.name.replace("-", "_").split("_"))
        if hasattr(fake_mod, cname):
            return getattr(fake_mod, cname)()
        # Provider-based fallback
        for attr in ("FakeProviderForBackendV2", "FakeProvider"):
            if hasattr(fake_mod, attr):
                prov = getattr(fake_mod, attr)()
                for b in prov.backends():
                    if spec.name.lower() in b.name.lower():
                        return b
        # Scan attributes
        for attr in dir(fake_mod):
            if attr.lower() == cname.lower():
                return getattr(fake_mod, attr)()
        raise RuntimeError(f"Fake backend '{spec.name}' not found.")

    if spec.kind == "ibm":
        rt_mod = importlib.import_module("qiskit_ibm_runtime")
        token = os.environ.get("QISKIT_IBM_TOKEN", "").strip() or None
        kwargs = {}
        if token:
            kwargs["token"] = token
        instance = os.environ.get("QISKIT_IBM_INSTANCE", "").strip() or None
        if instance:
            kwargs["instance"] = instance
        service = rt_mod.QiskitRuntimeService(**kwargs) if kwargs else rt_mod.QiskitRuntimeService()
        return service.backend(spec.name)

    raise RuntimeError("Unsupported backend kind")

def backend_dt(backend) -> Optional[float]:
    try:
        if hasattr(backend, "dt") and backend.dt is not None:
            return float(backend.dt)
    except Exception:
        pass
    try:
        cfg = backend.configuration()
        if hasattr(cfg, "dt") and cfg.dt is not None:
            return float(cfg.dt)
    except Exception:
        pass
    return None

def two_qubit_gate_names(backend) -> Set[str]:
    names: Set[str] = set()
    try:
        target = backend.target
        for op_name in target.operation_names:
            try:
                op = target.operation_from_name(op_name)
                if getattr(op, "num_qubits", None) == 2:
                    names.add(op_name)
            except Exception:
                props = target[op_name]
                if props and len(next(iter(props.keys()))) == 2:
                    names.add(op_name)
    except Exception:
        # heuristic fallback
        names = {"cx", "cz", "ecr", "iswap", "rzz", "swap"}
    return names
