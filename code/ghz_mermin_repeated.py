"""
Repeated GHZ/Mermin runs on real IBM Quantum hardware, with raw data
logging -- the same treatment chsh_repeated.py gave the CHSH result.

Extends ghz_mermin_test.py: instead of a single job, submits N_REPEATS
separate batches of the same five circuits (basic GHZ check + four Mermin
terms) so a real mean/SEM for M can be reported, closing the one gap left
in this paper where a headline number came from a single run.

Same two design choices as chsh_repeated.py: (1) the backend and physical
qubits are picked once and reused for every repeat, so run-to-run
variation reflects genuine shot noise plus whatever calibration drift
happens on a single device between jobs, not a different chip; (2) every
run's raw data (counts, per-term correlators, M, calibration snapshot) is
appended to results/ghz_mermin_repeated.jsonl as it completes.

SETUP: same as chsh_bell_test.py -- IBM_QUANTUM_TOKEN environment
variable.

USAGE:
    python ghz_mermin_repeated.py [N_REPEATS] [BACKEND_NAME]
    # e.g. python ghz_mermin_repeated.py 9 ibm_marrakesh
"""

import os
import sys
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

N_REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 9
BACKEND_NAME = sys.argv[2] if len(sys.argv) > 2 else None
SHOTS = 2048
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "ghz_mermin_repeated.jsonl"
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

token = os.environ.get("IBM_QUANTUM_TOKEN")
if token:
    QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token=token, overwrite=True)
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
else:
    try:
        service = QiskitRuntimeService(channel="ibm_quantum_platform")
    except Exception:
        print("No IBM_QUANTUM_TOKEN environment variable set, and no saved account found.")
        sys.exit(1)


def ghz_prep(qc):
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(0, 2)


def basic_ghz_circuit():
    qc = QuantumCircuit(3, 3)
    ghz_prep(qc)
    qc.measure([0, 1, 2], [0, 1, 2])
    return qc


def mermin_circuit(bases):
    qc = QuantumCircuit(3, 3)
    ghz_prep(qc)
    for i, b in enumerate(bases):
        if b == "X":
            qc.h(i)
        elif b == "Y":
            qc.sdg(i)
            qc.h(i)
    qc.measure([0, 1, 2], [0, 1, 2])
    return qc


MERMIN_TERMS = ["XXX", "YYX", "YXY", "XYY"]
MERMIN_SIGNS = {"XXX": +1, "YYX": -1, "YXY": -1, "XYY": -1}

circuits = {"basic": basic_ghz_circuit()}
for term in MERMIN_TERMS:
    circuits[term] = mermin_circuit(list(term))

if BACKEND_NAME:
    backend = service.backend(BACKEND_NAME)
else:
    backend = service.least_busy(operational=True, simulator=False, min_num_qubits=3)
print(f"Fixed backend for this whole batch of {N_REPEATS} runs: {backend.name} "
      f"(pending jobs ahead of us: {backend.status().pending_jobs})")

pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
labels = ["basic"] + MERMIN_TERMS
isa_circuits = [pm.run(circuits[label]) for label in labels]

layout = isa_circuits[0].layout
physical_qubits = tuple(int(q) for q in layout.initial_index_layout()[:3]) if layout is not None else None
print(f"Physical qubits used: {physical_qubits}")


def calibration_snapshot(backend, physical_qubits):
    if physical_qubits is None:
        return None
    try:
        props = backend.properties()
        readout = [props.readout_error(q) for q in physical_qubits]
        return {"physical_qubits": list(physical_qubits), "readout_error": readout}
    except Exception as e:
        return {"error": str(e)}


sampler = Sampler(mode=backend)
m_values = []

for run_idx in range(N_REPEATS):
    print(f"\n=== Run {run_idx + 1}/{N_REPEATS} ===")
    job = sampler.run(isa_circuits, shots=SHOTS)
    print(f"Job ID: {job.job_id()}")
    result = job.result()

    counts_by_label = {label: res.data.c.get_counts() for label, res in zip(labels, result)}

    basic_counts = counts_by_label["basic"]
    total_basic = sum(basic_counts.values())
    correlated = basic_counts.get("000", 0) + basic_counts.get("111", 0)

    E = {}
    for term in MERMIN_TERMS:
        counts = counts_by_label[term]
        total = sum(counts.values())
        e_val = sum(
            (1 if sum(int(b) for b in bitstring) % 2 == 0 else -1) * n
            for bitstring, n in counts.items()
        ) / total
        E[term] = e_val

    M = sum(MERMIN_SIGNS[term] * E[term] for term in MERMIN_TERMS)
    m_values.append(M)
    print(f"basic GHZ correlated fraction: {100*correlated/total_basic:.1f}%")
    print(f"E: {E}")
    print(f"M = {M:.4f}  ({'VIOLATION' if abs(M) > 2 else 'no violation this run'})")

    record = {
        "run_index": run_idx,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "backend": backend.name,
        "job_id": job.job_id(),
        "shots_per_circuit": SHOTS,
        "physical_qubits": physical_qubits,
        "basic_ghz_counts": basic_counts,
        "mermin_counts": {t: counts_by_label[t] for t in MERMIN_TERMS},
        "E": E,
        "M": M,
        "calibration": calibration_snapshot(backend, physical_qubits),
    }
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")

m_arr = np.array(m_values)
print("\n=== SUMMARY ===")
print(f"N runs: {len(m_arr)}")
print(f"Mean M: {m_arr.mean():.4f}")
print(f"SEM M: {(m_arr.std(ddof=1)/np.sqrt(len(m_arr))) if len(m_arr) > 1 else 0.0:.4f}")
print(f"Std M (sample, ddof=1): {m_arr.std(ddof=1) if len(m_arr) > 1 else 0.0:.4f}")
print(f"Min / Max M: {m_arr.min():.4f} / {m_arr.max():.4f}")
print(f"Fraction of runs with |M| > 2 (classical bound): {np.mean(np.abs(m_arr) > 2):.2%}")
print(f"Quantum maximum |M| = 4")
print(f"\nRaw per-run data appended to {RESULTS_PATH}")
