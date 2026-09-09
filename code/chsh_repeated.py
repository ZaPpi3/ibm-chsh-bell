"""
Repeated CHSH runs on real IBM Quantum hardware, with raw data logging.

Extends chsh_bell_test.py: instead of a single job, submits N_REPEATS
separate CHSH jobs (same circuit, same angles, same shot count) so a real
mean/std for S can be reported instead of two anecdotal numbers -- this
was the biggest limitation flagged in paper/chsh_bell.tex.

Two design choices, both deliberate:

1. The backend is picked ONCE at the start (least-busy at that moment) and
   reused for every repeat, rather than re-picking least-busy each time.
   This keeps "run-to-run variation" isolated to genuine shot noise plus
   whatever calibration drift happens on a single device between jobs,
   instead of confounding it with switching to a different, differently
   calibrated chip mid-experiment.
2. Every run's per-angle counts, computed S, job ID, timestamp, and a
   calibration snapshot (readout error + two-qubit gate error for the
   actual physical qubits the transpiler assigned) are appended to
   results/chsh_runs.jsonl as they complete -- not held in memory and
   written once at the end -- so partial data survives if the script is
   interrupted mid-run (hardware queues can be slow and unpredictable).

SETUP: same as chsh_bell_test.py -- IBM_QUANTUM_TOKEN environment
variable, see that script's docstring.

USAGE:
    python chsh_repeated.py [N_REPEATS] [BACKEND_NAME]
    # e.g. python chsh_repeated.py 10 ibm_marrakesh
    # BACKEND_NAME optional -- omit to auto-pick least-busy as before.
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

N_REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
BACKEND_NAME = sys.argv[2] if len(sys.argv) > 2 else None
SHOTS = 2048
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "chsh_runs.jsonl"
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

# =========================================================
# 1. Connect to IBM Quantum
# =========================================================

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

# =========================================================
# 2. Build the four CHSH circuits (identical to chsh_bell_test.py)
# =========================================================


def build_chsh_circuit(a_angle, b_angle):
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(-a_angle, 0)
    qc.ry(-b_angle, 1)
    qc.measure([0, 1], [0, 1])
    return qc


a0, a1 = 0, np.pi / 2
b0, b1 = np.pi / 4, -np.pi / 4
angle_pairs = [("a0b0", a0, b0), ("a0b1", a0, b1), ("a1b0", a1, b0), ("a1b1", a1, b1)]
circuits = {label: build_chsh_circuit(a, b) for label, a, b in angle_pairs}

# =========================================================
# 3. Pick ONE backend for the whole batch, transpile once, reuse the
#    same ISA circuits (and therefore the same physical qubits) for
#    every repeat.
# =========================================================

if BACKEND_NAME:
    backend = service.backend(BACKEND_NAME)
else:
    backend = service.least_busy(operational=True, simulator=False, min_num_qubits=2)
print(f"Fixed backend for this whole batch of {N_REPEATS} runs: {backend.name} "
      f"(pending jobs ahead of us: {backend.status().pending_jobs})")

pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
isa_circuits = [pm.run(circuits[label]) for label, _, _ in angle_pairs]

layout = isa_circuits[0].layout
physical_qubits = tuple(int(q) for q in layout.initial_index_layout()[:2]) if layout is not None else None
print(f"Physical qubits used: {physical_qubits}")


def calibration_snapshot(backend, physical_qubits):
    if physical_qubits is None:
        return None
    try:
        props = backend.properties()
        q0, q1 = physical_qubits
        two_q_errors = []
        for gate in props.gates:
            if len(gate.qubits) == 2 and set(gate.qubits) == {q0, q1}:
                for param in gate.parameters:
                    if param.name == "gate_error":
                        two_q_errors.append({"gate": gate.gate, "error": param.value})
        return {
            "physical_qubits": [q0, q1],
            "readout_error": [props.readout_error(q0), props.readout_error(q1)],
            "two_qubit_gate_error": two_q_errors,
        }
    except Exception as e:
        return {"error": str(e)}


# =========================================================
# 4. Run N_REPEATS times, logging raw data incrementally
# =========================================================

sampler = Sampler(mode=backend)
s_values = []

for run_idx in range(N_REPEATS):
    print(f"\n=== Run {run_idx + 1}/{N_REPEATS} ===")
    job = sampler.run(isa_circuits, shots=SHOTS)
    print(f"Job ID: {job.job_id()}")
    result = job.result()

    E = {}
    per_angle_counts = {}
    for i, (label, a, b) in enumerate(angle_pairs):
        counts = result[i].data.c.get_counts()
        per_angle_counts[label] = counts
        total = sum(counts.values())
        n00, n11 = counts.get("00", 0), counts.get("11", 0)
        n01, n10 = counts.get("01", 0), counts.get("10", 0)
        E[label] = (n00 + n11 - n01 - n10) / total

    S = E["a0b0"] + E["a0b1"] + E["a1b0"] - E["a1b1"]
    s_values.append(S)
    print(f"S = {S:.4f}  ({'VIOLATION' if abs(S) > 2 else 'no violation this run'})")

    record = {
        "run_index": run_idx,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "backend": backend.name,
        "job_id": job.job_id(),
        "shots_per_angle": SHOTS,
        "physical_qubits": physical_qubits,
        "counts": per_angle_counts,
        "E": E,
        "S": S,
        "calibration": calibration_snapshot(backend, physical_qubits),
    }
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")

# =========================================================
# 5. Summary statistics
# =========================================================

s_arr = np.array(s_values)
print("\n=== SUMMARY ===")
print(f"N runs: {len(s_arr)}")
print(f"Mean S: {s_arr.mean():.4f}")
print(f"Std S (sample, ddof=1): {s_arr.std(ddof=1) if len(s_arr) > 1 else 0.0:.4f}")
print(f"Min / Max S: {s_arr.min():.4f} / {s_arr.max():.4f}")
print(f"Fraction of runs with |S| > 2 (classical bound): {np.mean(np.abs(s_arr) > 2):.2%}")
print(f"Tsirelson bound 2*sqrt(2) = {2*np.sqrt(2):.4f}")
print(f"\nRaw per-run data appended to {RESULTS_PATH}")
