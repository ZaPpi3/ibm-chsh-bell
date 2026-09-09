"""
Repeated runs of the mechanism control experiment
(hardware_noise_fingerprint_control.py): same three branches (unitary,
split, collapse), same fixed transpiled circuits reused across repeats,
appended to results/hardware_noise_fingerprint_control.jsonl.

USAGE:
    python hardware_noise_fingerprint_control_repeated.py N [BACKEND_NAME]
"""

import os
import sys
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, DensityMatrix, entropy as qi_entropy
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.synthesis import LieTrotter
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

N_REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
BACKEND_NAME = sys.argv[2] if len(sys.argv) > 2 else None
SHOTS = 4096
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "hardware_noise_fingerprint_control.jsonl"
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

GEOM_QUBIT = 0

G_COUPLING = 2.0
adj = np.zeros((4, 4))
for i in range(4):
    adj[i, (i + 1) % 4] = 1
    adj[(i + 1) % 4, i] = 1
D = adj / np.max(np.abs(np.linalg.eigvalsh(adj)))
sigma_x = np.array([[0, 1], [1, 0]])
P_center = np.zeros((4, 4))
P_center[0, 0] = 1
H = np.kron(D, np.eye(2)) + G_COUPLING * np.kron(P_center, sigma_x)
op = SparsePauliOp.from_operator(H).simplify()

evo_full = PauliEvolutionGate(op, time=1.2, synthesis=LieTrotter(reps=1))
evo_half = PauliEvolutionGate(op, time=0.6, synthesis=LieTrotter(reps=1))

IDEAL_ENTROPY = {"unitary": 0.8920, "split": 0.8920, "collapse": 0.7548}


def base_circuit(branch):
    qc = QuantumCircuit(3, 3)
    if branch == "unitary":
        qc.append(evo_full, [0, 1, 2])
    elif branch == "split":
        qc.append(evo_half, [0, 1, 2])
        qc.append(evo_half, [0, 1, 2])
    else:
        qc.append(evo_half, [0, 1, 2])
        qc.measure(GEOM_QUBIT, GEOM_QUBIT)
        qc.append(evo_half, [0, 1, 2])
    return qc


def tomography_circuit(branch, basis):
    qc = base_circuit(branch)
    if basis == "X":
        qc.h(GEOM_QUBIT)
    elif basis == "Y":
        qc.sdg(GEOM_QUBIT)
        qc.h(GEOM_QUBIT)
    qc.measure([0, 1, 2], [0, 1, 2])
    return qc


def reconstruct_rho_and_entropy(expect):
    ex, ey, ez = expect["X"], expect["Y"], expect["Z"]
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    rho = (I + ex * X + ey * Y + ez * Z) / 2
    evals, evecs = np.linalg.eigh(rho)
    evals = np.clip(evals, 0, None)
    evals = evals / evals.sum()
    rho_phys = evecs @ np.diag(evals) @ evecs.conj().T
    S = qi_entropy(DensityMatrix(rho_phys), base=2)
    return rho_phys, float(S)


def extract_geom_bit(bitstring):
    return int(bitstring[-1]) if GEOM_QUBIT == 0 else int(bitstring[-1 - GEOM_QUBIT])


token = os.environ.get("IBM_QUANTUM_TOKEN")
if token:
    QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token=token, overwrite=True)
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
else:
    service = QiskitRuntimeService(channel="ibm_quantum_platform")

if BACKEND_NAME:
    backend = service.backend(BACKEND_NAME)
else:
    backend = service.least_busy(operational=True, simulator=False, min_num_qubits=3)
print(f"Backend: {backend.name} (pending jobs ahead of us: {backend.status().pending_jobs})")

branches = ["unitary", "split", "collapse"]
bases = ["Z", "X", "Y"]
labels = [f"{b}_{basis}" for b in branches for basis in bases]
circuits = {f"{b}_{basis}": tomography_circuit(b, basis) for b in branches for basis in bases}

# Pin one fixed physical layout (from the most complex circuit) and force every
# circuit onto it -- transpiling each circuit independently lets Qiskit's layout
# pass pick different physical qubits for circuits that only differ in trailing
# basis-rotation gates, which silently breaks the X/Y/Z tomography reconstruction
# AND the cross-branch comparison this whole experiment depends on.
pm_probe = generate_preset_pass_manager(backend=backend, optimization_level=3)
reference_label = labels[-1]
probe = pm_probe.run(circuits[reference_label])
pinned_layout = list(probe.layout.initial_index_layout(filter_ancillas=True)[:3])
print(f"Pinned physical qubits (from {reference_label}): {pinned_layout}")

pm = generate_preset_pass_manager(backend=backend, optimization_level=3, initial_layout=pinned_layout)
isa_circuits = [pm.run(circuits[label]) for label in labels]
for label, isa in zip(labels, isa_circuits):
    layout = list(isa.layout.initial_index_layout(filter_ancillas=True)[:3])
    assert layout == pinned_layout, f"{label} landed on {layout}, expected {pinned_layout}"
print("All circuits confirmed on identical physical qubits.")

sampler = Sampler(mode=backend)

for run_idx in range(N_REPEATS):
    job = sampler.run(isa_circuits, shots=SHOTS)
    print(f"\n[Run {run_idx+1}/{N_REPEATS}] Job ID: {job.job_id()}")
    result = job.result()
    counts_by_label = {label: res.data.c.get_counts() for label, res in zip(labels, result)}

    results_summary = {}
    for branch in branches:
        expect = {}
        for basis in bases:
            counts = counts_by_label[f"{branch}_{basis}"]
            total = sum(counts.values())
            e_val = sum(n * (1 if extract_geom_bit(bs) == 0 else -1) for bs, n in counts.items()) / total
            expect[basis] = e_val
        rho, S = reconstruct_rho_and_entropy(expect)
        results_summary[branch] = {
            "expect": expect,
            "rho_real": rho.real.tolist(),
            "rho_imag": rho.imag.tolist(),
            "entropy": S,
            "counts": {basis: counts_by_label[f"{branch}_{basis}"] for basis in bases},
        }

    dev_unitary = results_summary["unitary"]["entropy"] - IDEAL_ENTROPY["unitary"]
    dev_split = results_summary["split"]["entropy"] - IDEAL_ENTROPY["split"]
    dev_collapse = results_summary["collapse"]["entropy"] - IDEAL_ENTROPY["collapse"]
    print(f"  unitary dev={dev_unitary:+.4f}  split dev={dev_split:+.4f}  collapse dev={dev_collapse:+.4f}")

    def calibration_snapshot(backend, physical_qubits):
        try:
            props = backend.properties()
            readout = [props.readout_error(q) for q in physical_qubits]
            return {"physical_qubits": list(physical_qubits), "readout_error": readout}
        except Exception as e:
            return {"error": str(e)}

    record = {
        "run_index": run_idx,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "backend": backend.name,
        "job_id": job.job_id(),
        "shots_per_circuit": SHOTS,
        "geom_qubit": GEOM_QUBIT,
        "physical_qubits": pinned_layout,
        "calibration": calibration_snapshot(backend, pinned_layout),
        "ideal_entropy": IDEAL_ENTROPY,
        "measured": results_summary,
        "unitary_deviation": dev_unitary,
        "split_deviation": dev_split,
        "collapse_deviation": dev_collapse,
    }
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")

print(f"\nAll {N_REPEATS} runs appended to {RESULTS_PATH}")
