"""
Repeated runs of the CORRECTED noise fingerprint experiment
(hardware_noise_fingerprint_v2.py, geometry qubit = circuit qubit 0).
Same structure as hardware_noise_fingerprint_repeated.py: transpile once,
submit N times as independent jobs on a fixed backend.

USAGE:
    python hardware_noise_fingerprint_v2_repeated.py [N_REPEATS] [BACKEND_NAME]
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
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "hardware_noise_fingerprint_v2_repeated.jsonl"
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
IDEAL_ENTROPY = {"unitary": 0.8920, "collapse": 0.7548}


def base_circuit(branch):
    qc = QuantumCircuit(3, 3)
    if branch == "unitary":
        qc.append(evo_full, [0, 1, 2])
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


def extract_expect(counts):
    total = sum(counts.values())
    return sum(n * (1 if int(bs[-1]) == 0 else -1) for bs, n in counts.items()) / total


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

if BACKEND_NAME:
    backend = service.backend(BACKEND_NAME)
else:
    backend = service.least_busy(operational=True, simulator=False, min_num_qubits=3)
print(f"Backend: {backend.name} (pending jobs ahead of us: {backend.status().pending_jobs})")

branches = ["unitary", "collapse"]
bases = ["Z", "X", "Y"]
labels = [f"{b}_{basis}" for b in branches for basis in bases]
circuits = {f"{b}_{basis}": tomography_circuit(b, basis) for b in branches for basis in bases}

# Pin one fixed physical layout (from the most complex circuit) and force every
# circuit onto it -- transpiling each circuit independently lets Qiskit's layout
# pass pick different physical qubits for circuits that only differ in trailing
# basis-rotation gates, which silently breaks the X/Y/Z tomography reconstruction.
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
print(f"All circuits confirmed on identical physical qubits. Transpiled once, reused for all {N_REPEATS} runs.")

sampler = Sampler(mode=backend)

all_unitary_dev, all_collapse_dev, all_gap = [], [], []

for run_idx in range(N_REPEATS):
    print(f"\n=== Run {run_idx + 1}/{N_REPEATS} ===")
    job = sampler.run(isa_circuits, shots=SHOTS)
    print(f"Job ID: {job.job_id()}")
    result = job.result()
    counts_by_label = {label: res.data.c.get_counts() for label, res in zip(labels, result)}

    summary = {}
    for branch in branches:
        expect = {basis: extract_expect(counts_by_label[f"{branch}_{basis}"]) for basis in bases}
        rho, S = reconstruct_rho_and_entropy(expect)
        summary[branch] = {
            "expect": expect,
            "rho_real": rho.real.tolist(),
            "rho_imag": rho.imag.tolist(),
            "entropy": S,
            "counts": {basis: counts_by_label[f"{branch}_{basis}"] for basis in bases},
        }

    unitary_dev = summary["unitary"]["entropy"] - IDEAL_ENTROPY["unitary"]
    collapse_dev = summary["collapse"]["entropy"] - IDEAL_ENTROPY["collapse"]
    gap_measured = summary["collapse"]["entropy"] - summary["unitary"]["entropy"]

    all_unitary_dev.append(unitary_dev)
    all_collapse_dev.append(collapse_dev)
    all_gap.append(gap_measured)

    print(f"S_unitary={summary['unitary']['entropy']:.4f} (dev {unitary_dev:+.4f})   "
          f"S_collapse={summary['collapse']['entropy']:.4f} (dev {collapse_dev:+.4f})   "
          f"gap={gap_measured:+.4f}  (ideal gap -0.1372)")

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
        "measured": summary,
        "unitary_deviation": unitary_dev,
        "collapse_deviation": collapse_dev,
        "gap_measured": gap_measured,
    }
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")

ud = np.array(all_unitary_dev)
cd = np.array(all_collapse_dev)
gm = np.array(all_gap)
print("\n=== SUMMARY ACROSS RUNS ===")
print(f"N runs: {N_REPEATS}")
print(f"Unitary deviation:  mean={ud.mean():+.4f}  std={ud.std(ddof=1) if N_REPEATS>1 else 0:.4f}  values={[f'{v:+.4f}' for v in ud]}")
print(f"Collapse deviation: mean={cd.mean():+.4f}  std={cd.std(ddof=1) if N_REPEATS>1 else 0:.4f}  values={[f'{v:+.4f}' for v in cd]}")
print(f"Measured gap:       mean={gm.mean():+.4f}  std={gm.std(ddof=1) if N_REPEATS>1 else 0:.4f}  values={[f'{v:+.4f}' for v in gm]}")
print(f"Ideal gap: -0.1372")
print(f"\nRaw per-run data appended to {RESULTS_PATH}")
