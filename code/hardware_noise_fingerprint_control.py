"""
Mechanism control experiment for the corrected noise fingerprint
(hardware_noise_fingerprint_v2.py): isolates circuit depth/gate count
from the mid-circuit measurement itself.

MOTIVATION: the corrected result shows both branches gain a small
positive excess entropy on real hardware, with the collapse branch's
excess (+0.067 bits) somewhat larger than the unitary branch's
(+0.047 bits). The standing (unconfirmed) hypothesis was that this is a
gate-count effect: the collapse branch's transpiled circuit has roughly
double the unitary branch's two-qubit gate count, because splitting the
evolution into two separate PauliEvolutionGate calls around the
mid-circuit measurement prevents the transpiler from optimizing across
that boundary the way it can for one uninterrupted evolution block.

THE CONTROL: a third "split" branch -- two half-time (T=0.6) evolution
blocks applied back to back, structurally identical to the collapse
branch's two-block layout, but with NO mid-circuit measurement between
them. Verified in simulation before submission:
  - Ideal entropy: exactly 0.891973, matching the unitary branch's ideal
    entropy (0.891973) to 6 decimal places. This must be true, since
    composing the same evolution operator with itself,
    exp(-iH*0.6)*exp(-iH*0.6), is mathematically identical to a single
    exp(-iH*1.2) block regardless of how it's split into circuit
    instructions -- there is no way for "split" to have a different
    ideal target than "unitary".
  - Transpiled gate count (dry run against ibm_marrakesh, opt level 3):
    unitary=12 CZ (depth 48), split=24 CZ (depth 89), collapse=24 CZ
    (depth 88). The split control's gate count matches the collapse
    branch's almost exactly, while its ideal target matches the unitary
    branch's exactly -- a clean, depth-matched control.

INTERPRETATION RULE (decided before looking at the result): if the
split branch's measured deviation from ideal lands close to the
collapse branch's (~+0.067), gate count/circuit depth is the dominant
driver and the measurement operation itself contributes little beyond
that. If it lands close to the unitary branch's (~+0.047), gate count
alone does not explain the collapse branch's larger deviation, and the
measurement/reset operation itself is implicated.

SETUP: same as chsh_bell_test.py -- IBM_QUANTUM_TOKEN environment
variable.

USAGE:
    python hardware_noise_fingerprint_control.py [BACKEND_NAME]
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

BACKEND_NAME = sys.argv[1] if len(sys.argv) > 1 else None
SHOTS = 4096
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "hardware_noise_fingerprint_control.jsonl"
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

GEOM_QUBIT = 0

# =========================================================
# Model (identical Hamiltonian to hardware_noise_fingerprint_v2.py)
# =========================================================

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
print(f"Hamiltonian Pauli decomposition: {len(op.paulis)} terms")

evo_full = PauliEvolutionGate(op, time=1.2, synthesis=LieTrotter(reps=1))
evo_half = PauliEvolutionGate(op, time=0.6, synthesis=LieTrotter(reps=1))

# Ideal reference values, all verified by exact statevector simulation
# before submission (see module docstring). "split" == "unitary" exactly.
IDEAL_ENTROPY = {"unitary": 0.8920, "split": 0.8920, "collapse": 0.7548}


def base_circuit(branch):
    qc = QuantumCircuit(3, 3)
    if branch == "unitary":
        qc.append(evo_full, [0, 1, 2])
    elif branch == "split":
        qc.append(evo_half, [0, 1, 2])
        qc.append(evo_half, [0, 1, 2])
    else:  # collapse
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


# =========================================================
# Connect and submit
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
    print(f"  {label}: depth={isa.depth()}, ops={dict(isa.count_ops())}, physical_qubits={layout}")
print("All circuits confirmed on identical physical qubits.")

sampler = Sampler(mode=backend)
job = sampler.run(isa_circuits, shots=SHOTS)
print(f"\nJob ID: {job.job_id()}  ({len(labels)} circuits, {SHOTS} shots each)")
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
    deviation = S - IDEAL_ENTROPY[branch]
    print(f"\n{branch} branch: <X>={expect['X']:+.4f} <Y>={expect['Y']:+.4f} <Z>={expect['Z']:+.4f}")
    print(f"  reconstructed entropy = {S:.4f}   (ideal = {IDEAL_ENTROPY[branch]:.4f}, deviation = {deviation:+.4f})")

print("\n=== MECHANISM CONTROL RESULT ===")
dev_unitary = results_summary["unitary"]["entropy"] - IDEAL_ENTROPY["unitary"]
dev_split = results_summary["split"]["entropy"] - IDEAL_ENTROPY["split"]
dev_collapse = results_summary["collapse"]["entropy"] - IDEAL_ENTROPY["collapse"]
print(f"Unitary deviation (1 block,  12 CZ, no measurement): {dev_unitary:+.4f}")
print(f"Split deviation   (2 blocks, 24 CZ, no measurement): {dev_split:+.4f}")
print(f"Collapse deviation(2 blocks, 24 CZ, WITH measurement): {dev_collapse:+.4f}")
if abs(dev_split - dev_collapse) < abs(dev_split - dev_unitary):
    print("=> split tracks COLLAPSE more closely: gate count/depth is the dominant driver.")
else:
    print("=> split tracks UNITARY more closely: gate count alone does not explain the gap; "
          "the measurement/reset operation itself is implicated.")

def calibration_snapshot(backend, physical_qubits):
    try:
        props = backend.properties()
        readout = [props.readout_error(q) for q in physical_qubits]
        return {"physical_qubits": list(physical_qubits), "readout_error": readout}
    except Exception as e:
        return {"error": str(e)}


record = {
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
with open(RESULTS_PATH, "w") as f:
    f.write(json.dumps(record) + "\n")
print(f"\nRaw data written to {RESULTS_PATH}")
