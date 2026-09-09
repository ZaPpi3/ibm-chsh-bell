"""
CORRECTED version of hardware_noise_fingerprint.py, fixing a real
qubit-indexing bug found while designing a control experiment.

THE BUG: the Hamiltonian was built in NumPy with index convention
`site*2 + qubit` (site register slow-varying, geometry qubit fast-
varying). Qiskit's own matrix-to-circuit convention is the reverse
(qubit 0 is the fastest-varying / least-significant bit of the flat
index). The original script handed the matrix straight to
`SparsePauliOp.from_operator()` and `qc.append(evo, [0,1,2])` without
reconciling these two conventions, then measured/collapsed circuit
qubit 2 believing it was the geometry qubit. It wasn't.

Confirmed two independent ways before writing this corrected script:
(1) only circuit qubit 0 shows exactly zero entropy when g=0 (no
    coupling at all -- a hard physics constraint, since with g=0 the
    true geometry qubit cannot become entangled with anything);
(2) a direct hand-calculation of the reduced qubit state, using the
    intended `site*2+qubit` index convention explicitly (bypassing
    Qiskit's operator-to-circuit mapping entirely), matches circuit
    qubit 0's entropy, not qubit 2's.

So: THE GEOMETRY QUBIT IS CIRCUIT QUBIT 0, not qubit 2. This script
fixes the measurement/tomography target accordingly and recomputes the
ideal reference entropies for the correct qubit:
    unitary = 0.8920 (was wrongly reported as 0.6067)
    collapse = 0.7548 (was wrongly reported as 0.7686)
    ideal gap (collapse - unitary) = -0.1371 (note: SIGN FLIPS relative
        to the original, buggy result -- the unitary branch has HIGHER
        ideal entropy than the collapse branch for the actual geometry
        qubit, the opposite ordering from the mismeasured qubit)

This is the same category of pitfall as the CHSH and Mermin
sign-convention bugs documented elsewhere in this project: an unverified
convention assumption, caught by checking against exact/hard-constraint
math rather than trusted. The original hardware_noise_fingerprint.py
result is not "wrong data" -- the qubit that was actually measured is a
real physical qubit and the effect measured on it was real -- but the
physical story attached to it (that it was the companion project's
geometry qubit) was incorrect, and this script re-runs the same
diagnostic on the qubit that actually deserves that label.

SETUP: same as chsh_bell_test.py -- IBM_QUANTUM_TOKEN environment
variable.

USAGE:
    python hardware_noise_fingerprint_v2.py [BACKEND_NAME]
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
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "hardware_noise_fingerprint_v2.jsonl"
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

GEOM_QUBIT = 0  # CORRECTED: was 2

# =========================================================
# Model (identical Hamiltonian to the original script)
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

# CORRECTED ideal reference values (geometry qubit = circuit qubit 0)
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


def extract_geom_bit(bitstring):
    # Qiskit bitstrings are c2 c1 c0 (highest classical bit index leftmost).
    # GEOM_QUBIT=0 -> its classical bit is the RIGHTMOST character.
    return int(bitstring[-1 - GEOM_QUBIT]) if GEOM_QUBIT != 0 else int(bitstring[-1])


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

branches = ["unitary", "collapse"]
bases = ["Z", "X", "Y"]
labels = [f"{b}_{basis}" for b in branches for basis in bases]
circuits = {f"{b}_{basis}": tomography_circuit(b, basis) for b in branches for basis in bases}

# Transpiling each circuit independently lets Qiskit's layout pass pick DIFFERENT
# physical qubits for circuits that only differ in trailing basis-rotation gates --
# confirmed by inspecting job metadata after the fact (a real bug found in this
# project's second round of hardware runs). Pin one fixed physical layout, chosen
# from the most complex circuit, and force every circuit in the batch onto it, then
# verify with a hard assertion before ever submitting to hardware.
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
    print(f"\n{branch} branch: <X>={expect['X']:+.4f} <Y>={expect['Y']:+.4f} <Z>={expect['Z']:+.4f}")
    print(f"  reconstructed entropy = {S:.4f}   (ideal = {IDEAL_ENTROPY[branch]:.4f})")

print("\n=== HARDWARE NOISE FINGERPRINT (CORRECTED QUBIT) ===")
gap_ideal = IDEAL_ENTROPY["collapse"] - IDEAL_ENTROPY["unitary"]
gap_measured = results_summary["collapse"]["entropy"] - results_summary["unitary"]["entropy"]
excess_unitary = results_summary["unitary"]["entropy"] - IDEAL_ENTROPY["unitary"]
deficit_collapse = results_summary["collapse"]["entropy"] - IDEAL_ENTROPY["collapse"]
print(f"Ideal gap (collapse - unitary):    {gap_ideal:+.4f}")
print(f"Measured gap (collapse - unitary): {gap_measured:+.4f}")
print(f"Unitary-branch deviation (measured - ideal): {excess_unitary:+.4f}")
print(f"Collapse-branch deviation (measured - ideal): {deficit_collapse:+.4f}")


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
    "gap_ideal": gap_ideal,
    "gap_measured": gap_measured,
    "unitary_deviation": excess_unitary,
    "collapse_deviation": deficit_collapse,
}
with open(RESULTS_PATH, "w") as f:
    f.write(json.dumps(record) + "\n")
print(f"\nRaw data written to {RESULTS_PATH}")
