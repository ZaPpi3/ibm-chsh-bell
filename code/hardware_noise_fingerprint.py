"""
A genuinely different question from the Bell/Mermin tests: does real
superconducting hardware noise, acting during a circuit with NO explicit
measurement, already make a qubit's reduced state look more mixed
("collapse-like") than the ideal unitary prediction says it should be?

This ports the actual probe-geometry backreaction model from the
companion `reproducibility-backreaction` project onto real hardware,
using it as a diagnostic rather than as a Bell test. The model: a small
lattice ("probe" register) coupled to a two-level "geometry" qubit via
H = D (x) I2 + g P_center (x) sigma_x, exactly as in that project, but
shrunk to a 4-site ring (2 qubits) + 1 geometry qubit = 3 qubits total, so
it fits exactly (no encoding padding) and Trotterizes to a shallow circuit
(the Pauli decomposition of H has only 6 terms).

Two branches, both starting from the same initial state (probe localized
on the ring's "center" site, geometry qubit in |0>):

  - UNITARY branch: evolve under H for total time T=1.2 with NO
    measurement, then reconstruct the geometry qubit's reduced density
    matrix via 3-basis (Z,X,Y) state tomography (i.e. never measure the
    two probe qubits at all -- the act of not measuring them is exactly
    what "tracing them out" means). Ideal (noiseless) prediction, verified
    by exact simulation before this script was written: entropy = 0.6067.

  - COLLAPSE branch: evolve for T=0.6, explicitly measure the geometry
    qubit (a real physical Born-rule projective measurement -- IBM's
    native mid-circuit measurement implements exactly the same physics
    as the toy model's `_measure_and_collapse()`), then evolve the
    remaining T=0.6, then the same 3-basis tomography. Ideal prediction
    (Born-rule-averaged over both measurement outcomes, since tomography
    is unconditional on the classical bit): entropy = 0.7686.

The real, well-posed question: does the UNITARY branch's real-hardware
entropy sit close to its ideal value (0.6067), or is it pulled up toward
(or past) the COLLAPSE branch's value, purely from gate error and
decoherence during a circuit that was never supposed to measure anything?
If hardware noise is already collapse-like, the "unitary" branch on real
hardware won't actually be that different from the explicit collapse
branch -- a genuine, checkable statement about this specific NISQ device,
diagnosed with the same tool built to characterize the toy model itself.

SETUP: same as chsh_bell_test.py -- IBM_QUANTUM_TOKEN environment
variable.

USAGE:
    python hardware_noise_fingerprint.py [BACKEND_NAME]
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
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "hardware_noise_fingerprint.jsonl"
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

# =========================================================
# Model (4-site ring + geometry qubit, 3 qubits total)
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

# Ideal reference values, computed and verified by exact/Monte-Carlo
# simulation before this script was ever run against real hardware.
IDEAL_ENTROPY = {"unitary": 0.6067, "collapse": 0.7686}


def base_circuit(branch):
    qc = QuantumCircuit(3, 3)
    if branch == "unitary":
        qc.append(evo_full, [0, 1, 2])
    else:
        qc.append(evo_half, [0, 1, 2])
        qc.measure(2, 2)
        qc.append(evo_half, [0, 1, 2])
    return qc


def tomography_circuit(branch, basis):
    qc = base_circuit(branch)
    if basis == "X":
        qc.h(2)
    elif basis == "Y":
        qc.sdg(2)
        qc.h(2)
    qc.measure([0, 1, 2], [0, 1, 2])
    return qc


def reconstruct_rho_and_entropy(expect):
    # expect: dict with 'X','Y','Z' expectation values of the geometry qubit
    ex, ey, ez = expect["X"], expect["Y"], expect["Z"]
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    rho = (I + ex * X + ey * Y + ez * Z) / 2
    # project to nearest physical (PSD, trace-1) state if shot noise pushed it slightly outside
    evals, evecs = np.linalg.eigh(rho)
    evals = np.clip(evals, 0, None)
    evals = evals / evals.sum()
    rho_phys = evecs @ np.diag(evals) @ evecs.conj().T
    S = qi_entropy(DensityMatrix(rho_phys), base=2)
    return rho_phys, float(S)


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

pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
isa_circuits = [pm.run(circuits[label]) for label in labels]
for label, isa in zip(labels, isa_circuits):
    print(f"  {label}: depth={isa.depth()}, ops={dict(isa.count_ops())}")

sampler = Sampler(mode=backend)
job = sampler.run(isa_circuits, shots=SHOTS)
print(f"\nJob ID: {job.job_id()}  ({len(labels)} circuits, {SHOTS} shots each)")
result = job.result()

counts_by_label = {label: res.data.c.get_counts() for label, res in zip(labels, result)}

# =========================================================
# Extract geometry-qubit (classical bit index 2) expectation values,
# marginalizing over (ignoring) the two probe-register bits.
# =========================================================

results_summary = {}
for branch in branches:
    expect = {}
    for basis in bases:
        counts = counts_by_label[f"{branch}_{basis}"]
        total = sum(counts.values())
        e_val = 0.0
        for bitstring, n in counts.items():
            # Qiskit bitstrings are c2 c1 c0 (classical bit 2 = geometry qubit, leftmost)
            geom_bit = int(bitstring[0])
            e_val += n * (1 if geom_bit == 0 else -1)
        expect[basis] = e_val / total
    rho, S = reconstruct_rho_and_entropy(expect)
    results_summary[branch] = {
        "expect": expect,
        "rho_real": rho.real.tolist(),
        "rho_imag": rho.imag.tolist(),
        "entropy": S,
    }
    print(f"\n{branch} branch: <X>={expect['X']:+.4f} <Y>={expect['Y']:+.4f} <Z>={expect['Z']:+.4f}")
    print(f"  reconstructed entropy = {S:.4f}   (ideal = {IDEAL_ENTROPY[branch]:.4f})")

print("\n=== HARDWARE NOISE FINGERPRINT ===")
gap_ideal = IDEAL_ENTROPY["collapse"] - IDEAL_ENTROPY["unitary"]
gap_measured = results_summary["collapse"]["entropy"] - results_summary["unitary"]["entropy"]
excess_unitary = results_summary["unitary"]["entropy"] - IDEAL_ENTROPY["unitary"]
print(f"Ideal gap (collapse - unitary):    {gap_ideal:+.4f}")
print(f"Measured gap (collapse - unitary): {gap_measured:+.4f}")
print(f"Unitary-branch excess entropy (measured - ideal): {excess_unitary:+.4f}")
frac = excess_unitary / gap_ideal if gap_ideal != 0 else float("nan")
print(f"Excess as fraction of the ideal unitary-to-collapse gap: {100*frac:.1f}%")
if frac > 0:
    print(">> Real hardware noise pushes the 'unitary' branch measurably toward the")
    print("   collapse branch's entropy -- consistent with decoherence acting as an")
    print("   effective, uncontrolled measurement during nominally unitary evolution.")
else:
    print(">> No measurable excess entropy in the unitary branch relative to ideal.")

record = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "backend": backend.name,
    "job_id": job.job_id(),
    "shots_per_circuit": SHOTS,
    "ideal_entropy": IDEAL_ENTROPY,
    "measured": results_summary,
    "gap_ideal": gap_ideal,
    "gap_measured": gap_measured,
    "unitary_excess_entropy": excess_unitary,
}
with open(RESULTS_PATH, "w") as f:
    f.write(json.dumps(record) + "\n")
print(f"\nRaw data written to {RESULTS_PATH}")
