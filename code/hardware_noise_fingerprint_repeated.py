"""
Repeated runs of the hardware noise fingerprint experiment
(hardware_noise_fingerprint.py) -- same model, same two branches, same
circuits transpiled once and reused, but submitted as N independent jobs
on a single fixed backend so the single-run result can be checked for
stability rather than trusted as a one-off.

The single-run result (2026-07-14, ibm_marrakesh) found a statistically
significant (shot-noise-only) opposite-signed deviation from ideal in the
two branches: unitary branch entropy elevated, collapse branch entropy
suppressed, with the branch-to-branch gap collapsing to consistent-with-
zero on hardware despite a large ideal gap. This script exists to answer
the obvious next question: is that stable across independent runs, or was
it a one-off feature of that specific submission's noise realization?

SETUP: same as chsh_bell_test.py -- IBM_QUANTUM_TOKEN environment
variable.

USAGE:
    python hardware_noise_fingerprint_repeated.py [N_REPEATS] [BACKEND_NAME]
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
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "hardware_noise_fingerprint_repeated.jsonl"
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

# =========================================================
# Model (identical to hardware_noise_fingerprint.py)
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

evo_full = PauliEvolutionGate(op, time=1.2, synthesis=LieTrotter(reps=1))
evo_half = PauliEvolutionGate(op, time=0.6, synthesis=LieTrotter(reps=1))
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
    return sum(n * (1 if int(bs[0]) == 0 else -1) for bs, n in counts.items()) / total


# =========================================================
# Connect, transpile once, run N times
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
print(f"Transpiled once, reused for all {N_REPEATS} runs.")

sampler = Sampler(mode=backend)

all_unitary_excess = []
all_collapse_deficit = []
all_gap_measured = []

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

    unitary_excess = summary["unitary"]["entropy"] - IDEAL_ENTROPY["unitary"]
    collapse_deficit = summary["collapse"]["entropy"] - IDEAL_ENTROPY["collapse"]
    gap_measured = summary["collapse"]["entropy"] - summary["unitary"]["entropy"]

    all_unitary_excess.append(unitary_excess)
    all_collapse_deficit.append(collapse_deficit)
    all_gap_measured.append(gap_measured)

    print(f"S_unitary={summary['unitary']['entropy']:.4f} (excess {unitary_excess:+.4f})   "
          f"S_collapse={summary['collapse']['entropy']:.4f} (deficit {collapse_deficit:+.4f})   "
          f"gap={gap_measured:+.4f}")

    record = {
        "run_index": run_idx,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "backend": backend.name,
        "job_id": job.job_id(),
        "shots_per_circuit": SHOTS,
        "ideal_entropy": IDEAL_ENTROPY,
        "measured": summary,
        "unitary_excess_entropy": unitary_excess,
        "collapse_deficit_entropy": collapse_deficit,
        "gap_measured": gap_measured,
    }
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")

# =========================================================
# Summary across runs
# =========================================================

ue = np.array(all_unitary_excess)
cd = np.array(all_collapse_deficit)
gm = np.array(all_gap_measured)

print("\n=== SUMMARY ACROSS RUNS ===")
print(f"N runs: {N_REPEATS}")
print(f"Unitary excess entropy:   mean={ue.mean():+.4f}  std={ue.std(ddof=1) if N_REPEATS>1 else 0:.4f}  "
      f"all values: {[f'{v:+.4f}' for v in ue]}")
print(f"Collapse deficit entropy: mean={cd.mean():+.4f}  std={cd.std(ddof=1) if N_REPEATS>1 else 0:.4f}  "
      f"all values: {[f'{v:+.4f}' for v in cd]}")
print(f"Measured gap:             mean={gm.mean():+.4f}  std={gm.std(ddof=1) if N_REPEATS>1 else 0:.4f}  "
      f"all values: {[f'{v:+.4f}' for v in gm]}")
print(f"Fraction of runs with unitary excess > 0: {100*np.mean(ue>0):.0f}%")
print(f"Fraction of runs with collapse deficit < 0: {100*np.mean(cd<0):.0f}%")
print(f"\nRaw per-run data appended to {RESULTS_PATH}")
