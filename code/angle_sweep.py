"""
Angle sweep on real IBM Quantum hardware: instead of checking the CHSH
correlator only at the four angles that maximize the violation, fix
Alice's angle at a=0 and sweep Bob's angle b across a full period,
measuring the correlator E(0,b) at each point and comparing the whole
curve against the theoretical prediction.

Verified by ideal statevector simulation (see chsh_bell_test.py's
sign-convention pitfall write-up for why this matters): for this circuit
convention (H + CX to prepare the Bell state, then a y-rotation by
-angle on each qubit before measuring in Z), E(0, b) = cos(b) exactly.
This is a stronger, more convincing check than the four-point CHSH value
alone -- it verifies the whole functional shape predicted by quantum
mechanics, not just that one combination of four points exceeds a
threshold.

SETUP: same as chsh_bell_test.py -- IBM_QUANTUM_TOKEN environment
variable, see that script's docstring.

USAGE:
    python angle_sweep.py [N_POINTS] [BACKEND_NAME]
    # default: 16 points over one full period, backend picked once (least-busy
    # unless BACKEND_NAME is given)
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

N_POINTS = int(sys.argv[1]) if len(sys.argv) > 1 else 16
BACKEND_NAME = sys.argv[2] if len(sys.argv) > 2 else None
SHOTS = 2048
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "angle_sweep.jsonl"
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


def build_circuit(a_angle, b_angle):
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(-a_angle, 0)
    qc.ry(-b_angle, 1)
    qc.measure([0, 1], [0, 1])
    return qc


a_fixed = 0.0
b_angles = [2 * np.pi * k / N_POINTS for k in range(N_POINTS)]
circuits = [build_circuit(a_fixed, b) for b in b_angles]

if BACKEND_NAME:
    backend = service.backend(BACKEND_NAME)
else:
    backend = service.least_busy(operational=True, simulator=False, min_num_qubits=2)
print(f"Backend: {backend.name} (pending jobs ahead of us: {backend.status().pending_jobs})")

pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
isa_circuits = [pm.run(qc) for qc in circuits]

layout = isa_circuits[0].layout
physical_qubits = tuple(int(q) for q in layout.initial_index_layout()[:2]) if layout is not None else None
print(f"Physical qubits used: {physical_qubits}")

sampler = Sampler(mode=backend)
job = sampler.run(isa_circuits, shots=SHOTS)
print(f"Job ID: {job.job_id()}  ({N_POINTS} circuits, {SHOTS} shots each)")
result = job.result()

records = []
for b_angle, res in zip(b_angles, result):
    counts = res.data.c.get_counts()
    total = sum(counts.values())
    n00, n11 = counts.get("00", 0), counts.get("11", 0)
    n01, n10 = counts.get("01", 0), counts.get("10", 0)
    E = (n00 + n11 - n01 - n10) / total
    E_ideal = np.cos(b_angle)
    records.append(dict(
        b_angle_rad=b_angle, b_angle_deg=np.degrees(b_angle),
        counts=counts, E=E, E_ideal=E_ideal,
    ))
    print(f"  b={np.degrees(b_angle):6.1f} deg:  E_measured={E:+.4f}  E_ideal={E_ideal:+.4f}  "
          f"diff={E - E_ideal:+.4f}")

with open(RESULTS_PATH, "w") as f:
    for r in records:
        f.write(json.dumps(dict(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            backend=backend.name, job_id=job.job_id(),
            physical_qubits=physical_qubits, shots=SHOTS, **r,
        )) + "\n")

E_meas = np.array([r["E"] for r in records])
E_ideal_arr = np.array([r["E_ideal"] for r in records])
rmse = np.sqrt(np.mean((E_meas - E_ideal_arr) ** 2))
print(f"\nRMSE between measured and ideal E across {N_POINTS} points: {rmse:.4f}")
print(f"Raw data written to {RESULTS_PATH}")
