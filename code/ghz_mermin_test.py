"""
Three-qubit GHZ state and the Mermin inequality on real IBM Quantum
hardware -- the natural next step up from the two-qubit CHSH test: genuine
tripartite entanglement and a genuinely different (three-body) nonlocality
inequality, not just another two-qubit Bell test.

The GHZ state |GHZ> = (|000> + |111>)/sqrt(2) is prepared by H(0), CX(0,1),
CX(0,2). Each qubit is then measured in either the X or Y basis. The
Mermin operator combines four such measurement settings into one number M;
any local hidden-variable theory bounds |M| <= 2, while quantum mechanics
allows |M| up to 4 for a perfect GHZ state.

SIGN-CONVENTION PITFALL (found and fixed the same way as the CHSH one in
chsh_bell_test.py): the "textbook" Mermin combination often quoted is
M = E(XXY) + E(XYX) + E(YXX) - E(YYY). For the exact GHZ phase this
circuit produces (H then CX, CX -- not the -i-phased variant some texts
implicitly assume), that combination evaluates to EXACTLY ZERO for a
perfect GHZ state -- verified directly against ideal statevector
simulation before ever touching hardware, not discovered after a
disappointing hardware run. The correct combination for *this* circuit,
verified to give exactly 4 in the ideal case, is:

    M = E(XXX) - E(YYX) - E(YXY) - E(XYY)

The classical bound |M| <= 2 for this exact combination was also verified
directly (brute-force over all 64 deterministic local hidden-variable
assignments across the three qubits' X and Y outcomes), not just cited
from the standard Mermin construction. As with the CHSH case, this sign
combination is a property of the specific circuit's phase convention, not
a universal formula -- re-derive it against ideal statevector math before
reusing this code with a different state-preparation circuit.

SETUP: same as chsh_bell_test.py -- IBM_QUANTUM_TOKEN environment
variable, see that script's docstring.

USAGE:
    python ghz_mermin_test.py [BACKEND_NAME]
"""

import os
import sys
import json
from datetime import datetime, timezone
from pathlib import Path

from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

BACKEND_NAME = sys.argv[1] if len(sys.argv) > 1 else None
SHOTS = 2048
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "ghz_mermin.jsonl"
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
    # bases: length-3 string/list over {'X','Y'}, one setting per qubit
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
print(f"Backend: {backend.name} (pending jobs ahead of us: {backend.status().pending_jobs})")

pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
labels = ["basic"] + MERMIN_TERMS
isa_circuits = [pm.run(circuits[label]) for label in labels]

layout = isa_circuits[0].layout
physical_qubits = tuple(int(q) for q in layout.initial_index_layout()[:3]) if layout is not None else None
print(f"Physical qubits used: {physical_qubits}")

sampler = Sampler(mode=backend)
job = sampler.run(isa_circuits, shots=SHOTS)
print(f"Job ID: {job.job_id()}  ({len(labels)} circuits, {SHOTS} shots each)")
result = job.result()

counts_by_label = {}
for label, res in zip(labels, result):
    counts_by_label[label] = res.data.c.get_counts()

# --- Basic GHZ correlation check ---
basic_counts = counts_by_label["basic"]
total_basic = sum(basic_counts.values())
n_000 = basic_counts.get("000", 0)
n_111 = basic_counts.get("111", 0)
correlated = n_000 + n_111
print(f"\n=== Basic GHZ correlation check ===")
print(f"counts: {basic_counts}")
print(f"'000'+'111' fraction: {100*correlated/total_basic:.1f}% "
      f"(ideal: 100%; anything else is gate error/decoherence)")

# --- Mermin correlators ---
print(f"\n=== Mermin correlators ===")
E = {}
for term in MERMIN_TERMS:
    counts = counts_by_label[term]
    total = sum(counts.values())
    e_val = sum(
        (1 if sum(int(b) for b in bitstring) % 2 == 0 else -1) * n
        for bitstring, n in counts.items()
    ) / total
    E[term] = e_val
    print(f"  E({term}) = {e_val:+.4f}   counts={counts}")

M = sum(MERMIN_SIGNS[term] * E[term] for term in MERMIN_TERMS)
print(f"\n=== MERMIN RESULT ===")
print(f"M = E(XXX) - E(YYX) - E(YXY) - E(XYY) = {M:.4f}")
print(f"|M| = {abs(M):.4f}")
print(f"Classical (local hidden-variable) bound: |M| <= 2")
print(f"Quantum maximum for ideal GHZ state:      |M| = 4")
if abs(M) > 2:
    print(f">> VIOLATION CONFIRMED: |M| = {abs(M):.4f} > 2 "
          f"({100*abs(M)/4:.1f}% of the quantum maximum).")
else:
    print(f">> |M| = {abs(M):.4f} did not exceed 2 this run.")

# --- calibration snapshot ---
def calibration_snapshot(backend, physical_qubits):
    if physical_qubits is None:
        return None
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
    "physical_qubits": physical_qubits,
    "basic_ghz_counts": basic_counts,
    "mermin_counts": {t: counts_by_label[t] for t in MERMIN_TERMS},
    "E": E,
    "M": M,
    "calibration": calibration_snapshot(backend, physical_qubits),
}
with open(RESULTS_PATH, "w") as f:
    f.write(json.dumps(record) + "\n")
print(f"\nRaw data written to {RESULTS_PATH}")
