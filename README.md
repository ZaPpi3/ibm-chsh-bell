# Bell Inequalities and a Hardware Noise Fingerprint on Real IBM Quantum Hardware

Small scripts that prepare entangled states on a real IBM quantum
processor and test them against local-hidden-variable inequalities: (1) a
two-qubit Bell state, checked against the CHSH inequality (`|S| <= 2`
classical, `2*sqrt(2) ~= 2.828` quantum maximum) across many repeated runs
and a full angle sweep, and (2) a three-qubit GHZ state, checked against
the Mermin inequality (`|M| <= 2` classical, `4` quantum maximum); a
genuinely tripartite result, not just a repeated two-qubit test. Every
hardware run reported here violates its respective classical bound.

**The most interesting result in this repo, though, is not an inequality
test.** We port the actual probe-geometry backreaction model from the
[companion reproducibility-backreaction project](../reproducibility-backreaction/)
onto real hardware and use *its own* reproducibility diagnostic; built
there to distinguish unitary from measurement-based dynamics in
simulation; as a real-hardware noise probe. See "The hardware noise
fingerprint" below; this is the first result in this thread that actually
connects the simulation work and the hardware work by content, not just
by shared motivation.

This grew out of a conversation about determinism in quantum mechanics.

## Results (summary)

| Test | Result |
|-|-|
| Bell-state correlation (`ibm_bell_test.py`) | 98.9% correlated (`00`/`11`), 1.1% leakage into `01`/`10` from gate error/decoherence |
| CHSH, initial exploratory run 1 (`chsh_bell_test.py`) | `S = 2.8194` (99.7% of the Tsirelson maximum) |
| CHSH, initial exploratory run 2 (`chsh_bell_test.py`) | `S = 2.6895` (95.1% of the Tsirelson maximum) |
| CHSH, systematic batch of 10 (`chsh_repeated.py`) | mean `S = 2.7269`, std `0.0262`, **100% of runs violate** `\|S\|<=2` |
| Angle sweep, 16 points (`angle_sweep.py`) | measured `E(0,b)` matches ideal `cos(b)` curve, **RMSE = 0.029** |
| GHZ correlation check (`ghz_mermin_test.py`) | 92.3% correlated (`000`/`111`) |
| Mermin inequality (`ghz_mermin_test.py`) | `M = 3.6318` (**90.8% of quantum max 4**, classical bound 2) |
| Mermin, systematic batch of 9 (`ghz_mermin_repeated.py`) | mean `M = 3.7565`, SEM `0.0071`, **100% of runs violate** `\|M\|<=2` |
| Noise fingerprint, **wrong qubit** (bug, kept for the record) | opposite-signed deviations, gap → 0; see ⚠️ below; not the paper's result |
| Noise fingerprint, **wrong qubit-layout** (2nd bug, kept for the record) | wild, internally inconsistent swings; see ⚠️⚠️ below; not the paper's result either |
| Noise fingerprint, **corrected (qubit + layout)**, N=5 | unitary **+0.0074±0.0038** (~2σ), collapse **−0.0081±0.0025** (~3σ, negative), both small, neither dramatic |
| Noise fingerprint, **corrected**, branch gap, N=5 | ideal gap `−0.137` bits vs. **measured gap −0.153±0.005 bits** (**111% of ideal gap retained**; fully robust) |
| Error budget: readout-error share of each gap | CHSH **87.7%**, GHZ/Mermin **24.8%**, noise fingerprint: only ~28% of unitary's (barely-significant) deviation, **wrong sign** for collapse's; see "Error budget" below |
| Mechanism control (corrected), N=5+6 (two independent batches) | **unitary shows the largest deviation of any branch** (+0.036); split & delay (gate/time-matched to collapse, no measurement) are **consistent with zero**; collapse sits significantly above them (2.7-4.7σ); a real but only partially understood result, see "Mechanism control" below |

All CHSH runs used angles `a0=0, a1=pi/2` (qubit 0) and `b0=pi/4,
b1=-pi/4` (qubit 1), on `ibm_marrakesh` (a 156-qubit device), 2048 shots per
angle combination. The 10-run batch and the angle sweep both pinned a
single fixed backend and physical qubit pair (0, 1) for the whole batch,
rather than re-selecting least-busy each time, to isolate shot noise from
cross-device calibration differences. See `paper/chsh_bell.tex` for the
full write-up, `results/chsh_runs.jsonl` for the 10-run raw data, and
`results/angle_sweep.jsonl` for the sweep raw data (counts, job IDs,
calibration snapshots).

**Note on data provenance:** the two exploratory `S` values above are the
console-reported summary numbers from those two runs; per-shot counts and
job IDs from those specific runs were not saved to a file at the time, only
transcribed as summary text. The 10-run CHSH batch, the single GHZ/Mermin
run, and the 9-run GHZ/Mermin batch, by contrast, log full raw data; see
`results/chsh_runs.jsonl`, `results/ghz_mermin.jsonl`, and
`results/ghz_mermin_repeated.jsonl`. Re-running any script reproduces the
experiment but will draw fresh values, not these exact ones; quantum-
hardware statistics vary run to run with shot noise and hardware
calibration. The single GHZ/Mermin run and its 9-run batch used different
physical qubit triples (backend re-selected as least-busy each time
rather than pinned), so; exactly like the CHSH exploratory runs versus
their batch; the two are reported separately rather than pooled into one
statistic.

## The hardware noise fingerprint

Everything else in this repo confirms known physics on real hardware. This
one instead asks: **does real hardware noise, acting during a circuit with
no explicit measurement, already push a qubit's state toward what an
explicit measurement would produce?**

We shrunk the companion project's probe-geometry model (`H = D⊗I₂ +
g·P_center⊗σx`) to a 4-site ring so it fits exactly on 3 qubits, verified
that a single Trotter step already matches exact evolution to 4 decimal
places, and ran two branches: **unitary** (evolve, no measurement,
reconstruct the geometry qubit's reduced state via 3-basis tomography) and
**collapse** (evolve halfway, perform a *real* mid-circuit projective
measurement; IBM's native mid-circuit measurement literally *is* the
model's projective collapse, not a simulated approximation of it; evolve
the rest, then the same tomography).

**⚠️ We found and fixed a real bug here, a third pitfall, different in
kind from the two sign-convention bugs above.** The Hamiltonian was built
in NumPy with index convention `site×2+qubit`; Qiskit's own convention for
mapping a matrix onto circuit qubits is the reverse (qubit 0 is the
fastest-varying bit). The first version of this script measured circuit
qubit **2**, believing it was the geometry qubit. It wasn't; confirmed by
checking a hard physical constraint (`g=0` must give *exactly* zero
entropy for the true geometry qubit, no approximation possible): only
qubit **0** satisfies it. **The geometry qubit is circuit qubit 0.**

The incorrect-qubit result (kept in `hardware_noise_fingerprint.py` /
`hardware_noise_fingerprint_repeated.py` for the record, not deleted) was
itself statistically overwhelming and 100% reproducible across 6 runs; opposite-signed deviations in the two branches, diagnostic discriminating
power collapsing to zero; but it was a real effect on the *wrong qubit*,
not a statement about the geometry qubit the model is about. Running more
repeats would never have caught this; only the hard-constraint check did.

**⚠️⚠️ We found and fixed a SECOND real bug here, on top of the first; caught only after an earlier draft of this section (and the mechanism
control below) had already been written.** Each script transpiled its
X/Y/Z tomography circuits (and, in the mechanism control, each branch)
*independently*. Qiskit's layout-selection pass isn't guaranteed to pick
the same physical qubits for circuits that only differ in trailing
basis-rotation gates or branch structure; and it didn't: in every
hardware job behind the first "corrected" result, the Z-basis measurement
and the X/Y-basis measurements landed on *different physical qubits*, so
the reconstructed density matrix wasn't a valid state of any single qubit.
This was first suspected because a follow-up control run produced results
wildly, internally inconsistent with everything before it; not just
noisier, but reversed in sign and magnitude; which prompted inspecting
the actual submitted jobs' transpiler metadata
(`job.inputs['pubs'][i][0].layout`) and confirming the mismatch directly.

**The fix**: transpile one circuit to let the layout pass pick physical
qubits, then re-transpile every other circuit in the batch with that exact
layout *pinned* (`initial_layout=...`), and assert every circuit shares it
before ever submitting to hardware. Every script now does this. The
old, layout-inconsistent data is kept on disk (`*_BUGGY_LAYOUT.jsonl`),
clearly marked, not deleted; same practice as the first bug.

**The properly corrected experiment** (geometry qubit = circuit qubit 0,
physical layout pinned and asserted) gives a smaller, less dramatic result
than either earlier version. Ideal entropies: unitary `0.8920`, collapse
`0.7548`. A 5-run fixed-qubit batch (physical qubits 14,15,19; a separate
single exploratory run landed on a different physical layout and is kept
out of this statistic, same treatment as CHSH's exploratory runs vs. its
batch):
- Unitary deviation: **+0.0074 ± 0.0038 bits** (mean/SEM ≈ 2.0; only marginally significant).
- Collapse deviation: **−0.0081 ± 0.0025 bits** (mean/SEM ≈ 3.2; small, and *negative*, which simple readout/decoherence can't produce on its own).
- Measured gap: **−0.1527 ± 0.0048 bits**; **111% of the ideal gap's magnitude**, fully robust, matching sign in every run.

So: the diagnostic's core ability to tell unitary from measurement-based
dynamics apart survives contact with real hardware essentially intact; that part is now on solid ground. But neither individual branch shows the
large, clean effect either earlier (buggy) version reported, and the
collapse branch's small negative shift isn't explained by ordinary
decoherence. See `paper/chsh_bell.tex` Section IV for the full writeup
(Model and method / A qubit-indexing pitfall / **A qubit-layout pitfall**
/ Corrected results / Interpretation), and
`results/hardware_noise_fingerprint*.jsonl` for all raw data (buggy and
corrected, clearly marked).

This is the one result in this repo we'd actually call novel rather than
a well-executed replication; not because the final number is dramatic
(it isn't, once both bugs are fixed), but because the method (any
simulation project's own diagnostic can double as a hardware noise probe,
and can be interrogated further with targeted controls) is reusable, and
because we're reporting the honest, twice-corrected result rather than
the more exciting wrong ones.

## Error budget: how much of each gap is readout error?

Every CHSH and GHZ/Mermin run logs a calibration snapshot (readout error,
two-qubit gate error) alongside the raw counts. Symmetric readout bit-flip
error with probability `r` attenuates a qubit's contribution to any `±1`
correlator by `(1-2r)`; for a `k`-qubit correlator, the ideal value is
attenuated by the product over all `k` qubits. This isolates one specific,
well-characterized error channel; it's a lower bound on total attenuation,
not a full noise model.

- **CHSH**: qubits 0,1 readout error `0.659%`, `0.928%` → predicted
  `S = 2.7393` from readout alone vs. ideal `2.828`. Measured batch mean
  `2.7269`. **Readout accounts for 87.7% of the total gap**; the rest
  (12.3%) is gate error/decoherence.
- **GHZ/Mermin**: qubits 14,13,15 readout error `0.269%`, `0.317%`,
  `0.562%` → predicted `M = 3.9089` from readout alone vs. ideal `4`.
  Measured `3.6318`. **Readout accounts for only 24.8%**; the GHZ
  circuit's extra entangling gate exposes it to proportionally more gate
  error/decoherence than CHSH.
- **Noise fingerprint**: the layout-pinning fix (see ⚠️⚠️ above) added
  direct calibration logging too, so this batch now has its own logged
  readout error (`r = 0.464%`, physical qubit 14) rather than a
  reconstructed proxy. Propagating this through the Bloch-vector magnitude
  (entropy is nonlinear, not a simple correlator): readout predicts only
  **+0.0020** of the unitary branch's (barely-significant) `+0.0074`
  deviation (~28%), and **+0.0048** for the collapse branch; but the
  collapse branch's *observed* deviation is `−0.0081`, the **opposite
  sign**. Readout error cannot explain the collapse branch's shift at all.
  This is a substantively different conclusion from the layout-buggy
  version of this analysis, which reported 5-9% of two large positive
  deviations; now the deviations themselves are much smaller, and one of
  them has a sign readout can't produce.

See `paper/chsh_bell.tex` Section V ("Error Budget: The Readout
Contribution") for the full derivation and per-branch numbers.

## Mechanism control: gate count, elapsed time, and measurement

The corrected noise fingerprint left a question open: what drives the
difference between the unitary and collapse branches' response to real
hardware noise? Standing (unconfirmed) guess: collapse's circuit has ~2x
the two-qubit gates of unitary's, since splitting evolution around a
mid-circuit measurement blocks transpiler optimization across that
boundary. We tested this directly; and along the way found the second
bug described above (⚠️⚠️), since the first version of this control
looked clean but wasn't.

Two control branches, both verified in simulation before touching
hardware: **split** (collapse's two-block structure, no measurement;
ideal entropy provably identical to unitary's, gate count matches
collapse's) and **delay** (same two-block structure, with an idle delay
matching the real measurement's duration; 2.18μs; instead of a
measurement; also ideal-identical to unitary, also gate/time-matched to
collapse). Together they isolate "more gates and more elapsed time, no
measurement" from "the same gates and time, plus an actual measurement."

**Once the layout bug was fixed**, two independent, self-consistent
batches (3-branch, N=5; 4-branch, N=6; both on the same physical qubits,
14/15/19 permutation) gave a real but genuinely puzzling result:

| Branch | Gates | Measurement | Deviation |
|-|-|-|-|
| unitary | 12-14 CZ (1 block) | no | **+0.036** (largest of any branch, ~26σ) |
| collapse | 24-26 CZ (2 blocks) | **yes** | +0.016 to +0.019 (~5σ) |
| split | 24-26 CZ (2 blocks) | no | +0.002 (consistent with **zero**) |
| delay | 24-26 CZ + idle gap | no | −0.002 (consistent with **zero**) |

Two things reproduce across both independent batches: (1) split and delay
sit at zero; a circuit with double the gates (and, for delay, the same
elapsed time) but no measurement shows no excess entropy at all; (2)
collapse sits significantly above them (2.7-4.7σ), so measurement really
does contribute something beyond gate count or elapsed time; that part
of the original hypothesis survives. But (3) **unitary, the shortest,
simplest circuit of all four, shows the *largest* deviation**, bigger
than collapse's. Neither "more gates → more noise" nor "measurement is
the only special operation" predicts that. Best current guess (explicitly
unconfirmed): a single long Trotter block and two short ones synthesize
to different specific gate *angles*, not just different counts, and
unitary's angles may be more exposed to a coherent calibration error on
these qubits; untested.

We're reporting this honestly rather than forcing a cleaner story: real,
reproduced across two independent hardware batches, but only partially
understood. See `paper/chsh_bell.tex` Section VI ("A Mechanism Control:
Gate Count, Elapsed Time, and Measurement") for the full writeup, and
`results/hardware_noise_fingerprint_control.jsonl` /
`results/hardware_noise_fingerprint_delay_control.jsonl` for all raw data
(plus `*_BUGGY_LAYOUT.jsonl` versions, kept for the record).

## Setup

```
pip install qiskit qiskit-ibm-runtime
```

Get an API key from the IBM Quantum dashboard
(`quantum.cloud.ibm.com` → API key → Create). Do **not** paste it into any
script; set it as an environment variable instead so it never sits in
plain text or version control:

```powershell
# Windows PowerShell (persists across sessions; restart terminal after)
setx IBM_QUANTUM_TOKEN "your-key-here"
```

```bash
# WSL / Linux / macOS
export IBM_QUANTUM_TOKEN="your-key-here"
```

The first run saves the account locally (in your user profile, not this
repo), so subsequent runs don't need the environment variable set again; `QiskitRuntimeService` remembers it.

## Usage

```
python code/ibm_bell_test.py             # basic Bell-state entanglement check
python code/chsh_bell_test.py            # single CHSH run, reports S
python code/chsh_repeated.py 10          # N repeated CHSH runs, fixed backend, logs raw data
python code/chsh_repeated.py 10 ibm_marrakesh   # optionally pin a specific backend
python code/plot_chsh_runs.py            # regenerate figures/chsh_repeated_runs.pdf from logged data
python code/angle_sweep.py 16 ibm_marrakesh     # N-point angle sweep, fixed backend, logs raw data
python code/plot_angle_sweep.py          # regenerate figures/angle_sweep.pdf from logged data
python code/ghz_mermin_test.py ibm_marrakesh    # GHZ state + Mermin inequality test, logs raw data
python code/plot_ghz_mermin.py           # regenerate figures/ghz_mermin_summary.pdf from logged data
python code/hardware_noise_fingerprint.py ibm_marrakesh  # single noise fingerprint run, logs raw data
python code/plot_noise_fingerprint.py    # regenerate figures/noise_fingerprint.pdf (bootstraps error bars)
python code/hardware_noise_fingerprint_repeated.py 5 ibm_marrakesh  # N repeated runs, fixed backend
python code/plot_noise_fingerprint_repeated.py  # regenerate figures/noise_fingerprint_repeated.pdf (across-run stats)
python code/ghz_mermin_repeated.py 9 ibm_marrakesh  # N repeated GHZ/Mermin runs, fixed backend, logs raw data
python code/plot_ghz_mermin_repeated.py  # regenerate figures/ghz_mermin_repeated.pdf
python code/hardware_noise_fingerprint_v2.py ibm_marrakesh  # CORRECTED (geometry qubit=0, layout pinned) single run
python code/hardware_noise_fingerprint_v2_repeated.py 5 ibm_marrakesh  # CORRECTED, N repeated runs
python code/plot_noise_fingerprint_v2.py  # regenerate figures/noise_fingerprint_v2.pdf
python code/hardware_noise_fingerprint_control.py ibm_marrakesh  # mechanism control: unitary/split/collapse, single run
python code/hardware_noise_fingerprint_control_repeated.py 5 ibm_marrakesh  # mechanism control, N repeated runs
python code/plot_noise_fingerprint_control.py  # regenerate figures/noise_fingerprint_control.pdf (across-run stats)
python code/hardware_noise_fingerprint_delay_control.py ibm_marrakesh 6  # 4-branch control incl. delay branch, N repeats in one call
python code/plot_noise_fingerprint_delay_control.py  # regenerate figures/noise_fingerprint_delay_control.pdf
```

All scripts that reconstruct a per-qubit density matrix from separate
X/Y/Z (or multi-branch) circuits now pin an explicit `initial_layout` and
assert every circuit in the batch shares it before submitting; see
"⚠️⚠️ A qubit-layout pitfall" above for why this matters.

`ibm_bell_test.py` and `chsh_bell_test.py` auto-select whichever real
(non-simulator) backend currently has the shortest queue via
`service.least_busy(operational=True, simulator=False, min_num_qubits=2)`; don't hardcode a backend name, availability changes. `chsh_repeated.py`
picks a backend once (least-busy, or the name you pass explicitly) and
reuses it for the whole batch, appending each run's raw data to
`results/chsh_runs.jsonl` as it goes so partial data survives if a run is
interrupted. If your least-busy device turns out to have a long queue
(check via `backend.status().pending_jobs`), just cancel and re-run with an
explicit backend name known to be free.

## Pitfalls worth knowing if you extend this

Two independent sign-convention bugs were found and fixed this project,
both the same category of mistake in two different inequalities:

- An earlier version of `chsh_bell_test.py` used the wrong sign combination
  for these specific angles; `S = E(a0,b0) - E(a0,b1) + E(a1,b0) +
  E(a1,b1)`; which gives exactly 0 for a perfect Bell state at this angle
  choice (verified analytically against ideal statevector math, not just on
  noisy hardware data where the bug could hide). The correct combination for
  this angle convention, verified to give exactly `2*sqrt(2)` in the ideal
  case, is `S = E(a0,b0) + E(a0,b1) + E(a1,b0) - E(a1,b1)`; already fixed in
  this repo's copy of the script. **This sign convention is specific to the
  `a0, a1, b0, b1` values chosen above, not a universal formula**; if you
  change the angles, re-derive it against ideal statevector math before
  trusting a new `S` value.
- The "textbook" Mermin combination, `M = E(XXY) + E(XYX) + E(YXX) -
  E(YYY)`, evaluates to exactly 0 for the GHZ state this project's exact
  circuit (`H(0)`, `CX(0,1)`, `CX(0,2)`) produces. The correct combination
  for this circuit, verified to give exactly `4` in the ideal case, is
  `M = E(XXX) - E(YYX) - E(YXY) - E(XYY)`; already used in
  `ghz_mermin_test.py`. **This is a property of the specific state-prep
  circuit's phase convention, not a universal formula**; if you change the
  GHZ-preparation circuit, re-derive the correct combination against ideal
  statevector math first. The classical bound `|M| <= 2` was also verified
  by brute-force enumeration over all 64 deterministic local
  hidden-variable assignments, not just cited.

Both bugs are the same underlying hazard: textbook sign conventions are
usually stated for one canonical state phase, and a specific circuit may
produce a different one. Always verify against ideal simulation for your
*exact* circuit before trusting a hardware result; a wrong sign produces
a small, "noisy-looking" number, not a crash, so it's easy to misdiagnose
as decoherence instead of a bug.

## Repo layout

```
ibm-chsh-bell/
├── README.md
├── code/
│   ├── ibm_bell_test.py             # basic Bell-state entanglement test
│   ├── chsh_bell_test.py            # single CHSH run
│   ├── chsh_repeated.py             # N repeated CHSH runs, fixed backend, raw data logging
│   ├── plot_chsh_runs.py            # regenerates figures/chsh_repeated_runs.pdf from logged data
│   ├── angle_sweep.py               # N-point sweep of E(0,b) vs. theoretical cos(b), raw data logging
│   ├── plot_angle_sweep.py          # regenerates figures/angle_sweep.pdf from logged data
│   ├── ghz_mermin_test.py           # 3-qubit GHZ state + Mermin inequality, raw data logging
│   ├── plot_ghz_mermin.py           # regenerates figures/ghz_mermin_summary.pdf from logged data
│   ├── ghz_mermin_repeated.py       # N repeated GHZ/Mermin runs, fixed backend, raw data logging
│   ├── plot_ghz_mermin_repeated.py  # regenerates figures/ghz_mermin_repeated.pdf from logged data
│   ├── hardware_noise_fingerprint.py             # ⚠️ WRONG QUBIT (bug 1); kept for the record
│   ├── plot_noise_fingerprint.py                 # plots the wrong-qubit single-run result
│   ├── hardware_noise_fingerprint_repeated.py    # ⚠️ WRONG QUBIT (bug 1); 5 repeats of the above
│   ├── plot_noise_fingerprint_repeated.py        # plots the wrong-qubit 6-session result
│   ├── hardware_noise_fingerprint_v2.py          # CORRECTED (right qubit + pinned layout), raw data + calibration logging
│   ├── plot_noise_fingerprint_v2.py              # plots the fixed-qubit batch (5 runs)
│   ├── hardware_noise_fingerprint_v2_repeated.py # CORRECTED, N repeated runs, fixed backend
│   ├── hardware_noise_fingerprint_control.py         # mechanism control: unitary/split/collapse, single run, layout-pinned
│   ├── hardware_noise_fingerprint_control_repeated.py # mechanism control, N repeated runs, layout-pinned
│   ├── plot_noise_fingerprint_control.py             # plots the 3-branch fixed-qubit batch (5 runs)
│   ├── hardware_noise_fingerprint_delay_control.py   # 4-branch control (adds "delay"), N repeats in one call, layout-pinned
│   ├── plot_noise_fingerprint_delay_control.py       # plots the 4-branch fixed-qubit batch (6 runs)
│   └── plot_noise_fingerprint.py, plot_noise_fingerprint_repeated.py also apply to the wrong-qubit files above
├── paper/
│   ├── chsh_bell.tex
│   └── chsh_bell.pdf
├── figures/
│   ├── chsh_repeated_runs.pdf
│   ├── angle_sweep.pdf
│   ├── ghz_mermin_summary.pdf
│   ├── ghz_mermin_repeated.pdf
│   ├── noise_fingerprint.pdf                # wrong-qubit (bug 1), single run
│   ├── noise_fingerprint_repeated.pdf       # wrong-qubit (bug 1), 6 sessions
│   ├── noise_fingerprint_v2.pdf             # CORRECTED, 5-run fixed-qubit batch
│   ├── noise_fingerprint_control.pdf        # mechanism control, 3-branch, 5-run fixed-qubit batch
│   └── noise_fingerprint_delay_control.pdf  # mechanism control, 4-branch, 6-run fixed-qubit batch; newest result
└── results/
    ├── chsh_runs.jsonl                             # raw per-run data: counts, S, job IDs, calibration snapshots
    ├── angle_sweep.jsonl                           # raw per-angle data: counts, E, job ID, calibration snapshot
    ├── ghz_mermin.jsonl                            # raw GHZ/Mermin data (single run): counts, E, M, calibration
    ├── ghz_mermin_repeated.jsonl                   # raw GHZ/Mermin data (9-run batch)
    ├── hardware_noise_fingerprint.jsonl            # ⚠️ wrong-qubit (bug 1) single run
    ├── hardware_noise_fingerprint_repeated.jsonl   # ⚠️ wrong-qubit (bug 1), 5 repeats
    ├── hardware_noise_fingerprint_v2.jsonl         # CORRECTED single run (+5-run batch below)
    ├── hardware_noise_fingerprint_v2_repeated.jsonl # CORRECTED, 5-run fixed-qubit batch
    ├── hardware_noise_fingerprint_control.jsonl     # CORRECTED, 3-branch: 1 exploratory + 5-run fixed-qubit batch
    ├── hardware_noise_fingerprint_delay_control.jsonl # CORRECTED, 4-branch, 6-run fixed-qubit batch
    ├── hardware_noise_fingerprint_v2_BUGGY_LAYOUT.jsonl            # ⚠️⚠️ pre-fix (bug 2), kept for the record
    ├── hardware_noise_fingerprint_v2_repeated_BUGGY_LAYOUT.jsonl   # ⚠️⚠️ pre-fix (bug 2)
    ├── hardware_noise_fingerprint_control_BUGGY_LAYOUT.jsonl       # ⚠️⚠️ pre-fix (bug 2)
    └── hardware_noise_fingerprint_delay_control_BUGGY_LAYOUT.jsonl # ⚠️⚠️ pre-fix (bug 2), the wild, internally-inconsistent run that led to its own discovery
```

## Status / open items

- Repeated-run statistics: **done** (CHSH 10-run batch, GHZ/Mermin 9-run batch, mean/std/SEM, raw data logged).
- Angle sweep: **done** (16-point sweep of `E(0,b)` vs. ideal `cos(b)`, RMSE 0.029, raw data logged).
- Tripartite entanglement (GHZ/Mermin): **done**, single run (`|M|=3.632`) plus a 9-run batch (mean `M=3.7565±0.0071`, 100% violation).
- CHSH/GHZ circuit indexing audit: **done**; both correlator formulas
  are numerically confirmed invariant under any bit-relabeling, and both
  circuits are built via direct named-qubit gates (not a matrix-to-circuit
  mapping), structurally immune to the qubit-indexing bug class. Not
  independently re-checked against the qubit-*layout* bug specifically
  (see below), though the same invariance argument should cover it.
- Hardware noise fingerprint: **done, twice-corrected**. Bug 1 (wrong
  qubit) and bug 2 (inconsistent physical-qubit layout across tomography
  bases, discovered while building the mechanism control; see ⚠️⚠️
  above) are both fixed and both kept on disk as documented pitfalls. The
  properly corrected result: branch-to-branch gap is robust and fully
  retained (111% of ideal), but neither individual branch shows a large
  effect, and the collapse branch's small deviation is actually negative.
- Error budget: **done, readout-only**, redone after the layout fix; readout explains 87.7% of the CHSH gap, 24.8% of GHZ/Mermin's, and only
  ~28% of the (barely-significant) unitary deviation / the wrong sign
  entirely for collapse's. Gate error and decoherence are not decomposed
  further; that would need randomized benchmarking or a full
  circuit-level noise simulation, neither attempted here.
- Mechanism control: **done, corrected, reproduced across two independent
  batches**; but the result is genuinely more complicated than either
  hypothesis tested. Split and delay (gate/time-matched to collapse, no
  measurement) sit at zero; collapse sits significantly above them
  (measurement contributes something real); but unitary, the *shortest*
  circuit, shows the *largest* deviation of any branch; unexplained by
  gate count or measurement alone. See "Mechanism control" above.
- All hardware experiments only cover a few hours on one day; no data on
  calibration drift over longer timescales (weeks, across a device
  recalibration).
- Candidate next steps, not started: identify why the unitary branch's
  deviation is anomalously large (candidate: coherent, angle-specific
  gate-synthesis differences between one long Trotter block and two short
  ones; untested); narrow down which part of the measurement operation
  specifically drives collapse's excess over split/delay; try a different
  backend for comparison; sweep the full two-angle $(a,b)$ CHSH surface;
  extend to larger GHZ states or W states.
