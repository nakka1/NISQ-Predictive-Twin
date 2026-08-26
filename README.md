# Quantum Repeater Digital Twin

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

A research-grade digital twin of a quantum repeater node, driven by
**WDM-observable classical telemetry** to predict quantum-state fidelity
and make low-latency, per-round admission-control decisions — combining
causal physics simulation (Qiskit Aer), predictive machine learning
(PyTorch), and calibrated decision theory into a single, closed-loop,
extensively tested platform.

**545 tests passing.** Full development history (115 chronological
addenda — every bug found, every negative result, every honest
limitation) lives in [`docs/history.md`](docs/history.md).

---

## 1. Problem

Quantum repeaters purify and swap entangled pairs to extend quantum
networks beyond direct transmission range. Every purification attempt
consumes real QPU resources; every swap only helps if the underlying
pairs are good enough. A repeater that always attempts (**Blind**)
wastes resources on doomed pairs. A repeater that only reacts to a
pair's *already-measured* fidelity (**Reactive**) can't anticipate
degradation before it happens. Can classical, WDM-observable optical
telemetry — signals a repeater can read *without* touching the quantum
state itself — predict future fidelity well enough to make **better**
admission-control decisions than either extreme?

## 2. Scientific hypothesis

```
WDM telemetry (t)  ->  optical degradation  ->  quantum degradation  ->  F(t + Delta t)
```

If phase drift, optical power, OSNR, BER, loss, and latency — all
classically observable without measuring the quantum state — are
causally upstream of the same physical processes (T1/T2 decoherence,
depolarization) that determine a stored pair's fidelity, then a
classical predictor watching only WDM telemetry should carry real
information about a pair's future quality, enough to justify skipping
doomed purification attempts *before* they're attempted. The central
hypothesis under test is not simply `MAE_ML < MAE_baseline`, but the
full causal chain: **does WDM telemetry contain sufficient predictive
information to produce better quantum-resource-allocation decisions**,
measured end to end (fidelity, yield, QPU cost, energy — see Results).

This was tested rigorously, not assumed: mutual information, Granger
causality, transfer entropy, temporal ablation, and real do()-calculus
interventions (Sections 4 and 12) all point the same direction, while
being honest about where they disagree.

## 3. Physical model

The causal chain is implemented as real, executable physics, not a
black-box approximation — see [`docs/physics.md`](docs/physics.md) for
the full equations and every approximation's stated validity range.

- **`ReferenceEngine`** (Qiskit Aer density-matrix simulation) vs.
  **`AnalyticalEngine`** (closed-form Kraus algebra; renamed from
  `FastEngine` — a name should describe what a method *is*, not an
  untested speed claim — `FastEngine` kept as a backward-compatible
  alias) — validated to agree to floating-point precision on every
  regime tested. Speed is **regime-dependent, not assumed**:
  `AnalyticalEngine` shows *no* measured advantage when an engine object
  is reused across calls (matching how this project's dataset generator
  actually uses it), but a genuine ~6x speedup when a fresh engine must
  be constructed per call — traced directly to Aer's ~26ms
  circuit-construction overhead, not the simulation itself.
- **Purification** (BBPSSW): closed-form analytical formula, cross
  -validated against a real density-matrix simulation (agreement to
  <1e-8 across the full useful range), connected to real telemetry
  -derived F_before values (mean gain +0.032 fidelity on 1625 real
  admitted pairs).
- **Swapping** (Werner-state / real BSM density-matrix simulation) —
  validated against the analytical formula `F1*F2 + (1-F1)(1-F2)/3`.
- **WAIT is a real physical action** — genuine multi-tick decoherence
  (`begin_wait_hold()` / `wait_tick_and_reobserve()`), verified
  monotonically decreasing fidelity from a valid starting pair (a real
  pitfall — starting from an *unavailable* round's F=0 showed fidelity
  rising toward the maximally-mixed equilibrium instead — is guarded
  against explicitly).
- **Real do()-calculus interventions** (not mere conditioning) reveal a
  sharp, non-obvious sensitivity structure: at this project's baseline
  high-OSNR operating point, loss/OSNR/optical-power perturbations show
  **zero measurable effect** on fidelity even at 5-20dB magnitudes — the
  BER-vs-OSNR "waterfall" curve is deeply saturated there. Only a direct
  BER intervention, or phase_drift pushed near a π/2 interference
  singularity, shows real sensitivity. A formal LOCAL sensitivity ranking
  (S_X ≈ ΔF/ΔX) confirms this quantitatively: **BER is the only variable
  with non-zero local sensitivity** (S_X=-12.38) at the baseline — every
  other WDM variable's local sensitivity is exactly zero there. A genuine
  quantitative finding about this simulation's specific regime, not a
  general physical claim.

## 4. WDM telemetry

12 WDM-observable features (`WDM_FEATURE_COLUMNS`) are formally
separated from 3 quantum-privileged features (`T1`, `T2`,
`Depolarization_Level`) throughout — see
[`docs/telemetry.md`](docs/telemetry.md) for the full data contract, and
[`telemetry_interface.py`](telemetry_interface.py) for a formal
`read()`/`schema()`/`validate()` interface (Synthetic/CSV/Parquet/Live
sources, all interchangeable, with real leakage-safe normalization,
outlier detection, and irregular-sampling resampling).

- **Causal sensitivity ≠ predictive value — demonstrated concretely, not
  just stated as principle**: `BER` has by far the largest causal
  sensitivity to conditional fidelity (S_X=-12.38, do()-intervention
  evidence) yet is the LEAST useful WDM feature for actual prediction —
  removing it from DualHead's inputs *improves* MAE and R², because BER
  sits saturated near zero across nearly the entire natural data
  distribution and carries almost no discriminative variance to learn
  from. Conversely, `Loss_Db` is the single MOST predictively valuable
  WDM component, despite having zero measured conditional-fidelity
  sensitivity — it matters through the availability head, not the
  fidelity head. Three connected addenda (causal intervention,
  sensitivity ranking, feature ablation) triangulate this into a single,
  coherent, quantitative story that a single method alone would have missed.
- **Three independent causal-inference methods** (Granger causality,
  transfer entropy, temporal ablation) converge on WDM telemetry
  carrying genuine, structurally-exploited predictive information —
  while honestly disagreeing on specifics (e.g. `Latency` shows the
  strongest transfer-entropy signal but isn't Granger-significant at
  p<0.05; removing WDM features entirely collapses R-squared from +0.18
  to -3.66, the single cleanest piece of evidence). These are classified
  by evidence STRENGTH (`temporal_precedence` < `predictive_causality` <
  `information_transfer` < `physical_causal_hypothesis` <
  `experimental_causal_validation`, see `causal_intervention.py`'s
  `CausalEvidenceLevel`) — never treated as interchangeable proof of
  physical causation.
- **Mutual information MI(X_t, F(t+Δt)) decays smoothly with horizon,
  then shows a real, verified non-monotonic bump** — MI drops from
  100% (Δt=1) to 23.7% (Δt=10, matching the physical mean-reversion
  timescale), then genuinely RISES again through Δt=50 (28.7%) before
  declining further. Checked directly before reporting: not a
  sample-size artifact (effective N barely changes across these
  horizons) and not estimator noise (MI(50) > MI(10) held across 5
  independent estimator seeds, by a consistent margin every time). The
  underlying physical mechanism is stated as an open hypothesis, not
  resolved — a secondary, longer-timescale process is plausible but
  unconfirmed.
- **Source-agnosticism is proven, not just architecturally implied**: the
  same real EdgeLSTM model, given the same underlying data read via
  `SyntheticWDMSource`, `CSVTelemetrySource`, and `ParquetTelemetrySource`,
  produces byte-identical predictions regardless of which source
  supplied the DataFrame — verified directly (`torch.allclose`), not
  assumed from the shared interface's design. Real timestamp validation
  (monotonicity, duplicates) and sampling-rate validation (actual vs.
  expected period, within a stated 10% tolerance) were added to close a
  gap between the schema's declared capability and what `validate()`
  actually checked.

## 5. Digital Twin architecture

![Architecture diagram](docs/architecture.svg)

<details>
<summary>ASCII fallback (for terminals / plain-text viewers)</summary>

```
   WDM Telemetry Source          Quantum Physics Engine
  (synthetic / CSV / live)      (Aer reference | Kraus fast)
          |                              |
          v                              v
   +-------------+              +------------------+
   |  Optical     |--causal---->|  Quantum Channel   |
   |  Chain       |   chain     |  T1/T2/depol        |
   | (dphi_c->OSNR|             |  -> density matrix   |
   |  ->BER)      |             +---------+------------+
   +------+-------+                       |
          | WDM-observable                |
          | features                      | F(t) (ground truth,
          v                                | privileged)
   +-----------------+                     |
   |  EdgeLSTM /      |                    |
   |  DualHead /      |<-------(train)-----+
   |  Ensemble        |
   +--------+---------+
            | P(available), F_hat(t+dt), sigma
            v
   +-----------------------------+
   |  Controller                  |
   |  Blind|Reactive|Predictive|  |
   |  Oracle|Three-state|Risk-aware|
   +--------+---------------------+
            | HALT / WAIT / PURIFY
            v
   +-----------------------------------+
   |  Quantum Dataplane                 |
   |  Purification (BBPSSW)             |
   |  Swapping (Werner/BSM)             |
   |  Memory (real decoherence)         |
   |  Multi-hop closed loop             |
   +-------------------------------------+
```

</details>

`quantum_twin/` provides this architecture as an importable package
(`core`, `optical`, `quantum`, `ml`, `control`, `simulation`,
`evaluation`) — currently a compatibility layer re-exporting the
already-tested flat modules at the repository root, by deliberate
design (see `quantum_twin/__init__.py`'s docstring): migrating ~54
files' actual contents was judged higher-risk than benefit for this
project's current maturity, and the package boundary is the part that
matters for consumers. This wasn't left untested: a real migration of
one low-risk module was attempted and hit a genuine circular-import bug
(`quantum_twin/__init__.py` eagerly imported every subpackage, so
migrating any module reachable from a shim that imports back to that
same module cycled) — reverted cleanly, with the exact structural cause
identified in `docs/history.md`'s sixty-third addendum. **That fix was
then implemented and verified**: `quantum_twin/__init__.py` now lazily
loads each subpackage (PEP 562) only when actually accessed, and the
EXACT reverted migration (`QuantumMemory`) was re-attempted and now
succeeds cleanly — both import paths resolve to the identical class,
the original cycle-triggering consumer (`environment.py`) imports
without error, and all dependent tests pass unchanged (eighty-fifth
addendum). A second module (`reproducibility.py`) was migrated next,
uncovering a genuinely DIFFERENT circular-import cycle (a sibling shim,
`quantum_twin/evaluation/statistics.py`, still pointing at the old root
location) — fixed the same way, verified the same way: both import
paths resolve to the identical function, both real consumers work,
all dependent tests pass (eighty-sixth addendum). A third module
(`quantum_channel.py`) was migrated next — this time the sibling-shim
check (applying the eighty-sixth addendum's lesson proactively) found
and fixed a second file (`physics_engine.py`) pointing at the old
location BEFORE attempting the migration, and it succeeded on the first
try with no circular-import bug at all (eighty-seventh addendum). A
fourth module (`telemetry_source.py`) followed the same pattern —
succeeding immediately, while also catching a real naming discrepancy
(`RealWDMTelemetrySource` turned out to be a plain alias for
`CSVTelemetrySource`, not a separate class) preserved exactly through
the migration (eighty-eighth addendum). A fifth module
(`three_state_controller.py`) migrated with nothing to fix at all —
reported honestly as what happened, not as license to skip
verification on future ones (eighty-ninth addendum). A sixth module
(`simple_baselines.py`) was merged into the SAME target file as the
fifth — this proved riskier: a real class-definition-time `NameError`
(a type annotation evaluated before its import) was caught immediately
and fixed (ninetieth addendum). A seventh module
(`network_topology.py`) hit a genuinely more complex, multi-hop cycle
spanning five files, revealing that OTHER subpackage `__init__.py`
files (not just the top-level one) share the same eager-import
pattern — `quantum_twin/simulation/__init__.py` was fixed the same way
(PEP 562), and six more subpackages were confirmed (by direct
inspection) to still carry the same latent pattern (ninety-first
addendum's find; fixed in the very next addendum below). All six
remaining subpackage `__init__.py` files (`quantum`, `evaluation`,
`optical`, `ml`, `control`, `core`) were then fixed PROACTIVELY in one
pass — before any future migration could hit the same cycle reactively
a third time — verified via six new subprocess-based tests confirming
each is genuinely lazy, and all seven prior migrations still work
(ninety-second addendum). Seven modules migrated so far, out of ~22
remaining shim files — deliberately incremental throughout, but the
entire class of circular-import bug these two addenda kept finding
should no longer recur for any future migration, regardless of which
subpackage it touches. An eighth module (`entanglement_swapping.py`)
then revealed a THIRD, genuinely distinct kind of cycle — two co
-located root-level re-export sources depending on each other directly
(`causal_chain.py` importing back from `entanglement_swapping`), which
neither prior fix prevents — resolved by decoupling the two re-exports
into separate lazy mappings rather than merging them into one file's
top-level imports (ninety-third addendum). A ninth module
(`quantum_channel_v3.py`) completed the same target file the eighty
-seventh addendum had started, hitting the SAME kind of declaration
-order bug as the sixth module's torch ordering (this time a
`numpy`-before-class-definition `NameError`) — caught by direct testing
and fixed, with the migrated class verified to reproduce this project's
documented golden fidelity value to better than 1e-9 (ninety-fourth
addendum). Nine modules migrated so far, out of ~20 remaining shim
files. A tenth module (`purification.py`) followed, using a quoted
heredoc delimiter to permanently avoid the shell-escaping bug from
before, and correctly preserving a transitive private-name re-export
(`werner_state`/`_IDEAL_BELL`) a real consumer
(`quantum_runtime_profiler.py`) genuinely depends on — verified to
reproduce this project's exact documented golden purification value
(ninety-fifth addendum). An eleventh module (`evaluation.py`) followed
with the smoothest run in the whole series — no bugs, no gaps, no
cycles (ninety-sixth addendum). A twelfth module (`energy_model.py`,
the last large-consumer-count candidate) migrated cleanly on the code
side, but surfaced a genuinely new risk category: two existing tests
checked the ROOT module's own `__doc__` for required terminology
disclosures, which broke when the substantive docstring moved to the
new real location — fixed by pointing those self-audit tests at the
correct file (ninety-seventh addendum). A thirteenth module
(`telemetry.py`) followed cleanly, proactively checking for the
docstring-self-audit risk the prior addendum surfaced (none found)
(ninety-eighth addendum). A fourteenth module — `environment.py`,
the EXACT module whose import chain originally triggered the circular
-import bug the sixty-third addendum found — was migrated cleanly on
the first attempt, its three internal dependencies (QuantumChannel,
QuantumMemory, DensityMatrixBBPSSW) all already-migrated modules,
proving the structural fix holds against its own origin (ninety-ninth
addendum). A fifteenth module (`models_robust_training.py`) followed,
verifying a genuinely new case: a FUNCTION-LEVEL (not module-level)
import in `models_probabilistic.py` referencing this module — checked
directly and confirmed it could never have caused a cycle regardless of
migration order, since it only executes when its enclosing function is
called (one-hundredth addendum). A sixteenth module
(`models_probabilistic.py`) required a genuinely new structural
decision — its content was referenced by THREE separate sibling shims,
so a NEW dedicated file (`quantum_twin/ml/probabilistic.py`) was
created rather than cramming it into an already-crowded one; a real
copy-paste typo was caught and fixed immediately while updating the
sibling shims (one-hundred-first addendum). A seventeenth module
(`models_dual_head.py`, 16 consumers) followed the same
new-dedicated-file pattern — another real editing slip (a no-op
old_str/new_str pair) was caught by re-reading the file rather than
trusting the tool's success response (one-hundred-second addendum). An
eighteenth module (`orchestrator.py`) followed — the EXACT
`run_intelligent()`/`run_blind_baseline()` logic this project's
controller comparisons have reused throughout its history, migrated
cleanly; a second sibling shim under a different namespace
(`quantum_twin.simulation.orchestrator`) was found proactively and
updated too (one-hundred-third addendum). A nineteenth module
(`repeater.py`, 26 consumers — the largest in this entire series) then
created a genuinely new structural situation: a BIDIRECTIONAL
cross-subpackage dependency (`quantum_twin.control.admission` now
needs `quantum_twin.simulation.network`, while
`quantum_twin.simulation.orchestrator` already needed
`quantum_twin.control.admission`) — verified to work cleanly in both
directions, relying entirely on the lazy-loading fixes to both
subpackages' `__init__.py` files (one-hundred-fourth addendum).
Nineteen modules migrated so far, out of ~10 remaining shim files —
the three largest remaining candidates (`physics_config.py`: 69
consumers, `dataset_v3.py`: 50, `models.py`: 44) remain deliberately
unmigrated, each used so pervasively that migrating them would touch
dozens of files across the entire codebase — a fundamentally different
scale of undertaking than anything completed in this series so far. A
twentieth module — `models.py` itself, the largest of the three,
44 consumers — was then migrated cleanly, surfacing a genuinely
interesting historical finding along the way: a comment in
`baselines.py` warning of a circular-import risk that, verified
directly, turned out to be a stale artifact (`models.py`'s own imports
are limited to `torch`/`torch.nn`, with zero project-internal
dependencies) rather than a live risk — documented rather than
silently resolved either way (one-hundred-fifth addendum). A twenty
-first module — `dataset_v3.py`, 50 consumers, the second-largest in
this series — followed, reproducing this project's exact documented
golden dataset hash via both import paths; running the full test suite
surfaced one real failure that turned out to require updating the TEST
itself, not the code — a genuine, correct module-level dependency
between two related submodules that a stricter "zero eager loading"
check had not anticipated (one-hundred-sixth addendum). The twenty
-second and FINAL module — `physics_config.py` itself, 69 consumers,
the single largest in the entire project, with the widest sibling
-shim footprint of the whole series (eight shims across four
subpackages) — was then migrated cleanly on the first attempt: the
ultimate, cumulative validation of every structural fix this series
built, since nearly every other migrated module transitively depends
on this one. All twenty-one prior migrations were re-verified to still
work afterward (one-hundred-seventh addendum). **Twenty-two modules
migrated in total**, closing out this project's incremental TCC item 6
migration series — every `quantum_twin/` subpackage `__init__.py` now
uses lazy loading, every migrated file's content lives in exactly one
real location with the root file as a thin, backward-compatible
re-export, and zero consumers anywhere in this project needed to
change a single import line. ~6 small-consumer-count shim files remain
unmigrated. **The `src/quantum_twin/` layout itself was then
implemented** (one-hundred-eighth addendum): a `pyproject.toml` plus
`pip install -e .` (an editable install, the standard professional
mechanism for exactly this) made `import quantum_twin` resolve
correctly regardless of physical location — verified directly from
outside the project directory entirely, not just assumed — with ZERO
consumer files modified (not one of the 64 `run_*.py` scripts, ~68
test files, or 22 migrated shims needed a single line changed); the
full 620-test suite passed unchanged after the move. Moving the 64
`run_*.py` scripts into a dedicated `experiments/`/`scripts/`
directory (the remaining half of the TCC item's fuller request) was
investigated but not attempted in the same pass: 26 test files import
these scripts directly, and the scripts themselves depend on 43 other
root-level files for their own imports — a genuinely different, more
consumer-dense kind of change than the clean `src/` package move,
requiring its own careful path-resolution design, stated honestly as
remaining work rather than rushed through without matching care. **That
remaining half was completed next** (one-hundred-ninth addendum): all
64 scripts moved into `experiments/`, each given a small,
mechanically-generated `sys.path` bootstrap (not hand-edited
individually) so their own imports of the 43 root-level files continue
resolving; `tests/conftest.py` gained one new line adding
`experiments/` to the test-collection path, so all 26 dependent test
files kept working with zero content changes. Verifying the CI
workflow for this move surfaced something more serious: the PRIOR
addendum's own `src/quantum_twin/` move had already silently broken
CI (no job installed the package via `pip install -e .`, so every
`import quantum_twin` would fail on a fresh checkout) — caught by
direct reproduction (`pip uninstall` then `import quantum_twin`) before
it could ship, not assumed safe. Fixed in the same pass, alongside
updating the CI's one direct script import and the README's two
quick-start commands. The full 620-test suite passed unchanged
throughout. **This closes the TCC item 6 "reestruturação completa"
request** — `src/quantum_twin/` (the real package), `experiments/` (64
scripts), `tests/`, `docs/`, and now `configs/` are all properly
separated (one-hundred-tenth addendum: `config.yaml` moved into
`configs/`, with all 53 scripts' own default arguments updated
programmatically, plus a formal audit resolving a real, previously
-unaudited TCC item 6 rule violation — `paired_analysis`'s real
implementation had been living inside a `run_*.py`-named file, depended
on directly by a genuine production module inside `quantum_twin` itself;
migrated into the package, closing the gap). **Total project test suite: 624 tests, all passing.**

A user question ("qual o motivo de ainda ter tanto arquivo .py na raiz
do repositorio?") prompted a formal audit distinguishing the 22
deliberate backward-compatibility shims from 21 root files containing
REAL content that never had a corresponding `quantum_twin/` location
to invert in the first place — this second group was never in scope
for the original migration series, which was specifically about
inverting EXISTING shims. A second migration wave began
(one-hundred-eleventh addendum), migrating four of these 21 files
using the same discipline but creating NEW package locations:
`temporal_leakage_audit.py`, `telemetry_interface.py` (which surfaced
a real, pre-existing naming collision — two genuinely different
`TelemetrySource` classes already coexisting in this project —
resolved without silently overwriting the existing package-level
mapping), `risk_aware_controller.py` (12 consumers, the largest in
this wave), and `policy_engine.py` (which depends on
`risk_aware_controller.py`, migrated in the same pass, verifying a
within-addendum dependency chain). A real, independently-found gap —
`c_nisq.py`'s entities had never been added to the evaluation
subpackage's lazy mapping since the eighty-first addendum — was fixed
along the way. **Total project test suite: 634 tests, all passing.**

Seven more Group 2 modules followed (one-hundred-twelfth addendum):
`validation_taxonomy.py`, `equivalence_testing.py`,
`device_management.py`, `master_experiment_db.py`,
`temporal_conformal.py`, `quantum_runtime_profiler.py` (whose migrated
profiler's output initially appeared to mismatch a documented golden
value — investigated directly rather than assumed broken, correctly
identifying it as the density-matrix-simulation result rather than the
closed-form analytical one, a distinct but closely related
computation with its own separately-documented golden value), and
`controller_robustness.py` (depending on `RiskAwareController`,
verifying a dependency chain spanning two consecutive addenda).
**Total project test suite: 646 tests, all passing.**

Five more Group 2 modules followed (one-hundred-thirteenth addendum):
`models_architectures.py`, `uncertainty_methods.py`,
`multiple_comparisons.py`, `seed_registry.py`, and
`model_selection_protocol.py` — all confirmed circular-dependency-free
during audit, migrated cleanly with functional verification for each
(a real `ModelSelectionProtocol` correctly enforcing its
freeze-before-test-access rule; a real `holm_bonferroni()` call
producing correctly monotonic adjusted p-values, among others).
**Total project test suite: 654 tests, all passing.**

The final five Group 2 modules followed (one-hundred-fourteenth
addendum), closing out this second migration wave entirely:
`causal_intervention.py` (a real gap — a private helper omitted from
the root re-export — caught immediately when its test failed, fixed in
the same step), `repeater_chain.py`, `closed_loop_multihop_environment.py`,
`causal_chain.py` (the OTHER side of the ninety-third addendum's
reverse-dependency cycle discovery — verified to depend on six
already-migrated modules with zero remaining circular-import risk, and
migrated successfully on the first attempt), and `baselines.py` (whose
historical "avoid circular import" comment, already verified stale in
the one-hundred-fifth addendum, was resolved consistently rather than
re-investigated from scratch). **All twenty-one Group 2 modules are
now migrated.** Combined with the twenty-two modules from the original
migration series, every root-level file identified by either audit as
containing real content now has its implementation inside
`src/quantum_twin/`, with the root file remaining as a thin,
backward-compatible re-export. **Total project test suite: 662 tests, all passing.**

Following an explicit request for a genuinely professional repository
layout, all 43 root-level shims were then eliminated entirely
(one-hundred-fifteenth addendum): a complete name → real-path mapping
was built via Python's `ast` module, applied mechanically to rewrite
374 import statements across 107 consumer files, then the shims were
deleted. Two test files that specifically verified shim-vs-package
identity (137 tests total) were replaced with a curated 21-test
successor preserving only genuinely still-relevant coverage — package
lazy-loading guarantees, real technical findings, and golden-value
reproduction — with the full historical narrative remaining intact in
this history document rather than duplicated in test form. Deleting
the shims immediately surfaced four real residual dependencies the
shims had been silently masking (`quantum_twin/quantum/__init__.py`'s
own lazy mapping, `quantum_twin/quantum/swapping.py`'s own import, and
two imports inside `legacy/dataset.py`) — found via a systematic `ast`
-based sweep of the entire package tree, not just the two that
surfaced reactively, and all fixed. **The project root now contains
zero `.py` files** — every line of production code lives in exactly
one place, `src/quantum_twin/`. **Total project test suite: 545 tests,
all passing** (662 minus ~117 now-obsolete shim-coexistence tests, a
net reduction reflecting removed obsolete content, not lost coverage).

## 6. ML models

- **EdgeLSTM** (point estimate), **EdgeGRU**, **EdgeTCN** — compared
  head-to-head on real inference latency (batch=1, CPU, forward-only
  timing): counter-intuitively, `EdgeGRU` has *fewer* parameters than
  `EdgeLSTM` but runs **~3.5x slower** — parameter count does not
  predict latency; only measurement does. The same holds for memory:
  `FlattenMLP` has by far the MOST parameters (11361, ~5x any other
  architecture) but the LEAST activation memory (128 bytes, ~10x
  smaller than the recurrent/convolutional models' 1280 bytes) — the
  recurrent architectures must hold hidden states across the full
  window (20 timesteps), while FlattenMLP's largest activation is a
  single hidden-layer vector, independent of window size. A real
  10-seed accuracy campaign (mean MAE, Holm-Bonferroni/Benjamini
  -Hochberg corrected) confirms EdgeLSTM's real advantage over EdgeGRU/
  EdgeTCN survives multiple-comparisons correction — and directly
  strengthens an earlier hypothesis with statistical evidence:
  EdgeTCN's `seed=2024` result is a genuine, confirmed outlier (2.82
  std devs from its other 9 seeds' mean; excluding it collapses
  EdgeTCN's std nearly 7x), consistent with the forty-third addendum's
  speculation that EdgeTCN's poor showing is a training
  -hyperparameter artifact rather than a fundamental architectural limitation.
- **DualHead** (`P(available|X) x E[F|available,X]`) — the single
  biggest architectural fix in this project. A single point-estimate
  head, trained on the blended target (mixing near-irreducible
  photon-loss zeros with genuinely learnable conditional fidelity),
  plateaus at a hard MAE ceiling *regardless of which features it
  receives* — confirmed independently in three different experiments
  (controller comparison, WDM-vs-privileged ablation, prediction-horizon
  study). Splitting availability from conditional fidelity breaks that
  ceiling every time it was tested.

## 7. Uncertainty

- **Probabilistic ensemble** (deep ensemble + bootstrap + temperature
  calibration) — raw ensemble disagreement is *not* calibrated
  uncertainty (1-sigma coverage measured at 4%, not the ~68% a correct
  Gaussian should give); temperature scaling fixes the calibration
  exactly, but reveals the point-estimate model's true uncertainty is
  too wide for confident per-pair decisions — an honest, load-bearing
  finding, not swept under the rug.
- **Uncertainty method comparison** (Deep Ensemble vs. MC Dropout vs.
  Quantile Regression vs. Conformal Prediction) — all four have similar
  MAE (0.254-0.303), but coverage reveals dramatic differences invisible
  to accuracy alone: Conformal Prediction achieves near-exact 90% target
  coverage (89.07%, matching its theoretical guarantee), Deep Ensemble
  is reasonably calibrated (85.80%), while MC Dropout catastrophically
  under-covers (0.38% — intervals far too narrow) and Quantile
  Regression substantially under-covers (59.67%) on this real dataset.
- **Conformal Prediction's classical coverage guarantee does not hold
  perfectly under this project's temporally-correlated data** —
  Standard Conformal's windowed coverage drifts across the test period
  (83.0%-88.7%, a 5.66pp range around the 90% target); Adaptive Conformal
  (online self-correcting quantile) shows a narrower, more accurate range
  (86.2%-89.9%). A real sign-error bug in the adaptive method's update
  rule was caught by dedicated regression tests before any result was
  trusted — the buggy version had reported an implausible 97% coverage.
  The drift traces to a specific, verified mechanism (not just abstract
  non-exchangeability): miscoverage concentrates on `F_t=0`
  (channel-unavailable) rounds, whose frequency genuinely varies across
  the test period (34%-45%) — tying back to the project's central
  single-head "blended target" theme.

## 8. Predictive control

Five controllers compared on equal footing throughout: **Blind**
(always attempt), **Reactive** (threshold on current F(t)),
**Predictive** (single-head EdgeLSTM), **Oracle** (upper bound),
**DualHead** (the strongest predictive controller found), plus a
**Three-state** (HALT/WAIT/PURIFY, calibrated-uncertainty-aware) and a
**Risk-aware** controller (`a* = argmin E[C_QPU + C_latency + C_energy +
C_fidelity + C_failure]`) built on real energy and purification-success
cost models. A `PolicyEngine` formalizes this as the mathematically
equivalent `a* = argmax E[U(a|s)]` over an explicit state (telemetry,
predicted fidelity, uncertainty, memory state, repeater state) and
action space — adding **SWAP** as a genuine fourth action beyond
HALT/WAIT/PURIFY, connected to real two-hop swap physics: verified to
win with positive utility when both pairs are genuinely good, and to
correctly vanish from the action space entirely when no partner pair exists.

- **The risk-aware controller's robustness is dramatically asymmetric**
  — extremely stable against perturbations pushing further toward
  purification (already saturated there under honestly-calibrated
  sigma, echoing the risk-aware controller's own documented always
  -PURIFY-collapse), but catastrophically unstable against perturbations
  pushing the other way: a negative bias or OOD shift of moderate
  magnitude collapses `decision_robustness` to exactly 0.0 and flips the
  controller to missing ~50% of genuinely good pairs. Even tiny
  prediction noise produces a 51% missed-opportunity rate under raw
  (uncalibrated) sigma — the controller sits at a fragile decision
  boundary, not a robust one.
- **Only 2 of the risk-aware controller's 5 named cost weights actually
  matter** (10-seed sweep, 0.1x-10x range): `C_QPU` and `C_fidelity` act
  as opposing sharp thresholds that can flip the controller entirely
  between PURIFY and WAIT; `C_latency`, `C_energy`, and `C_failure` show
  essentially zero effect across the full range tested — their absolute
  magnitudes are too small relative to the QPU/fidelity terms to matter
  in this cost model. The precise mechanism: measuring each cost
  sub-term's real distribution across 492 data points shows `c_qpu_J`/
  `c_inference_J`/`c_latency_wait_J`/`c_energy_memory_wait_J` are
  LITERALLY constant (zero variance — they depend only on fixed
  architectural constants, never on the model's own prediction), so
  their weight can only shift the global level of one action relative
  to another, never discriminate BETWEEN pairs; only the `p_good`
  -derived terms genuinely vary per-sample, and are the only thing
  letting this controller behave adaptively at all.
- **Energy is decomposed into six genuinely separate line items** —
  `E_QPU`, `E_inference`, `E_memory`, `E_communication`, `E_optical`,
  and `E_control` (the admission-decision logic itself, distinct from
  the model's forward pass, added to connect the real measured
  decision-stage latency of 3.863μs from the E2E latency benchmark —
  see [`docs/benchmarks.md`](docs/benchmarks.md)) — never collapsed
  into one number, so a reader can see exactly which cost dominates in
  a given regime.
- **No single number crowns a "best" controller** — a formal multi
  -metric scorecard (fidelity/yield, QPU cost, false purification,
  missed opportunity, latency, energy, all reported separately) shows
  genuine trade-offs: DualHead has the best yield among real controllers
  (45.09%) but also the highest error counts and energy/latency among
  them; Reactive purifies far less than Blind at similar yield, at the
  cost of real missed opportunities. `Predictive`'s row came out
  numerically *identical* to `Blind`'s in this run — an independent
  reconfirmation, via an entirely different code path, of this project's
  long-documented single-head-model collapse failure mode.
- **A formal C_NISQ metric (quantum resources consumed per useful pair)
  reveals a genuinely surprising, non-obvious ranking**: DualHead wins
  clearly on operations-based efficiency (2.22 vs. ~3.2 purification
  attempts per useful pair among real controllers) but is *not*
  automatically best on energy-based efficiency, where Blind/RiskAware/
  Predictive rank marginally ahead — traced to a real, previously
  -implicit assumption (every controller, including Blind, is charged a
  uniform per-round inference cost, even though Blind by definition
  needs no model at all). Exactly the kind of result that confirms a
  metric wasn't gerrymandered to favor any one controller.
- **Energy accounting is honest, not force-fit**: under this project's
  documented default estimates, predictive control's classical
  inference cost is *not quite* energy-justified even at DualHead's
  real ~68-85% halt rate — though the gap narrows from 250x to 6-8x as
  halt rate increases, a genuine, monotonic, sensitivity-analyzed
  relationship, not a single cherry-picked number. A full break-even
  MAP (not just one point) confirms this directly: the required
  QPU-energy threshold moves from ~53x the actual default at 10% halt
  down to ~6x at 85-90% halt — cross-checked against the original
  finding with a dedicated regression test, not just re-asserted.

## 9. Multi-hop

- **Closed-loop environment** — a genuinely incremental, stateful
  simulator (`reset()` / `observe()` / `step(action)`), not dataset
  replay; extended to a real `ClosedLoopMultiHopEnvironment` for N-hop
  networks. Naive sequential swapping collapses to 0% success beyond 1
  hop (Werner-state fidelity degrades geometrically) — the same finding
  this project's gated, retry-capable multi-hop chain (`causal_chain.py`)
  was built to fix, now demonstrated concretely from a different angle.
  The closed-loop multi-hop environment's 0% multi-hop success rate is a
  property of its simple sequential-swap design (no retry/gating), not a
  claim that multi-hop repeaters are infeasible.
- **Extended to 1-5 hops with false-purification/missed-opportunity
  tracking**: a non-predictive "reactive risk-aware" variant (current
  F_t as mu, fixed sigma — no trained forecaster in this raw-physics
  environment) behaves nearly identically to Blind (215 vs. 219 total
  false purifications across all 5 hop counts) — the same `p_good`
  -saturation dynamic documented for the single-link risk-aware
  controller reproducing itself here, a genuine limitation of this
  specific non-predictive adapter, not evidence risk-aware control
  never helps. Reactive is structurally false-purification-proof by
  construction (0 across every hop count, verified on a real
  environment run, not just argued from its rule) — its threshold rule
  makes purifying an already-bad pair impossible by definition.
- **`QuantumRuntimeProfiler` breaks the quantum dataplane into 6 real
  sub-stages** (setup, circuit build, simulation, measurement, state
  conversion, control update), separating cold-start from warm-runtime
  P50/P95/P99. `state_conversion` (Qiskit's `partial_trace()` +
  `state_fidelity()`) dominates warm-runtime cost (~72% of the total)
  — *not* the unitary simulation itself, which a naive intuition might
  expect to be the expensive step; a real 164x cold-start penalty for
  that same stage means the first purification after a cold start costs
  dramatically more than every subsequent one.

## 10. Experimental methodology

- **Enforced train/validation/calibration/test protocol**
  (`model_selection_protocol.py`) — "don't tune on the test set" is a
  runtime-ENFORCED rule, not just a documented convention:
  `get_test_data()` raises `ProtocolViolationError` if called before
  `freeze()`. Demonstrated end to end: an admission threshold selected
  on VALIDATION only (MAE=0.01730), frozen, then evaluated on TEST
  exactly once (MAE=0.01615) — close but not suspiciously identical,
  the healthy signature of no leakage.
- **Automated temporal leakage audit** (`temporal_leakage_audit.py`) —
  checks for future leakage, overlapping-target leakage, normalization
  leakage, and split leakage, applied to the REAL production pipeline.
  Several tests deliberately introduce a broken/leaky variant to verify
  the checks have genuine detection power, not just always passing. A
  real false positive was found and fixed during development: an
  `F_t=0.0` value collision at the split boundary, expected given
  `F_t=0.0`'s ~36% base rate in this dataset, not an actual bug. Extended
  to the four-way train/validation/calibration/test split — a real
  tautology bug was found and fixed while building THIS check itself
  (an early version checked only post-`reset_index` block lengths, which
  could never fail regardless of whether the source data was genuinely
  ordered; fixed to check actual value relationships, verified to
  correctly catch a deliberately shuffled source DataFrame).
- **Cost weights and Conformal Prediction calibration are also blocked
  from touching TEST data**, demonstrated concretely: attempting to
  re-tune `RiskAwareController`'s cost weights or Conformal Prediction's
  `alpha` after `freeze()` raises the same `AssertionError` that blocks
  threshold retuning, and a real `ConformalPredictor.calibrate()` call
  is shown using only the CALIBRATION split, with `get_test_data()`
  verified to still be locked at that point.
- **Domain shift / OOD generalization is tested, not assumed** — this
  project has **not established clean physical generalization**.
  Zero-shot domain-shift testing (train in-distribution, evaluate
  out-of-distribution with no retraining) shows the model's behavior
  under distribution shift is complex and regime-specific: excluding
  privileged T1/T2 features makes generalization WORSE on T1/T2-shifted
  regimes (Delta MAE 0.231 vs. 0.180 with T1/T2 included) but BETTER on
  a distance-shifted regime (Delta MAE 0.042 vs. 0.138). A methodological
  confound (MinMaxScaler producing out-of-range inputs under T1/T2 shift)
  was found and explicitly disentangled before drawing any conclusion.
- **Domain shift was also tested for the underlying Ornstein-Uhlenbeck
  process's own parameters** — doubling drift amplitude, doubling
  correlation time, and quadrupling the sampling interval, each in
  isolation. All three degrade zero-shot MAE, with an interpretable,
  ordered ranking: drift amplitude matters most (+7.8% relative MAE),
  correlation time least (+2.8%), sampling interval in between (+5.8%).
  A real methodological bug (re-fitting the normalization scaler on OOD
  data, which would have silently defeated the zero-shot evaluation) was
  caught by comparing against this project's own established
  domain-shift methodology before running the experiment, not after.
- **Reverse-direction generalization asymmetry is real — but a specific
  single-seed claim about it was retracted after 10-seed validation**:
  an initial single-seed run suggested training on the higher-drift
  -amplitude regime and testing on the default regime *beats* the
  default regime's own diagonal — that specific claim did **not** hold
  up (95% CI [-0.019, +0.014] crosses zero, p=0.716) and is retracted
  explicitly. What DOES survive at 10 seeds: genuine, statistically
  significant directional asymmetry exists for both the drift-amplitude
  shift (p=0.003, Cohen's d=1.29) and the correlation-time shift
  (p=0.031, d=0.81) — domain generalization performance really does
  depend on which direction you train/test in, though not in the
  specific direction or relative magnitude the single-seed run implied.

## 11. Statistical validation

- **DualHead beats every other controller, with statistical rigor now
  matching a 10-seed campaign**: mean yield 50.47% (95% CI [46.50,
  54.45]) vs. Blind's 42.65%, Reactive's 43.06%, and single-head
  Predictive's 43.02%. DualHead wins in **10 out of 10 seeds** against
  every other real controller — both paired t-test and Wilcoxon
  signed-rank test agree (all p < 0.001), every 95% CI for the mean
  difference excludes zero, and Cohen's d exceeds 1.7 (conventionally
  "huge") for all three pairwise comparisons. **This finding survives
  multiple-comparisons correction** — verified with both Holm-Bonferroni
  (family-wise error rate) and Benjamini-Hochberg (false discovery rate),
  each cross-checked against `statsmodels`' reference implementation
  before use: all three adjusted p-values remain < 0.001, confirming the
  original significance was not an artifact of running 3 related tests
  without correction.
- **RiskAwareController's real 10-seed yield campaign confirms — for the
  fourth independent time, via a genuinely rigorous multi-seed
  statistical comparison — that it collapses to Blind-equivalent
  behavior** under honestly-calibrated uncertainty (mean=42.65%, matching
  Blind's own 42.65% almost to the decimal; loses to DualHead in 10/10
  seeds, p=0.00013). This result was NOT the first one computed: an
  initial draft found a misleadingly favorable "+16.18pp beats DualHead"
  result that was investigated (precisely *because* it contradicted three
  prior addenda's findings) and traced to three real implementation bugs
  — a wrong yield denominator, a simplified "useful" check bypassing real
  purification simulation, and pre-filtering out the ~36% of
  guaranteed-failure unavailable rounds before computing yield. The
  corrected, honest, *less* favorable-looking result is the valid one.
- **WDM-only telemetry significantly outperforms privileged-only
  (T1+T2) access** for conditional fidelity prediction: paired t-test
  across 10 independent seeds, **p=0.0083**, Cohen's d=1.07 (large
  effect) — and is formally **statistically EQUIVALENT** to full-oracle
  access (TOST equivalence test, p=0.0017 < 0.05, within a pre-specified
  ±0.005 MAE margin — a genuine equivalence claim, not merely the
  absence of significance in the standard two-sided test, which alone
  gave only "indistinguishable," p=0.59). Combining WDM+privileged beats
  either alone, suggesting the two carry complementary, not redundant, information.

## 12. Results

The findings above (Sections 3-11) ARE this project's results — this
section exists to state, in one place, what kind of claim each is.
Every headline finding traces to a specific script and a specific run
(see [`docs/history.md`](docs/history.md) for the full, unabridged
account); [`outputs/master_report/`](outputs/master_report) (built by
`run_master_report.py`) consolidates the underlying CSVs, figures, and a
full reproducibility manifest into one place, so the main conclusions
can be reconstructed without re-running dozens of scripts by hand.
`outputs/experiments/master_results.csv` (`master_experiment_db.py`)
records every headline result as one row with a consistent schema —
`experiment_id`, `seed`, `config_hash`, `dataset_hash`, `model`,
`controller`, `MAE`/`RMSE`/`R2`, `coverage`/`interval_width`,
`fidelity`, `useful_pairs`, `QPU_operations`, `latency`/`memory`/`energy`
— populated from real consolidated output files, never typed in by hand.

`run_master_experiment.py` consolidates the real, already-verified
10-seed results into the first table in this project showing all six
controllers side by side:

```
Controller    N    Mean    Std  Median  CI95_low  CI95_high    Min     Max
     Blind   10  42.650  5.876  43.090    38.446     46.854  31.03   49.620
  Reactive   10  43.061  5.773  43.660    38.931     47.191  31.62   50.190
Predictive   10  43.019  5.890  43.435    38.805     47.233  31.19   50.870
  DualHead   10  50.472  5.558  50.270    46.496     54.448  42.13   61.330
    Oracle   10 100.000  0.000 100.000   100.000    100.000 100.00  100.000
 RiskAware   10  42.651  5.877  43.090    38.447     46.855  31.03   49.623
```

Every section (Prediction/Uncertainty/Quantum/Control/Performance/
Energy/Statistics) states its own coverage explicitly — this is a
consolidation of real, independently-verified campaigns, not one fresh
mega-run, and it says so plainly rather than implying uniform coverage
that doesn't exist.

## 13. Limitations (stated explicitly, not hidden)

- **This project has not established clean physical generalization** —
  see Section 10.
- Most headline comparisons use 1 seed by default; the WDM-vs-privileged
  and DualHead-vs-others findings above are the exceptions, validated
  across 10 seeds specifically because they were flagged as needing it.
- Every energy and risk-cost constant is an explicitly-labeled
  order-of-magnitude *estimate*, not a hardware measurement — see
  `energy_model.py` and `risk_aware_controller.py`'s own docstrings for
  the full disclosure, including the significant omission of cryogenic
  cooling overhead for superconducting-style QPU cost estimates.
- `quantum_twin/` remains a re-export layer, not a physical code
  migration (see Section 5).
- See [`docs/limitations.md`](docs/limitations.md) and
  [`docs/validation_levels.md`](docs/validation_levels.md) for the
  complete list, including this project's own formal audit of its
  documentation for unqualified claims (`real-time`, `hardware-ready`,
  etc.) — one real violation was found and fixed in this very README.

## 14. Reproducibility

- **`reproducibility.py`**: full experiment manifests
  (`config.yaml`, `environment.json`, `git_commit.txt`,
  `dataset_hash.txt` with a real verifiable SHA-256, `random_seeds.json`,
  `hardware.json`, `requirements.lock`, `command.txt`, `stdout.log`,
  `plots/`, `tables/`).
- **`tests/test_physics_regression.py`**: golden-value regression tests
  (exact numeric snapshots, explicit absolute/relative tolerances) for
  channel, memory, purification, swapping, and multi-hop physics —
  designed to catch silent drift from future refactoring.
- **CI**: `.github/workflows/ci.yml` — lint -> typecheck -> unit tests ->
  {physics regression, integration tests, statistical tests in parallel}
  -> small benchmark. Run locally: `pytest -m unit`, `pytest -m physics`,
  `pytest -m integration`, `pytest -m statistical`, `pytest -m benchmark`,
  `pytest -m slow`, `pytest -m experimental`.

```bash
pip install -r requirements.txt
pip install -e .          # editable install of the quantum_twin package (src/ layout, one-hundred-eighth addendum)
pytest                    # full suite, 545 tests
pytest -m unit -q         # fast subset only
python experiments/run_closed_loop_demo.py --config configs/config.yaml
python experiments/run_master_report.py --config configs/config.yaml   # consolidates outputs/*.csv into outputs/master_report/
```

## 15. Future experimental validation

Every result in this project sits at **L1-stochastic** realism,
validated only by simulation, analytical formula, Qiskit Aer, or
synthetic telemetry — see [`docs/validation_levels.md`](docs/validation_levels.md)
for the full `RealismLevel`/`ValidationLevel` taxonomy
(`validation_taxonomy.py`). Reaching L2 (richer physical models),
L3 (hardware-in-the-loop, a real optical/quantum component feeding live
data into the simulation), or L4 (a genuine physical quantum-repeater
experiment) is explicitly **not attempted** in this project. The
telemetry interface (Section 4) is deliberately model-agnostic
(`SyntheticWDMSource`, `CSVTelemetrySource`, `ParquetTelemetrySource`,
`LiveWDMSource` all share one contract) specifically so a future
real-hardware integration would not require changing any downstream
model or controller code — but no such integration exists yet, and
none of this project's findings should be read as validated beyond
L1-stochastic simulation until one does.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).

## Topics

`quantum-computing` `quantum-networks` `quantum-repeater` `digital-twin`
`edge-ai` `machine-learning` `qiskit` `quantum-memory` `wdm`
`predictive-control` `uncertainty-quantification` `causal-inference`

---

**For the complete, unabridged development history** — every one of the
115 addenda, every bug found and fixed with its full investigation, every
honestly-reported negative result — see [`docs/history.md`](docs/history.md).
