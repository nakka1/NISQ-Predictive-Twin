"""quantum_twin.evaluation -- prediction, quantum, energy, and statistical evaluation utilities.

LAZY LOADING (ninety-second addendum, TCC item 6): applies the same
PEP 562 fix the eighty-fifth/ninety-first addenda applied to
quantum_twin/__init__.py and quantum_twin/simulation/__init__.py,
proactively to THIS subpackage -- per the ninety-first addendum's own
"Honest limitations" note, which identified this exact file as still
carrying the same latent eager-import pattern (verified there by direct
inspection: 4 eager import lines) before any migration forced
the issue reactively.
"""

import importlib

_NAME_TO_SUBMODULE = {
    "compute_confusion_matrix": "quantum_twin.evaluation.prediction",
    "compute_extended_metrics": "quantum_twin.evaluation.prediction",
    "summarize_tradeoff": "quantum_twin.evaluation.prediction",
    "compare_analytical_vs_density_matrix": "quantum_twin.evaluation.quantum",
    "EnergyConfig": "quantum_twin.evaluation.energy",
    "estimate_energy_breakdown": "quantum_twin.evaluation.energy",
    "summarize_run_energy": "quantum_twin.evaluation.energy",
    "paired_analysis": "quantum_twin.evaluation.statistics",
    "save_experiment_manifest": "quantum_twin.evaluation.statistics",
    "compute_dataset_hash": "quantum_twin.evaluation.statistics",
    "verify_dataset_hash": "quantum_twin.evaluation.statistics",
    # --- one-hundred-eleventh addendum (TCC item 6, second migration wave):
    # two real gaps found and fixed while extending this mapping --
    # CNisqResult/compute_c_nisq (eighty-first addendum's c_nisq.py) had
    # NEVER been added here at all, meaning quantum_twin.evaluation.compute_c_nisq
    # (package-level access) silently never worked, only the submodule
    # -level quantum_twin.evaluation.c_nisq.compute_c_nisq did. Fixed here
    # alongside adding the newly-migrated temporal_leakage module. ---
    "CNisqResult": "quantum_twin.evaluation.c_nisq",
    "compute_c_nisq": "quantum_twin.evaluation.c_nisq",
    "AuditResult": "quantum_twin.evaluation.temporal_leakage",
    "check_scaler_fit_matches_train_only": "quantum_twin.evaluation.temporal_leakage",
    "check_no_test_only_row_in_scaler_fit": "quantum_twin.evaluation.temporal_leakage",
    "check_future_leakage_in_window": "quantum_twin.evaluation.temporal_leakage",
    "check_train_test_target_temporal_ordering": "quantum_twin.evaluation.temporal_leakage",
    "check_four_way_split_temporal_ordering": "quantum_twin.evaluation.temporal_leakage",
    "check_window_construction_arithmetic": "quantum_twin.evaluation.temporal_leakage",
    "check_no_overlapping_target_leakage": "quantum_twin.evaluation.temporal_leakage",
    "run_full_audit": "quantum_twin.evaluation.temporal_leakage",
}


def __getattr__(name):
    """PEP 562: called only when normal attribute lookup fails -- i.e.
    the FIRST time this specific name is accessed. Imports ONLY the one
    submodule that name actually lives in, not the others."""
    if name in _NAME_TO_SUBMODULE:
        module = importlib.import_module(_NAME_TO_SUBMODULE[name])
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'quantum_twin.evaluation' has no attribute '{name}'")


def __dir__():
    return sorted(_NAME_TO_SUBMODULE.keys())


__all__ = list(_NAME_TO_SUBMODULE.keys())
