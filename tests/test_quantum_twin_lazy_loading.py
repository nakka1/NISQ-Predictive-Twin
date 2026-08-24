"""
tests/test_quantum_twin_lazy_loading.py

Unit tests for quantum_twin/__init__.py's lazy subpackage loading
(TCC item 6, eighty-fifth addendum), and a direct regression guard that
the exact circular-import bug the sixty-third addendum found and
reverted stays fixed.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib


def test_quantum_twin_import_does_not_eagerly_load_all_subpackages():
    """Regression guard for the eighty-fifth addendum's central fix:
    importing bare `quantum_twin` must NOT immediately import every
    subpackage into sys.modules -- verified by checking sys.modules
    directly right after a fresh import, in a subprocess to guarantee a
    clean module cache (this project's own test suite may have already
    imported quantum_twin.* elsewhere, which would make an in-process
    check unreliable)."""
    import subprocess
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; import quantum_twin; "
         "loaded = [m for m in ['quantum_twin.core', 'quantum_twin.optical', 'quantum_twin.quantum', "
         "'quantum_twin.ml', 'quantum_twin.control', 'quantum_twin.simulation', 'quantum_twin.evaluation'] "
         "if m in sys.modules]; print(len(loaded))"],
        capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        timeout=30,
    )
    n_eagerly_loaded = int(result.stdout.strip())
    assert n_eagerly_loaded == 0, (
        f"Expected zero subpackages eagerly loaded by bare 'import quantum_twin', got {n_eagerly_loaded}"
    )


def test_quantum_twin_subpackage_accessible_via_attribute():
    import quantum_twin
    assert quantum_twin.quantum is not None
    assert quantum_twin.evaluation is not None


def test_quantum_twin_dir_lists_all_subpackages():
    import quantum_twin
    listed = dir(quantum_twin)
    for name in ["core", "optical", "quantum", "ml", "control", "simulation", "evaluation"]:
        assert name in listed


def test_quantum_twin_unknown_attribute_raises_attribute_error():
    import quantum_twin
    try:
        quantum_twin.this_does_not_exist
        assert False, "Expected AttributeError"
    except AttributeError:
        pass


def test_quantum_memory_migration_succeeds_via_both_import_paths():
    """Direct regression guard for the exact circular-import bug the
    sixty-third addendum found and reverted: importing QuantumMemory via
    the ROOT path (which now re-exports FROM quantum_twin.quantum.memory,
    the reversed direction that previously triggered the cycle) must
    succeed, and both import paths must resolve to the IDENTICAL class."""
    from quantum_memory import QuantumMemory as QM_root
    from quantum_twin.quantum.memory import QuantumMemory as QM_package
    assert QM_root is QM_package


def test_environment_py_the_original_cycle_trigger_still_imports_cleanly():
    """The exact consumer (environment.py) whose import chain caused the
    sixty-third addendum's circular-import failure must still import
    without error now that the lazy-loading fix is in place."""
    import environment
    assert environment is not None
