"""
quantum_memory.py
====================

Thin re-export -- the REAL implementation now lives in
`quantum_twin/quantum/memory.py` (eighty-fifth addendum, TCC item 6),
migrated there successfully after `quantum_twin/__init__.py`'s lazy
subpackage loading fix unblocked the exact migration the sixty-third
addendum had to revert due to a circular-import bug.

Kept here so the three pre-existing consumers that import this module
directly (`environment.py`, `tests/test_swapping_and_memory.py`,
`tests/test_physics_regression.py`) continue to work completely
UNCHANGED -- backward compatibility was the explicit priority.
"""
from quantum_twin.quantum.memory import QuantumMemory, MultiMemoryBank

__all__ = ["QuantumMemory", "MultiMemoryBank"]
