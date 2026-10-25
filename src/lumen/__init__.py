"""lumen: visual inspection for manufacturing.

The package is split by responsibility so that the serving path never needs
PyTorch: ``lumen.data`` renders surfaces and defects with exact masks,
``lumen.features`` and ``lumen.models`` hold the three detectors,
``lumen.eval`` the metrics, ``lumen.bench`` the reproducible benchmark and
``lumen.api`` the inspection service, which runs on onnxruntime and numpy.
"""

import os

# onnxruntime 1.31 sends usage telemetry and flushes it when the interpreter
# exits; once during development that flush busy-waited forever on a stalled
# upload (seen with macOS `sample`), so a finished process never exited.
# Telemetry is switched off before onnxruntime can be imported; setdefault
# leaves an explicit user choice alone.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

SURFACES: tuple[str, ...] = ("metal", "fabric", "wood", "pcb")
DEFECTS: tuple[str, ...] = ("scratch", "dent", "stain", "crack", "missing_component")

__all__ = ["DEFECTS", "SURFACES"]
