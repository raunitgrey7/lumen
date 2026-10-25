"""lumen: visual inspection for manufacturing.

The package is split by responsibility so that the serving path never needs
PyTorch: ``lumen.data`` renders surfaces and defects with exact masks,
``lumen.features`` and ``lumen.models`` hold the three detectors,
``lumen.eval`` the metrics, ``lumen.bench`` the reproducible benchmark and
``lumen.api`` the inspection service, which runs on onnxruntime and numpy.
"""

SURFACES: tuple[str, ...] = ("metal", "fabric", "wood", "pcb")
DEFECTS: tuple[str, ...] = ("scratch", "dent", "stain", "crack", "missing_component")

__all__ = ["DEFECTS", "SURFACES"]
