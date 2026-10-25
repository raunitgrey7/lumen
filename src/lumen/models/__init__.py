"""The three detectors, their calibration and the runtime used for serving.

Modules that need PyTorch (``backbone``, ``patchcore``, ``cnn``, ``export``)
are imported only by training and benchmarking code; ``classical``,
``heatmap``, ``router``, ``calibration`` and ``runtime`` depend on numpy and
onnxruntime alone so the service image can leave PyTorch out.
"""
