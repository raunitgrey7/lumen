# Architecture

lumen has two halves that share one package. The training side (generator,
detectors, benchmark) needs PyTorch. The serving side (bundle loader,
inspector, API, dashboard) runs on numpy, scipy, Pillow and onnxruntime only,
and a test asserts that importing it never imports torch.

```
            training side (uv sync --all-extras)                         serving side (runtime image)
 +------------------------------------------------------+      +-------------------------------------------+
 | lumen.data          seeded surfaces + defects + masks |      | lumen.imaging    validate and decode upload |
 |   textures, pcb  -> radiance                          |      |        |                                  |
 |   defects        -> radiance, exact mask             |      |        v                                  |
 |   camera         -> 8-bit image (pointwise)          |      | lumen.inspection                          |
 |   dataset        -> train / val / test / sup splits  |      |   router (mean chromaticity) -> surface   |
 |        |                                             |      |   detector: ONNX graph or numpy model     |
 |        v                                             |      |   calibration: z-map, thresholds          |
 | lumen.models                                          |      |   verdict, regions                        |
 |   classical   LBP + Gabor + shrunk Gaussian (numpy)   |      |        |                                  |
 |   patchcore   ResNet18 layer1+2, coreset bank (torch) |      |        v                                  |
 |   cnn         per-cell supervised classifier (torch)  |      | lumen.api   FastAPI, metrics, logs, auth  |
 |   calibration border z-score, thresholds (numpy)     |      |   static/   dashboard (vanilla JS)        |
 |   router      nearest centroid on chromaticity       |      +-------------------------------------------+
 |   export      torch -> ONNX (whole scoring graph)    |                       ^
 |        |                                             |                       |
 |        v                                             |     artifacts/models/ |  manifest.json pins the
 | lumen.pipeline  fit, calibrate, write bundle --------+-----------------------+  SHA-256 of every file
 | lumen.bench     evaluate, experiments, report, gate  |
 +------------------------------------------------------+
```

## Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `lumen.data.noise` | Gaussian random fields by spectral synthesis (anisotropic, power law, 1D) | numpy |
| `lumen.data.raster` | Analytic anti-aliased coverage of rectangles, strokes and disks | numpy |
| `lumen.data.textures` | Brushed metal, plain-weave fabric, flat-sawn wood | noise |
| `lumen.data.pcb` | One fixed board design; parts as separate layers for exact removal | raster, noise |
| `lumen.data.defects` | Scratch, dent, stain, crack, missing component; exact masks | raster, pcb |
| `lumen.data.camera` | Illumination, photon-transfer noise, quantisation; test-time shifts | numpy, scipy |
| `lumen.data.dataset` | Seed addressing, split plans, parallel rendering, checksummed cache | all of the above |
| `lumen.features.texture` | LBP (riu2) histograms, Gabor energies, colour statistics per patch | numpy |
| `lumen.models.classical` | Ledoit-Wolf Gaussian over patch descriptors, maps | features |
| `lumen.models.backbone` | ResNet18 trunk, weight download with pinned SHA-256, random-init fallback | torch, torchvision |
| `lumen.models.patchcore` | Reflect-padded embedder, greedy k-centre coreset, chunked nearest neighbour | backbone |
| `lumen.models.cnn` | Small fully convolutional classifier, per-cell training, deterministic | torch |
| `lumen.models.torch_maps` | Upsampling, Gaussian smoothing and max in torch (mirrors `heatmap`) | torch |
| `lumen.models.heatmap` | The same post-processing in numpy (for the classical model) | scipy |
| `lumen.models.calibration` | Border-distance z-scoring, image and pixel thresholds, persistence | numpy |
| `lumen.models.router` | Surface routing and out-of-distribution flag | numpy |
| `lumen.models.export` | TorchScript ONNX export of whole scoring graphs | torch, onnx |
| `lumen.models.runtime` | onnxruntime sessions with fixed threads | onnxruntime |
| `lumen.pipeline` | Fit every detector, calibrate, write the bundle | models, data |
| `lumen.inspection` | Load and verify the bundle, inspect one image, find regions | runtime, models |
| `lumen.imaging` | Hostile-input decoding, overlays, PNG encoding | Pillow |
| `lumen.api` | FastAPI app, schemas, metrics, JSON logs, auth, dashboard | inspection, imaging |
| `lumen.bench` | Evaluation, experiments, report, gate, supervised sweep | pipeline, eval |
| `lumen.eval.metrics` | AUROC, recall at FPR, AUPRO, IoU, bootstrap | numpy, scipy |

## Data flow

1. **Rendering.** `render_sample(surface, defect, key)` seeds a
   `SeedSequence` with the key and spawns three independent streams:
   texture, camera and defect. The texture renderer returns linear radiance;
   the defect renderer edits radiance only inside its own support and
   returns that support as the mask; the camera multiplies by an
   illumination field, adds photon-transfer noise from a fixed noise draw and
   quantises. Every camera step is pointwise, so a defective image and its
   nominal twin (same key, no defect) are identical outside the mask, bit for
   bit. A test checks this for every surface and defect pair and for random
   seeds.
2. **Splits.** `train` and `val` are nominal only, `test` is mixed and `sup`
   is a separate labelled split used only by the supervised CNN. Splits are
   rendered in two processes and cached under `data/cache` with a manifest
   holding the SHA-256 of the file; a tampered cache is regenerated.
3. **Fitting.** The classical model and the PatchCore banks are fitted per
   surface on `train`; the CNN is trained once on `sup` for all surfaces.
4. **Calibration.** For every detector and surface, raw maps of the nominal
   `val` images give a per-border-distance mean and standard deviation, an
   image threshold at 1 percent nominal FPR and a pixel threshold at 0.1
   percent nominal pixel rate. No defect is used.
5. **Bundle.** `write_bundle` exports four PatchCore graphs and one CNN graph
   to ONNX, saves the classical model, calibrations and router as `.npz`,
   and writes `manifest.json` with the SHA-256 of each file.
6. **Serving.** `ModelBundle.load` verifies every checksum and refuses a
   bundle that does not match. `Inspector.inspect` routes the image when no
   surface is given, computes the raw map, z-scores it, takes the maximum as
   the image score, compares it with the threshold and extracts regions as
   connected components above the pixel threshold.

## Why it is built this way

* **Masks are exact by construction, not by annotation.** Analytic coverage
  instead of hard stamps, defect edits confined to their support, and a
  pointwise camera mean that localisation metrics measure the detector, not
  annotation noise.
* **One scoring graph per detector.** The ONNX graph contains the backbone,
  the nearest-neighbour search against the bank (as a matrix product over
  2,048-row chunks), upsampling and smoothing, so the service does no
  numpy post-processing besides calibration, and parity is measured on the
  exact quantities the benchmark reports.
* **Calibration outside the graph.** It is one affine map per pixel shared
  by all three detectors, including the numpy-only classical model, so it
  lives in one numpy implementation.
* **Reflect-padded context in PatchCore.** Without it, border patches see the
  backbone's zero padding and dominate image scores; with it plus border
  calibration, the benchmark measures where nominal maxima fall (see
  `benchmarks/RESULTS.md`).
* **Fixed PCB design.** A line builds one design repeatedly, so a missing part
  is detectable as "this pad pair should carry a part". Registration shift,
  placement error and lot colour are the nominal variation.
* **Routing by chromaticity.** Invariant to exposure and to blur, the shifts
  a line actually sees; texture statistics were not.
* **Determinism.** Seeds address every image; the coreset start and the
  projection are seeded; the CNN trains with deterministic algorithms on a
  fixed thread count and restores the global setting afterwards. Tests
  train the whole bundle twice and require identical scores and maps.
* **Two threads.** Training, scoring and the service default to two intra-op
  threads because other jobs share the machine; latency is reported at that
  setting.

## Service

| Concern | Implementation |
|---|---|
| Validation | Format allow-list (PNG, JPEG, BMP), 16.7 megapixel cap read from the header, size floor, truncated data and decompression bombs rejected with 422, byte cap 8 MB with 413 |
| Concurrency | Async routes; decoding and inspection run in the thread pool |
| Auth | `X-API-Key` on every `/v1` route when `APP_API_KEY` is set, constant-time comparison |
| Observability | JSON log line per request with a request id (caller id accepted only if it matches `[A-Za-z0-9._-]{1,64}`), Prometheus text on `/metrics` |
| Failure mode | Missing or tampered bundle: the service starts, `/health` reports `degraded` with the reason, inspection returns 503 |
| Telemetry | onnxruntime telemetry is disabled before import (`ORT_DISABLE_TELEMETRY=1`) |
