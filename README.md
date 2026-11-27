# lumen

[![ci](https://github.com/raunitgrey7/lumen/actions/workflows/ci.yml/badge.svg)](https://github.com/raunitgrey7/lumen/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Visual inspection for manufacturing: a physically motivated generator of
textured surfaces (brushed metal, woven fabric, wood, populated PCB) with
planted defects and exact pixel masks, three detectors (a classical texture
model, PatchCore on ResNet18 features trained on good parts only, and a
supervised CNN), a benchmark that measures detection, localisation,
generalisation to an unseen defect, robustness to lighting and focus, ONNX
parity and CPU latency, and an inspection API with a heatmap dashboard.

Everything runs on a laptop CPU with no API key and no network at runtime.
Python 3.13, `uv`, PyTorch for training only, onnxruntime for serving,
FastAPI.

![The lumen dashboard: recent inspections with heatmap overlays and verdicts](docs/dashboard.png)

## Why

Visual inspection lines face two problems that public datasets hide. Labelled
defects are scarce and new defect types appear after deployment, so a
detector trained only on good parts is attractive, but nobody knows how much
it gives up against a supervised model, or what happens when the lamp ages
or the lens drifts. Public datasets also come with hand-drawn masks and a
fixed defect list, which makes localisation numbers noisy and severity
impossible to control. lumen generates the data from documented physics
(abrasive grooves, plain-weave floats, growth rings, solder mask over
copper, Beer-Lambert stains, Lambertian dents, brittle cracks) so every mask
is exact and every defect has a severity, then measures the three families
of detector on the same footing and serves all three behind one API, with
the detector that needs no labels as the default.

## Architecture

```
 lumen.data                    lumen.models                       lumen.bench
 surfaces + defects   ---->    classical  LBP, Gabor, Gaussian  -> AUROC [CI], recall at 1% FPR,
 exact masks, camera           patchcore  ResNet18 layer1+2,       AUPRO, IoU, unseen defect,
 train/val/test/sup            (good parts only) coreset bank      robustness, ablations,
        |                      cnn        per-cell supervised      ONNX parity, latency, gate
        |                      calibration on good parts only            |
        v                              |                                 v
 seeded, cached, checksummed   ONNX export + manifest (SHA-256) ---> artifacts/models
                                                                         |
 lumen.api: upload -> validate -> route (chromaticity) -> ONNX graph -> z-map -> verdict,
            regions, heatmap overlay PNG; batch endpoint; dashboard; /metrics; JSON logs
```

Module responsibilities and data flow are in `docs/ARCHITECTURE.md`; the
methodology, dataset and metric definitions in `docs/EVALUATION.md`.

## Quickstart

```
git clone https://github.com/raunitgrey7/lumen.git && cd lumen
make setup     # uv sync with the training extra; download and verify the ResNet18 weights once
make test      # the test suite, offline (make lint runs ruff)
make bench     # data, training, evaluation, export, quality gate (about 11 minutes on two threads)
make serve     # API and dashboard on http://127.0.0.1:8771 (trains the bundle first if missing)
```

Then open http://127.0.0.1:8771, pick a surface and a defect, and press
"Generate and inspect", or upload your own images.

## Measured results

Produced by `make bench` on this machine (Apple Silicon, macOS, two
threads, seed 2026, 1,240 test images). The block below is written by the
benchmark from `benchmarks/results.json` and a test fails if they disagree.
Full detail, including per-surface numbers, ablations and the environment,
is in `benchmarks/RESULTS.md` and `benchmarks/results.json`.

<!-- RESULTS:BEGIN -->
**Detection and localisation** (test split)

| Detector | Trained on | Image AUROC [95% CI] | Recall at 1% FPR | Pixel AUPRO | Mean IoU | Deployed FPR | Deployed recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| classical: LBP + Gabor, Gaussian density | nominal only | 0.899 [0.880, 0.918] | 0.638 | 0.861 | 0.166 | 0.028 | 0.692 |
| patchcore: ResNet18 layer1+2 memory bank | nominal only | 0.928 [0.911, 0.942] | 0.753 | 0.920 | 0.204 | 0.023 | 0.777 |
| cnn: supervised, per-cell labels | labelled defects | 0.975 [0.965, 0.983] | 0.897 | 0.965 | 0.211 | 0.028 | 0.827 |

**Per defect type**: recall at 1% FPR and image AUROC

| Defect | classical recall | patchcore recall | cnn recall | classical AUROC | patchcore AUROC | cnn AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| scratch | 0.625 | 0.812 | 0.800 | 0.890 | 0.943 | 0.938 |
| dent | 0.550 | 0.775 | 0.863 | 0.895 | 0.947 | 0.984 |
| stain | 0.806 | 0.731 | 0.981 | 0.946 | 0.909 | 0.997 |
| crack | 0.481 | 0.781 | 0.900 | 0.837 | 0.948 | 0.981 |
| missing component | 0.825 | 0.450 | 1.000 | 0.970 | 0.898 | 1.000 |

**Unseen defect**: crack held out of the CNN's training data

| Model | Saw crack in training | crack recall at 1% FPR | crack AUROC | Mean AUROC, all defects |
| --- | --- | ---: | ---: | ---: |
| cnn trained on all defects | yes | 0.900 | 0.981 | 0.975 |
| cnn trained without crack | no | 0.375 | 0.809 | 0.926 |
| patchcore | no, nominal only | 0.781 | 0.948 | 0.928 |
| classical | no, nominal only | 0.481 | 0.837 | 0.899 |

**Robustness**: thresholds calibrated on unshifted nominal images

| Shift | classical AUROC | patchcore AUROC | cnn AUROC | classical FPR | patchcore FPR | cnn FPR | Router accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0.904 | 0.915 | 0.978 | 0.013 | 0.025 | 0.025 | 1.000 |
| exposure_0.7 | 0.860 | 0.942 | 0.757 | 0.269 | 0.031 | 0.625 | 1.000 |
| exposure_1.3 | 0.826 | 0.836 | 0.904 | 0.787 | 0.675 | 0.469 | 1.000 |
| gradient_0.3 | 0.830 | 0.861 | 0.919 | 0.662 | 0.438 | 0.512 | 1.000 |
| blur_1.0 | 0.644 | 0.824 | 0.944 | 1.000 | 0.831 | 0.256 | 1.000 |
| blur_2.0 | 0.557 | 0.744 | 0.877 | 1.000 | 1.000 | 0.294 | 1.000 |

**ONNX parity**

| Graph | Max abs score diff | Max abs map diff | Max abs calibrated score diff | Verdict agreement | Max AUROC delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| patchcore | 2.86e-06 | 6.79e-06 | 4.39e-05 | 1.0000 | 0.00e+00 |
| cnn | 1.44e-05 | 2.15e-05 | 1.53e-05 | 1.0000 | 0.00e+00 |

**CPU latency**, 2 threads

| Path (batch of one) | p50 (ms) | p95 (ms) |
| --- | ---: | ---: |
| classical_numpy | 13.57 | 14.02 |
| patchcore_torch | 24.64 | 26.03 |
| patchcore_onnx | 40.52 | 41.38 |
| cnn_torch | 6.22 | 6.83 |
| cnn_onnx | 1.26 | 1.38 |
| inspect_routed_patchcore | 41.05 | 42.12 |
<!-- RESULTS:END -->

How to read it:

* **Labels buy accuracy on the defects that were labelled.** The supervised
  CNN leads on the test split: mean AUROC 0.975 against 0.928 for PatchCore
  and 0.899 for the classical model, and recall at 1 percent FPR of 0.897
  against 0.753 and 0.638. It needs 30 labelled images of each defect type
  per surface, with masks.
* **Good parts alone cover what nobody labelled.** PatchCore never sees a
  defect. With cracks removed from the CNN's training data, the CNN's recall
  on cracks falls from 0.900 to 0.375, below PatchCore's 0.781. `make sweep`
  holds out every defect type in turn (`benchmarks/SWEEP.md`). This is why
  PatchCore is the service default and the CNN is one form field away for a
  line that has labels.
* **Every detector has a weakest defect.** PatchCore finds 0.450 of missing
  components, the classical model 0.481 of cracks, the CNN 0.800 of
  scratches. The classical model is the best nominal-only detector for a
  missing component (0.825).
* **A capture change breaks the thresholds before it breaks the ranking.**
  At 1 px of defocus PatchCore still ranks parts with AUROC 0.824, but its
  deployed false positive rate goes from 0.025 to 0.831, because the
  thresholds were set on sharp images. Darker exposure is the one shift
  PatchCore absorbs (FPR 0.031); the CNN is the least affected by defocus
  (FPR 0.256) and the most affected by darker exposure (0.625). No detector
  here can be left uncalibrated after a lamp or lens change.
* **Thresholds from 60 good parts run high.** The deployed false positive
  rate is 0.023 to 0.028 against a target of 0.010.
* **Defects are found, then outlined loosely.** AUPRO is 0.861 to 0.965
  while mean IoU is 0.166 to 0.211: the maps are smooth at the feature-grid
  resolution, so thin defects get wide outlines (IoU on scratches and cracks
  is between 0.048 and 0.111 for every detector).
* **The served graphs are the benchmarked models.** ONNX and PyTorch agree
  on every verdict of the 280 parity images, calibrated scores differ by at
  most 4.39e-05, and a routed PatchCore inspection takes 41.05 ms at the
  median on two threads (the CNN graph alone takes 1.26 ms).

## API

| Method and path | Purpose |
|---|---|
| `GET /health`, `GET /metrics` | liveness and bundle status; Prometheus text format |
| `POST /v1/inspect` | one image (multipart `file`; form `surface` = auto, metal, fabric, wood, pcb; `detector` = patchcore, classical, cnn; `overlay` = true or false): verdict, score, threshold, regions, base64 overlay |
| `POST /v1/inspect/overlay` | the heatmap overlay as `image/png`, verdict and score in `X-Lumen-*` headers |
| `POST /v1/inspect/batch` | up to 16 files (`files`); per-file results, rejected uploads listed with the reason |
| `GET /v1/samples/{surface}?defect=&seed=` | a freshly generated part, for trying the service |
| `GET /v1/models` | backbone, surfaces, detectors and every calibrated threshold |
| `GET /v1/history?limit=` | recent inspections with overlay thumbnails |

```
curl -s "http://127.0.0.1:8771/v1/samples/pcb?defect=missing_component&seed=3" -o part.png
curl -s -F file=@part.png http://127.0.0.1:8771/v1/inspect | python -m json.tool | head -20
uv run lumen inspect part.png --overlay-dir overlays     # the same from the command line
```

All `/v1` routes require `X-API-Key` when `APP_API_KEY` is set. Every response
carries `X-Request-ID`; logs are JSON lines with that id. Uploads are limited
to PNG, JPEG and BMP, 8 MB and 16.7 megapixels; corrupt files and
decompression bombs get a 422 with the reason.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `APP_API_KEY` | unset | API key for `/v1` routes |
| `LUMEN_BUNDLE_DIR` | `artifacts/models` | model bundle (ONNX graphs, calibration, manifest) |
| `LUMEN_THREADS` | `2` | onnxruntime intra-op threads |
| `LUMEN_MAX_UPLOAD_BYTES` | `8388608` | per-file upload limit |
| `LUMEN_MAX_BATCH` | `16` | files per batch request |
| `LUMEN_LOG_LEVEL` | `INFO` | log level |

## Docker

```
make docker-build     # multi-stage image, non-root user, no PyTorch
make docker-run       # serves on :8771 with ./artifacts/models mounted read-only
```

## Limitations

* Synthetic data only. The physics is documented and the masks are exact, but
  no number here transfers to a real line without a study on real parts.
* One product specification per surface; a real line changes products and
  would need a model per product.
* Thresholds come from 60 nominal validation images per surface, so the
  deployed false positive rate is a noisy estimate of its 1 percent target.
* The detectors trained on good parts treat any capture change as an
  anomaly: under defocus or over-exposure they flag most good parts (see the
  robustness table). The thresholds must be recalibrated, or the bank
  extended with images under the new conditions, before such a change.
* Thin defects are found but outlined loosely: IoU is low for scratches and
  cracks because the maps are smoothed at the feature-grid resolution.
* The dashboard was checked through its HTTP endpoints and by rendering the
  loaded page in headless Chrome (the screenshot above); its buttons were
  not driven by an automated browser test.

## Roadmap

* Recalibration from a short run of good parts after a capture change, and
  measurement of how many images it needs.
* A feature bank that includes expected capture variation (exposure,
  defocus) and the measured trade-off against sensitivity.
* Per-product models selected by the router, with the router's
  out-of-distribution check strengthened beyond colour.
* Evaluation on a public dataset (MVTec AD textures) as an external check.
