# REPORT: lumen

What was built, how every published number was produced, what went wrong on the way and what is still
missing. Companion documents: `README.md` (overview and results), `docs/ARCHITECTURE.md` (modules and data
flow), `docs/EVALUATION.md` (methodology, dataset and metric definitions).

## 1. What was built

| Area | Delivered |
|---|---|
| Data | A seeded generator of 256 x 256 surfaces (brushed steel, plain-weave fabric, flat-sawn wood, a populated PCB of one fixed design) with five planted defect types (scratch, dent, stain, crack, missing component), exact pixel masks and a severity per defect. Every image is addressed by an integer key, so a defective image and its nominal twin share texture and camera and differ only inside the mask. Splits: nominal-only train (400) and validation (240), mixed test (1,240), and a labelled split used only by the supervised model (930). |
| Detectors | Classical: LBP and Gabor patch statistics with a shrunk Gaussian density per surface. PatchCore: ResNet18 layer1 and layer2 features with a coreset memory bank per surface, trained on good parts only. Supervised CNN: six convolutions classifying every 16 x 16 cell from exact mask labels, one network for all surfaces. |
| Calibration | Maps are z-scored per distance to the image border on nominal validation images; image and pixel thresholds are quantiles of nominal validation scores. No defect is used to calibrate anything. |
| Benchmark | `python -m lumen.bench`: image AUROC with bootstrap intervals, recall at 1 percent FPR per defect type, deployed FPR and recall, pixel AUPRO and IoU, one defect type held out of the CNN, robustness to exposure, illumination gradient and defocus, PatchCore ablations, ONNX parity, CPU latency, and a 14 rule quality gate. `python -m lumen.bench.sweep`: three CNN training seeds and every defect type held out in turn. |
| Serving | ONNX export of PatchCore and the CNN with the map post-processing inside the graph; a bundle with a manifest that pins every file's SHA-256; a surface router on mean chromaticity; FastAPI with typed schemas, single, overlay and batch inspection, a sample generator, history, `/health`, `/metrics`, JSON logs with request ids, upload validation and an optional API key; a dashboard in plain JavaScript. The serving image has no PyTorch. |
| Tooling | `lumen` CLI (fetch-weights, train, inspect, serve), Makefile, multi-stage non-root Dockerfile, GitHub Actions workflow with lint, tests and the benchmark gate. |
| Tests | 130 tests: unit, property-based (Hypothesis), adversarial uploads, determinism of data and training, API contract, CLI, benchmark harness, README against `results.json`, and a repository style check. |

## 2. Environment

macOS 26.5.1 on Apple Silicon (arm64), Python 3.13.17 through uv 0.13.5, torch 2.14.1 (training only),
onnxruntime 1.31.0, numpy 2.5.4. Two threads for training and for inference. ResNet18 ImageNet weights are
downloaded once by `make setup` and checked against a pinned SHA-256
(`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`).

## 3. Measured results

All numbers come from `make bench` at commit `4de50af` (dataset seed 2026, 640.6 s in total) and are stored
in `benchmarks/results.json`; `benchmarks/RESULTS.md` is the full rendering and the README block is written
from the same file. A test fails if the README block and the results file disagree.

| Detector | Trained on | Image AUROC [95% CI] | Recall at 1% FPR | Pixel AUPRO | Mean IoU | Deployed FPR | Deployed recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| classical | nominal only | 0.899 [0.880, 0.918] | 0.638 | 0.861 | 0.166 | 0.028 | 0.692 |
| patchcore | nominal only | 0.928 [0.911, 0.942] | 0.753 | 0.920 | 0.204 | 0.023 | 0.777 |
| cnn | labelled defects | 0.975 [0.965, 0.983] | 0.897 | 0.965 | 0.211 | 0.028 | 0.827 |

Other headline numbers from the same run:

* **Unseen defect.** With cracks removed from its training data the CNN's recall on cracks is 0.375 (0.900
  when it saw them); PatchCore, which never sees a defect, reaches 0.781.
* **Robustness.** At 1 px of defocus the deployed false positive rate is 1.000 for the classical model,
  0.831 for PatchCore and 0.256 for the CNN; at exposure 0.7 it is 0.269, 0.031 and 0.625. The router keeps
  an accuracy of 1.000 under every shift.
* **Ablations.** PatchCore on layer2 and layer3 gives AUROC 0.895 against 0.915 for the default layers on
  the same 280 images; with a random-init backbone it gives 0.685. Without border calibration PatchCore's
  AUROC on the full test split is 0.869 against 0.928 with it.
* **ONNX parity.** Verdicts agree on all 280 parity images for both graphs; the largest difference in a
  calibrated score is 4.39e-05 (PatchCore) and 1.53e-05 (CNN).
* **Latency**, batch of one, two threads: routed PatchCore inspection 41.05 ms at the median and 42.12 ms
  at the 95th percentile; the CNN graph 1.26 ms and 1.38 ms; the classical model 13.57 ms and 14.02 ms.

Timings of that run: classical fit 4.9 s, PatchCore fit 21.8 s, CNN training 173.6 s, evaluation of 1,240
test images 76.0 s, robustness 75.0 s, held-out CNN 166.8 s, ablations 77.9 s.

### Supervised sweep

`make sweep` (`benchmarks/SWEEP.md`, `benchmarks/sweep.json`, 1,380.8 s) trains the CNN with three seeds on
all defects and once with each defect type held out.

| Training seed | Mean AUROC | Recall at 1% FPR | missing component recall |
| --- | ---: | ---: | ---: |
| 0 | 0.975 | 0.897 | 1.000 |
| 1 | 0.976 | 0.880 | 1.000 |
| 2 | 0.977 | 0.890 | 0.975 |

Mean AUROC over seeds 0.976 with a standard deviation of 0.001. Seed 0 reproduces the main benchmark's CNN to
every printed digit in a separate process, which is the cross-process determinism check.

| Held-out defect | CNN recall, not in training | CNN recall, in training (mean of seeds) | patchcore recall | classical recall |
| --- | ---: | ---: | ---: | ---: |
| scratch | 0.506 | 0.771 | 0.812 | 0.625 |
| dent | 0.613 | 0.892 | 0.775 | 0.550 |
| stain | 0.819 | 0.977 | 0.731 | 0.806 |
| crack | 0.375 | 0.892 | 0.781 | 0.481 |
| missing component | 0.000 | 0.992 | 0.450 | 0.825 |

Every defect type loses recall when the CNN has not seen it. On four of the five types the unseen-defect CNN
is below PatchCore; stains are the exception (0.819 against 0.731). A missing component the CNN was never
shown is not found at all.

## 4. Findings on the way

1. **Nominal maxima sat on the border.** On development data every nominal maximum of the raw PatchCore map
   fell within 24 px of the border, because border patches have less real context. The backbone now pads by
   reflection and every map is z-scored per distance to the border on nominal validation images. On the test
   split 0.798 of raw PatchCore maxima are within 24 px of the border and 0.442 of calibrated ones.
2. **A PCB is a design, not a texture.** A line builds one design repeatedly, so the PCB became one fixed
   design with registration, placement and lot variation. A missing part is then a defect because the
   design says the part belongs there, which a random layout per image could not express.
3. **Crop-level labels were too weak.** A CNN trained with one label per crop (max or log-sum-exp pooled)
   learned too slowly to be a fair baseline in a few minutes; it now gets a label per 16 x 16 cell from the
   exact mask.
4. **A decompression bomb escaped as a server error.** Pillow raises `DecompressionBombError` from
   `Image.open`, outside the block that caught decoding errors. The adversarial upload test found it; the
   upload is now rejected with a 422 and the reason.
5. **onnxruntime telemetry hung the interpreter at exit.** Its flush once busy-waited forever when the
   process ended. Telemetry is disabled before the library is imported.
6. **The first router failed under blur.** A router on texture statistics sent 51 percent of images blurred
   by 1 px to the wrong surface model. This was seen on the first evaluation run. Mean chromaticity does not
   change with exposure or blur; it was validated on the development seed, where it routed every shifted
   image correctly, and then adopted. This is one of the two places where an evaluation result prompted a
   design change.
7. **A stale bundle answered every routed request with a 500.** A bundle written before the router change
   had the old router file. Bundles now carry a format number that is checked at load, so a stale bundle
   leaves the service degraded with a clear reason.
8. **The supervised baseline was undertrained and never learned one defect.** The first evaluation run gave
   the CNN a mean AUROC of 0.897 and a recall of 0.000 on missing components. Scoring the network on its own
   training images showed the same blindness (AUROC 0.398 on the labelled PCB images with a missing
   component, below chance), so this was a training failure and not a generalisation gap. Two causes, both checked on the development
   seed: the type occurs on one surface and marks two to four cells per image, about one positive cell in a
   thousand; and the 40 epoch schedule stopped while the loss was still falling. On the development seed 100
   epochs alone gave 0.964 mean AUROC and a recall of 0.150 on the type; repeating rarer defect types up to
   the count of the commonest and training for 80 epochs gave 0.988 and 1.000. That schedule was adopted and
   evaluated once: 0.975 and 1.000 on the evaluation seed. The gate now requires a CNN AUROC of 0.93 and a
   recall of 0.5 on missing components, so an undertrained baseline fails it. This is the second place where
   an evaluation result prompted a change, and it changes the conclusion: with a fair baseline, labels beat
   good-parts-only detection on every defect type that was labelled, and lose to it on the type that was
   not.
9. **Two counters were updated outside the metrics lock.** The rejected-upload counters were incremented on
   the event loop while `/metrics` renders under a lock in a worker thread. Both updates now take the lock.

## 5. Commands and outputs

Run from the repository root with the machine otherwise idle for the benchmark.

`make lint`

```
uv run ruff check .
All checks passed!
uv run ruff format --check .
61 files already formatted
```

`make test`

```
uv run pytest -q
........................................................................ [ 55%]
..........................................................               [100%]
130 passed in 41.51s
```

`make bench` (the gate at the end of the run)

```
wrote benchmarks/results.json in 640.6 s
PASS models.patchcore.image_auroc.mean = 0.927637 (want >= 0.9)
PASS models.patchcore.pixel_aupro.mean = 0.920392 (want >= 0.88)
PASS models.patchcore.recall_at_1pct_fpr.overall = 0.753333 (want >= 0.6)
PASS models.patchcore.deployed.fpr = 0.0234375 (want <= 0.05)
PASS models.classical.image_auroc.mean = 0.898685 (want >= 0.85)
PASS models.cnn.image_auroc.mean = 0.974541 (want >= 0.93)
PASS models.cnn.recall_at_1pct_fpr.per_defect.missing_component = 1 (want >= 0.5)
PASS onnx.patchcore.max_abs_calibrated_score_diff = 4.3869e-05 (want <= 0.01)
PASS onnx.patchcore.verdict_agreement = 1 (want >= 0.99)
PASS onnx.cnn.max_abs_calibrated_score_diff = 1.52588e-05 (want <= 0.01)
PASS onnx.cnn.verdict_agreement = 1 (want >= 0.99)
PASS latency.patchcore_onnx.p50_ms = 40.518 (want <= 150)
PASS latency.inspect_routed_patchcore.p50_ms = 41.0534 (want <= 250)
PASS router.accuracy = 1 (want >= 0.99)
14/14 threshold rules passed
```

The classical and PatchCore numbers of this run equal those of the first evaluation run a month earlier to
every printed digit (0.899 and 0.928 mean AUROC), so the nominal-only pipeline is reproducible across runs;
only the CNN changed, for the reason in finding 8.

Service checks, with the bundle this benchmark wrote:

* Every route was exercised over HTTP: single, overlay and batch inspection with each detector, the sample
  generator, `/v1/models`, `/v1/history`, `/metrics`, validation errors (unknown surface, a defect that does
  not occur on a surface, an undecodable upload) and, with `APP_API_KEY` set, rejection of a missing or wrong
  key on every `/v1` route while `/health` and `/metrics` stay open.
* The container image was built from the Dockerfile (674 MB, no PyTorch), started as uid 999 with the bundle
  mounted read-only and `APP_API_KEY` set, answered `/health` with `bundle_loaded: true`, refused a request
  without the key, returned a defect verdict from all three detectors for a generated PCB with a missing
  component, and in a batch of three files inspected two and rejected the one that was not an image. The
  image was removed afterwards.
* The dashboard was rendered in headless Chrome after eight inspections; the screenshot in the README is
  that render.

## 6. Known gaps

* **Synthetic data only.** The generator is documented and tested and the masks are exact, but no number
  here transfers to a real line without a study on real parts. An external check on MVTec AD textures is
  the first item on the roadmap.
* **One product per surface.** A real line changes products and lots.
* **Thresholds from 60 good parts run high.** The deployed false positive rate is 0.023 to 0.028 against a
  target of 0.010.
* **No detector survives a capture change uncalibrated.** Defocus and over-exposure push deployed false
  positive rates far above the target for all three detectors. Recalibration after a capture change is not
  built.
* **Localisation is coarse.** Mean IoU is 0.166 to 0.211; thin defects are found and outlined loosely.
* **PatchCore's weakest type is the missing component** (recall 0.450), the type the classical model finds
  best among the nominal-only detectors (0.825). The two are not combined.
* **The CNN schedule was changed after an evaluation run** (finding 8). The change was chosen on the
  development seed and evaluated once, but the trigger was an evaluation result.
* **Latency was measured on a laptop**, in process, with batches of one.
* **The dashboard's buttons were not driven by an automated browser test.** The loaded page was rendered in
  headless Chrome and every endpoint it calls was exercised over HTTP.
* **No LLM component.** None was added; nothing here needs an API key.
