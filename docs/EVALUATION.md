# Evaluation

Every number in `README.md`, `REPORT.md` and `benchmarks/RESULTS.md` comes
from two commands:

```
uv run python -m lumen.bench          # make bench: main benchmark and the quality gate
uv run python -m lumen.bench.sweep    # make sweep: CNN seed variance and every defect held out
```

`lumen.bench` renders (or loads from `data/cache`) the seeded splits, fits
the three detectors, calibrates them on nominal validation images, evaluates
on the test split, exports the model bundle to `artifacts/models`, runs the
experiments below against the exported models, writes
`benchmarks/results.json` and `benchmarks/RESULTS.md`, refreshes the results
block of the README and applies the gate in `benchmarks/thresholds.json`.
`--offline` forbids the weight download, `--quick` is a tiny smoke run.

## Protocol in one paragraph

Design choices (feature layers, reflect padding, border calibration, the PCB
design, CNN supervision, routing features) were made on a development
dataset rendered with seed 11. The benchmark uses seed 2026, which was never
used for a design decision, with two exceptions that are recorded. The router
change was prompted by the first evaluation run and then validated on the
development seed before it was adopted (REPORT.md, finding 6). The CNN's
training schedule (80 epochs, defect types balanced) replaced a 40 epoch
schedule after the first evaluation run showed the baseline finding no
missing component at all; the cause was diagnosed and the new schedule
chosen on the development seed, then evaluated once (REPORT.md, finding 8).
The unsupervised detectors and every threshold see nominal images only.

## Dataset

Synthetic, with exact ground truth, because public inspection datasets
(MVTec AD, VisA) have hand-drawn masks and a fixed set of defects; here
every mask is exact and severity is controlled. Images are 256 x 256 RGB.

| Split | Content per surface | Total | Used by |
|---|---|---:|---|
| train | 100 nominal | 400 | classical, PatchCore, router |
| val | 60 nominal | 240 | calibration of every detector, router radius |
| test | 160 nominal + 40 per applicable defect | 1240 | all metrics |
| sup | 120 nominal + 30 per applicable defect, with masks | 930 | supervised CNN only |

Applicable defects: metal (scratch, dent, stain, crack), fabric (scratch,
stain, crack), wood (scratch, dent, stain, crack), PCB (scratch, stain,
crack, missing component). Every image is addressed by a key (seed, split,
surface, defect slot, index) that seeds independent texture, camera and
defect streams.

### Surfaces and their physics

* **Brushed stainless steel.** Abrasive grooves form an anisotropic Gaussian
  field: correlation length 30 to 70 px along the stroke, 0.6 to 1.1 px
  across, stroke angle N(0, 1.5 degrees), plus fine grit (6 to 12 px by
  0.45 px). Anisotropic reflection spreads the highlight across the grooves,
  rendered as a band perpendicular to the stroke (gain 6 to 16 percent,
  width 50 to 110 px).
* **Plain-weave chambray.** Indigo warp over off-white weft, alternating
  floats in a checkerboard, 8.5 px pitch varying by 3 percent between
  images (thread-count tolerance within one fabric specification). Threads
  are shaded as cylinders (sine profile), floats darken where they dive
  under a neighbour, yarns carry a per-thread gain (standard deviation 7
  percent), wander by 0.7 px with a 40 px correlation, and loose fibres add
  fine noise.
* **Flat-sawn oak.** Annual rings cut by a plane 120 to 400 px from the pith
  appear as elongated arcs. Within a ring, density rises as `f ** p` (p from
  2.5 to 4.5) from light earlywood to dark latewood and drops at the next
  spring. Ring widths are log-normal (median 8 to 14 px, sigma 0.25), growth
  irregularities perturb the radius with a smooth fractal field (6 px,
  spectral exponent 4.6), fibres streak along the grain and vessels show as
  dark flecks.
* **PCB.** One fixed design (9 two-terminal parts, 13 routed traces, 7 vias)
  on green solder mask: traces under the mask are light green, pads are ENIG
  gold, silkscreen outlines each part, resistors have a black body with a
  marking, capacitors a tan body, both with tinned caps. What varies between
  boards is what varies on a line: registration under the camera (up to 3
  px), pick-and-place error of each part body (standard deviation 0.3 px,
  at most 0.6 px), part lot colour (10 percent), mask colour (5 percent) and
  mask thickness.
* **Camera.** Illumination gain 0.94 to 1.06, a linear gradient of up to 6
  percent from a random direction, quadratic vignetting of up to 8 percent,
  photon-transfer noise (variance `k * signal + read**2`, k from 2e-4 to
  6e-4, read noise 0.004 to 0.008) and 8-bit quantisation. Every step is
  pointwise.

### Defects and their physics

Severity s is uniform on [0, 1] and scales contrast; ranges are set per
surface so that s = 0 sits near the visibility threshold of that texture.

| Defect | Model | Parameters |
|---|---|---|
| scratch | Groove whose walls reflect at another angle: thin bright (70 percent) or dark line; on PCB it exposes copper | length 25 to 110 px, half width 0.5 to 1.4 px tapering to the ends, contrast 0.04 to 0.30 (metal, wood), 0.12 to 0.50 (fabric), copper exposure 0.25 to 0.95 (PCB) |
| dent | Compact biweight depression; Lambertian shading against a light at azimuth N(-135, 17) degrees and 50 degrees elevation; reflected pattern displaced by the slope (8 px per unit on metal, 2 on wood); crushed wood fibres darken | radius 8 to 22 px, aspect 1 to 1.6, maximum slope 0.06 + 0.45 s |
| stain | Dried film in the two-flux approximation: radiance times `T**2` plus film reflectance times `1 - T**2`, `T = exp(-a c)` per channel (Beer-Lambert); pinned contact line gives a coffee ring (Deegan et al. 1997) | radius 8 to 30 px, aspect 1 to 1.4, fractal outline, ring width 1.5 to 4 px, concentration 0.06 + 0.5 s |
| crack | Brittle fracture: tortuous path with kinks (probability 0.08 per 2 px step) and up to two branches, opening tapering to the tips, gap in shadow; along the grain in wood; cut fabric shows dark backing | length 30 to 110 px, half width 0.5 to 1.5 px (fabric 1.0 to 2.5), depth 0.25 + 0.6 s |
| missing component | One part of the design absent: bare gold pads and mask inside the silkscreen outline | severity is the part's area over the largest part's |

Masks are the support of each edit: analytic coverage for strokes and
rectangles (a pixel with zero coverage is never touched), the footprint for
dents, the largest connected component of the outline for stains. A test
asserts, for every surface and defect pair and for 25 random seeds, that a
defective image equals its nominal twin outside the mask.

## Metrics

| Metric | Definition |
|---|---|
| Image AUROC | Mann-Whitney U with average ranks for ties, per surface, then the mean over the four surfaces. The 95 percent interval resamples nominal and defective images of every surface independently (1000 resamples, seed 2026) and recomputes the mean. |
| Recall at 1% FPR | Per surface the threshold is the smallest value that leaves at most 1 percent of nominal test images strictly above it (ties never count as false positives); recall pools detections of a defect type over the surfaces where it occurs. With 160 nominal images per surface at most one nominal image may exceed the threshold. |
| Deployed FPR and recall | The threshold a line would use: the 99th percentile of nominal validation image scores (linear interpolation). Reported as realised FPR on nominal test images and recall on defective ones. |
| Pixel AUPRO | Bergmann et al. (MVTec AD): mean per-region overlap against the false positive rate on nominal pixels, integrated up to an FPR of 0.3 and divided by 0.3. Regions are 8-connected components of the masks, so a small crack counts as much as a large stain. Computed exactly by sorting all pixels at or above the score where the FPR passes 0.3; a test checks it against an explicit threshold sweep. |
| Mean IoU | Per defective image, IoU of `z > pixel threshold` with the mask, where the pixel threshold is the 99.9th percentile of nominal validation pixels; averaged over images. The oracle IoU in `results.json` picks the best single threshold on the test maps and is an upper bound, not a deployable number. |
| Router accuracy | Share of test images routed to their true surface. |

All three detectors produce a 256 x 256 map; the image score is the maximum
of the calibrated map, so verdict and heatmap always agree.

## Experiments

* **Unseen defect.** The CNN is retrained with every crack image removed from
  `sup` (all other settings equal) and evaluated on the full test split. The
  held-out type was fixed before any held-out run: cracks occur on all four
  surfaces and are the defect whose miss costs most in practice. `make sweep`
  repeats this for every defect type.
* **Training-seed variance.** `make sweep` trains the CNN with seeds 0, 1
  and 2. Seed 0 must reproduce the main benchmark's CNN exactly, which checks
  determinism across processes.
* **Robustness.** A fixed subset (per surface the first 40 nominal images and
  8 of each defect, 280 images) is scored under each shift with the models
  and thresholds calibrated on unshifted images: exposure 0.7 and 1.3 (with
  saturation), a horizontal illumination gradient from 1.3 to 0.7, and
  Gaussian defocus with sigma 1 and 2 px. Reported: mean AUROC, deployed FPR
  and router accuracy.
* **Ablations.** On the same subset: PatchCore with layer2+layer3 instead of
  layer1+layer2, and with the random-init backbone (the no-download
  fallback). On the full test split: every detector without border
  calibration, and where the maximum of each nominal image falls.
* **ONNX parity.** The exported graphs against PyTorch on the robustness
  subset: maximum absolute difference of raw scores, raw maps and
  calibrated scores, agreement of deployed verdicts, AUROC difference.
* **Latency.** Batch of one, two intra-op threads, 10 warm-up calls, 60 timed
  images spread over all surfaces; p50 and p95 of wall time. The routed
  inspection path includes routing, the ONNX graph, calibration and region
  extraction, but not decoding.

## Quality gate

`benchmarks/thresholds.json` holds 14 rules, set from development-seed
measurements before the evaluation run they gate, below them by a margin for
other platforms and thread counts: PatchCore AUROC at least 0.90, AUPRO at
least 0.88, recall at 1 percent FPR at least 0.60 and deployed FPR at most
0.05; classical AUROC at least 0.85; CNN AUROC at least 0.93 and CNN recall
on missing components at least 0.5 (0.988 and 1.000 on the development
seed), so an undertrained baseline fails the gate; ONNX calibrated score
difference at most 0.01 and verdict agreement at least 0.99 for both
graphs; PatchCore ONNX p50 latency at most 150 ms and routed inspection at
most 250 ms; router accuracy at least 0.99. A missing metric fails the gate.

## Limitations of this evaluation

* Synthetic data only. The generator is documented and tested, but no claim
  here transfers to a real line without a study on real parts.
* One product per surface. Real lines change products and lots; the
  benchmark measures one specification with its tolerances.
* 60 validation images per surface put the 1 percent quantile between the
  top two nominal scores, so the deployed FPR is a noisy estimate of the
  target (see the deployed FPR column).
* Latency was measured on an Apple Silicon laptop with other jobs running,
  not on an embedded camera computer.
