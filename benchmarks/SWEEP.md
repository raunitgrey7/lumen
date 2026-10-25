# Supervised-model sweep

**CNN across training seeds** (all defects labelled)

| Training seed | Mean AUROC | Recall at 1% FPR | scratch recall | dent recall | stain recall | crack recall | missing_component recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.897 | 0.683 | 0.613 | 0.825 | 0.919 | 0.619 | 0.000 |
| 1 | 0.889 | 0.668 | 0.562 | 0.812 | 0.938 | 0.594 | 0.025 |
| 2 | 0.881 | 0.613 | 0.525 | 0.800 | 0.881 | 0.494 | 0.000 |

Mean AUROC over seeds 0.889, standard deviation 0.008.

**Each defect type held out of the CNN's training data in turn** (recall at 1% FPR on that type)

| Held-out defect | CNN recall, not in training | CNN recall, in training (mean of seeds) | patchcore recall | classical recall |
| --- | ---: | ---: | ---: | ---: |
| scratch | 0.481 | 0.567 | 0.812 | 0.625 |
| dent | 0.537 | 0.812 | 0.775 | 0.550 |
| stain | 0.775 | 0.912 | 0.731 | 0.806 |
| crack | 0.281 | 0.569 | 0.781 | 0.481 |
| missing_component | 0.000 | 0.008 | 0.450 | 0.825 |
