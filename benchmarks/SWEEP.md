# Supervised-model sweep

**CNN across training seeds** (all defects labelled)

| Training seed | Mean AUROC | Recall at 1% FPR | scratch recall | dent recall | stain recall | crack recall | missing_component recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.975 | 0.897 | 0.800 | 0.863 | 0.981 | 0.900 | 1.000 |
| 1 | 0.976 | 0.880 | 0.719 | 0.938 | 0.975 | 0.887 | 1.000 |
| 2 | 0.977 | 0.890 | 0.794 | 0.875 | 0.975 | 0.887 | 0.975 |

Mean AUROC over seeds 0.976, standard deviation 0.001.

**Each defect type held out of the CNN's training data in turn** (recall at 1% FPR on that type)

| Held-out defect | CNN recall, not in training | CNN recall, in training (mean of seeds) | patchcore recall | classical recall |
| --- | ---: | ---: | ---: | ---: |
| scratch | 0.506 | 0.771 | 0.812 | 0.625 |
| dent | 0.613 | 0.892 | 0.775 | 0.550 |
| stain | 0.819 | 0.977 | 0.731 | 0.806 |
| crack | 0.375 | 0.892 | 0.781 | 0.481 |
| missing_component | 0.000 | 0.992 | 0.450 | 0.825 |
