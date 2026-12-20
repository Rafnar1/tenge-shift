# Results summary

Seeds: [0, 1, 2]. Bootstrap: 10000 iterations, percentile 95% CI.

## Macro-F1 / accuracy (mean ± std over seeds)

| model | set | macro-F1 | accuracy | n |
|---|---|---|---|---|
| finetune | phone | 0.564 ± 0.101 | 0.664 ± 0.062 | 245 |
| finetune | val | 0.980 ± 0.003 | 0.979 ± 0.005 | 126 |
| scratch | phone | 0.230 ± 0.072 | 0.283 ± 0.091 | 245 |
| scratch | val | 0.713 ± 0.034 | 0.746 ± 0.042 | 126 |

## Confidence intervals

| quantity | estimate | 95% CI | P(≤0) |
|---|---|---|---|
| phone macro-F1: finetune - scratch (paired, mean over seeds) | 0.334 | [0.281, 0.381] | 0.000 |
| domain drop scratch: val - phone macro-F1 | 0.483 | [0.413, 0.547] | 0.000 |
| domain drop finetune: val - phone macro-F1 | 0.416 | [0.368, 0.474] | 0.000 |
| domain drop: scratch - finetune (H2) | 0.067 | [-0.015, 0.134] | 0.059 |
| phone macro-F1: finetune - scratch (paired, mean over seeds) [scene bootstrap, 61 scenes] | 0.334 | [0.250, 0.397] | 0.000 |
| domain drop scratch: val - phone macro-F1 [scene bootstrap, 61 scenes] | 0.483 | [0.404, 0.563] | 0.000 |
| domain drop finetune: val - phone macro-F1 [scene bootstrap, 61 scenes] | 0.416 | [0.349, 0.524] | 0.000 |
| domain drop: scratch - finetune (H2) [scene bootstrap, 61 scenes] | 0.067 | [-0.041, 0.144] | 0.128 |
| phone macro-F1 diff, seed 0 only | 0.414 | [0.327, 0.492] | 0.000 |
| phone macro-F1 diff, seed 1 only | 0.136 | [0.054, 0.215] | 0.000 |
| phone macro-F1 diff, seed 2 only | 0.451 | [0.364, 0.531] | 0.000 |

## Phone accuracy by condition (finetune)

| factor | value | n | acc |
|---|---|---|---|
| light | day | 4 | 0.750 ± 0.204 |
| light | indoor | 241 | 0.663 ± 0.050 |
| angle | flat | 193 | 0.699 ± 0.055 |
| angle | tilted | 52 | 0.532 ± 0.055 |
| background | hand | 26 | 0.436 ± 0.073 |
| background | patterned | 14 | 0.452 ± 0.067 |
| background | plain | 7 | 0.905 ± 0.067 |
| background | textured | 198 | 0.700 ± 0.062 |
| side | back | 142 | 0.876 ± 0.046 |
| side | front | 94 | 0.376 ± 0.067 |
| series | new | 195 | 0.682 ± 0.048 |
| series | old | 45 | 0.593 ± 0.076 |
| occlusion | none | 204 | 0.683 ± 0.058 |
| occlusion | partial | 41 | 0.569 ± 0.030 |
