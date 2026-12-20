# Results summary

Seeds: [0, 1, 2]. Bootstrap: 10000 iterations, percentile 95% CI.

## Macro-F1 / accuracy (mean ± std over seeds)

| model | set | macro-F1 | accuracy | n |
|---|---|---|---|---|
| finetune | phone | 0.446 ± 0.067 | 0.551 ± 0.080 | 245 |
| finetune | val | 0.995 ± 0.004 | 0.995 ± 0.005 | 126 |
| scratch | phone | 0.188 ± 0.058 | 0.301 ± 0.123 | 245 |
| scratch | val | 0.813 ± 0.080 | 0.831 ± 0.061 | 126 |

## Confidence intervals

| quantity | estimate | 95% CI | P(≤0) |
|---|---|---|---|
| phone macro-F1: finetune - scratch (paired, mean over seeds) | 0.258 | [0.202, 0.307] | 0.000 |
| domain drop scratch: val - phone macro-F1 | 0.625 | [0.565, 0.679] | 0.000 |
| domain drop finetune: val - phone macro-F1 | 0.549 | [0.499, 0.606] | 0.000 |
| domain drop: scratch - finetune (H2) | 0.075 | [-0.002, 0.141] | 0.027 |
| phone macro-F1: finetune - scratch (paired, mean over seeds) [scene bootstrap, 61 scenes] | 0.258 | [0.174, 0.311] | 0.000 |
| domain drop scratch: val - phone macro-F1 [scene bootstrap, 61 scenes] | 0.625 | [0.553, 0.692] | 0.000 |
| domain drop finetune: val - phone macro-F1 [scene bootstrap, 61 scenes] | 0.549 | [0.490, 0.638] | 0.000 |
| domain drop: scratch - finetune (H2) [scene bootstrap, 61 scenes] | 0.075 | [-0.023, 0.145] | 0.069 |
| phone macro-F1 diff, seed 0 only | 0.298 | [0.224, 0.372] | 0.000 |
| phone macro-F1 diff, seed 1 only | 0.220 | [0.139, 0.297] | 0.000 |
| phone macro-F1 diff, seed 2 only | 0.257 | [0.178, 0.327] | 0.000 |

## Phone accuracy by condition (finetune)

| factor | value | n | acc |
|---|---|---|---|
| light | day | 4 | 0.583 ± 0.425 |
| light | indoor | 241 | 0.550 ± 0.061 |
| angle | flat | 193 | 0.579 ± 0.062 |
| angle | tilted | 52 | 0.449 ± 0.081 |
| background | hand | 26 | 0.385 ± 0.083 |
| background | patterned | 14 | 0.262 ± 0.089 |
| background | plain | 7 | 0.952 ± 0.067 |
| background | textured | 198 | 0.579 ± 0.064 |
| side | back | 142 | 0.667 ± 0.125 |
| side | front | 94 | 0.404 ± 0.130 |
| series | new | 195 | 0.554 ± 0.067 |
| series | old | 45 | 0.548 ± 0.055 |
| occlusion | none | 204 | 0.570 ± 0.062 |
| occlusion | partial | 41 | 0.455 ± 0.080 |
