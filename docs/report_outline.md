# Report outline (PDF, 1–2 pages)

1. **Question and hypotheses**: one sentence each, plus the commit hash where the hypotheses were frozen.
2. **Data**: classes; web sources (count, licenses); phone test set (n per class, conditions table); dedup and grouping; leak check result.
3. **Architecture and loss**: ResNet18 (11.2M params), new 6-way linear head; cross-entropy; AdamW + cosine; letterbox preprocessing; augmentation list.
4. **System design**: one diagram: data → split → train (scratch / finetune × 3 seeds) → T on val → τ on val → single test pass → analysis.
5. **Experiments table**: every run from experiments/log.csv that matters (tuning + main + failed), with val macro-F1.
6. **Main result**: phone macro-F1 per arm (mean ± std); paired bootstrap CI of the difference; domain drop CIs.
7. **Calibration and abstention**: ECE before/after on val and phone; reliability diagram; coverage–accuracy plot; τ and how it behaves on phone.
8. **Error analysis**: failure gallery counts per cause; accuracy by light/angle/background; confusion pairs.
9. **Negative result**: what did not work and why.
10. **AI-use statement.**
