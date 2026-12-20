# Project context for Claude Code

DSSC5113 final exam (40 points, individual, defended alone in front of the instructor). Option A:
"Can you trust your model outside the lab?" Tenge banknote classifier trained on web images,
tested on the student's own phone photos. Full assignment rules: see README.md and the course PDF.
The student must be able to explain every line, number and plot at the defense, so explain
changes clearly and keep code simple. Communicate with the user in Russian.

## Hard rules from the assignment (never break)
- Test set = own phone photos only, labeled by hand, committed and pushed BEFORE any training,
  never changed afterwards (commit history is checked). No synthetic or web images in test.
- All model/threshold/hyperparameter choices on validation data. Test evaluated once at the end
  (`src.predict_test --final`, logged in experiments/test_access.csv).
- Main comparison: finetune vs scratch on phone set, macro-F1, >= 3 seeds, paired bootstrap CI.
  Domain drop CI: resample val and phone independently. Temperature fitted on val only.
- Every run (incl. failed) logged in experiments/log.csv. Cite every web source (data/web_sources.csv).
- No personal data, faces, tokens in the repo. Phone photos go through tools.ingest_phone_photos (strips EXIF).

## Design decisions already made
- 6 classes = denominations 500, 1000, 2000, 5000, 10000, 20000 (no 200: the student has none); side/series are metadata. 
- Both arms ResNet18 (only ImageNet pretraining differs), letterbox (pad, no centre crop), no flips,
  no label smoothing (would confound calibration), class-balanced sampler, AdamW + cosine, early stop on val macro-F1.
- Dedup via pHash (<=4 drop, <=10 same-class group), group-aware StratifiedGroupKFold val split.
- Selective prediction: tau = lowest threshold with val accuracy >= 0.95, applied unchanged to phone.
- One note per test photo; multi-note photos are excluded.

## Status (2026-12-19)
- Code complete; full pipeline verified end to end on fake data (`configs/smoke.yaml`).
- Test set: 245 photos (500: 10, 1000: 17, 2000: 61, 5000: 75, 10000: 64, 20000: 18), 61 scenes, ingested; labels confirmed by the student 2026-12-19.
  test_meta.csv was filled by Claude and must be verified by the student.
- Commit author name: Amir Garifulla. Training data candidate: tools/fetch_mendeley.py (instructor approved, per the student).
- Windows laptop, RTX 4050; run Python as `py` (3.14, torch cu128), set PYTHONUTF8=1.
- Shooting is finished (student decision); docs/shooting_plan.md is obsolete. Original photos: data/phone_raw/ (git-ignored zip).
- No web training data yet: run tools.fetch_web locally, hand-sort into data/web/<class>/.
- Hypotheses H1-H4 approved by the student 2026-12-19.

## Next steps
1. Finish phone test set -> ingest -> fill test_meta.csv -> commit + push.
2. Fetch + sort web images -> `python -m tools.prepare_data` (check results/data_report.md).
3. LR tuning on val (README), set lrs in configs/default.yaml, commit.
4. `bash run_all.sh` on the local RTX 5090 workstation; fill error causes; render gallery.
5. README results, report (docs/report_outline.md), <= 5 slides, weights link, AI-use statement.

## Update 2026-12-20
- Final training and the single test pass are DONE (see README Results). Never rerun predict_test or change the test set.
- Left: student fills `cause` in results/errors_finetune_resnet18_s0.csv, then failures render; weights link; report; slides; AI-use statement.

## Update 2026-12-20 (code moved)
- All code now lives in `tenge_shift.ipynb` (student decision). `src/`, `tools/`, `demo.py`, `run_all.*` were removed from the
  current version with a normal commit; the original scripts are in commit `d354d5a`. Do not rewrite the history.
- Commands above that mention `src.` or `tools.` refer to that commit.
- Second experiment (augmentation v2, exploratory) is done; report and slides are drafted in docs/.
