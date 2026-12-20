# Tenge banknotes: can the model be trusted outside the lab?

Final project, Option A

**Start here: [`tenge_shift.ipynb`](tenge_shift.ipynb).** One notebook with all the code, the class distribution, the plots and explanations (text in Russian). *Run All* is safe: it recomputes the results from the saved model outputs, and does not train or touch the test set.

The experiments reported here were run with Python scripts (`src/`, `tools/`). On 2026-12-20, after the experiments, the code was moved into the notebook and the scripts were removed from the current version. They are in the git history, last in commit `d354d5a`, and the commands in `runs/*/run.json` refer to them.

## Research question

How much macro-F1 does a Kazakhstani banknote classifier lose when it is trained on web images and tested on my own phone photos, and can calibrated confidence tell it when to abstain?

## Hypotheses (written and committed BEFORE any experiment)

- **H1.** A fine-tuned ImageNet ResNet18 has higher macro-F1 on my phone photos than the same ResNet18 trained from scratch, and the 95% paired-bootstrap CI of the difference excludes 0.
- **H2.** Both models lose macro-F1 from web validation to phone photos, and the from-scratch model loses more.
- **H3.** Temperature scaling (fitted on validation) lowers ECE on validation, but on phone photos ECE stays clearly higher than on validation. Calibration fitted in-distribution does not fix shift-induced overconfidence.
- **H4.** The abstention threshold chosen on validation for 95% accuracy gives less than 95% accuracy on the answered phone photos.

## Task and classes

6 classes = denomination of a circulating tenge banknote: `500, 1000, 2000, 5000, 10000, 20000`. These are the denominations I had in hand for the phone test set; the choice was made before any training.
Series (older / newer design) and side (front / back) are recorded as metadata, not as classes.

| Split | Source | Role |
|---|---|---|
| train | web images: an open dataset and 10 official pictures without an open licence (`data/web/`, sources in `data/web_sources.csv`) | fitting |
| val | held-out web images, group-aware split | all choices: epochs, lr, temperature, abstain threshold |
| test | **my own phone photos** (`data/test_phone/`, `data/test_meta.csv`) | one pass at the end for the main result; a second pass for the exploratory experiment |

## Labeling rules

General rule: the label is the denomination a careful person can read or recognise **from this image alone**. If they could not, the image is excluded, not guessed.

| Case | Decision |
|---|---|
| Front or back side | Include. Label = denomination; `side` goes in metadata. |
| Older and newer design of the same denomination | Include, same class; `series` goes in metadata. |
| Note partly hidden (fingers, fold, frame edge) | Include if the denomination digits or a design unique to it are visible; otherwise exclude. |
| Several notes in one image | Web: exclude unless all notes are the same denomination. Test: never; one note per photo by protocol. |
| Specimen notes (overprinted "ҮЛГІ / ОБРАЗЕЦ") | Include in web training; they look like the real note. |
| Commemorative notes, pre-2006 designs, coins, fakes, drawings, collages, edited images | Exclude: not the target distribution. |
| Watermarked stock photos | Include if the note itself is fully readable. |
| Strong blur in a phone photo | Include in test if a human can still read the denomination. It is a realistic condition, and the abstain mechanism should catch it. |

Example images for these rules, included and excluded, are in [`docs/labeling_examples/`](docs/labeling_examples/README.md).

## Test-set protocol (phone photos)

- 245 photos: 500 (10), 1000 (17), 2000 (61), 5000 (75), 10000 (64), 20000 (18). `note_id` records the physical note.
- 14 photos had a second note in the frame; it was cropped out before the test set was frozen (`_crop` in `original_name`). Three photos with an unreadable denomination were excluded.
- **Limitation:** many photos are series of the same scene (same floor, same room light), so they are not 245 independent samples: there are 61 scenes (`scene` in `test_meta.csv`). The analysis therefore also reports a bootstrap over scenes. The classes 500, 1000 and 20000 are small, so their F1 is noisy.
- Vary conditions on purpose and record them in `test_meta.csv`:
  - `light`: day (window), indoor (room light), warm_lamp, dim, flash, backlit
  - `angle`: flat (top-down), tilted (~30°), steep (~60°)
  - `background`: plain (table), patterned (carpet, fabric), textured (wood floor), cluttered, hand-held (`hand`)
  - `side`: front / back; `series`; `occlusion`: none / partial
- Privacy: no faces, documents, cards or screens in the frame. `add_phone_photos` in the notebook re-encodes every photo **without EXIF** (no GPS, no device data). Export HEIC photos as JPEG first.
- The test set is committed and pushed **before training**. It is never edited afterwards. A wrong label found later is reported as `label_error` in the failure gallery, not fixed.
- Web sources and phone photos never overlap. `make_split` in the notebook stops with an error on any near-identical pair.

## Training data and sources

Training images come from a public dataset, used with the instructor's approval:

> Yerzhan M., Sadyk U. *Kazakh Banknote Image Dataset*, version 1, Mendeley Data, 2025, https://data.mendeley.com/datasets/gyw87k93yb/1, licence CC BY 4.0. Changes made: subset of folders, images shrunk to 1024 px, EXIF removed.

Each file is checked against the published SHA-256. Most images show several notes of one denomination; the `Mix` folder (several denominations) is not used. These are photos taken by other people, not shop scans, so the shift to my photos is a change of notes, places, cameras and framing.

**New 2000 and 10000 notes.** The dataset has only the old design of these two notes, but most 2000 and 10000 notes in my test set are the new "Saka Style" design. I added 11 official pictures of the new notes (10 after deduplication) (National Bank of Kazakhstan, via its site and news sites; pages in `data/web_sources.csv`). This was decided before any training, knowing which notes are in the test set. The pictures are always in train, never in val. They have no open licence, so the files are not in the repository.

The photos were downloaded once, before training, with `tools/fetch_mendeley.py` and `tools/select_mendeley.py` (commit `d354d5a`). The notebook does not download anything: it reads them from `data/web/`. This folder is not in the repository, so retraining (`RUN_TRAINING`) and `CHECK_SPLIT` need a local copy of it; the reported numbers can be checked without it.

A script for Wikimedia Commons and Openverse was the first plan. It gave no images: the robots.txt of both sites disallows the API paths it needs, and the script respects that.

Every training image has a row in `data/web_sources.csv` (license, author, page URL). There is no synthetic data.

## Method

- **Same architecture in both arms** (ResNet18, 224 px), so the only difference is ImageNet pretraining.
- Same augmentation, epoch budget (40), early stopping (val macro-F1, patience 8), AdamW + cosine LR, sampling balanced by class and, inside a class, by note design (old / new), and cross-entropy without label smoothing (smoothing would confound the calibration study).
- Images are **letterboxed** (padded to a square), never centre-cropped, because banknotes are about 2:1 and a crop cuts off the digits.
- Duplicates (pHash ≤ 4) are removed. Near-duplicates (pHash ≤ 10, same class) and images from the same source page stay in the same split. The Mendeley photos were shot in series, so every 10 consecutive file numbers count as one page.
- **Calibration:** temperature T fitted on val logits by minimising NLL. ECE uses 15 equal-width bins. Reliability diagrams are drawn before and after scaling, for val and phone.
- **Selective prediction:** abstain if `max softmax(z/T) < τ`. τ is the lowest threshold whose answered-set accuracy on **val** is ≥ 95% (maximum coverage at that target). It is then applied unchanged to phone photos.
- **Main comparison:** fine-tuned vs scratch, phone macro-F1, 3 seeds. The 95% CI comes from a paired bootstrap over the same phone photos (10,000 iterations): each iteration averages macro-F1 over seeds, then takes the difference.
- **Domain drop** (val − phone macro-F1): one 95% CI per model, resampling val and phone independently in each iteration.

## How to reproduce

**Check the reported numbers** (about 30 seconds, no GPU needed):

```bash
pip install -r requirements.txt
jupyter notebook tenge_shift.ipynb     # Run All
```

The notebook recomputes macro-F1, the bootstrap intervals, ECE, thresholds and the second experiment from `runs/*/val_logits.npz` and `runs/*/test_logits.npz`, and checks the main ones against `results/`.

**Run the experiment again.** Switches at the top of the notebook:

| switch | what it does |
|---|---|
| `CHECK_SPLIT` | builds the train/val split again and compares it with `data/splits.csv` |
| `RUN_TRAINING` | trains the 6 models into `runs_notebook/`; the reported runs are not overwritten, and the tables below still show the reported runs |
| `RUN_TEST` | runs the new models on the phone photos once and logs the pass |

Training in the notebook gives close, not identical, numbers, because the random order of the augmentations is different. For the exact original code use `git checkout d354d5a` and `run_all.ps1` (Windows) or `run_all.sh`.

Learning rates 1e-4, 3e-4 and 1e-3 were compared on validation with seed 0; the choice is in `configs/default.yaml`.

Every run, including failed ones, is in `experiments/log.csv`. Each test-set pass is in `experiments/test_access.csv`. Each `runs/<id>/` contains `run.json` (exact command and config), `env.json` (library versions, GPU, git commit), `history.csv`, val/test logits, and `test_predictions.csv`. Rows with `notebook` in `run_id` are checks of the notebook code and are not used in the results.

Hardware used: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), CUDA 12.8, driver 573.05, Windows 11. Library versions: `requirements.txt` + `runs/*/env.json`.

## Demo

Trained weights (finetune, seed 0, 45 MB): [`best.pt`](https://github.com/Rafnar1/tenge-shift/raw/weights/best.pt), from the `weights` branch. Put the file into `runs/finetune_resnet18_s0/`.

In the notebook, section 11: `recognise("my_photo.jpg")` shows the answer and its confidence, or says that the model is not sure.

## Results

Full tables: `results/summary.md`, `results/bootstrap.csv`, `results/calibration.csv`, `results/selective.csv`, `results/per_condition.csv`. Mean ± std over 3 seeds.

| model | val macro-F1 (n = 126) | phone macro-F1 (n = 245) | phone accuracy |
|---|---|---|---|
| finetune | 0.995 ± 0.004 | **0.446 ± 0.067** | 0.551 ± 0.080 |
| scratch | 0.813 ± 0.080 | **0.188 ± 0.058** | 0.301 ± 0.123 |

| hypothesis | result |
|---|---|
| H1 finetune > scratch on phone photos | **Supported.** Difference 0.258, 95% CI [0.202, 0.307]; bootstrap over scenes [0.174, 0.311]. |
| H2 both drop, scratch drops more | **Partly.** Both drop: finetune 0.549 [0.499, 0.606], scratch 0.625 [0.565, 0.679]. The gap 0.075 has a CI that includes 0: [-0.002, 0.141], over scenes [-0.023, 0.145]. This interval was added after the test pass, from the saved predictions. |
| H3 temperature lowers ECE on val, phone ECE stays higher | **Partly.** Phone ECE is far above val ECE in all 6 runs. But scaling did not lower val ECE reliably: finetune 0.018 → 0.011, scratch 0.077 → 0.080 (means over seeds). |
| H4 threshold chosen for 95% on val gives < 95% on phone | **Supported.** Accuracy on answered phone photos is 0.17-0.75 in the 6 runs. |

Figures: `results/figures/` (reliability, coverage, confusion).

Report: `docs/report.pdf` (source: `docs/report.html`). Slides: `docs/slides.pdf`.

Test access: one pass for these results; the second row in `experiments/test_access.csv` is the second experiment below. The run logs say `no-git` because git was not on PATH in that shell; the code and config of all final runs are commit `7b6ca28`, pushed before they started.

## Negative result

Temperature scaling can do harm. Finetune seed 1 had 100% validation accuracy, so the NLL has no finite optimum and the fit returned T = 0.04. Validation ECE became 0.000, but on phone photos mean confidence rose from 0.82 to 0.99 at 0.555 accuracy, and ECE went from 0.283 to 0.440. An easy validation set cannot calibrate a model for shifted photos. I keep this run as it is.

## Second experiment: stronger augmentation (exploratory)

**Designed after the main test results were known, so this is not a clean test result.** The main result above stays the main result. The first augmentation never made notes smaller, rotated by at most 15° and had no blur, while my photos have small, turned and blurred notes. `configs/aug2.yaml` adds zoom-out (scale 0.35-1, p = 0.5), rotation by any angle and Gaussian blur (p = 0.3); data, models, lr and seeds are the same (`docs/augmentation_v2.png`). One setting was tried. It uses a second pass over the phone photos, logged in `experiments/test_access.csv`.

| model | val macro-F1, first → second | phone macro-F1, first → second | phone accuracy, first → second | phone macro-F1 change, 95% CI (photos) | 95% CI (scenes) |
|---|---|---|---|---|---|
| finetune | 0.995 → 0.980 | 0.446 → **0.564 ± 0.101** | 0.551 → 0.664 | +0.118 [0.073, 0.164] | [0.061, 0.166] |
| scratch | 0.813 → 0.713 | 0.188 → **0.230 ± 0.072** | 0.301 → 0.283 | +0.042 [0.002, 0.082] | [-0.016, 0.091] |

- Finetune improved on phone photos. For scratch the change is not clear: the scene interval includes 0 and accuracy went down.
- Validation went down for both while phone macro-F1 went up, so this validation set would not have chosen the second augmentation.
- Finetune still beats scratch: 0.334 [0.281, 0.381]. The H2 gap still includes 0: 0.067 [-0.015, 0.134].
- The drop from validation to phone is still large for finetune: 0.416 [0.368, 0.474].
- Two patterns did not repeat in every run. Scratch seed 1 has lower ECE on phone (0.051) than on validation (0.081). Scratch seed 2 is 100% right on answered phone photos, but it answers only 2 of 245.

Tables: `results_aug2/` (change: `results_aug2/aug_comparison.csv`).

Commit hashes: commit messages were edited on 2026-12-20 (content and dates unchanged), so runs logged as `b5ed2ae` are commit `18922c0`.

## Repository layout

```
tenge_shift.ipynb   all the code with explanations
configs/            default.yaml (main experiment), aug2.yaml (second experiment)
data/               web_sources.csv, splits.csv, duplicates.csv, test_phone/<class>/, test_meta.csv
experiments/        log.csv, test_access.csv
runs/<id>/          outputs of every run (weights not committed); runs_aug2/ for the second experiment
results/            tables, summary.md, figures/; results_aug2/ for the second experiment
docs/               report, slides
```

