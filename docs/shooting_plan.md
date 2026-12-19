# Phone test set: shooting plan

Target: 35 photos per class, 245 total (minimum required: 200 across all 7 classes).

| class | have | still needed |
|---|---|---|
| 200 | 0 | 35 |
| 500 | 0 | 35 |
| 1000 | 0 | 35 |
| 2000 | 4 | 31 |
| 5000 | 8 | 27 |
| 10000 | 3 | 32 |
| 20000 | 0 | 35 |

## Rules for every photo
- **One banknote per photo.** Photos with several notes are excluded: their label is ambiguous for a 7-class classifier.
- Use 2–3 different physical notes per denomination where possible (`note_id` = 5000_a, 5000_b, …), both sides, and old and new design if you can get them.
- No bursts: move the note, the camera or the light between shots, otherwise the photos are near-duplicates.
- No faces, documents, cards or screens in the frame.

## Conditions to cover in each class (about 35 photos)
Spread the photos over these values. Every value should appear several times in every class, so the per-condition table compares like with like.

| factor | values |
|---|---|
| light | day (window) · indoor (room light) · dim (evening, one lamp) · flash |
| angle | flat (top-down) · tilted (~30°) · steep (~60°) |
| background | plain (table) · patterned (carpet, fabric) · textured (wood floor) · hand (held in hand) |
| state | flat note · folded / crumpled (`occlusion: partial`) |

The 15 photos already taken are mostly indoor + flat; take the remaining ones mainly in **dim**, **flash**, **steep** and **hand**.

## Already excluded
4 photos with several notes in one frame (original names ending in …91, …92, …93, …96).
