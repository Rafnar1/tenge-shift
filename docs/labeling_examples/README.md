# Labeling examples

Examples for the rules in the main README ("Labeling rules").

| Rule | Include | Exclude |
|---|---|---|
| Front or back side | `1_side_include_front.jpg`, `1_side_include_back.jpg`: both are 10000 | none: both sides are always kept |
| Older and newer design | `2_design_include_old.jpg`, `2_design_include_new.jpg`: both are 5000 | none: both designs are always kept |
| Note partly hidden | `3_hidden_include.jpg`: "10000" is readable next to the fingers | `3_hidden_exclude.jpg`: the note is closed in the hand |
| Several notes, web | `4_several_include_web_same_class.jpg`: all are 2000 | `4_several_exclude_web_mixed.jpg`: several denominations |
| Several notes, phone test | none: one note per photo | `4_several_exclude_test_before_crop.jpg`: a 2000 note is also in the frame, so it was cropped out before the test set was frozen |
| Strong blur, phone test | `5_blur_include.jpg`: still recognisable as 5000 | `5_blur_exclude.jpg`: the denomination cannot be read |

No image here for three rules:

- **Specimen notes:** used in training, but the pictures have no open licence. Their pages are in `data/web_sources.csv` (`file_id` contains `specimen`).
- **Commemorative notes, coins, fakes, collages** and **watermarked stock photos:** no example is kept.

Sources: files `2_*` and `4_*_web_*` are from Yerzhan M., Sadyk U., *Kazakh Banknote Image Dataset*, version 1, Mendeley Data, 2025, https://data.mendeley.com/datasets/gyw87k93yb/1, CC BY 4.0 (shrunk). All other files are my own phone photos (shrunk, EXIF removed).
