# Does a Dengue Model Travel?

**CSE445 Machine Learning · North South University · Group 5**

If a dengue model is trained on routine blood-count features at one Bangladeshi site, does it still work at other sites?
This project uses only **age, sex, platelet count and white-cell count (no NS1 test)** and compares four datasets from Bangladesh.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/raid4h/dengue-model-travel/blob/main/Group5_Dengue_Final.ipynb)

---

## Headline findings

- **Logistic regression travels; tree models do not.** Mean AUC for logistic regression goes from 0.925 (same hospital) to 0.922 (new hospital), a drop of only 0.003. Random forest and XGBoost lose about 0.073 and 0.081, and their worst cross-hospital cases fall to 0.685 and 0.664.
- **SHAP shows why:** the tree models learn hospital-specific platelet cut-offs.
- **Fixed decision thresholds do not transfer** between hospitals.
- **A small local reset helps:** recalibrating with about 100 patients from the new hospital restores recall.

None of these results would mean anything without trustworthy data. The raw files contain copied, scrambled and impossible rows, and Section 1 below is what makes the rest of the notebook valid.

---

## Section 1–2 — Data audit, cleaning and preparation (Tahmina Faiza Mahmud Raidah)

**This is the foundation of the whole project.** Every model, SHAP plot and calibration result in Sections 3–6 starts from the files produced here. I audited the raw data, removed rows that are not real patients, harmonised the four datasets into one format, built the features, and prepared the train/test split.

### 1. Data audit: finding rows that are not real patients

Before cleaning, I checked each raw file row by row. Several files had blocks of rows that were copies or generated values rather than real patient records:

| Site | Raw rows | Found | After audit | After cleaning |
|---|---:|---|---:|---:|
| **Jamalpur** | 1,523 | Rows 0–251 genuine. Rows 252–522 (271) are copies with mixed-up labels (the label differs from the source row in 121 of 271). Rows 523–1,522 (1,000) look random (3-decimal platelet values). | 252 | **251** |
| **Dhaka hospitals** | 1,329 | A block of 590 rows made of fixed-factor copies and reused blood values, plus 33 rows repeating the same five blood values and 3 double-entered patients. | 703 | **675** (28 impossible values removed) |
| **Munshiganj** | 1,018 | Looks simulated. Kept, but flagged. | 1,018 | **1,018** |
| **Dhaka 36 areas** | 1,000 | No block problems found. | 1,000 | **1,000** (999 in the de-duplicated combined file used by the cross-hospital analyses) |

Combined cleaned dataset: **2,944 rows × 6 columns**.

### 2. Cleaning and harmonisation

- Removed exact duplicates, empty rows and junk values.
- Range rules: age 0–110; platelets and WBC ≥ 1 (thousands per µL); HCT 10–70; RBC 1–9.
- Dropped constant columns and columns more than 50% empty.
- Dropped NS1/IgG/IgM from the Dhaka 36-areas data so that **no model can see NS1**.
- Dhaka hospitals label = NS1 result.
- Harmonised units (platelets and WBC converted to thousands per µL when the median was above 1,000).
- Standardised coding: sex 1 = male; dengue 1 = positive.

### 3. Feature engineering

`log_platelets`, `log_wbc`, `plt_wbc_ratio`, `low_platelets` (< 100) and `low_wbc` (< 4).

### 4. Train/test split and leak-free scaling

- Stratified **80/20 split, seed 42**: Jamalpur 200/51, Dhaka hospitals 540/135, Munshiganj 814/204, Dhaka 36 areas 800/200 (train/test).
- `StandardScaler` and `OneHotEncoder` inside a `ColumnTransformer` (`make_preprocessor`), **fitted on training rows only**, so no information from test patients leaks into training.
- This split and preprocessing pipeline is saved in `prepared/` and available for reuse. Sections 3–6 use their own cross-validation protocols (see the table below).

### 5. Exploratory data analysis (Section 2)

Per-site charts of age, sex, platelets, WBC and class balance, saved to `figures/`. These make the site differences visible before any model is trained, which is the whole point of the project.

### Outputs written by my sections

| Folder | Contents |
|---|---|
| `cleaned/` | Cleaned CSV per site and the combined file |
| `prepared/` | Train/test splits and the preprocessing pipeline |
| `figures/` | EDA charts |

---

## Rest of the team

| Section | Member | Work |
|---|---|---|
| 3 | Urbana Andalib | Within-hospital models |
| 4 | Rimi Sarker | Cross-hospital evaluation and data audit |
| 5 | Natasha Anwar | SHAP explainability |
| 6 | Rhidita Rahman | Calibration, uncertainty and NS1 fallback |

Model settings used by the team: random forest 300 trees; XGBoost 300 trees, depth 4, learning rate 0.05; repeated stratified 5×5 cross-validation (seed 42); nested tuning with `RandomizedSearchCV` (15 iterations, inner 3-fold, outer 5-fold).

---

## How to run it

The notebook runs in **Google Colab**; you do not need to install anything.

1. Download the four CSV files from the `data/` folder of this repository. Keep the filenames exactly as they are.
2. Click the **Open in Colab** badge above (or open Colab, choose **File → Open notebook → GitHub**, and paste this repository's link).
3. In Colab, click the **folder icon** on the left to open the file panel. Drag the four CSV files into it (into `/content`, not into a sub-folder).
4. Click **Runtime → Run all**.

Sections 1–2 (my part) finish in a few minutes. Sections 3–6 involve repeated cross-validation, tuning and SHAP, and take much longer.

Alternatively, put the four CSVs in a Google Drive folder named `CSE445-dengue` and run the notebook; it will mount Drive and find them.

Results and figures are saved to `dengue_project/` (file-panel route) or inside your `CSE445-dengue` folder (Drive route).

### Required raw files

- `Dengue Fever Hematological Dataset.csv` (Jamalpur)
- `Dengue Hematology Dataset_bd.csv` (Dhaka hospitals)
- `Dengue_clinical_dataset.csv` (Munshiganj)
- `dataset-AYDoYV.csv` (Dhaka 36 areas)

---

## Repository contents

```
├── Group5_Dengue_Final.ipynb   # the single notebook (Sections 0–6)
├── README.md
├── data/                       # the four original raw CSV files, unmodified
└── report/                     # project report (PDF)
```

---

## Data sources

All four datasets are public datasets on Mendeley Data. They are included unmodified so the notebook can reproduce the cleaning; **all credit for the raw data belongs to the original authors**, and each dataset keeps its own licence (check each dataset page before reusing).

1. Thakur & Nasrin — Dhaka hospitals — doi:[10.17632/jsbmtk8hty.4](https://doi.org/10.17632/jsbmtk8hty.4)
2. Ahmad & Akter — Dhaka 36 areas — doi:[10.17632/zdtc3n6xv2.5](https://doi.org/10.17632/zdtc3n6xv2.5)
3. Nirob et al. — Jamalpur — doi:[10.17632/6fsrsk3mb8.2](https://doi.org/10.17632/6fsrsk3mb8.2)
4. Rachin & Kholilullah — Munshiganj — doi:[10.17632/673swz9tb4.1](https://doi.org/10.17632/673swz9tb4.1)

## Caveat

This is a university course project on public datasets. It is not a clinical tool and should not be used for diagnosis.

## License

MIT — see [LICENSE](./LICENSE).
