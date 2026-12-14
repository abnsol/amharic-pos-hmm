# Amharic POS Tagger (Supervised First-Order HMM + Log-Space Viterbi)

Course: Natural Language Processing (`TSC-7261`), Addis Ababa University  
Dataset: Walta Information Center (`wic.vert.gz`) & General-Purpose Amharic Corpus (`GPAC.txt`)

## 1. Environment Setup

Run from the repository root. The tagger uses NumPy for the HMM and Viterbi, Matplotlib/Seaborn for plots and scikit-learn for metrics only. No HMM or POS library is used.

```bash
uv venv .venv --python 3.9
source .venv/bin/activate
uv pip install numpy==2.0.2 pandas==2.3.3 matplotlib==3.9.4 seaborn==0.13.2 scikit-learn==1.6.1
```

The recorded run used Python 3.9.6. For a full run, place the two course datasets in `data/raw/`:
- [WIC](https://nlp.fi.muni.cz/projects/habit/download/wic.vert.gz) → `data/raw/wic.vert.gz` (keep compressed)
- [GPAC](https://drive.google.com/file/d/1jEOAORylTBAiNKes_JerD6gFF7cnLFyr/view?usp=sharing) → `data/raw/GPAC.txt` (1,063,098,071 bytes)

**Keep [gpac_manual_25.tsv](outputs/gpac/gpac_manual_25.tsv).** This tracked file is a fixed human-labeled input, not a generated template. Both sampling and scoring require exactly 25 distinct sentences after normalization. The pipeline verifies that they occur in GPAC, excludes them from the 500 automatic examples, and scores only adjudicated labels. It never rewrites this file.

## 2. One-Command Full Reproduction

With the inputs above, one command regenerates the processed splits, model, tables, plots, worked trace, demos, WIC scores and GPAC predictions and scores. The [report](report/technical_report.md) and [error analysis](outputs/error_analysis/error_analysis.md) are written interpretations of these results.

```bash
python src/main.py
```

Seed 42 fixes the article split and the GPAC shuffle. Only training sentences contribute counts. The validation set selects the unknown-word strategy, threshold and smoothing by token accuracy. Use `python src/train_hmm.py` for validation experiments; do not use test or GPAC scores to choose settings.

In [results.json](outputs/evaluation/results.json), `by_training_frequency` compares HMM and full MFT on identical tokens. Their usual “unknown” categories differ: with `k=1`, the HMM groups singletons with unseen words, but full MFT remembers them.

## 3. Running Individual Components

*(Assuming `.venv` is activated with `source .venv/bin/activate`.)*

- **1. Preprocessing & article-level 80/10/10 split:**
  ```bash
  python src/preprocess.py
  ```
- **2. HMM MLE parameter estimation, add-α smoothing & validation tuning:**
  ```bash
  python src/train_hmm.py
  ```
- **3. Viterbi verification, underflow demo & 3+ Amharic sentences:**
  ```bash
  python src/viterbi.py
  ```
  The worked example uses a three-tag teaching HMM, not the trained 31-tag model. The JSON includes the parameter tables, scores, backpointers, final argmax and reverse path. The 110-token stress test joins two validation sequences for numerical illustration only.
- **4. Integrated POS Tagger (loads saved parameters from `models/`, no retraining):**
  WIC supplies token boundaries. The CLI, GUI and GPAC share a raw tokenizer and use WIC normalization, but cannot reproduce every WIC boundary. For example, WIC can treat a multiword span or a slash-separated number like `በ1993/94` as one token. The raw tokenizer splits the latter into `በ1993`, `/` and `94`.
  - Web GUI (recommended for live demo):
    ```bash
    python src/gui/tagger.py --gui
    ```
    Select any of the five examples, or enter an Amharic sentence and press **Tag sentence** (Ctrl/⌘ + Enter). Each word sits above its predicted WIC tag. A sand-colored dot marks unknown words. Expand **Viterbi path** to see the exact `<UNK_…>` mappings, previous tags and log scores.

    The GUI works offline. [Inter](https://fontsource.org/fonts/inter) is used for controls and tags, [Noto Serif Ethiopic](https://fontsource.org/fonts/noto-serif-ethiopic) for Amharic text and [JetBrains Mono](https://fontsource.org/fonts/jetbrains-mono) for log scores. The fonts and licenses are bundled in [src/gui/fonts](src/gui/fonts/).
  - Single sentence from CLI:
    ```bash
    python src/gui/tagger.py --text "ሰውሰራሽ አስተውሎት በዘመናዊው አለም ፈጣን ለውጥ እያመጣ ይገኛል።"
    ```
  - Interactive CLI prompt / 5 non-WIC demo sentences:
    ```bash
    python src/gui/tagger.py
    python src/gui/tagger.py --demo5
    ```
- **5. Held-out WIC Test evaluation + Most-Frequent-Tag baseline:**
  ```bash
  python src/evaluate.py
  ```
- **6. GPAC extraction, auto-tagging (500 sentences) & manual scoring:**
  ```bash
  python src/gpac_apply.py
  python src/gpac_apply.py --score-manual
  ```
