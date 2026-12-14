# Amharic POS Tagger (Supervised First-Order HMM + Log-Space Viterbi)

Course: Natural Language Processing (`TSC-7261`), Addis Ababa University  
Dataset: Walta Information Center (`wic.vert.gz`) & General-Purpose Amharic Corpus (`GPAC.txt`)

## 1. Environment Setup

Python 3 + `NumPy`, `pandas`, `Matplotlib`, `Seaborn`, and `scikit-learn` (metrics only — no HMM/POS libraries are used for training or decoding).

```bash
uv venv .venv --python python3
source .venv/bin/activate
uv pip install numpy pandas matplotlib seaborn scikit-learn
```

Place raw datasets inside `data/raw/`:
- `data/raw/wic.vert.gz`
- `data/raw/GPAC.txt`

## 2. One-Command Full Reproduction

Retrains everything from raw `wic.vert.gz` and `GPAC.txt` (`seed = 42`), saves model parameters to `models/`, and reproduces every table, heatmap, worked trace, test metric, and GPAC output in `outputs/`:

```bash
python src/main.py
```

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
- **4. Integrated POS Tagger (loads saved parameters from `models/`, no retraining):**
  - Web GUI (recommended for live demo):
    ```bash
    python src/tagger.py --gui
    ```
  - Single sentence from CLI:
    ```bash
    python src/tagger.py --text "ሰውሰራሽ አስተውሎት በዘመናዊው አለም ፈጣን ለውጥ እያመጣ ይገኛል።"
    ```
  - Interactive CLI prompt / 5 non-WIC demo sentences:
    ```bash
    python src/tagger.py
    python src/tagger.py --demo5
    ```
- **5. Held-out WIC Test evaluation + Most-Frequent-Tag baseline:**
  ```bash
  python src/evaluate.py
  ```
- **6. GPAC extraction, auto-tagging (500 sentences) & manual scoring:**
  ```bash
  python src/gpac_apply.py
  # After filling Annotator_Tag / annotator_Tag_2 / Adjudicated_Gold_Tag in outputs/gpac/gpac_manual_25.tsv:
  python src/gpac_apply.py --score-manual
  ```

## 4. Repository Layout

```text
amharic-pos-hmm/
├── data/
│   ├── raw/                  # wic.vert.gz, GPAC.txt (gitignored)
│   └── processed/            # train.tsv, val.tsv, test.tsv
├── models/                   # hmm_model.npz (full pi/A/B), hmm_meta.json
├── outputs/                  # Organized per-component deliverables:
│   ├── preprocessing/        # summary.csv, tag_inventory.csv, preprocessing_log.json
│   ├── hmm/                  # pi.csv, A_matrix.csv, A_heatmap.png, B_top_words.csv, validation_tuning.csv
│   ├── viterbi/              # demos_and_underflow.json (compact trace verification, underflow & 3+ demos)
│   ├── tagger/               # demo_5_sentences.md
│   ├── evaluation/           # per_tag_metrics.csv, baseline_comparison.csv, confusion_matrix_norm.csv, confusion_matrix.png, results.json
│   ├── gpac/                 # gpac_500_tagged.tsv, gpac_stats.json, gpac_manual_25.tsv, gpac_manual_eval.json
│   └── error_analysis/       # error_analysis.md
├── report/                   # Technical report (Markdown + LaTeX)
├── src/
│   ├── text_norm.py          # Shared normalization, tokenization, <UNK> bucketing
│   ├── preprocess.py         # WIC vertical parser & article split
│   ├── train_hmm.py          # MLE counting, smoothing, validation tuning
│   ├── viterbi.py            # From-scratch log-space Viterbi + demos
│   ├── tagger.py             # CLI + local Web GUI
│   ├── tagger_ui.html        # Web GUI frontend
│   ├── evaluate.py           # Test evaluation & MFT baseline
│   ├── gpac_apply.py         # GPAC extraction, tagging & manual scorer
│   └── main.py               # One-command full pipeline runner
└── README.md
```
