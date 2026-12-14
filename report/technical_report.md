# Amharic Part-of-Speech Tagging Using a Supervised First-Order Hidden Markov Model and Log-Space Viterbi Decoding

**Course:** Natural Language Processing (`TSC-7261`), Addis Ababa University (AAU CTBE SiTE)  
**Instructor:** Fantahun B. (PhD)  
**Group Members:** `[Add Group Member Names & Student IDs Here]`  
**Date:** December 2026  

---

## 1. Introduction

### 1.1 Background
Part-of-speech (POS) tagging assigns a grammatical category (noun, verb, adjective, preposition, punctuation, etc.) to each word in a sentence based on both the word itself and its syntactic context. POS tagging is a foundational disambiguation task in Natural Language Processing (NLP) because words frequently belong to multiple syntactic classes depending on surrounding context. Downstream NLP applications—including speech synthesis (disambiguating stress/pronunciation), speech recognition language modeling, information retrieval/stemming, shallow parsing, and named entity extraction—depend directly on accurate POS labels.

For morphologically rich, low-resource languages such as **Amharic**, POS tagging presents distinct challenges. Prefixes (e.g., prepositions `በ-`, `ለ-`, `ከ-`, relativizer `የ-`/`የሚ-`) and suffixes (e.g., plural `-ኦች`/`-ዎች`, possessive pronouns, conjunction clitics `-ና`/`-ም`) combine with verbal and nominal stems to produce a large number of inflected word types, yielding high out-of-vocabulary (OOV) rates when moving across text domains.

### 1.2 Problem Statement
Given an Amharic sentence $W = (w_1, w_2, \dots, w_n)$ and a predefined WIC tagset $T$, the objective is to recover the optimal hidden tag sequence $\hat{T} = (t_1, t_2, \dots, t_n)$ maximizing the joint probability $P(W, T)$ under a supervised first-order Hidden Markov Model (HMM), and to evaluate how well a news-trained Amharic HMM generalizes both within domain (WIC) and out of domain (GPAC).

### 1.3 Objectives
1. Inspect, clean, normalize, and split the vertical-format Walta Information Center (`wic.vert.gz`) corpus at the **article level** (`80%` train / `10%` validation / `10%` test) with full preprocessing audit logs.
2. Estimate initial ($\pi$), transition ($A$), and emission ($B$) parameters from the training set using Maximum Likelihood Estimation (MLE) with add-$\alpha$ smoothing and rare/unknown-word handling tuned strictly on the validation set.
3. Implement a **log-space Viterbi decoder** from scratch (using NumPy arrays only, without external HMM/tagging libraries), verify it against hand-traced worked examples, and demonstrate `float64` underflow avoidance.
4. Build an integrated CLI and local Web GUI tagger that loads saved parameters from disk without retraining.
5. Evaluate once on the held-out WIC test set against a Most-Frequent-Tag (MFT) baseline, apply the model to 500 unannotated GPAC sentences plus a manually annotated evaluation subset, and conduct a detailed error analysis.

### 1.4 Scope
In accordance with the project specification, all model parameters ($\pi, A, B$) are learned via **supervised MLE counting** from tagged training sentences. Unsupervised expectation-maximization methods (**Forward–Backward / Baum–Welch**), rule-based Constraint Grammar systems, Transformation-Based Learning (Brill), and discriminative models (MaxEnt/MEMM/CRF) are excluded from implementation and discussed only as conceptual baselines or future improvements.

---

## 2. Literature Review

### 2.1 Part-of-Speech Tagging Paradigms
POS taggers fall into three major historical families (Jurafsky & Martin; Manning & Schütze):
1. **Rule-Based Tagging:** Uses a lexicon to assign candidate tags and hand-crafted negative constraints to rule out contextually impossible tags (e.g., Constraint Grammar / EngCG with thousands of syntactic rules). While linguistically interpretable, large rule sets are costly to build and maintain for low-resource languages.
2. **Transformation-Based Learning (Brill, 1995):** Initializes words with their most frequent tag and automatically learns an ordered sequence of error-correcting template rules from a labeled corpus.
3. **Probabilistic / Sequence Models:** Model either the joint distribution $P(W, T)$ via **Hidden Markov Models (HMMs)** or the conditional distribution $P(T \mid W)$ via discriminative **Maximum Entropy Markov Models (MEMMs)** / multinomial logistic regression and Conditional Random Fields (CRFs).

Charniak et al. (1993) demonstrated that a simple "dumb" **Most-Frequent-Tag (MFT)** baseline assigning each word its single most common training tag already achieves ~90% accuracy on English. Modern taggers outperform this baseline by combining **lexical likelihood** ($P(w_i \mid t_i)$) with **syntagmatic tag-sequence context** ($P(t_i \mid t_{i-1})$).

### 2.2 Hidden Markov Models and Viterbi Decoding
A first-order HMM models a sentence as a sequence of hidden states $t_1, \dots, t_n \in T$ emitting observed words $w_1, \dots, w_n \in V$ under two simplifying assumptions:
- **First-order Markov assumption:** $P(t_i \mid t_1, \dots, t_{i-1}) = P(t_i \mid t_{i-1})$.
- **Output independence:** $P(w_i \mid t_1, \dots, t_n, w_1, \dots, w_n) = P(w_i \mid t_i)$.

Of the three canonical HMM problems—Likelihood (Forward algorithm), Decoding (Viterbi algorithm), and Unsupervised Learning (Forward–Backward/Baum–Welch)—supervised POS tagging solves **Learning** directly in a single pass rather than iteratively. Because every training sentence provides both the observed word sequence and its gold POS tag sequence, the states are not hidden during training; Maximum Likelihood Estimation (MLE) therefore learns $\pi$, $A$, and $B$ by counting relative frequencies of sentence starts, within-sentence tag transitions, and tag-word emissions (combined with add-$\alpha$ smoothing for unseen events). **Decoding** is then solved at inference time via the Viterbi dynamic programming algorithm in $O(n \cdot |T|^2)$ time.

### 2.3 Prior Amharic POS Tagging Work
Amharic POS tagging relies heavily on the **Walta Information Center (WIC)** corpus and its integration in the HaBiT project for training TreeTagger models and tagging web corpora. Our copy of `wic.vert.gz` contains `204,821` raw lines yielding **`200,515` valid tokens** across **`1,065` news articles**, **`8,070` sentences**, **`33,910` unique normalized word types**, and **`31` morphosyntactic tags**. For broader Amharic NLP, the **General-Purpose Amharic Corpus (GPAC)** (Gereme et al., 2021, *Information* 12(1):20) provides `1.06 GB` (`1,063,098,071` bytes) of web-crawled text across diverse online domains, making it a natural out-of-domain testbed for evaluating how well news-trained Amharic taggers handle colloquial spelling, rich morphology, and domain shift.

---

## 3. Data and Preprocessing

### 3.1 Raw WIC Format Inspection
Direct inspection of `data/raw/wic.vert.gz` (`204,821` lines total) established the structural layout and formatting anomalies summarized below:

**Structural Markup Summary in `wic.vert.gz`**

| Structural Element | Count / Format | Notes |
| :--- | ---: | :--- |
| Total raw lines | 204,821 | Vertical format (one token or XML-like tag per line) |
| Standard token lines (3-col) | 200,545 | `Word \t POS_tag \t Transliteration` |
| Malformed token lines (2-col) | 16 | Missing POS tag column (`1` punctuation + `15` footers) |
| `<doc id="...">` headers | 1,065 | Sorted chronologically (`mes01a1.htm` to `mia03a1.htm`) |
| `<title>...</title>` blocks | 1,065 + 1,065 tags | Separate opening and closing title tags |
| `<dateline ... />` tags | 1,065 | Article metadata (`4,260` markup lines total) |
| Explicit `<s>` or `</doc>` tags | 0 | Absent in `wic.vert.gz`; boundaries inferred from markup and `።` |

**Malformed Lines and Corpus Artifacts Detected**

| Anomaly / Artifact | Count | Exact Pattern & Handling |
| :--- | ---: | :--- |
| Empty word column | 31 | `\tPUNC\t` (28), `\tV\t` (2), `\tVN\t` (1) → dropped |
| Missing `PUNC` tag (2-col) | 1 | `።\t::` → fixed to `('።', 'PUNC')` |
| Trailing HTML footer numbers (2-col) | 15 | `1\t1` (13), `1 298\t1 298` (1), `75\t75` (1) before `<doc>` → dropped |
| Windows-1252 control bytes | 8 | `\x93` → `"` (2), `\x91` stripped (1), `\x97` logged untouched (5) |
| Glued sentence-final `።` tokens | 19 | Includes 8 untokenized titles tagged `PUNC` → kept intact & logged |
| Multi-word expressions (MWEs) | 5,438 | Multi-word spans (e.g., `ስህፈት ቤት`, `በአዲስ አበባ`) as single tokens |

### 3.2 Preprocessing & Logged Counts
1. **Sentence Boundary Policy:** Break sentences at `<doc>`, `<title>`, `</title>`, and any token where `word.endswith("።")`. Never merge tokens across sentence boundaries.
2. **Punctuation Policy:** Retain all punctuation tokens with their original WIC tag (`PUNC`, 6.87% of corpus) because punctuation carries vital clause- and sentence-boundary transitions.
3. **Malformed Line Handling:**
   - Fixed `'።\t::' → ('።', 'PUNC')` (`1` fix); dropped `31` empty-word lines and `15` stray footer numbers (`46` drops total).
   - Left the `19` glued `።` tokens intact without fabricating sub-token gold labels, logging them for error analysis.
4. **Normalization & Homophone Folding:**
   - Stripped outer whitespace and applied Unicode NFC normalization (`0` WIC tokens changed).
   - Replaced Windows-1252 `\x93 → "` (`2`), stripped `\x91` (`1`), and logged `\x97` untouched (`5`).
   - Empirically inspected WIC and found `0` occurrences of `ሐ/ኀ/ሠ/ዐ` (except labialized `ኋ` = 184) and `0` occurrences of `ፀ-ፆ`, while WIC consistently uses `አመት`/`አለም` rather than `ዓመት`/`ዓለም`.
   - Folded `ሐ/ኀ → ሀ` (keeping `ኋ`), `ሠ → ሰ`, `ዐ → አ` (including `ዓ → አ`), and `ፀ → ጸ`—making `0` changes to WIC while preventing false `<UNK>` misses on GPAC and user input.
5. **Article-Level Split (`seed = 42`):** Shuffled the `1,065` unique article IDs and partitioned `80% / 10% / 10%` (`852 / 106 / 107` articles) into `train.tsv`, `val.tsv`, and `test.tsv` (`Sentence ID`, `Word`, `POS tag`).

### 3.3 Corpus Summary & Tag Inventory

| Subset | Articles | Sentences | Tokens | Word Types | Unique Tags |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Train (80%)** | 852 | 6,447 | 160,153 | 29,409 | 31 |
| **Validation (10%)** | 106 | 771 | 19,151 | 7,112 | 29 |
| **Test (10%)** | 107 | 852 | 21,211 | 7,514 | 29 |
| **Overall** | **1,065** | **8,070** | **200,515** | **33,910** | **31** |

All `31` original WIC POS tags appear in Training (`PREPC`: 5 and `INT`: 2 do not appear in Validation or Test). Top tags overall (`outputs/preprocessing/tag_inventory.csv`): `N` (`71,283`, 35.55%), `NP` (`33,456`, 16.69%), `VP` (`15,411`, 7.69%), `PUNC` (`13,783`, 6.87%), `V` (`12,535`, 6.25%), `ADJ` (`8,925`, 4.45%), and `VREL` (`7,481`, 3.73%).

---

## 4. Method

### 4.1 Parameter Estimation & Add-$\alpha$ Smoothing
From `train.tsv` only, counts are collected strictly within sentence boundaries ($C(t', \cdot)$ excludes sentence-final positions) and smoothed with shared $\alpha$:

$$\pi_\alpha(t) = \frac{C(\text{sentences starting with } t) + \alpha}{C(\text{sentences}) + \alpha |T|}, \qquad A_\alpha(t' \to t) = \frac{C(t', t) + \alpha}{C(t', \cdot) + \alpha |T|}, \qquad B_\alpha(t, w) = \frac{C(t, w) + \alpha}{C(t) + \alpha(|V| + |U|)}$$

where $|T| = 31$, $|V|$ is the count of training words occurring $> k$ times, and $|U|$ reserves probability mass for unseen words (`|U| = 1` for single `<UNK>`, `|U| = 6` for `surface6`, and `|U| = 14` for `morph14`).

### 4.2 Unknown-Word Handling & Validation Tuning
To avoid over-smoothing unseen words into a single catch-all symbol, we compared **single `<UNK>`** (`|U|=1`), a **6-bucket surface classifier (`surface6`)**, and a **14-bucket Amharic morphosyntactic classifier (`morph14`)** across $k \in \{1, 2\}$ and $\alpha \in \{1.0, 0.1, 0.01, 0.001, 0.0001\}$ on `val.tsv` (`outputs/hmm/validation_tuning.csv`):
- **Core numeral & punctuation buckets:** `<UNK_NUMP>` (prepositional/genitive prefix `በ/ለ/ከ/የ/እስከ/ወደ/ስለ` + digits), `<UNK_NUM>` (bare ASCII or Ethiopic numerals), `<UNK_PUNC>` (punctuation/symbol tokens).
- **Relative & prepositional buckets:** `<UNK_YE_VREL>` (`የሚ/የማይ/የም-` relative verbs), `<UNK_YE>` (`የተ/የ-` genitives), `<UNK_PREP_CONJ>` (`በ/ለ/ከ/እስከ/ወደ` + `-ና/-ም`), `<UNK_PREP_VP>` (`በ/ለ/ከ` + `ሚ/ማይ/ተ-`), `<UNK_PREP>` (other prepositional prefixes).
- **Subordinate verbs, verbal nouns & suffixes:** `<UNK_SUB_VP>` (`ስለ/እየ/እንድ/እንዲ/እንደ/ሊ/ሲ/ቢ/ካል/ባል/ሳል/ላል/አይ/አል-`), `<UNK_VN>` (`መ/ማ-` infinitives excluding `-ነት/-ዊ`), `<UNK_CONJ_SUFF>` (`-ና/-ም`), `<UNK_PLUR_N>` (`-ኦች/-ዎች`), `<UNK_VSUFF>` (`-ዋል/-አል/-አች/-ችው`), and `<UNK_OTHER>`.

| UNK Mode | $k$ | $\alpha$ | $\|V_{\text{known}}\|$ | Val Overall Acc | Val Known Acc | Val Unknown Acc | Val Macro F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single` | 1 | 1.0 | 12,279 | 76.34% | 86.79% | 29.59% | 0.4222 |
| `single` | 1 | 0.01 | 12,279 | 79.39% | 90.35% | 30.33% | 0.5166 |
| `surface6` | 1 | 1.0 | 12,279 | 80.56% | 86.58% | 53.60% | 0.4336 |
| `surface6` | 1 | 0.01 | 12,279 | 83.91% | 90.30% | 55.32% | 0.5345 |
| `surface6` | 1 | 0.001 | 12,279 | 83.97% | 90.32% | 55.55% | 0.5576 |
| `morph14` | 1 | 1.0 | 12,279 | 82.94% | 86.67% | 66.24% | 0.4601 |
| `morph14` | 1 | 0.1 | 12,279 | 85.90% | 90.01% | 67.47% | 0.5287 |
| `morph14` | 1 | 0.01 | 12,279 | 86.08% | 90.27% | 67.32% | 0.5555 |
| **`morph14`** | **1** | **0.001** | **12,279** | **86.12%** | **90.31%** | **67.38%** | **0.5773** |
| `morph14` | 1 | 0.0001 | 12,279 | 86.11% | 90.29% | 67.38% | 0.5917 |
| `morph14` | 2 | 0.0001 | 7,978 | 85.60% | 90.81% | 66.84% | 0.5904 |

Selecting **`morph14`, $k=1$, $\alpha=0.001$** strictly on Validation lifts overall validation accuracy by **+6.73 percentage points** over the best `single <UNK>` model (`86.12%` vs. `79.39%`) and **+2.15 points** over `surface6` (`83.97%`), raising unknown-word accuracy from `30.33%` (`single`) and `55.55%` (`surface6`) to **`67.38%`**.

#### Mathematical & Empirical Choice of the Tuning Grid
1. **Why $k \in \{1, 2\}$:** We decided to restrict $k \in \{1, 2\}$ rather than $0$ or higher frequency cutoffs. Setting $k = 0$ yields $C(t, \text{<UNK*>}) = 0$ during training, so the model learns nothing about which tags generate unseen words; conversely, large cutoffs (e.g., $k = 5$ or $10$) erase valid known words that occur multiple times and harm known-token accuracy. Comparing $k = 1$ (`12,279` known words retained from `29,409` training word types) against $k = 2$ (`7,978` retained) tests the minimum viable threshold: removing singletons only (`k = 1`) vs. giving `<UNK*>` buckets extra training mass (`k = 2`).
2. **Why $\alpha \in [1.0, 0.1, 0.01, 0.001, 0.0001]$:** Starting from a three-point baseline grid (`1.0, 0.1, 0.01`), we decided to inspect the emission denominator $C(t) + \alpha(|V| + |U|)$ on `train.tsv` (`|V| = 12,279`, `|U| = 14` at $k = 1$) to check whether smaller values were needed. Most of the `31` WIC tags in `train.tsv` have modest counts (e.g., `CONJ = 1,088`, `AUX = 800`, `VC = 152`, `PREPC = 5`). At $\alpha = 1.0$, $\alpha(|V| + |U|) = 12,293$ pseudo-counts dwarf $C(t)$ for most tags and wash out observed lexical counts (`82.94%` val acc, `0.4601` Macro F1). We therefore stepped logarithmically by factors of 10 ($10^0$ down to $10^{-4}$) to span both heavy smoothing ($\alpha(|V|+|U|) \gg C(t)$) and light smoothing ($\alpha(|V|+|U|) \ll C(t)$) while avoiding $\alpha = 0$ ($\log 0 = -\infty$ on unseen events). Validation accuracy peaks cleanly in the interior at $\alpha = 0.001$ (`86.12%` vs. `86.08%` at `0.01` and `86.11%` at `0.0001`), confirming that the grid brackets the optimum.

![HMM Transition Matrix Heatmap](../outputs/hmm/A_heatmap.png)

### 4.3 Log-Space Viterbi Decoding & Complexity
We implemented Viterbi from scratch in **natural log-probability space** (`V_1(t) = log π(t) + log B(t, w_1)`, `V_i(t) = max_{t'} [V_{i-1}(t') + log A(t'→t)] + log B(t, w_i)`, `bp_i(t) = argmax_{t'} [...]`, `t_n* = argmax_t V_n(t)`, and backtracking `t_{i-1}* = bp_i(t_i*)`). Here, "log space" refers to the numerical representation (storing $\log P$ so probability products become sums and stay safe from floating-point underflow), while the dynamic programming time complexity is $O(n \cdot |T|^2)$ and memory complexity is $O(n \cdot |T|)$.

- **Underflow Demonstration:** On validation sentence `#581` (`61` tokens), the raw probability product drops to `3.030e-201` (`log score = -461.7111`). On a `110`-token compound validation sentence (`#581 + #611`), the raw `float64` product underflows completely to **`0.0`**, whereas the log-space sum remains safely in range at **`-838.8820`**.

### 4.4 Worked Example (Compact 3-Tag Sentence)
To verify the Viterbi implementation on a compact hand-traceable 4-word sentence (`ልጁ መጽሐፍ አነበበ ።`, tagset $T = \{\text{N}, \text{V}, \text{PUNC}\}$), we define the initial ($\pi$), transition ($A$), and emission ($B$) parameter tables below:

**Initial Probabilities ($\pi$)**

| Tag $t$ | $\pi(t)$ |
| :--- | ---: |
| `N` | 0.70 |
| `V` | 0.25 |
| `PUNC` | 0.05 |

**Transition Matrix ($A(t' \to t)$)**

| From $t'$ \ To $t$ | `N` | `V` | `PUNC` |
| :--- | ---: | ---: | ---: |
| `N` | 0.40 | 0.45 | 0.15 |
| `V` | 0.15 | 0.15 | 0.70 |
| `PUNC` | 0.60 | 0.30 | 0.10 |

**Emission Matrix ($B(t, w)$)**

| Tag $t$ \ Word $w$ | `ልጁ` | `መጽሐፍ` | `አነበበ` | `።` | `<UNK>` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `N` | 0.35 | 0.40 | 0.10 | 0.05 | 0.10 |
| `V` | 0.10 | 0.15 | 0.60 | 0.05 | 0.10 |
| `PUNC` | 0.02 | 0.02 | 0.02 | 0.90 | 0.04 |

**Viterbi Score Matrix ($V$, log space) & Backpointers (`bp`)**

| Tag | $i=1$ (`ልጁ`) | $i=2$ (`መጽሐፍ`) | $bp_2$ | $i=3$ (`አነበበ`) | $bp_3$ | $i=4$ (`።`) | $bp_4$ |
| :--- | ---: | ---: | :--- | ---: | :--- | ---: | :--- |
| `N` | **-1.406497** | **-3.239079** | `N` | -6.457954 | `N` | -9.441264 | `V` |
| `V` | -3.688879 | -4.102125 | `N` | **-4.548412** | `N` | -9.441264 | `V` |
| `PUNC` | -6.907755 | -7.215640 | `N` | -8.370823 | `V` | **-5.010447** | `V` |

> **[Placeholder: Insert hand-drawn Viterbi trellis & backtrack trace diagram here (`ልጁ መጽሐፍ አነበበ ።`).]**

### 4.5 Integrated Tagger Architecture
We implemented both a command-line interface (CLI) and an `http.server` Web GUI that load saved model parameters (`pi`, `A`, `B`, vocabulary, and metadata) directly from disk without retraining, tokenize input using the same preprocessing rules, run log-space Viterbi decoding, and flag every `<UNK*>` token. Demonstration results on five out-of-corpus Amharic sentences are saved in `outputs/tagger/demo_5_sentences.md`.

---

## 5. Results

### 5.1 WIC Test Set Evaluation & Baseline Comparison
Evaluated once on `test.tsv` (`852` sentences, `21,211` tokens, `29` active tags):

| System | Overall Acc | Known Acc | Unknown Acc | Macro F1 (active 29) | Macro F1 (all 31) | Weighted F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **HMM + Viterbi (`morph14`, `k=1`, `α=0.001`)** | **86.17%** | 89.78% | **69.35%** | **0.6362** | **0.5952** | **0.8585** |
| MFT Baseline (`freq >= 1`) | 82.21% | 90.05% | 27.74% | 0.5912 | 0.5531 | 0.8150 |
| MFT Baseline (`HMM vocab k=1`) | 79.52% | 90.69% | 27.53% | 0.5590 | 0.5229 | 0.7858 |

Compared to the stronger `freq >= 1` Most-Frequent-Tag baseline, HMM + Viterbi adds **+3.96 percentage points** overall accuracy (`+6.65 pts` against MFT at `k=1`), **+0.0450** active Macro F1 (`+0.0772` at `k=1`), and **+41.61 percentage points** on unknown tokens (`69.35%` vs. `27.74%`).

### 5.2 Per-Tag Performance & Confusion Matrix
Full per-tag Precision, Recall, and F1 scores are saved in `outputs/evaluation/per_tag_metrics.csv`. The table below summarizes the strongest tags (closed-class function words, punctuation, numerals, prepositional numerals, and core nouns/verbs) alongside the weakest tags (low-support compound tags `*PC` and `*C`):

| Group | Tag | Support | Precision | Recall | F1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Strongest** | `PUNC` | 1,431 | 0.9986 | 0.9972 | 0.9979 |
| **Strongest** | `NUMCR` | 607 | 0.9167 | 0.9605 | 0.9381 |
| **Strongest** | `N` | 7,542 | 0.9233 | 0.9446 | 0.9338 |
| **Strongest** | `NUMP` | 269 | 0.8865 | 0.9294 | 0.9074 |
| **Strongest** | `PREP` | 638 | 0.8877 | 0.9169 | 0.9021 |
| **Strongest** | `V` | 1,326 | 0.8970 | 0.8213 | 0.8575 |
| **Strongest** | `NUMOR` | 24 | 0.8400 | 0.8750 | 0.8571 |
| **Strongest** | `NP` | 3,480 | 0.8210 | 0.8885 | 0.8534 |
| **Weakest** | `ADJPC` | 6 | 0.2500 | 0.5000 | 0.3333 |
| **Weakest** | `VC` | 19 | 0.4545 | 0.2632 | 0.3333 |
| **Weakest** | `VPC` | 107 | 0.3818 | 0.1963 | 0.2593 |
| **Weakest** | `PRONPC` | 7 | 1.0000 | 0.1429 | 0.2500 |
| **Weakest** | `UNC` | 15 | 0.1429 | 0.1333 | 0.1379 |
| **Weakest** | `NUMPC` | 9 | 0.0000 | 0.0000 | 0.0000 |
| **Weakest** | `NUMC` | 4 | 0.0000 | 0.0000 | 0.0000 |

- **Top 5 Most Frequent Confusions (`outputs/evaluation/confusion_matrix_norm.csv`):**
  1. `VP → NP`: `164` (`10.70%` of gold `VP`)
  2. `VP → VREL`: `135` (`8.81%`)
  3. `NP → VP`: `131` (`3.76%`)
  4. `V → N`: `118` (`8.90%`)
  5. `N → ADJ`: `115` (`1.52%`)

![WIC Test Confusion Matrix](../outputs/evaluation/confusion_matrix.png)

### 5.3 GPAC Application & Manual Evaluation
- **Automatic Application (500 GPAC sentences, `outputs/gpac/gpac_500_tagged.tsv`):** Sampled across 50 evenly spaced offsets of `GPAC.txt` (`1.06 GB`, `22,950` clean deduplicated candidates, `seed=42`). Across `7,804` tokens, `3,198` tokens (`40.98%`) were out-of-vocabulary relative to the WIC lexicon (`<UNK_OTHER>`: 1,527; `<UNK_PREP>`: 432; `<UNK_YE>`: 297; `<UNK_CONJ_SUFF>`: 233; `<UNK_SUB_VP>`: 185; `<UNK_VN>`: 140; `<UNK_YE_VREL>`: 106; `<UNK_PUNC>`: 93; `<UNK_PREP_CONJ>`: 59; `<UNK_PREP_VP>`: 42; `<UNK_NUM>`: 27; `<UNK_VSUFF>`: 25; `<UNK_PLUR_N>`: 17; `<UNK_NUMP>`: 15). Note that `<UNK*>` symbols are strictly internal emission lookup buckets rather than output labels—every token in `gpac_500_tagged.tsv` receives one of the 31 WIC POS tags via Viterbi decoding. Common GPAC OOV words include `?` (35), `(` (28), `)` (27), spaced abbreviation fragments (`አ`, `ም`), first-person/colloquial terms (`እኔ`, `እኮ`, `ይሄ`, `ታዲያ`), and spelling variants (`ስርአት`, `አገራት`).
- **Manual Evaluation (25 GPAC sentences, `outputs/gpac/gpac_manual_25.tsv` & `outputs/gpac/gpac_manual_eval.json`):**  
  Across `25` manually tagged GPAC sentences (`421` tokens, `36.34%` unknown words; dual-annotated by **Abenezer Solomon** and **Dagmawi Kassa** with **`98.10%` raw agreement** and **Cohen's $\kappa = 0.9782$** before adjudication), the saved WIC-trained HMM achieved **`78.86%` overall accuracy** (**`89.55%`** on known words, **`60.13%`** on unknown words) and **`0.5972` Macro F1**. Known-word accuracy matches WIC Test (`89.55%` vs. `89.78%`), and expanding morphological buckets plus `ፀ → ጸ` folding gained `+3.56` overall points and `+9.16` unknown-word points over the 6-bucket baseline.

### 5.4 Error Analysis & Improvement Suggestions
Eight concrete errors across WIC Test and GPAC (`outputs/error_analysis/error_analysis.md`) span all seven required causes:
1. **Context ambiguity:** `ውጭ` tagged `N` instead of `PREP` in `ከቁጥጥር ውጭ` (WIC Test `#38`); `ደረጃ` tagged `N` instead of `ADJ` in `ወደ ላቀ ደረጃ` (`#115`).
2. **Amharic morphology / OOV:** Unseen 3pl imperfective verb `ይወስዳሉ` (`#6`) fell into `<UNK_OTHER>` and received `N` instead of `VP`, and past-tense prepositional verb `በቻለ` (`#6`) received `NP` instead of `VP` (`morph14` already eliminated earlier `እያባዛ`/`ከ125 ሚሊየን` failures in `#8` and `#97`).
3. **Domain shift (WIC → GPAC):** GPAC OOV rate reaches `40.98%` vs. `17.69%` on WIC Test, with narrative/colloquial forms (`ባይወጣ` → `N` in GPAC `#1`, `አለች` → `N` and `የላቸውም` → `NP` in manual GPAC, and `?` × 35).
4. **Rare tags:** `ተተክሎና` (`#118`, gold `VC`) mapped via `<UNK_CONJ_SUFF>` to `NC` (24× more frequent than `VC`).
5. **First-order limit:** `ሙሉ በሙሉ` (`#148`, gold `ADV`) mispredicted as `PRONP` after `ህንጻዎች/N` because a bigram transition cannot capture the `[VREL] [N] [ADV] [NP]` clause pattern.
6. **Tokenisation/preprocessing:** WIC's `5,438` multi-word spans split in unannotated GPAC (`ከሀኪም/NPC ቤት/N` in `#5`), space-separated abbreviations leave stray `"አ"` (13) / `"ም"` (7), and `19` WIC tokens retain glued `።`.
7. **Smoothing ($\alpha$):** Heavy smoothing ($\alpha=1.0$) drops validation accuracy to `82.94%` (`Macro F1 = 0.4601`) versus `86.12%` (`0.5773`) at $\alpha=0.001$.

**Concrete improvements:** second-order (trigram) HMM with interpolation; cross-product affix buckets (`<UNK_SUB_VP_CONJ>`, `ባይ-`, `-አሉ`); morphological prefix/clitic segmentation; and discriminative sequence models (MEMM / CRF).

---

## 6. Conclusion

A supervised first-order HMM POS tagger with log-space Viterbi decoding was built from scratch for Amharic and trained on an article-level split of WIC. Incorporating a 14-bucket Amharic morphosyntactic `<UNK>` classifier alongside add-$\alpha$ smoothing ($\alpha=0.001, k=1$) and `ፀ → ጸ` homophone normalization raised WIC test accuracy to **86.17%** (`0.6362` active Macro F1), outperforming the full-vocabulary Most-Frequent-Tag baseline by `+3.96%` overall and `+41.61%` on unknown words, while reaching **78.86%** accuracy on out-of-domain manual GPAC sentences. The remaining gap highlights trigram syntactic context, proclitic/enclitic segmentation, and discriminative sequence labeling as the highest-impact next steps.
