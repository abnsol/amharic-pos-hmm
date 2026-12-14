# Amharic Part-of-Speech Tagging Using a Supervised First-Order Hidden Markov Model and Log-Space Viterbi Decoding

## 1. Introduction

### 1.1 Background
Part-of-speech (POS) tagging assigns a grammatical category (noun, verb, adjective, preposition, punctuation, etc.) to each word in a sentence based on both the word itself and its syntactic context. POS tagging is a foundational disambiguation task in Natural Language Processing (NLP) because words frequently belong to multiple syntactic classes depending on surrounding context. Downstream NLP applications, including speech synthesis (disambiguating stress/pronunciation), speech recognition language modeling, information retrieval/stemming, shallow parsing, and named entity extraction, depend directly on accurate POS labels.

For morphologically rich, low-resource languages such as **Amharic**, POS tagging presents distinct challenges. Prefixes (e.g., prepositions `በ-`, `ለ-`, `ከ-`, relativizer `የ-`/`የሚ-`) and suffixes (e.g., plural `-ኦች`/`-ዎች`, possessive pronouns, conjunction clitics `-ና`/`-ም`) combine with verbal and nominal stems to produce a large number of inflected word types, yielding high out-of-vocabulary (OOV) rates when moving across text domains.

### 1.2 Problem Statement
Given an Amharic sentence $W = (w_1, w_2, \dots, w_n)$ and a predefined WIC tagset $T$, the objective is to recover the optimal hidden tag sequence $\hat{T} = (t_1, t_2, \dots, t_n)$ maximizing the joint probability $P(W, T)$ under a supervised first-order Hidden Markov Model (HMM), and to evaluate how well a news-trained Amharic HMM generalizes both within domain (WIC) and out of domain (GPAC).

### 1.3 Objectives
1. Inspect, clean, normalize, and split the vertical-format Walta Information Center (`wic.vert.gz`) corpus at the **article level** (`80%` train / `10%` validation / `10%` test) with full preprocessing audit logs.
2. Estimate initial (π), transition (A), and emission (B) parameters from the training set using Maximum Likelihood Estimation (MLE) with add-α smoothing and rare/unknown-word handling tuned strictly on the validation set.
3. Implement **log-space Viterbi** from scratch using NumPy arrays, verify the scores and backpointers against a hand calculation, and demonstrate `float64` underflow avoidance.
4. Build an integrated CLI and local Web GUI tagger that loads saved parameters from disk without retraining.
5. Evaluate once on the held-out WIC test set against a Most-Frequent-Tag (MFT) baseline, apply the model to 500 unannotated GPAC sentences plus a manually annotated evaluation subset, and conduct a detailed error analysis.

### 1.4 Scope
In accordance with the project specification, all model parameters ($\pi, A, B$) are learned via **supervised MLE counting** from tagged training sentences. Unsupervised expectation-maximization methods (**Forward–Backward / Baum–Welch**), rule-based Constraint Grammar systems, Transformation-Based Learning (Brill), and discriminative models (MaxEnt/MEMM/CRF) are excluded from implementation and discussed only as conceptual baselines or future improvements.

---

## 2. Literature Review

### 2.1 Part-of-Speech Tagging Paradigms
Rule-based taggers restrict a word’s candidate tags using a lexicon and grammatical constraints. Transformation-based taggers start from a preliminary labeling and learn corrections. Probabilistic taggers such as HMMs instead score complete sequences. An HMM models the joint probability of words and tags; a discriminative model such as a CRF models the tags conditional on the words.

A most-frequent-tag (MFT) baseline ignores context. It is a useful comparison because it shows how far lexical counts alone can go. Our HMM also changes how rare words are represented, so the difference between systems is not a measure of transitions alone.

### 2.2 Hidden Markov Models and Viterbi Decoding
A first-order HMM models a sentence as a sequence of hidden states $t_1, \dots, t_n \in T$ emitting observed words $w_1, \dots, w_n \in V$ under two simplifying assumptions:
- **First-order Markov assumption:** $P(t_i \mid t_1, \dots, t_{i-1}) = P(t_i \mid t_{i-1})$.
- **Output independence:** $P(W\mid T)=\prod_{i=1}^n P(w_i\mid t_i)$. Given the tags, a word’s emission depends only on its own tag.

The gold tags are visible during supervised training, so we estimate the parameters by counting. At inference the tags are hidden. For a fixed sentence, $P(W)$ is constant across candidate paths, so maximizing $P(T\mid W)$ is equivalent to maximizing $P(W,T)$. Viterbi keeps the best path into each state and follows backpointers to recover the whole sequence.

### 2.3 Prior Amharic POS Tagging Work
[Gambäck et al. (2009), Table 3](https://aclanthology.org/W09-0715.pdf#page=6) evaluated Amharic taggers on WIC using ten-fold cross-validation. Their trigram HMM (TnT) achieved 85.56% with the original ELRC tagset, but accuracy differed sharply between known words (90.00%) and unknown words (52.13%). This motivates reporting the two groups separately.

[Tachbelie, Abate & Besacier (2011), Tables 1–2](https://aflat.org/sites/default/files/files/HLTD201109.pdf#page=4) reported TnT accuracy of 83.49% before segmentation and 91.67% after separating attached morphemes. Segmentation also reduced their inventory from 30 to 16 tags. We instead preserve all 31 labels in our WIC copy and split by article. The different units, tagsets and evaluation splits preclude a direct ranking.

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
| Tokens ending in an attached `።` | 19 | Kept as supplied; no fabricated sub-token labels |
| Tokens containing spaces | 5,438 | Spans such as `ስህፈት ቤት` and `በአዲስ አበባ` retained as one token |

### 3.2 Preprocessing & Logged Counts
1. **Sentence boundaries:** With no explicit sentence tags, infer boundaries at `<doc>`, `<title>`, `</title>` and tokens ending in `።`. Never count transitions across those boundaries.
2. **Punctuation:** Retain punctuation with its original WIC label, usually `PUNC` (6.87% of all tokens). Five standalone `።` carry other labels and are not relabeled.
3. **Malformed Line Handling:**
   - Fixed `'።\t::' → ('።', 'PUNC')` (`1` fix); dropped `31` empty-word lines and `15` stray footer numbers (`46` drops total).
   - Left the `19` glued `።` tokens intact without fabricating sub-token gold labels, logging them for error analysis.
4. **Normalization & Homophone Folding:**
   - Stripped outer whitespace and applied Unicode NFC normalization (`0` WIC tokens changed).
   - Replaced Windows-1252 `\x93 → "` (`2`), stripped `\x91` (`1`), and logged `\x97` untouched (`5`).
   - Folded `ሐ/ኀ → ሀ` (keeping `ኋ`), `ሠ → ሰ`, `ዐ → አ` (including `ዓ → አ`), and `ፀ → ጸ`. This changed no WIC tokens, but maps raw spelling variants such as `ዓመት` to WIC’s `አመት`.
5. **Article-Level Split (`seed = 42`):** Shuffled the `1,065` unique article IDs and partitioned `80% / 10% / 10%` (`852 / 106 / 107` articles) into `train.tsv`, `val.tsv`, and `test.tsv` (`Sentence ID`, `Word`, `POS tag`).

Each [article ID](../outputs/preprocessing/article_ids.csv) belongs to one split. However, [10 test sentences (189 tokens)](../outputs/preprocessing/preprocessing_log.json) repeat the exact word sequences of sentences in other training articles. Five validation sentences (71 tokens) repeat training text and two test sentences (30 tokens) repeat validation text. The official scores use the fixed article split. Excluding exact training matches from the [same test predictions](../outputs/evaluation/results.json) gives 18,123/21,022 correct (86.21%), versus 86.17% overall.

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

### 4.1 Parameter Estimation & Add-α Smoothing
The training set contributes 6,447 sentence starts, 160,153 emissions and 153,706 within-sentence transitions (tokens minus sentences). Initial counts estimate how often each tag starts a sentence. Transition counts estimate which tag follows a given tag, excluding positions without a successor. Emission counts estimate which words a tag generates, not which tag a word takes. We add the same $\alpha$ to each possible outcome before normalizing:

$$\pi_\alpha(t) = \frac{C(\text{sentences starting with } t) + \alpha}{C(\text{sentences}) + \alpha |T|}$$

$$A_\alpha(t' \to t) = \frac{C(t', t) + \alpha}{C(t', \cdot) + \alpha |T|}$$

$$B_\alpha(t, w) = \frac{C(t, w) + \alpha}{C(t) + \alpha(|V| + |U|)}$$

where $|T| = 31$, $|V|$ is the count of training words occurring $> k$ times, and $|U|$ reserves probability mass for unseen words (`|U| = 1` for single `<UNK>`, `|U| = 6` for `surface6`, and `|U| = 14` for `morph14`).

### 4.2 Unknown-Word Handling & Validation Tuning
We compared three ways to represent unknown words: a **single `<UNK>` symbol**, **six surface classes (`surface6`)**, and **14 classes based on Amharic word patterns (`morph14`)**. For each strategy, we tested both thresholds $k \in \{1, 2\}$ and all five smoothing values $\alpha \in \{1.0, 0.1, 0.01, 0.001, 0.0001\}$ on `val.tsv`.

The `morph14` strategy uses the following classes:
- **Numerals and punctuation:** An unknown token containing an ASCII digit or Ethiopic numeral maps to `<UNK_NUM>`, including mixed forms such as `88ኛ`. If it starts with `በ`, `ለ`, `ከ`, `የ`, `እስከ`, `ወደ` or `ስለ`, it maps to `<UNK_NUMP>` instead (e.g. `ከ350`). Punctuation-only and symbol-only tokens map to `<UNK_PUNC>`.
- **Relative & prepositional buckets:** `<UNK_YE_VREL>` (`የሚ/የማይ/የም-` relative verbs), `<UNK_YE>` (`የተ/የ-` genitives), `<UNK_PREP_CONJ>` (`በ/ለ/ከ/እስከ/ወደ` + `-ና/-ም`), `<UNK_PREP_VP>` (`በ/ለ/ከ` + `ሚ/ማይ/ተ-`), `<UNK_PREP>` (other prepositional prefixes).
- **Subordinate verbs, verbal nouns & suffixes:** `<UNK_SUB_VP>` (`ስለ/እየ/እንድ/እንዲ/እንደ/ሊ/ሲ/ቢ/ካል/ባል/ሳል/ላል/አይ/አል-`), `<UNK_VN>` (`መ/ማ-` infinitives excluding `-ነት/-ዊ`), `<UNK_CONJ_SUFF>` (`-ና/-ም`), `<UNK_PLUR_N>` (`-ኦች/-ዎች`), `<UNK_VSUFF>` (`-ዋል/-አል/-አች/-ችው`), and `<UNK_OTHER>`.

**Selected validation results (11 of 30 combinations).** The table includes the best setting for each strategy. The [full validation results](../outputs/hmm/validation_tuning.csv) cover all 5 smoothing values × 2 thresholds × 3 strategies.

| UNK Mode | $k$ | $\alpha$ | Known types | Val Overall Acc | Val Known Acc | Val Unknown Acc | Val Macro F1 |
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

#### Choice of threshold and smoothing
Training words occurring at most $k$ times are mapped to their unknown symbol. At inference, words not retained in the training vocabulary use the same mapping. The assignment’s two thresholds retain 12,279 types ($k=1$) or 7,978 types ($k=2$). With 14 unknown symbols and $k=1$, $\alpha=1$ adds 12,293 pseudo-counts to each emission denominator but only 31 to each transition row and the initial distribution. This can overwhelm rare tags such as `VC` (152 training tokens).

We chose the setting with the highest validation token accuracy, not the highest macro F1. For `morph14` and $k=1$, $\alpha=0.001$ won by only three correct predictions (16,493 vs 16,490 of 19,151) over $\alpha=0.0001$. The latter gave higher macro F1 (0.5917 vs 0.5773), averaged over all 31 tags.

#### What do learned transitions contribute?

For the [validation comparison](../outputs/hmm/validation_ablation.json), we held the selected vocabulary, rare-word mapping and emissions fixed. We estimated the tag prior from training tag counts with the same add-α smoothing. Assigning that prior to every transition row removes dependence on the previous tag. The first two rows below differ only in the distribution at the first word.

| Initial distribution | Transition rows | Accuracy | Unknown accuracy | Macro F1 (31 tags) |
| --- | --- | ---: | ---: | ---: |
| Tag prior | Tag prior | 86.42% | 65.49% | 0.5603 |
| π | Tag prior | 86.38% | 65.61% | 0.5591 |
| π | Learned A | 86.12% | 67.38% | 0.5773 |

With π fixed, learned transitions raised unknown accuracy by 1.77 percentage points and macro F1 by 0.0182. Overall accuracy fell by 0.26 points. These are validation diagnostics for the selected HMM. The required test comparison against MFT also changes how rare words are handled.

![HMM Transition Matrix Heatmap](../outputs/hmm/A_heatmap.png)

### 4.3 Log-Space Viterbi Decoding & Complexity
We implemented Viterbi from scratch in **natural log-probability space** (`V_1(t) = log π(t) + log B(t, w_1)`, `V_i(t) = max_{t'} [V_{i-1}(t') + log A(t'→t)] + log B(t, w_i)`, `bp_i(t) = argmax_{t'} [...]`, `t_n* = argmax_t V_n(t)`, and backtracking `t_{i-1}* = bp_i(t_i*)`). Adding log probabilities instead of multiplying probabilities avoids numerical underflow.

For $n$ tokens and a tagset $T$, decoding takes $O(n \cdot |T|^2)$ time. The score and backpointer tables use $O(n \cdot |T|)$ space. At each step, NumPy also forms a temporary $|T| \times |T|$ matrix of scores for all previous and current tag pairs. These matrices are not saved across the sentence, so peak working memory is $O(n \cdot |T| + |T|^2)$, excluding the model.

- **Underflow demonstration:** During [final evaluation](../outputs/evaluation/results.json), all 852 test paths had nonzero products. The longest sentence (`#154`, 56 tokens) gave `2.7411e-179` and a log score of `−411.1544`. On validation sentence `#581` (61 tokens), the probability product is `3.030e-201` and the log score is `−461.7111`. For a synthetic 110-token stress test, we removed the last mark of `#581` and appended validation sentence `#611`. The product for the winning path becomes **0.0** in `float64`, while the sum of logs remains **−838.8820**. Exponentiating the log score in decimal arithmetic gives approximately `4.7662e-365`, below the smallest positive float64 value (about `4.94e-324`). The synthetic sequence is excluded from model fitting and evaluation.

### 4.4 Worked Example (Compact 3-Tag Sentence)
For the three words and final punctuation in `ልጁ መጽሐፍ አነበበ ።`, we use a small **teaching HMM** with three states. Its parameters below are defined for hand calculation, not extracted from the 31-tag WIC model.

**Initial Probabilities (π)**

| Tag $t$ | $\pi(t)$ |
| :--- | ---: |
| `N` | 0.70 |
| `V` | 0.25 |
| `PUNC` | 0.05 |

**Transition Matrix (A(t′ → t))**

| From $t'$ \ To $t$ | `N` | `V` | `PUNC` |
| :--- | ---: | ---: | ---: |
| `N` | 0.40 | 0.45 | 0.15 |
| `V` | 0.15 | 0.15 | 0.70 |
| `PUNC` | 0.60 | 0.30 | 0.10 |

**Emission Matrix (B(t, w))**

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

The first column contains the initial scores. For example, $V_1(N)=\ln(0.70\times0.35)=-1.406497$. Each later column compares three predecessors. For `መጽሐፍ` ending in `N`, the incoming products are $0.245\times0.40$, $0.025\times0.15$ and $0.001\times0.60$. The first is largest, so $bp_2(N)=N$ and $V_2(N)=\ln(0.098\times0.40)=-3.239079$.

| Step | Result |
| :--- | :--- |
| Final argmax | max(−9.441264, −9.441264, **−5.010447**) gives `PUNC` |
| Backtrack | PUNC₄ → V₃ → N₂ → N₁ |
| Tagged sentence | `ልጁ/N መጽሐፍ/N አነበበ/V ።/PUNC` |
| Joint probability | (0.70 × 0.35)(0.40 × 0.40)(0.45 × 0.60)(0.70 × 0.90) = **0.00666792** |

[Decoder output](../outputs/viterbi/demos_and_underflow.json) records these tables and the reverse path. The verification checks every score to six decimal places, every backpointer, the winning tags and the log probability.

### 4.5 Integrated Tagger Architecture
The CLI and local Web GUI load the saved model without retraining, run Viterbi and mark unknown words with their emission buckets. The [five non-WIC demonstrations](../outputs/tagger/demo_5_sentences.md) use the same raw tokenizer as GPAC. It preserves common abbreviations and decimals, splits punctuation and applies the normalization from §3.2.

Raw text keeps decimal points and slashes between digits, as in `በ1993/94`. Each sentence restarts at π. Dotted forms such as `ኢ.ኤ.አ` and spaced initials such as `እ . አ . አ` stay within one sequence. For each multiword vocabulary entry we count training occurrences as a single token and as separate words. We keep entries joined at least half the time (405 phrases), taking the longest match first. Demo 4 now recognizes `በአዲስ አበባ` as one token.

We selected the minimum joined share by [validation boundary F1](../outputs/hmm/boundaries.csv). We joined each sentence's gold tokens with spaces and compared internal token boundaries by character offset after removing spaces. The deployed splitter kept each of the 771 reconstructed sentences in a single sequence. This check detects extra splits within a sentence. It cannot detect missed breaks between sentences. Phrase matching raised boundary F1 from 0.9838 to 0.9887 and exact token matches from 432 to 498. Reconstructed spacing is approximate. Official tagging metrics use the supplied gold boundaries.

---

## 5. Results

### 5.1 WIC Test Set Evaluation & Baseline Comparison
The final WIC evaluation uses the validation-selected model on 852 held-out sentences (21,211 tokens). Full MFT assigns each word its most frequent training tag, breaking ties alphabetically, and defaults to `N` for unseen words. A second MFT uses the HMM’s vocabulary threshold. The 29 active tags exclude `INT` and `PREPC`, which have no test support. The all-31 macro F1 counts these two as zero.

| System | Overall Acc | Known Acc | Unknown Acc | Macro F1 (active 29) | Macro F1 (all 31) | Weighted F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **HMM + Viterbi (`morph14`, `k=1`, `α=0.001`)** | **86.17%** | 89.78% | **69.35%** | **0.6362** | **0.5952** | **0.8585** |
| MFT Baseline (`freq >= 1`) | 82.21% | 90.05% | 27.74% | 0.5912 | 0.5531 | 0.8150 |
| MFT Baseline (`HMM vocab k=1`) | 79.52% | 90.69% | 27.53% | 0.5590 | 0.5229 | 0.7858 |

**Matched comparison.** Full MFT treats only 2,671 tokens as unknown. The HMM and vocabulary-matched MFT also group 1,081 training singletons as unknown, for 3,752 tokens. The known and unknown columns above therefore have different denominators across systems. The [frequency breakdown](../outputs/evaluation/results.json) compares the same positions:

| Word frequency in training | Test tokens | HMM correct | Full MFT correct |
| :--- | ---: | ---: | ---: |
| Never seen | 2,671 | 1,855 (69.45%) | 741 (27.74%) |
| Once | 1,081 | 747 (69.10%) | 862 (79.74%) |
| Twice or more | 17,459 | 15,675 (89.78%) | 15,834 (90.69%) |

The HMM gets 1,114 more unseen tokens right (**+41.71 percentage points**) but loses 115 correct singleton predictions and 159 on repeated words. The net advantage is **840 tokens, or 3.96 percentage points** overall, with a 0.0450 increase in active macro F1. Both contextual transitions and the treatment of unknowns differ between systems.

### 5.2 Per-Tag Performance & Confusion Matrix
We scored all **21,211 WIC test tokens** (17,459 known and 3,752 unknown). **Support** counts how often a tag occurs in the gold annotations, not how often the model predicts it. For example, 7,542 test tokens are labeled `N`. The model identified 94.46% of those tokens (recall), and 92.33% of its `N` predictions were correct (precision).

The table shows the eight highest and seven lowest F1 scores among tags with test support. The [full per-tag results](../outputs/evaluation/per_tag_metrics.csv) include all 31 tags.

| Group | Tag | Support (gold tokens) | Precision | Recall | F1 |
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

Punctuation has distinctive forms and a high training count. In contrast, `NUMC` and `NUMPC` have just 20 and 36 training examples respectively. Among common tags, `VP` has 0.6667 recall: many of its errors are substitutions of `NP` or `VREL`. The [row-normalized CSV](../outputs/evaluation/confusion_matrix_norm.csv) contains all 31 tags; the heatmap shows 29 supported rows and columns.

**Five most frequent directed confusions** (ranked by [raw counts](../outputs/evaluation/results.json), with percentage of the gold row):
  1. `VP → NP`: `164` (`10.70%` of gold `VP`)
  2. `VP → VREL`: `135` (`8.81%`)
  3. `NP → VP`: `131` (`3.76%`)
  4. `V → N`: `118` (`8.90%`)
  5. `N → ADJ`: `115` (`1.52%`)

![WIC Test Confusion Matrix](../outputs/evaluation/confusion_matrix.png)

### 5.3 GPAC Application & Manual Evaluation
**Automatic application.** We sampled 50 evenly spaced 120,000-byte windows from the untagged [GPAC corpus](https://doi.org/10.3390/info12010020), normalized doubled `፡` to `።` and removed partial window edges. The raw splitter recognizes `።`, `፧`, `፨`, `!`, `?`, standalone periods and line breaks. Closing quotes and brackets stay with the preceding terminal marks.

Before phrase matching, we required 6–35 tokens including punctuation, a terminal mark before any closing quotes or brackets, no leading closing bracket or closing curly quote, and no replacement character (`U+FFFD`). We counted only tokens containing a letter or number for the language check. At least four had to remain and at least 80% had to contain a character in the Ethiopic block (`U+1200–U+137F`).

For deduplication and manual sample exclusion only, we ignored spaces and collapsed repeated identical final marks. For example, GPAC sentence 12 ends with two question marks in the source and one in the annotation. This yielded 23,013 distinct candidates. We shuffled with seed 42 and selected 500, replacing any manual overlap with the next eligible candidate. All 525 selected sentences (500 automatic and 25 manual) passed the language check.

The [automatic output](../outputs/gpac/gpac_500_tagged.tsv) has **7,814 tokens, of which 3,196 (40.90%) are unknown** to the model. Examples include `?` (54), `(` (23), `እኔ` (6) and `እንዲህ` (8). Unknown symbols are internal emission lookups. The [statistics](../outputs/gpac/gpac_stats.json) measure vocabulary coverage. Accuracy requires human labels.

**Manual evaluation.** The [fixed annotated sample](../data/annotations/gpac_manual_25.tsv) has 25 sentences, all verified against the GPAC candidate pool. Scoring preserves the original human token boundaries, including the three tokens in `15 / 2009` in sentence 25. Abenezer Solomon and Dagmawi Kassa agreed on 413 of 421 tokens before adjudication (98.10%; Cohen’s κ = 0.9782). Using the adjudicated tags, the [model scored](../outputs/gpac/gpac_manual_eval.json) **332/421 correct (78.86%)** and **0.5972 macro F1** over 26 active tags. Known accuracy was 240/268 (89.55%); unknown accuracy was 92/153 (60.13%). Unknowns made up 36.34% of this sample but accounted for 61 of its 89 errors.

### 5.4 Error Analysis & Improvement Suggestions
The [eight annotated errors](../outputs/error_analysis/error_analysis.md) include complete sentences, target positions, gold tags and predictions. They illustrate seven issues:

1. **Ambiguity:** In WIC #38, the emission for `ውጭ` favors `PREP`, but a stronger `NP → N` transition favors the predicted noun. In #115, training occurrences of `ደረጃ` are overwhelmingly nominal despite the gold `ADJ` here.
2. **Morphology:** In #6, the unseen `ይወስዳሉ` and `በቻለ` are both `VP` but receive `N` and `NP` respectively.
3. **Domain shift:** Manual GPAC #1 begins with `አለች` (`V → N`). The news-trained initial distribution strongly favors nouns over verbs.
4. **Sparse tags:** In #118, `ተተክሎና` (`VC → NC`) illustrates frequent noun transitions outweighing a slightly stronger `VC` emission.
5. **First-order context:** In #148, `ሙሉ በሙሉ` (`ADV → PRONP`) is influenced by the following predicted noun. Viterbi uses the entire path, but each transition directly conditions on just one preceding tag.
6. **Tokenization:** In manual GPAC #8, `ቀደም` (`ADV → V`) is separate from `ሲል`, unlike many WIC instances of the combined span.
7. **Smoothing:** For `morph14` and $k=1$, validation accuracy rose from 82.94% at $\alpha=1$ to 86.12% at $\alpha=0.001$. The three distributions varied together, so the sweep cannot isolate any one of them.

---

## 6. Conclusion

The supervised first-order HMM achieved **86.17% WIC accuracy**, 3.96 percentage points above full MFT. The advantage came from truly unseen words; the baseline did better on words observed in training. The manual GPAC result of **78.86%** suggests a domain gap, but 25 sentences cannot represent the entire corpus. WIC’s supplied token boundaries also make the two settings different.

Future experiments should test more specific verb affixes and context-sensitive multiword recognition on validation, tracking both rare-tag F1 and unknown accuracy. A second-order model would be a separate extension beyond this assignment.

## References

- Fantahun B. *Parts of Speech Tagging and Sequence Labeling*. NLP Chapter 4, Addis Ababa University.
- Jurafsky, D. & Martin, J. H. (2023). *Speech and Language Processing*, third-edition draft, January 7, Chapter 8, §8.4.
- Gambäck, B., Olsson, F., Argaw, A. A. & Asker, L. (2009). [Methods for Amharic Part-of-Speech Tagging](https://aclanthology.org/W09-0715/). *First Workshop on Language Technologies for African Languages*, 104–111.
- Tachbelie, M. Y., Abate, S. T. & Besacier, L. (2011). [Part-of-Speech Tagging for Under-Resourced and Morphologically Rich Languages – The Case of Amharic](https://aflat.org/sites/default/files/files/HLTD201109.pdf). *Human Language Technology for Development*, 50–55.
- Gereme, F. et al. (2021). [Combating Fake News in “Low-Resource” Languages: Amharic Fake News Detection Accompanied by Resource Crafting](https://doi.org/10.3390/info12010020). *Information*, 12(1), 20.
