# Error Analysis (WIC Test Set & GPAC)

Below is an analysis of eight concrete tagging errors observed in the held-out **WIC test set** (`data/processed/test.tsv`, metrics in `outputs/evaluation/results.json`) and **GPAC outputs** (`outputs/gpac/gpac_500_tagged.tsv` and `outputs/gpac/gpac_manual_eval.json`) under our best validation-tuned model (`morph14`, $k=1$, $\alpha=0.001$), covering all seven required error causes.

---

## 1. Ambiguous Known Words Depending on Context
- **Source:** WIC Test Sentence `#38`
- **Sentence:** `በመሆኑም በርካታ ሰዎች በበሽታው ሊጠቁ የሚችሉ ቢሆንም ከቁጥጥር ውጭ ሊወጣና ሊያሰጋ እንደማይችል ከፍተኛ ባለሙያው አመልክተዋል ።`
- **Target word:** `ውጭ` (known word, position 9)
- **Gold tag:** `PREP` | **Predicted tag:** `N` (both HMM and MFT)
- **Root cause:** `ውጭ` is strongly dominated by nominal occurrences in WIC (`N`: "abroad/outside"), whereas here it follows `ከቁጥጥር` (`NP`) in the circumposition `ከ ... ውጭ` ("out of control"). Because `A(NP → N)` exceeds `A(NP → PREP)`, Viterbi follows the lexical prior `P(ውጭ | N)`.

- **Source:** WIC Test Sentence `#115`
- **Sentence:** `በመሆኑም መሳሪያው የባንኩን አሰራር ወደ ላቀ ደረጃ ለማድረስና የአለማቀፍ የባንክ አሰራሮችን በተሟላ ሁኔታ ለመተግበር ጉልህ አስተዋጾ እንደሚያበረክት ባንኩ አመልክቷል ።`
- **Target word:** `ደረጃ` (known word, position 7)
- **Gold tag:** `ADJ` | **Predicted tag:** `N`
- **Root cause:** `ደረጃ` is overwhelmingly tagged as common noun `N` ("level/stage") in training, and `ላቀ` (`<UNK_OTHER> → N`) precedes it, so lexical bias chooses `N`.

---

## 2. Unknown Words from Rich Amharic Morphology
- **Source:** WIC Test Sentence `#6`
- **Sentence:** `" ብዙ ሰዎች ፍትህ ሚኒስቴርንና ፍርድ ቤትን አንድ አድርገው ይወስዳሉ ወይም ፍትህ ሚኒስቴር የፌዴራሉ መንግስት ስራ አስፈጻሚ አካል ፤ ፍርድ ቤቶች ደግሞ ራሱን በቻለ ተቋም ስር ያሉ በመሆናቸው የሚኖረን ግንኙነት የትብብር ነው ... ።`
- **Target words:**
  - `ይወስዳሉ` (position 9, `<UNK_OTHER>`, gold `VP`, predicted `N`)
  - `በቻለ` (position 34, `<UNK_PREP>`, gold `VP`, predicted `NP`)
- **Root cause:** While upgrading from `surface6` to `morph14` fixed earlier progressive-verb and prepositional-numeral errors (e.g., `እያባዛ` in WIC Test `#8` and `ከ125 ሚሊየን` in `#97` are now tagged with 0 errors in those sentences), `morph14` does not cover 3pl imperfective suffixes (`-አሉ` in `ይወስዳሉ`) or past-tense prepositional verbs (`በ-` + 3ms past stem in `በቻለ`). Consequently, `ይወስዳሉ` falls into noun-dominated `<UNK_OTHER>`, and `በቻለ` stays in `<UNK_PREP>` where `NP` outweighs `VP` (72.8% `NP`).

---

## 3. Domain Shift from WIC News to GPAC
- **Source 1:** GPAC Application Sentence `#1` (`outputs/gpac/gpac_500_tagged.tsv`) — `ዳይመንዱ ከትልቁ አንጀቷ ባይወጣ/N ኖሮ/N ...` (`ባይወጣ` is a negative conditional verb `VP` that fell into `<UNK_OTHER>` and received `N`).
- **Source 2:** GPAC Manual Evaluation (`outputs/gpac/gpac_manual_eval.json`, Sentences `#1`–`#2`) — `አለች` (`V → N`, `<UNK_OTHER>`), `በሚያሳይ` (`VREL → VP`, `<UNK_PREP_VP>`), and `የላቸውም` (`V → NP`, `<UNK_YE>`).
- **Root cause:** WIC consists of formal third-person Walta news reports (`17.69%` OOV on WIC test), whereas GPAC mixes narrative fiction, blogs, and dialogue (`40.98%` OOV in GPAC-500). Colloquial/narrative tokens (`?` × 35, `እኔ`, `እኮ`, `ይሄ`, `ታዲያ`, negative conditional `ባይ-`, feminine 3sg `-አለች`) and conversational discourse patterns are rare or absent in WIC news. Even after `morph14` cut GPAC `<UNK_OTHER>` tokens from `2,025` to `1,527`, `1,527` unbucketed OOV words remain driven by unseen lexical stems and domain vocabulary.

---

## 4. Rare Tags with Few Training Examples
- **Source:** WIC Test Sentence `#118`
- **Sentence:** `መሳሪያው በተጠቀሱት ቦታዎች ተተክሎና ትቅም ላይ ውሎ የሚያሳየው ውጤት ተገምግሞ በሌሎቹ የከተማዋ ክፍሎችና በክልሎች የማስፋፋት ስራ እንደሚቀጥል ባንኩ አመልክቷል ።`
- **Target word:** `ተተክሎና` (`<UNK_CONJ_SUFF>`, position 4)
- **Gold tag:** `VC` | **Predicted tag:** `NC`
- **Root cause:** Compound conjunction tags like `VC` (`152` train tokens, Test F1 `0.3333`), `VPC` (`Test #2`: `እንዲከበርና`, Test F1 `0.2593`), `NUMPC` (`F1 = 0.0000`), and `NUMC` (`F1 = 0.0000`) suffer severe data sparsity. Within `<UNK_CONJ_SUFF>` (`-ና`/`-ም`), `NC` (`3,661` train tokens, 24× larger than `VC`) captures the majority of probability mass, overriding `VC` and `VPC`.

---

## 5. First-Order Markov Limit ($t_i$ depends only on $t_{i-1}$)
- **Source:** WIC Test Sentence `#148`
- **Sentence:** `ይሁንና ዩኒቨርሲቲውን ለማስፋፋት እየተገነቡ ያሉት ህንጻዎች ሙሉ በሙሉ ባለመጠናቀቃቸው ተማሪዎቹ ... ።`
- **Target word:** `ሙሉ በሙሉ` (known multi-word token, position 7)
- **Gold tag:** `ADV` | **Predicted tag:** `PRONP`
- **Root cause:** In training, `ሙሉ በሙሉ` slightly favors `PRONP` (`B = 0.0058`) over `ADV` (`B = 0.0054`). Because a first-order HMM only sees the immediately preceding tag `N` (`ህንጻዎች/N`) while the following verbal noun `ባለመጠናቀቃቸው` (`NP`) falls into `<UNK_OTHER>` (`N`), the bigram model cannot use the wider clause frame `[VREL] [N] [ADV] [NP]` to recognize that `ሙሉ በሙሉ` modifies the negated action rather than acting as a pronoun.

---

## 6. Tokenisation and Preprocessing Effects
- **Source 1 (WIC MWE mismatch vs. GPAC):** In `wic.vert.gz`, `5,438` multi-word spans (`ሀኪም ቤት`, `ቤተ መጻሕፍት`, `አለም አቀፍ`) are single tokens, whereas raw GPAC text splits on spaces (`GPAC #5`: `ከሀኪም/NPC ቤት/N`; `ቤተ` appears `5` times in top-20 GPAC OOV words).
- **Source 2 (Spaced abbreviations & numbers):** Although `_ABBREV_RE` now keeps glued `ዓ/ም` dates intact (`በ1972ዓ/ም`), space-separated GPAC abbreviations (`ዓ ም`, `እ አ አ`) still appear as stray tokens (`"አ"` × 13, `"ም"` × 7 in GPAC top-20 OOVs), and `278 000` (`GPAC #1`) splits into two `NUMCR` tokens (`278` and `000`). In WIC itself, `19` tokens remain glued with sentence-final `።`.

---

## 7. Effect of $\pi$, $A$, and $B$ Smoothing (Validation Findings)
From `outputs/hmm/validation_tuning.csv` (`morph14`, $k=1$, `19,151` validation tokens):
- **`α = 1.0` (Laplace smoothing):** Adds `|V| + |U| = 12,293` pseudo-counts to every tag denominator, over-smoothing rare tags and transitions and pulling validation accuracy down to **`82.94%`** (`Macro F1 = 0.4601`, vs. `76.34%` / `0.4222` under `single, k=1`).
- **`α = 0.1 → 0.01 → 0.001`:** Steadily recovers lexical and transition sharpness: `85.90%` (`Macro F1 = 0.5287`) → `86.08%` (`0.5555`) → **`86.12%` (`0.5773`)**, preventing `log(0) = -∞` without washing out genuine counts.
- **`α = 0.0001`:** Slightly improves `val_macro_f1` (`0.5917`) on rare tags (`support < 20`), with essentially identical overall accuracy (`86.11%`).

---

## Concrete Improvement Suggestions
1. **Second-Order (Trigram) HMM:** Condition $P(t_i \mid t_{i-2}, t_{i-1})$ with deleted interpolation to capture multi-tag syntactic frames (`[VREL] [N] [ADV] [NP]`, `NP → PREP → VP`).
2. **Prefix + Enclitic Cross-Product Features:** Combine verbal-prefix and enclitic-conjunction cues (`<UNK_SUB_VP_CONJ>` for `እንዲከበርና` / `ሲያውቅና`), plus conditional/imperfective patterns (`ባይ-`, `-አሉ`, `-አለች`).
3. **Morphological Segmentation:** Strip Amharic proclitic prepositions (`በ-`, `ለ-`, `ከ-`, `የ-`) and enclitics (`-ና`, `-ም`) before vocabulary lookup so inflected GPAC stems match known WIC roots.
4. **Discriminative Sequence Models (MaxEnt / MEMM / CRF):** Incorporate overlapping character n-gram prefixes/suffixes, neighboring word context, and orthography indicators simultaneously without the HMM output-independence restriction.
