# Error Analysis (WIC Test Set & GPAC)

These eight errors compare the validation-selected HMM (`morph14`, $k=1$, $\alpha=0.001$) with [WIC test labels](../../data/processed/test.tsv) and [adjudicated GPAC labels](../../data/annotations/gpac_manual_25.tsv). Positions count tokens from 1, including punctuation. The [saved model](../../models/hmm_model.npz) gives the transition probabilities $A$ and emission probabilities $B$. The [generated comparison table](evidence.csv) uses the predicted neighbors for both candidate tags. Its last column counts occurrences of the word and its successor as a single training token. Each comparison explains a likely influence on the winning path, not a decision made in isolation.

---

## 1. Ambiguous Known Words Depending on Context
- **Source:** WIC Test Sentence `#38`
- **Sentence:** `በመሆኑም በርካታ ሰዎች በበሽታው ሊጠቁ የሚችሉ ቢሆንም ከቁጥጥር ውጭ ሊወጣና ሊያሰጋ እንደማይችል ከፍተኛ ባለሙያው አመልክተዋል ።`
- **Target word:** `ውጭ` (known word, position 9)
- **Gold tag:** `PREP` | **Predicted tag:** `N` (both HMM and MFT)
- **Likely cause:** In `ከቁጥጥር ውጭ` (“out of control”), WIC labels `ውጭ` as `PREP`. The word appears more often as `N` than `PREP` in training (16 vs 2), but $B$ divides by each tag’s smoothed total: the emission actually favors `PREP` (0.000455 vs 0.000281). The much stronger transition from `NP` to `N` (0.5408 vs 0.0451 to `PREP`) outweighs that advantage.

- **Source:** WIC Test Sentence `#115`
- **Sentence:** `በመሆኑም መሳሪያው የባንኩን አሰራር ወደ ላቀ ደረጃ ለማድረስና የአለማቀፍ የባንክ አሰራሮችን በተሟላ ሁኔታ ለመተግበር ጉልህ አስተዋጾ እንደሚያበረክት ባንኩ አመልክቷል ።`
- **Target word:** `ደረጃ` (known word, position 7)
- **Gold tag:** `ADJ` | **Predicted tag:** `N`
- **Likely cause:** Training contains 312 instances of `ደረጃ/N` and just one of `ደረጃ/ADJ`. Here both the emission and the transition from the preceding prediction `ላቀ/N` favor `N`.

---

## 2. Unknown Words from Rich Amharic Morphology
- **Source:** WIC Test Sentence `#6`
- **Sentence:** `" ብዙ ሰዎች ፍትህ ሚኒስቴርንና ፍርድ ቤትን አንድ አድርገው ይወስዳሉ ወይም ፍርድ ቤት በፍትህ ሚኒስቴር ስር ያለ ይመስላቸዋል " የሚሉት አቶ ሃርቃ ፤ ፍትህ ሚኒስቴር የፌዴራሉ መንግስት ስራ አስፈጻሚ አካል ፤ ፍርድ ቤቶች ደግሞ ራሱን በቻለ ተቋም ስር ያሉ በመሆናቸው የሚኖረን ግንኙነት የትብብር ነው በማለት ስለዳኝነት ስራ መሻሻል ተያይዞ ለቀረበላቸው ጥያቄ ምላሽ ሰጥተዋል ።`
- **Target words:**
  - `ይወስዳሉ` (position 9, gold `VP`, predicted `N`): No rule recognizes this unseen verb form. Its `<UNK_OTHER>` emission is higher for `N` than `VP` (0.0553 vs 0.0456), and `N` also transitions more readily to the following `CONJ`.
  - `በቻለ` (position 34, gold `VP`, predicted `NP`): The unseen word’s `በ-` prefix triggers `<UNK_PREP>` without distinguishing the verbal stem. This bucket’s emission is 0.0681 for `NP` vs 0.0203 for `VP`.

---

## 3. Domain Shift from WIC News to GPAC
- **Source:** Manual GPAC Sentence `#1`
- **Sentence:** `አለች ነገሩን እንዳልሰማችው ላይሆን ፤ ሰምታ እንደናቀችው በሚያሳይ የእልህኝነት ድምፅ ።`
- **Target word:** `አለች` (`<UNK_OTHER>`, position 1)
- **Gold tag:** `V` | **Predicted tag:** `N`
- **Likely cause:** This narrative sentence opens with “she said”, a form absent from WIC training. The news-trained initial distribution strongly favors a noun over a verb ($\pi(N)=0.2015$, $\pi(V)=0.0047$), despite a slightly higher emission for `V`.

Unknown tokens make up 36.34% of the [manual GPAC sample](../gpac/gpac_manual_eval.json) versus 17.69% of [WIC test](../evaluation/results.json). Their accuracy drops from 69.35% on WIC to 60.13% on GPAC. This suggests a vocabulary mismatch, but 25 sentences cannot establish performance across all of GPAC.

---

## 4. Rare Tags with Few Training Examples
- **Source:** WIC Test Sentence `#118`
- **Sentence:** `መሳሪያው በተጠቀሱት ቦታዎች ተተክሎና ትቅም ላይ ውሎ የሚያሳየው ውጤት ተገምግሞ በሌሎቹ የከተማዋ ክፍሎችና በክልሎች የማስፋፋት ስራ እንደሚቀጥል ባንኩ አመልክቷል ።`
- **Target word:** `ተተክሎና` (`<UNK_CONJ_SUFF>`, position 4)
- **Gold tag:** `VC` | **Predicted tag:** `NC`
- **Likely cause:** [Training](../preprocessing/tag_inventory.csv) contains only 152 `VC` tokens against 3,661 `NC` tokens. The suffix bucket’s emission slightly favors `VC` (0.2800 vs 0.2619), but the preceding `N` transitions to `NC` far more often than to `VC` (0.01903 vs 0.00135). The transition to the next `N` also favors `NC`.

---

## 5. First-Order Markov Limit ($t_i$ depends only on $t_{i-1}$)
- **Source:** WIC Test Sentence `#148`
- **Sentence:** `ይሁንና ዩኒቨርሲቲውን ለማስፋፋት እየተገነቡ ያሉት ህንጻዎች ሙሉ በሙሉ ባለመጠናቀቃቸው ተማሪዎቹ የመጀመሪያውን መንፈቃመት ትምህርት በአዲስ አበባ ዩኒቨርሲቲ ተከታትለው በሁለተኛው መንፈቅ አመት ወደ ዩኒቨርስቲው እንደሚገቡ አቶ አብዲ ገልጸዋል ።`
- **Target word:** `ሙሉ በሙሉ` (known multi-word token, position 7)
- **Gold tag:** `ADV` | **Predicted tag:** `PRONP`
- **Likely cause:** The transition from the previous `N` favors `ADV`, but the emission slightly favors `PRONP` and the transition to the next predicted `N` favors `PRONP` (0.4033 vs 0.1586). Viterbi scores the whole path, including later evidence. The first-order limitation is that the transition after `N` cannot depend directly on whether that `N` followed `VREL`.

---

## 6. Tokenisation and Preprocessing Effects
- **Source:** Manual GPAC Sentence `#8`
- **Sentence:** `በአሁኑ ወቅት ያለው ሁኔታ ቀደም ሲል ባስቀመጥነው እቅዳችን ላይ ከፍተኛ ለውጥ ነው ያመጣው ።`
- **Target word:** `ቀደም` (known word, position 5)
- **Gold tag:** `ADV` | **Predicted tag:** `V`
- **Likely cause:** [WIC training](../../data/processed/train.tsv) records `ቀደም ሲል` as one token 75 times. In the fixed manual GPAC annotations the words are separate, so the model looks up `ቀደም` alone. Its standalone training examples favor `V` (24) over `ADV` (6).

---

## 7. Effect of $\pi$, $A$, and $B$ Smoothing (Validation Findings)
With `morph14` and $k=1$, add-$\alpha$ smoothing adds $31\alpha$ to the initial and each transition denominator, but $12{,}293\alpha$ to each emission denominator. At $\alpha=1$ that emission mass dwarfs the 152 training examples for `VC`. The [Task 2 validation sweep](../hmm/validation_tuning.csv) varies all three distributions together, so it cannot isolate any one of them.

| α | Accuracy (19,151 tokens) | Macro F1 (31 tags) |
|---:|---:|---:|
| 1 | 82.94% | 0.4601 |
| 0.1 | 85.90% | 0.5287 |
| 0.01 | 86.08% | 0.5555 |
| **0.001** | **86.12%** | 0.5773 |
| 0.0001 | 86.11% | **0.5917** |

The accuracy criterion selected 0.001 by just three correct tokens over 0.0001. The latter gave better macro F1.

---

## Concrete Improvement Suggestions
1. Test additional verb prefix and suffix combinations against `morph14` on validation, checking both unknown accuracy and rare-tag F1.
2. Investigate the remaining missed and incorrect merges in the [validation boundary results](../hmm/boundaries.csv). Preserve gold boundaries for scoring.
3. In future work beyond the required first-order HMM, compare an interpolated trigram model with the same vocabulary and emissions to isolate the effect of longer tag history.
