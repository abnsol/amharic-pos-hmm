# Integrated Tagger Demo (5 Non-WIC Amharic Sentences)

## Sentence 1
**Input:** `ሰውሰራሽ አስተውሎት በዘመናዊው አለም ፈጣን ለውጥ እያመጣ ይገኛል።`
**Viterbi log score:** `-50.6531` | **`<UNK>` tokens:** `4`

| Word | Predicted Tag | Unknown Status |
| :--- | :--- | :--- |
| ሰውሰራሽ | **N** | `<UNK>` (`<UNK_OTHER>`) |
| አስተውሎት | **N** | `<UNK>` (`<UNK_OTHER>`) |
| በዘመናዊው | **NP** | `<UNK>` (`<UNK_PREP>`) |
| አለም | **N** | known |
| ፈጣን | **ADJ** | known |
| ለውጥ | **N** | known |
| እያመጣ | **N** | `<UNK>` (`<UNK_OTHER>`) |
| ይገኛል | **V** | known |
| ። | **PUNC** | known |

## Sentence 2
**Input:** `ተማሪዎቹ ጠዋት ወደ ዩኒቨርሲቲ ቤተመጻህፍት ሄዱ።`
**Viterbi log score:** `-39.1628` | **`<UNK>` tokens:** `3`

| Word | Predicted Tag | Unknown Status |
| :--- | :--- | :--- |
| ተማሪዎቹ | **N** | known |
| ጠዋት | **N** | `<UNK>` (`<UNK_OTHER>`) |
| ወደ | **PREP** | known |
| ዩኒቨርሲቲ | **N** | known |
| ቤተመጻህፍት | **N** | `<UNK>` (`<UNK_OTHER>`) |
| ሄዱ | **V** | `<UNK>` (`<UNK_OTHER>`) |
| ። | **PUNC** | known |

## Sentence 3
**Input:** `አዲሱ የቴክኖሎጂ ስልጠና ከ350 በላይ ወጣቶችን ተጠቃሚ አድርጓል።`
**Viterbi log score:** `-64.4950` | **`<UNK>` tokens:** `1`

| Word | Predicted Tag | Unknown Status |
| :--- | :--- | :--- |
| አዲሱ | **ADJ** | known |
| የቴክኖሎጂ | **NP** | known |
| ስልጠና | **N** | known |
| ከ350 | **NUMP** | `<UNK>` (`<UNK_NUMP>`) |
| በላይ | **PREP** | known |
| ወጣቶችን | **N** | known |
| ተጠቃሚ | **N** | known |
| አድርጓል | **V** | known |
| ። | **PUNC** | known |

## Sentence 4
**Input:** `ዛሬ ጠዋት በአዲስ አበባ ከባድ ዝናብ ዘነበ።`
**Viterbi log score:** `-52.6690` | **`<UNK>` tokens:** `2`

| Word | Predicted Tag | Unknown Status |
| :--- | :--- | :--- |
| ዛሬ | **ADV** | known |
| ጠዋት | **N** | `<UNK>` (`<UNK_OTHER>`) |
| በአዲስ | **ADJP** | known |
| አበባ | **N** | known |
| ከባድ | **ADJ** | known |
| ዝናብ | **N** | known |
| ዘነበ | **V** | `<UNK>` (`<UNK_OTHER>`) |
| ። | **PUNC** | known |

## Sentence 5
**Input:** `ኢትዮጵያዊው አትሌት በ2025 ዓ.ም በማራቶን ውድድር አሸነፈ!`
**Viterbi log score:** `-70.3826` | **`<UNK>` tokens:** `1`

| Word | Predicted Tag | Unknown Status |
| :--- | :--- | :--- |
| ኢትዮጵያዊው | **ADJ** | known |
| አትሌት | **N** | known |
| በ2025 | **NUMP** | `<UNK>` (`<UNK_NUMP>`) |
| አ.ም | **N** | known |
| በማራቶን | **NP** | known |
| ውድድር | **N** | known |
| አሸነፈ | **V** | known |
| ! | **PUNC** | known |
