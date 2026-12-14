"""Recreate the eight comparisons in the written error analysis from evaluation traces."""

import csv
from collections import Counter
from pathlib import Path
from typing import Sequence

from viterbi import ViterbiTrace, load_saved_model, load_tsv_sentences


# One-based sentence and token positions from the report.
CASES = {
    "WIC": {38: [9], 115: [7], 6: [9, 34], 118: [4], 148: [7]},
    "GPAC": {1: [1], 8: [5]},
}


Examples = dict[tuple[str, int], tuple[Sequence[str], ViterbiTrace]]


def write_evidence(root: Path, examples: Examples) -> None:
    tags, vocab, _, model = load_saved_model(root / "models")
    train = load_tsv_sentences(root / "data/processed/train.tsv")
    counts = Counter((w, t) for _, words, labels in train for w, t in zip(words, labels))
    frequencies = Counter(w for _, words, _ in train for w in words)
    out = root / "outputs/error_analysis"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "evidence.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["corpus", "sentence", "position", "word", "observation", "role", "tag",
                         "training_count", "previous", "pi_or_transition", "emission", "next", "transition_out",
                         "word_and_next_as_one_training_token"])
        for (corpus, sid), (gold, trace) in examples.items():
            path = trace.predicted_tags
            for position in CASES[corpus][sid]:
                i = position - 1
                word, symbol = trace.words[i], trace.mapped_tokens[i]
                prev = path[i - 1] if i else "START"
                following = path[i + 1] if i + 1 < len(path) else None
                for role, tag in (("gold", gold[i]), ("predicted", path[i])):
                    t = tags.index(tag)
                    incoming = model["A"][tags.index(prev), t] if i else model["pi"][t]
                    outgoing = model["A"][t, tags.index(following)] if following else None
                    writer.writerow([corpus, sid, position, word, symbol, role, tag, counts[word, tag],
                                     prev, incoming, model["B"][t, vocab[symbol]], following, outgoing,
                                     frequencies[word + " " + trace.words[i + 1]] if following else None])
