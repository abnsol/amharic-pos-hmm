from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from sklearn.metrics import cohen_kappa_score, f1_score

from error_analysis import CASES, Examples
from text_norm import CLOSERS, SENTENCE_ENDS, merge_phrases, normalize_stops, normalize_token, raw_sentences
from viterbi import load_saved_model, viterbi_decode

MANUAL_TSV = Path(__file__).resolve().parents[1] / "data/annotations/gpac_manual_25.tsv"
DEFAULT_SEED = 42
ETHIOPIC_CHAR_RE = re.compile(r"[\u1200-\u137f]")


def enough_ethiopic(tokens: list[str]) -> bool:
    words = [word for word in tokens if any(c.isalnum() for c in word)]
    return len(words) >= 4 and sum(bool(ETHIOPIC_CHAR_RE.search(w)) for w in words) >= 0.8 * len(words)


def is_clean_amharic_sentence(tokens: list[str], min_len: int = 6, max_len: int = 35) -> bool:
    """Keep complete, clean Ethiopic sentences of moderate length."""
    if not (min_len <= len(tokens) <= max_len):
        return False
    if tokens[0] in CLOSERS:
        return False
    last = next((w for w in reversed(tokens) if w not in CLOSERS and w not in {'"', "'"}), None)
    if last not in SENTENCE_ENDS:
        return False
    if any("\ufffd" in tok for tok in tokens):
        return False

    return enough_ethiopic(tokens)


def sentence_key(words: Iterable[str]) -> str:
    """Match the same normalized text even when gold and raw token boundaries differ."""
    text = "".join(words).replace(" ", "")
    # The raw source can repeat an annotated final mark, e.g. "? ?" in GPAC 12.
    if text and text[-1] in SENTENCE_ENDS:
        return text.rstrip(text[-1]) + text[-1]
    return text


def load_manual_sentences(manual_tsv: Path, tags: list[str]) -> dict[int, list[tuple[str, str, str, str]]]:
    """Read the fixed human annotations, keeping each word and its three labels together."""
    sentences: dict[int, list[tuple[str, str, str, str]]] = {}
    with manual_tsv.open(encoding="utf-8") as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
        if header != ["Sentence ID", "Word", "Annotator_Tag", "annotator_Tag_2", "Adjudicated_Gold_Tag"]:
            raise ValueError(f"Unexpected annotation columns in {manual_tsv}")
        for row_num, line in enumerate(fh, 2):
            sid, word, a1, a2, gold = line.rstrip("\r\n").split("\t")
            word = normalize_token(word)
            if not gold.strip():
                raise ValueError(f"Missing gold tag on line {row_num} ({word})")
            if not word or any(tag not in tags for tag in (a1, a2, gold)):
                raise ValueError(f"Empty word or invalid WIC tag on line {row_num}")
            sentences.setdefault(int(sid), []).append((word, a1, a2, gold))

    if len(sentences) != 25:
        raise ValueError(f"Expected exactly 25 annotated GPAC sentences, found {len(sentences)}")
    # Compare normalized words, not IDs or labels, so both scoring and sampling reject duplicates.
    if len({sentence_key(row[0] for row in rows) for rows in sentences.values()}) != len(sentences):
        raise ValueError("Duplicate sentences in the manual GPAC evaluation")
    return sentences


def sample_gpac_sentences(
    gpac_path: Path,
    reserved: set[tuple[str, ...]],
    n_app: int = 500,
    seed: int = DEFAULT_SEED,
    n_chunks: int = 50,
    chunk_bytes: int = 120_000,
) -> tuple[list[list[str]], dict[str, object]]:
    """Sample automatic examples without reusing the manually labeled sentences."""
    reserved_text = {sentence_key(words) for words in reserved}
    file_size = gpac_path.stat().st_size
    seen: set[str] = set()
    pool: list[list[str]] = []
    candidates_scanned = 0
    digest = hashlib.sha256()

    with gpac_path.open("rb") as fh:
        for idx in range(n_chunks):
            offset = int((file_size - chunk_bytes) * idx / max(1, n_chunks - 1))
            offset = max(0, offset)
            fh.seek(offset)
            chunk = fh.read(chunk_bytes)
            digest.update(chunk)
            text = normalize_stops(chunk.decode("utf-8", errors="ignore"))

            # Discard the first and last partial sentences inside a raw byte slice.
            first_end = text.find("።")
            last_end = text.rfind("።")
            if first_end == -1 or last_end <= first_end:
                continue
            trimmed = text[first_end + 1 : last_end + 1]

            for tokens in raw_sentences(trimmed):
                candidates_scanned += 1
                if not is_clean_amharic_sentence(tokens):
                    continue
                key = sentence_key(tokens)
                if key not in seen:
                    seen.add(key)
                    pool.append(tokens)

    if not reserved_text.issubset(seen):
        raise ValueError("Some manual sentences are absent from the GPAC pool. Check the corpus and tokenization.")
    if len(pool) - len(reserved_text) < n_app:
        raise ValueError(f"Not enough distinct GPAC sentences for {n_app} automatic examples")

    random.Random(seed).shuffle(pool)
    # Keep existing demo IDs stable: replace only overlaps with the next eligible sentences.
    replacements = (s for s in pool[n_app:] if sentence_key(s) not in reserved_text)
    app_sentences = [next(replacements) if sentence_key(s) in reserved_text else s for s in pool[:n_app]]

    extraction_info = {
        "gpac_file_bytes": file_size,
        "sampled_bytes_sha256": digest.hexdigest(),
        "offsets_sampled": n_chunks,
        "chunk_bytes": chunk_bytes,
        "candidate_segments_scanned": candidates_scanned,
        "clean_dedup_pool_size": len(pool),
        "app_sentences_selected": len(app_sentences),
        "manual_sentences_excluded": len(reserved_text),
        "seed": seed,
    }
    return app_sentences, extraction_info


def run_gpac_application(
    gpac_path: Path,
    models_dir: Path,
    outputs_dir: Path,
    manual_tsv: Path = MANUAL_TSV,
) -> dict[str, object]:
    """Tag 500 GPAC sentences and log OOV statistics without modifying the human labels."""
    gpac_dir = outputs_dir / "gpac"
    gpac_dir.mkdir(parents=True, exist_ok=True)
    tags, word_to_id, meta, arrays = load_saved_model(models_dir)
    unk_mode = str(meta["unk_mode"])

    manual = load_manual_sentences(manual_tsv, tags)
    reserved = {tuple(row[0] for row in rows) for rows in manual.values()}
    app_sents, extraction_info = sample_gpac_sentences(gpac_path, reserved)

    phrases = frozenset(meta.get("phrases", []))
    total_tokens = 0
    unk_tokens = 0
    unk_bucket_counts: Counter[str] = Counter()
    unk_word_counts: Counter[str] = Counter()
    unk_examples: list[dict[str, str]] = []
    pred_tag_counts: Counter[str] = Counter()

    tagged_path = gpac_dir / "gpac_500_tagged.tsv"
    with tagged_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("Sentence ID\tWord\tPredicted tag\n")
        for sid, tokens in enumerate(app_sents, 1):
            words = merge_phrases(tokens, phrases)
            pred_tags, _, trace = viterbi_decode(
                words, tags, arrays["log_pi"], arrays["log_A"], arrays["log_B"],
                word_to_id, unk_mode=unk_mode, return_trace=True,
            )
            assert trace is not None
            for w, p, m, u in zip(words, pred_tags, trace.mapped_tokens, trace.is_unknown):
                assert "\t" not in w and "\n" not in w
                fh.write(f"{sid}\t{w}\t{p}\n")
                total_tokens += 1
                pred_tag_counts[p] += 1
                if u:
                    unk_tokens += 1
                    unk_bucket_counts[m] += 1
                    unk_word_counts[w] += 1
                    if len(unk_examples) < 15:
                        unk_examples.append({
                            "sentence_id": str(sid),
                            "word": w,
                            "unk_bucket": m,
                            "predicted_tag": p,
                        })

    # Recheck the report's language threshold excluding all punctuation-only tokens.
    selected = app_sents + [[row[0] for row in rows] for rows in manual.values()]
    extraction_info["passed_language_recheck"] = sum(map(enough_ethiopic, selected))
    stats = {
        "extraction": extraction_info,
        "application_tokens": total_tokens,
        "unknown_tokens": unk_tokens,
        "unknown_share_pct": round(100.0 * unk_tokens / total_tokens, 4),
        "unknown_bucket_counts": dict(unk_bucket_counts.most_common()),
        "top_unknown_gpac_words": [
            {"word": w, "count": c} for w, c in unk_word_counts.most_common(20)
        ],
        "sample_unknown_predictions": unk_examples,
        "predicted_tag_distribution": dict(pred_tag_counts.most_common()),
    }
    (gpac_dir / "gpac_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return stats


def score_manual_gpac(
    manual_tsv: Path,
    models_dir: Path,
    outputs_dir: Path,
    examples: Examples | None = None,
) -> dict[str, object]:
    """Evaluate saved HMM against manually annotated GPAC sentences and report agreement."""
    tags, word_to_id, meta, arrays = load_saved_model(models_dir)
    unk_mode = str(meta["unk_mode"])
    sentences = load_manual_sentences(manual_tsv, tags)
    gold_all: list[str] = []
    ann1_all: list[str] = []
    ann2_all: list[str] = []

    pred_all: list[str] = []
    known_flags: list[bool] = []
    mismatches: list[dict[str, object]] = []
    for sid in sorted(sentences):
        words, ann1, ann2, gold = zip(*sentences[sid])
        ann1_all.extend(ann1)
        ann2_all.extend(ann2)
        gold_all.extend(gold)
        pred, _, trace = viterbi_decode(
            words, tags, arrays["log_pi"], arrays["log_A"], arrays["log_B"],
            word_to_id, unk_mode=unk_mode, return_trace=True,
        )
        assert trace is not None
        if examples is not None and sid in CASES["GPAC"]:
            examples["GPAC", sid] = gold, trace
        pred_all.extend(pred)
        known_flags.extend(not u for u in trace.is_unknown)
        for pos, (w, g, p, u, m) in enumerate(zip(words, gold, pred, trace.is_unknown, trace.mapped_tokens), 1):
            if g != p:
                mismatches.append({
                    "sentence_id": sid,
                    "position": pos,
                    "sentence": " ".join(words),
                    "word": w,
                    "gold": g,
                    "pred": p,
                    "is_unk": u,
                    "mapped_token": m,
                })

    active_tags = sorted(set(gold_all) | set(pred_all))
    total = len(gold_all)
    correct = sum(1 for g, p in zip(gold_all, pred_all) if g == p)
    known_tot = sum(1 for k in known_flags if k)
    known_cor = sum(1 for g, p, k in zip(gold_all, pred_all, known_flags) if k and g == p)
    unk_tot = total - known_tot
    unk_cor = correct - known_cor

    eval_summary = {
        "manual_sentences": len(sentences),
        "manual_tokens": total,
        "correct_tokens": correct,
        "known_tokens": known_tot,
        "unknown_tokens": unk_tot,
        "active_tags_count": len(active_tags),
        "accuracy": correct / total,
        "known_accuracy": known_cor / known_tot if known_tot else 0.0,
        "unknown_accuracy": unk_cor / unk_tot if unk_tot else 0.0,
        "unknown_share_pct": round(100.0 * unk_tot / total, 2),
        "macro_f1_active": float(f1_score(gold_all, pred_all, labels=active_tags, average="macro", zero_division=0)),
        "agreement": {
            "annotators_checked": 2,
            "raw_agreement": sum(a == b for a, b in zip(ann1_all, ann2_all)) / total,
            "cohens_kappa": float(cohen_kappa_score(ann1_all, ann2_all)),
        },
        "mismatches_sample": mismatches[:30],
    }
    gpac_dir = outputs_dir / "gpac"
    gpac_dir.mkdir(parents=True, exist_ok=True)
    (gpac_dir / "gpac_manual_eval.json").write_text(
        json.dumps(eval_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return eval_summary


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Apply saved HMM tagger to GPAC")
    parser.add_argument(
        "--score-manual",
        action="store_true",
        help="Score manually annotated data/annotations/gpac_manual_25.tsv",
    )
    args = parser.parse_args()

    if args.score_manual:
        res = score_manual_gpac(
            MANUAL_TSV,
            root / "models",
            root / "outputs",
        )
    else:
        res = run_gpac_application(
            root / "data" / "raw" / "GPAC.txt",
            root / "models",
            root / "outputs",
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
