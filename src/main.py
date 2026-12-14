"""Single-command reproducibility runner"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import run_test_evaluation
from gpac_apply import run_gpac_application, score_manual_gpac
from preprocess import DEFAULT_SEED, run_preprocessing
from tagger import LoadedPOSTagger, run_demo5
from train_hmm import run_training_and_tuning
from viterbi import run_viterbi_demos


def main() -> None:
    raw_wic = ROOT / "data" / "raw" / "wic.vert.gz"
    raw_gpac = ROOT / "data" / "raw" / "GPAC.txt"
    processed_dir = ROOT / "data" / "processed"
    models_dir = ROOT / "models"
    outputs_dir = ROOT / "outputs"

    print("=== [1/6] Preprocessing WIC corpus ===")
    t1 = run_preprocessing(raw_wic, processed_dir, outputs_dir, seed=DEFAULT_SEED)
    print(f"Splits: {t1['splits']}")

    print("\n=== [2/6] Training HMM & tuning on validation ===")
    t2 = run_training_and_tuning(processed_dir, models_dir, outputs_dir)
    print("Best config:", json.dumps(t2["best_config"], indent=2))

    print("\n=== [3/6] Running Viterbi demos & underflow verification ===")
    t3 = run_viterbi_demos(processed_dir, models_dir, outputs_dir)
    print("Mini worked trace match:", t3["mini_worked_example"]["matches_hand_trace"])
    print("Underflow check (110 tokens):", t3["underflow_demo"]["compound_long_sentence_underflow"])

    print("\n=== [4/6] Running Integrated Tagger 5-sentence demo ===")
    tagger = LoadedPOSTagger(models_dir)
    t4 = run_demo5(tagger, outputs_dir)
    print(f"Tagged {len(t4)} non-WIC sentences -> outputs/tagger/demo_5_sentences.md")

    print("\n=== [5/6] Evaluating once on WIC Test Set + MFT baseline ===")
    t5 = run_test_evaluation(processed_dir, models_dir, outputs_dir)
    print("HMM test scores:", json.dumps(t5["hmm_scores"], indent=2))
    print("MFT (freq>=1) test scores:", json.dumps(t5["mft_freq1_scores"], indent=2))

    print("\n=== [6/6] Applying saved HMM to GPAC ===")
    t6 = run_gpac_application(raw_gpac, models_dir, outputs_dir)
    print(
        f"GPAC application: {t6['application_tokens']} tokens, "
        f"{t6['unknown_tokens']} unknown ({t6['unknown_share_pct']}%)"
    )

    manual_tsv = outputs_dir / "gpac" / "gpac_manual_25.tsv"
    if manual_tsv.exists():
        first_data = [
            ln.split("\t")
            for ln in manual_tsv.read_text(encoding="utf-8").splitlines()[1:]
            if ln.strip()
        ]
        if first_data and all(len(p) >= 5 and (p[4].strip() or p[2].strip()) for p in first_data):
            t6_eval = score_manual_gpac(manual_tsv, models_dir, outputs_dir)
            print("Manual GPAC evaluation:", json.dumps(t6_eval, indent=2))
        else:
            print(
                "Note: outputs/gpac/gpac_manual_25.tsv has blank manual tags; "
                "fill them and run `python src/gpac_apply.py --score-manual` to compute manual GPAC scores."
            )

    print("\nReproducibility run completed cleanly.")


if __name__ == "__main__":
    main()
