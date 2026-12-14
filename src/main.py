"""Single-command reproducibility runner"""

from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

from error_analysis import write_evidence
from evaluate import run_test_evaluation
from gpac_apply import MANUAL_TSV, run_gpac_application, score_manual_gpac
from gui.tagger import LoadedPOSTagger, run_demo5
from preprocess import DEFAULT_SEED, run_preprocessing
from train_hmm import run_training_and_tuning
from viterbi import run_viterbi_demos

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    raw_wic = ROOT / "data" / "raw" / "wic.vert.gz"
    raw_gpac = ROOT / "data" / "raw" / "GPAC.txt"
    processed_dir = ROOT / "data" / "processed"
    models_dir = ROOT / "models"
    outputs_dir = ROOT / "outputs"
    for path in (raw_wic, raw_gpac, MANUAL_TSV):
        if not path.is_file():
            raise FileNotFoundError(f"Required input missing: {path}. See README.md for setup.")

    print("=== [1/6] Preprocessing WIC corpus ===")
    t1 = run_preprocessing(raw_wic, processed_dir, outputs_dir, seed=DEFAULT_SEED)
    print(f"Splits: {t1['splits']}")

    print("\n=== [2/6] Training HMM & tuning on validation ===")
    t2 = run_training_and_tuning(processed_dir, models_dir, outputs_dir)
    print("Best config:", json.dumps(t2["best_config"], indent=2))

    print("\n=== [3/6] Running Viterbi demos & underflow verification ===")
    t3 = run_viterbi_demos(processed_dir, models_dir, outputs_dir)
    print("Mini worked trace match:", t3["mini_worked_example"]["matches_hand_trace"])
    print("Synthetic underflow check:", t3["underflow_demo"]["compound_long_sentence_underflow"])

    print("\n=== [4/6] Running Integrated Tagger 5-sentence demo ===")
    tagger = LoadedPOSTagger(models_dir)
    t4 = run_demo5(tagger, outputs_dir)
    print(f"Tagged {len(t4)} non-WIC sentences -> outputs/tagger/demo_5_sentences.md")

    print("\n=== [5/6] Evaluating once on WIC Test Set + MFT baseline ===")
    examples = {}
    t5 = run_test_evaluation(processed_dir, models_dir, outputs_dir, examples)
    print("WIC underflow check:", t5["underflow_demo"])
    print("HMM test scores:", json.dumps(t5["hmm_scores"], indent=2))
    print("MFT (freq>=1) test scores:", json.dumps(t5["mft_freq1_scores"], indent=2))

    print("\n=== [6/6] Applying saved HMM to GPAC ===")
    t6 = run_gpac_application(raw_gpac, models_dir, outputs_dir, MANUAL_TSV)
    print(
        f"GPAC application: {t6['application_tokens']} tokens, "
        f"{t6['unknown_tokens']} unknown ({t6['unknown_share_pct']}%)"
    )

    manual = score_manual_gpac(MANUAL_TSV, models_dir, outputs_dir, examples)
    print(f"Manual GPAC: {manual['correct_tokens']}/{manual['manual_tokens']} correct "
          f"({manual['accuracy']:.2%}), macro F1 = {manual['macro_f1_active']:.4f}")

    write_evidence(ROOT, examples)
    manifest = {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "pandas", "matplotlib", "seaborn", "scikit-learn")},
        "wic_sha256": hashlib.sha256(raw_wic.read_bytes()).hexdigest(),
        "gpac_windows_sha256": t6["extraction"]["sampled_bytes_sha256"],
        "annotations_sha256": hashlib.sha256(MANUAL_TSV.read_bytes()).hexdigest(),
        "wic_seed": t1["seed"],
        "gpac_seed": t6["extraction"]["seed"],
        "model": t2["best_config"],
    }
    (outputs_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nReproducibility run completed cleanly.")


if __name__ == "__main__":
    main()
