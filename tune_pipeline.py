"""
MeetingAI - Tune the pipeline settings on the VALIDATION meetings (no training)

The fine-tuned model reaches ~9% WER on clean validation clips but ~19% on full test meetings:
much of the remaining error comes from the pipeline (VAD cuts, chunk length, decoding), not the model.
This script runs the whole recognition pipeline (VAD -> Whisper chunks) on the full validation
meetings (ES2003a-d, ES2011a-d) and measures WER for several settings, one group at a time:

    stage 1  VAD margin (dB)          12 / 15 / 18
    stage 2  max chunk length (s)     30 / 20
    stage 3  padding around speech    0.15 / 0.30
    stage 4  decoding                 greedy / beam search 5

Each stage keeps the best value of the previous ones. Only validation meetings are used, so the
test set stays untouched; the chosen settings are then used for BOTH models on the test set.

Run (from the project folder, GUI and notebooks closed):
    python tune_pipeline.py              # all 8 validation meetings (~50-60 min)
    python tune_pipeline.py --quick      # 4 meetings (~25-30 min)
"""
import os
import json
import time
import argparse

import jiwer
import pandas as pd

import prepare_data as P
from src.audio_utils import load_audio
from src.vad import detect_speech, MARGIN_DB, PAD, MAX_CHUNK
from src.asr import transcribe_chunks, load_model, normalize_text

VAL_MEETINGS = [s + p for s in P.VAL for p in "abcd"]            # ES2003a-d, ES2011a-d
QUICK_MEETINGS = ["ES2003a", "ES2003c", "ES2011a", "ES2011c"]
OUT_DIR = os.path.join("results", "tuning")


def reference_text(meeting):
    """All reference words of the meeting in time order (every speaker, overlap included),
    built the same way as the test reference used by evaluate.py."""
    segs, _ = P.parse_meeting(meeting)
    segs = [s for s in segs if s["start"] is not None and s["end"] is not None]
    return " ".join(s["text"] for s in sorted(segs, key=lambda s: s["start"]))


def run_config(meetings, refs, model, cfg):
    """Corpus WER (%) of the pipeline on the given meetings with one setting."""
    hyps, t0 = [], time.time()
    batch = 8 if cfg["beams"] == 1 else 4
    for m in meetings:
        y, sr = load_audio(os.path.join("audio", f"{m}.Mix-Headset.wav"))
        segs = detect_speech(y, sr, margin_db=cfg["margin"], pad=cfg["pad"], max_chunk=cfg["max_chunk"])
        res = transcribe_chunks(y, segs, model, sr, num_beams=cfg["beams"], batch_size=batch)
        hyps.append(normalize_text(" ".join(r["text"] for r in res)))
    o = jiwer.process_words([refs[m] for m in meetings], hyps)
    return {**cfg, "wer": round(100 * o.wer, 2), "sub": o.substitutions, "del": o.deletions,
            "ins": o.insertions, "minutes": round((time.time() - t0) / 60, 1)}


def main():
    ap = argparse.ArgumentParser(description="Tune VAD / chunking / decoding on the validation meetings.")
    ap.add_argument("--model", default="finetuned",
                    help="model used for tuning (default: finetuned = v5, the final model; v1 was tuned first)")
    ap.add_argument("--quick", action="store_true", help="use 4 validation meetings instead of 8")
    a = ap.parse_args()

    meetings = QUICK_MEETINGS if a.quick else VAL_MEETINGS
    assert not set(meetings) & {s + p for s in P.TEST for p in "abcd"}, "test meetings must not be used"
    os.makedirs(OUT_DIR, exist_ok=True)

    import transformers
    transformers.logging.set_verbosity_error()
    print(f"model: {a.model} | validation meetings: {meetings}")
    load_model(a.model)
    refs = {m: normalize_text(reference_text(m)) for m in meetings}
    print(f"reference words: {sum(len(r.split()) for r in refs.values())}")

    best = {"margin": MARGIN_DB, "max_chunk": MAX_CHUNK, "pad": PAD, "beams": 1}
    stages = [("margin", [12.0, 15.0, 18.0]),
              ("max_chunk", [30.0, 20.0]),
              ("pad", [0.15, 0.30]),
              ("beams", [1, 5])]
    rows, done = [], {}
    for name, values in stages:
        print(f"\n== stage: {name} ==")
        stage_rows = []
        for v in values:
            cfg = {**best, name: v}
            key = json.dumps(cfg, sort_keys=True)
            if key in done:                                   # already measured in an earlier stage
                r = done[key]
            else:
                r = run_config(meetings, refs, a.model, cfg)
                done[key] = r
                rows.append({"stage": name, **r})
                pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "pipeline_tuning.csv"), index=False)
            print(f"  {name}={v}: WER {r['wer']:.2f}%  (sub {r['sub']}, del {r['del']}, ins {r['ins']}, "
                  f"{r['minutes']} min)", flush=True)
            stage_rows.append(r)
        winner = min(stage_rows, key=lambda r: r["wer"])
        best = {k: winner[k] for k in best}
        print(f"  -> keep {name} = {best[name]}")

    default = done[json.dumps({"margin": MARGIN_DB, "max_chunk": MAX_CHUNK, "pad": PAD, "beams": 1},
                              sort_keys=True)]
    final = done[json.dumps(best, sort_keys=True)]
    summary = {"model": a.model, "validation_meetings": meetings,
               "default_settings": {k: default[k] for k in best}, "default_val_wer": default["wer"],
               "best_settings": best, "best_val_wer": final["wer"],
               "selection": "greedy stage-wise search on full validation meetings (corpus WER)"}
    with open(os.path.join(OUT_DIR, "best_config.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n== Result (validation meetings, full pipeline) ==")
    print(f"  default {summary['default_settings']}: WER {default['wer']:.2f}%")
    print(f"  best    {best}: WER {final['wer']:.2f}%")
    print(f"\nNext: evaluate both models on the test set with these settings:")
    print(f"  python evaluate.py --margin {best['margin']} --max-chunk {best['max_chunk']} "
          f"--pad {best['pad']} --beams {best['beams']} --out results/test_tuned")
    print(f"Saved: {OUT_DIR}/pipeline_tuning.csv, {OUT_DIR}/best_config.json")


if __name__ == "__main__":
    main()
