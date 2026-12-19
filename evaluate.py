"""
MeetingAI - Final evaluation on the held-out TEST meetings (ES2004a-d, ES2014a-d)

For every test meeting:
  1. Load the full meeting audio (mono 16 kHz)
  2. ONE VAD segmentation, shared by both models (identical segmentation)
  3. Whisper baseline and fine-tuned (v5) on the same chunks, same decoding
     (beam search 5 by default, --beams 1 = greedy), same text normalizer
     ->  WER + processing time
  4. Speaker diarization (ECAPA + K-means, 4 speakers) -> label-matched agreement,
     with and without overlapping speech
  5. Save transcripts (plain ASR + full transcript with speakers)

The reference annotations (data/test_reference.json) are used ONLY for scoring,
never as model input.

Run (from the project folder):
    python evaluate.py                         # all 8 test meetings
    python evaluate.py --meetings ES2004a      # just one (quick check)
    python evaluate.py --models baseline v1 finetuned   # also the v1 experiment
Outputs in results/final/ (or --out): test_results.json, test_summary.csv, transcripts/
"""
import os
import json
import time
import argparse

import numpy as np
import pandas as pd
import jiwer

from src.audio_utils import load_audio
from src.vad import detect_speech, merge_intervals, frame_scores
from src.asr import transcribe_chunks, load_model, normalize_text, NUM_BEAMS
from src.diarization import diarize, load_encoder, score_diarization
from src.alignment import align, to_txt

TEST_MEETINGS = [s + p for s in ("ES2004", "ES2014") for p in "abcd"]
REF_PATH = os.path.join("data", "test_reference.json")
AUDIO_DIR = "audio"
OUT_DIR = "results"
N_SPEAKERS = 4                       # every AMI scenario meeting has 4 participants


# =====================================================================
#  Reference helpers (scoring only)
# =====================================================================
def reference_text(ref_meeting):
    """All reference segments in time order -> one string."""
    segs = sorted(ref_meeting["segments"], key=lambda s: s["start"])
    return " ".join(s["text"] for s in segs)


def reference_turns(ref_meeting, merge_gap=0.3):
    """Speaker turns from the reference word times: [(start, end, speaker)]."""
    by_spk = {}
    for s in ref_meeting["segments"]:
        for w in s.get("words", []):
            if w["s"] is not None and w["e"] is not None and w["e"] > w["s"]:
                by_spk.setdefault(s["speaker"], []).append((w["s"], w["e"]))
    out = []
    for spk, iv in by_spk.items():
        out += [(a, b, spk) for a, b in merge_intervals(iv, merge_gap)]
    return sorted(out)


def wer_details(ref, hyp):
    """WER (%) + error counts, after the shared normalizer."""
    r, h = normalize_text(ref), normalize_text(hyp)
    if not r:
        return None
    o = jiwer.process_words(r, h if h else "")
    n = o.hits + o.substitutions + o.deletions
    return {"wer": round(100 * o.wer, 2), "ref_words": n,
            "sub": o.substitutions, "del": o.deletions, "ins": o.insertions,
            "_ref": r, "_hyp": h}


# =====================================================================
#  Evaluation of one meeting
# =====================================================================
def evaluate_meeting(meeting, ref, models, out_dir, num_beams=1, batch_size=8, vad_kwargs=None):
    path = os.path.join(AUDIO_DIR, f"{meeting}.Mix-Headset.wav")
    y, sr = load_audio(path)
    audio_sec = len(y) / sr
    row = {"meeting": meeting, "audio_min": round(audio_sec / 60, 2)}

    # 1) one shared VAD segmentation
    t = time.time()
    segs = detect_speech(y, sr, **(vad_kwargs or {}))
    vad_sec = time.time() - t
    ref_speech = merge_intervals([(a, b) for a, b, _ in reference_turns(ref)], 0.3)
    vs = frame_scores(segs, ref_speech, audio_sec)
    row.update({"vad_segments": len(segs), "vad_recall": vs["recall"],
                "vad_precision": vs["precision"]})

    # 2) ASR with each model on the SAME chunks
    ref_txt = reference_text(ref)
    asr_out = {}
    for m in models:
        load_model(m)                                    # loading not timed
        t = time.time()
        res = transcribe_chunks(y, segs, m, sr, num_beams=num_beams, batch_size=batch_size)
        asr_sec = time.time() - t
        asr_out[m] = res
        hyp_txt = " ".join(r["text"] for r in res)
        d = wer_details(ref_txt, hyp_txt)
        row[f"wer_{m}"] = d["wer"]
        row[f"sub_{m}"], row[f"del_{m}"], row[f"ins_{m}"] = d["sub"], d["del"], d["ins"]
        row["ref_words"] = d["ref_words"]
        row[f"time_{m}_sec"] = round(vad_sec + asr_sec, 1)
        row[f"rtf_{m}"] = round((vad_sec + asr_sec) / audio_sec, 3)
        with open(os.path.join(out_dir, f"{meeting}_{m}_asr.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(f"[{r['start']:.2f}-{r['end']:.2f}] {r['text']}" for r in res))

    # 3) diarization (independent of the ASR model)
    t = time.time()
    turns = diarize(y, segs, N_SPEAKERS, sr)
    row["diar_time_sec"] = round(time.time() - t, 1)
    ref_turns = reference_turns(ref)
    s_ex = score_diarization(turns, ref_turns, audio_sec, exclude_overlap=True)
    s_in = score_diarization(turns, ref_turns, audio_sec, exclude_overlap=False)
    row.update({"spk_agree_no_overlap": s_ex["agreement"],
                "spk_agree_with_overlap": s_in["agreement"],
                "overlap_sec": s_ex["overlap_sec"],
                "ref_speech_sec": s_ex["ref_speech_sec"],
                "spk_mapping": json.dumps(s_ex["mapping"])})

    # 4) full transcript with speakers (fine-tuned model if available)
    best = "finetuned" if "finetuned" in asr_out else models[0]
    transcript = align(asr_out[best], turns)
    with open(os.path.join(out_dir, f"{meeting}_{best}_transcript.txt"), "w", encoding="utf-8") as f:
        f.write(to_txt(transcript, header=f"MeetingAI transcript - {meeting} ({best})"))
    return row, asr_out


# =====================================================================
def main():
    p = argparse.ArgumentParser(description="Evaluate MeetingAI on the AMI test meetings.")
    p.add_argument("--meetings", nargs="*", default=TEST_MEETINGS)
    p.add_argument("--models", nargs="*", default=["baseline", "finetuned"])
    p.add_argument("--beams", type=int, default=NUM_BEAMS,
                   help=f"1 = greedy, 5 = beam search (same for all models; default {NUM_BEAMS} = final system)")
    p.add_argument("--out", default=os.path.join(OUT_DIR, "final"), help="output folder (default: results/final)")
    p.add_argument("--margin", type=float, default=None, help="VAD margin in dB (default: src/vad.py = 12)")
    p.add_argument("--pad", type=float, default=None, help="VAD padding in s (default: src/vad.py = 0.3)")
    p.add_argument("--max-chunk", type=float, default=None, help="max chunk length in s (default: 30)")
    a = p.parse_args()
    out_dir = a.out
    batch = 8 if a.beams == 1 else 4           # beam search needs more GPU memory
    vad_kwargs = {k: v for k, v in {"margin_db": a.margin, "pad": a.pad, "max_chunk": a.max_chunk}.items()
                  if v is not None}

    bad = [m for m in a.meetings if m not in TEST_MEETINGS]
    if bad:
        raise SystemExit(f"Not test meetings: {bad}. Test = {TEST_MEETINGS}")
    with open(REF_PATH, encoding="utf-8") as f:
        refs = json.load(f)

    tdir = os.path.join(out_dir, "transcripts")
    os.makedirs(tdir, exist_ok=True)
    print("Loading models ...")
    for m in a.models:
        load_model(m)
    load_encoder()

    rows, corpus = [], {m: {"ref": [], "hyp": []} for m in a.models}
    for i, meeting in enumerate(a.meetings, 1):
        t0 = time.time()
        row, asr_out = evaluate_meeting(meeting, refs[meeting], a.models, tdir, a.beams, batch, vad_kwargs)
        rows.append(row)
        for m in a.models:
            corpus[m]["ref"].append(normalize_text(reference_text(refs[meeting])))
            corpus[m]["hyp"].append(normalize_text(" ".join(r["text"] for r in asr_out[m])))
        wers = " | ".join(f"WER {m}: {row[f'wer_{m}']:.2f}%" for m in a.models)
        print(f"[{i}/{len(a.meetings)}] {meeting} ({row['audio_min']} min): {wers} | "
              f"speakers: {row['spk_agree_no_overlap']:.3f} | {time.time() - t0:.0f}s")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "test_summary.csv"), index=False)

    # ---------------- overall numbers ----------------
    total_audio = df["audio_min"].sum() * 60
    overall = {"meetings": a.meetings, "audio_hours": round(total_audio / 3600, 2),
               "decoding": ("greedy (num_beams=1)" if a.beams == 1 else f"beam search (num_beams={a.beams})")
                           + ", same VAD chunks and decoding for all models",
               "normalizer": "Whisper EnglishTextNormalizer", "vad_settings": vad_kwargs or "defaults", "n_speakers": N_SPEAKERS}
    for m in a.models:
        o = jiwer.process_words(corpus[m]["ref"], corpus[m]["hyp"])
        overall[f"test_wer_{m}"] = round(100 * o.wer, 2)
        overall[f"processing_sec_{m}"] = round(df[f"time_{m}_sec"].sum(), 1)
        overall[f"rtf_{m}"] = round(df[f"time_{m}_sec"].sum() / total_audio, 3)
    if {"baseline", "finetuned"} <= set(a.models):
        b, f_ = overall["test_wer_baseline"], overall["test_wer_finetuned"]
        overall["relative_wer_reduction_%"] = round(100 * (b - f_) / b, 1)
    w = df["ref_speech_sec"]
    overall["speaker_agreement_no_overlap"] = round(float(np.average(df["spk_agree_no_overlap"], weights=w)), 3)
    overall["speaker_agreement_with_overlap"] = round(float(np.average(df["spk_agree_with_overlap"], weights=w)), 3)
    overall["overlap_share_of_speech_%"] = round(100 * df["overlap_sec"].sum() / w.sum(), 1)
    overall["vad_recall"] = round(float(np.average(df["vad_recall"], weights=w)), 3)
    overall["vad_precision"] = round(float(np.average(df["vad_precision"], weights=w)), 3)

    with open(os.path.join(out_dir, "test_results.json"), "w") as f:
        json.dump({"overall": overall, "per_meeting": rows}, f, indent=2)

    cols = ["meeting", "audio_min"] + [f"wer_{m}" for m in a.models] + \
           [f"time_{m}_sec" for m in a.models] + ["spk_agree_no_overlap", "spk_agree_with_overlap"]
    print("\n== Per meeting ==")
    print(df[cols].to_string(index=False))
    print("\n== Overall (test set) ==")
    for k, v in overall.items():
        print(f"  {k}: {v}")
    print(f"\nSaved: {out_dir}/test_results.json, {out_dir}/test_summary.csv, {tdir}/")


if __name__ == "__main__":
    main()