"""
MeetingAI - Compare several models on one recording (same VAD, same decoding)

Runs VAD + Whisper with each model on the same audio and prints the transcripts.
If the audio is an AMI meeting, the reference text of the chosen time window is taken
from the AMI word annotations and the WER of each model is computed.

Examples (from the project folder):
    # 3 minutes of the test meeting ES2014a, from 1:00 to 4:00
    python compare_models.py audio/ES2014a.Mix-Headset.wav --start 60 --duration 180

    # any other recording (no reference -> transcripts only)
    python compare_models.py samples/my_clip.wav

    # another recording with its correct transcript in a text file
    python compare_models.py samples/ted_talk.mp3 --ref samples/ted_talk_ref.txt

Models: --models baseline v1 finetuned   (names from MODELS in src/asr.py; finetuned = v5)
Only use test/validation meetings or recordings outside AMI: training meetings were seen by the
fine-tuned models, so a comparison on them is not fair.
"""
import os
import argparse

import jiwer

from src.asr import transcribe_file, normalize_text, load_model

TRAIN_SESSIONS = ["ES2002", "ES2005", "ES2006", "ES2007", "ES2008", "ES2009",
                  "ES2010", "ES2012", "ES2013", "ES2015", "ES2016"]


def ami_reference(meeting, start, end):
    """Reference words of all speakers whose middle falls inside [start, end], in time order."""
    import prepare_data as P
    segs, _ = P.parse_meeting(meeting)
    words = []
    for s in segs:
        for w in s.get("words", []):
            if w["s"] is None or w["e"] is None:
                continue
            mid = (w["s"] + w["e"]) / 2
            if start <= mid <= end:
                words.append((w["s"], w["w"]))
    return " ".join(w for _, w in sorted(words))


def main():
    ap = argparse.ArgumentParser(description="Compare models on one recording.")
    ap.add_argument("path")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--duration", type=float, default=None, help="seconds to use (default: all)")
    ap.add_argument("--models", nargs="*", default=["baseline", "v1", "finetuned"])
    ap.add_argument("--out", default=os.path.join("results", "compare"))
    ap.add_argument("--ref", default=None, help="text file with the correct transcript (non-AMI recordings)")
    a = ap.parse_args()

    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    name = os.path.basename(a.path).split(".")[0]
    meeting = name[:7]
    is_ami = len(meeting) == 7 and meeting.startswith("ES20") and meeting[-1] in "abcd"
    if is_ami and meeting[:6] in TRAIN_SESSIONS:
        print(f"!! {meeting} is a TRAINING meeting: the fine-tuned models have seen it -> not a fair test.")

    ref = None
    if a.ref:
        with open(a.ref, encoding="utf-8") as f:
            ref = normalize_text(f.read())                 # (Laughter), [Applause] etc. are removed
        print(f"reference from {a.ref}: {len(ref.split())} words")
    elif is_ami:
        import soundfile as sf
        total = sf.info(a.path).duration
        end = min(total, a.start + a.duration) if a.duration else total
        ref = normalize_text(ami_reference(meeting, a.start, end))
        print(f"AMI reference: {meeting} {a.start:.0f}-{end:.0f} s, {len(ref.split())} words")

    os.makedirs(a.out, exist_ok=True)
    rows = []
    for m in a.models:
        load_model(m)
        res, info = transcribe_file(a.path, m, offset=a.start, duration=a.duration)
        hyp = " ".join(r["text"] for r in res)
        tag = f"{name}_{int(a.start)}s_{m}"
        with open(os.path.join(a.out, tag + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(f"[{r['start']:.1f}-{r['end']:.1f}] {r['text']}" for r in res))
        row = {"model": m, "asr_sec": info["asr_sec"]}
        if ref:
            o = jiwer.process_words(ref, normalize_text(hyp))
            row.update(wer=round(100 * o.wer, 2), sub=o.substitutions, dele=o.deletions, ins=o.insertions)
        rows.append(row)
        print(f"\n== {m} ==\n{hyp}")

    print("\n== Summary ==")
    for r in rows:
        if "wer" in r:
            print(f"  {r['model']:<10} WER {r['wer']:6.2f}%  (sub {r['sub']}, del {r['dele']}, ins {r['ins']})"
                  f"  ASR {r['asr_sec']} s")
        else:
            print(f"  {r['model']:<10} ASR {r['asr_sec']} s  (no reference -> no WER)")
    print(f"\nTranscripts saved in {a.out}/")


if __name__ == "__main__":
    main()