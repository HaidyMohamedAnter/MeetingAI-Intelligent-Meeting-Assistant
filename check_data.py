"""
MeetingAI - Check the downloaded AMI data
  - 60 Mix-Headset WAV files (ES2002a .. ES2016d): present, readable, 16 kHz
  - annotations: words/ and segments/ XML for every meeting (4 speakers x 60 = 240 each)

Run (from the project folder, after download_data.py):
    python check_data.py
"""
import os
import glob

import soundfile as sf

AUDIO_DIR = "audio"
ANN_DIR = "annotations"
SESSIONS = [f"ES20{n:02d}" for n in range(2, 17)]   # ES2002 .. ES2016
MEETINGS = [s + p for s in SESSIONS for p in "abcd"]  # 60 meetings


def check_audio():
    missing, broken, wrong_sr, total_sec, total_bytes = [], [], [], 0.0, 0
    for m in MEETINGS:
        path = os.path.join(AUDIO_DIR, f"{m}.Mix-Headset.wav")
        if not os.path.exists(path):
            missing.append(m)
            continue
        try:
            info = sf.info(path)
        except Exception as e:
            broken.append(f"{m} ({e})")
            continue
        if info.samplerate != 16000:
            wrong_sr.append(f"{m} ({info.samplerate} Hz)")
        total_sec += info.duration
        total_bytes += os.path.getsize(path)
    ok = len(MEETINGS) - len(missing) - len(broken)
    print(f"Audio: {ok}/{len(MEETINGS)} readable | {total_sec / 3600:.2f} h | "
          f"{total_bytes / 1e9:.2f} GB")
    if missing:
        print("  missing:", missing)
    if broken:
        print("  broken:", broken)
    if wrong_sr:
        print("  not 16 kHz:", wrong_sr)
    return not (missing or broken or wrong_sr)


def check_annotations():
    good = True
    for sub in ("words", "segments"):
        files = glob.glob(os.path.join(ANN_DIR, sub, "ES20*.xml"))
        ours = [f for f in files if os.path.basename(f)[:7] in MEETINGS]
        print(f"{sub}: {len(ours)} files for our 60 meetings (expected 240)")
        if len(ours) != 240:
            good = False
    if not os.path.isdir(os.path.join(ANN_DIR, "corpusResources")):
        print("corpusResources: missing")
        good = False
    else:
        print("corpusResources: OK")
    return good


if __name__ == "__main__":
    a = check_audio()
    b = check_annotations()
    print("\nALL OK" if a and b else "\nSome files are missing -> run download_data.py again")