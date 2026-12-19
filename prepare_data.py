"""
MeetingAI - Download the data (AMI meeting corpus, scenario meetings ES2002-ES2016)
  - 60 Mix-Headset WAV files (ES2002a ... ES2016d) -> audio/
  - Manual annotations v1.6.2: only words/, segments/, corpusResources/ -> annotations/
  - Retries when the AMI server is busy; files already downloaded are skipped

Run (from the project folder):
    python download_data.py
Then check everything with:  python check_data.py
"""
import os
import shutil
import urllib.request
import zipfile

AUDIO_DIR = "audio"
ANN_DIR = "annotations"

# The URL given in the project brief, with the standard mirror path as a fallback
AUDIO_URLS = [
    "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/HeadsetAudio/{m}.Mix-Headset.wav",
    "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav",
]
ANN_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"

SESSIONS = [f"ES20{n:02d}" for n in range(2, 17)]   # ES2002 .. ES2016
MEETINGS = [s + p for s in SESSIONS for p in "abcd"]  # 60 meetings


def download(url, dest, tries=8):
    """Download with retries (the AMI server often answers 503 when busy)."""
    import time
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for t in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            os.replace(tmp, dest)
            time.sleep(3)
            return
        except Exception as e:
            wait = 10 * (t + 1)
            print(f"   retry {t+1}/{tries} after {wait}s ({e})")
            time.sleep(wait)
    raise RuntimeError("gave up: " + url)


def get_audio():
    os.makedirs(AUDIO_DIR, exist_ok=True)
    failed = []
    for i, m in enumerate(MEETINGS, 1):
        dest = os.path.join(AUDIO_DIR, f"{m}.Mix-Headset.wav")
        if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
            print(f"[{i}/60] {m} already exists")
            continue
        for url in AUDIO_URLS:
            try:
                print(f"[{i}/60] downloading {m} ...")
                download(url.format(m=m), dest)
                break
            except Exception as e:
                print(f"    failed from {url.split('/amicorpus/')[0]}...: {e}")
        else:
            failed.append(m)
    if failed:
        print("These files failed, run the script again:", failed)
    else:
        print("All 60 files downloaded")


def get_annotations():
    needed = ["words", "segments", "corpusResources"]
    if all(os.path.isdir(os.path.join(ANN_DIR, d)) for d in needed):
        print("Annotations already exist")
        return
    zip_path = "ami_public_manual_1.6.2.zip"   # keep only the 3 folders we need
    if not os.path.exists(zip_path):
        print("Downloading annotations (22 MB) ...")
        download(ANN_URL, zip_path)
    os.makedirs(ANN_DIR, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            top = name.split("/")[0]
            if top in needed:
                z.extract(name, ANN_DIR)
    print("Annotations extracted to", ANN_DIR)


if __name__ == "__main__":
    get_annotations()
    get_audio()