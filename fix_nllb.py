"""
One-time fix for the NLLB translation model (bonus) on Windows.

transformers crashes (exit code -1073741819) while it reads NLLB's 2.4 GB pytorch_model.bin.
This script reads the same file with torch directly and saves the model again as
safetensors in models/nllb-200-distilled-600M/. src/multilingual.py then loads that folder,
which does not need the .bin at all.

Run once from the project folder:
    python fix_nllb.py
"""
import os
import sys

NLLB = "facebook/nllb-200-distilled-600M"
OUT = os.path.join("models", "nllb-200-distilled-600M")


def step(msg):
    print(msg, flush=True)


step("1/5 finding the cached checkpoint ...")
from huggingface_hub import hf_hub_download
bin_path = hf_hub_download(NLLB, "pytorch_model.bin")
step(f"    {bin_path} ({os.path.getsize(bin_path):,} bytes)")

step("2/5 reading it with torch (no memory mapping) ...")
import torch
try:
    sd = torch.load(bin_path, map_location="cpu", weights_only=True, mmap=False)
except Exception as e:
    step(f"    weights_only failed ({type(e).__name__}: {e}); retrying without it")
    sd = torch.load(bin_path, map_location="cpu", weights_only=False, mmap=False)
step(f"    {len(sd)} tensors")

step("3/5 building the model and copying the weights ...")
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer
cfg = AutoConfig.from_pretrained(NLLB)
model = AutoModelForSeq2SeqLM.from_config(cfg)
missing, unexpected = model.load_state_dict(sd, strict=False)
model.tie_weights()
missing = [k for k in missing if k not in ("lm_head.weight", "model.encoder.embed_tokens.weight",
                                           "model.decoder.embed_tokens.weight")]
step(f"    missing: {missing or 'none'} | unexpected: {unexpected or 'none'}")
if missing:
    sys.exit("    weights do not match the model - stopping")
del sd

step("4/5 saving as safetensors ...")
os.makedirs(OUT, exist_ok=True)
model.save_pretrained(OUT, safe_serialization=True)
AutoTokenizer.from_pretrained(NLLB).save_pretrained(OUT)
step(f"    saved to {OUT}")

step("5/5 quick test ...")
tok = AutoTokenizer.from_pretrained(OUT, src_lang="eng_Latn")
m = AutoModelForSeq2SeqLM.from_pretrained(OUT).eval()
enc = tok(["Good morning, let's start the meeting."], return_tensors="pt")
ids = m.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids("arb_Arab"), max_new_tokens=40)
step("    " + tok.batch_decode(ids, skip_special_tokens=True)[0])
step("done - the bonus model now loads from models/nllb-200-distilled-600M")
