"""
Client for the XTTS-v2 RunPod serverless endpoint.

Usage:
  - Upload a clean 6-30s sample of YOUR voice to R2 once (e.g. voice-refs/vishal.wav).
  - Call generate() per script; it returns/saves the cloned voiceover.

Env needed:
  RUNPOD_API_KEY, XTTS_ENDPOINT_ID
"""

import os
import time
import base64
import requests

RUNPOD_API_KEY = os.environ["RUNPOD_API_KEY"]
ENDPOINT_ID = os.environ["XTTS_ENDPOINT_ID"]

BASE = f"https://api.runpod.ai/v2/{ENDPOINT_ID}"
HEADERS = {"Authorization": f"Bearer {RUNPOD_API_KEY}",
           "Content-Type": "application/json"}


def generate(text, speaker_wav_url, language="hi",
             output_r2_key=None, save_path=None, poll=2.0, timeout=600):
    """Generate cloned voiceover. Returns dict with r2_url and/or local save_path."""
    payload = {"input": {
        "text": text,
        "language": language,
        "speaker_wav_url": speaker_wav_url,
    }}
    if output_r2_key:
        payload["input"]["output_r2_key"] = output_r2_key

    r = requests.post(f"{BASE}/run", json=payload, headers=HEADERS)
    r.raise_for_status()
    job_id = r.json()["id"]

    deadline = time.time() + timeout
    while time.time() < deadline:
        s = requests.get(f"{BASE}/status/{job_id}", headers=HEADERS).json()
        status = s.get("status")
        if status == "COMPLETED":
            out = s["output"]
            if save_path and out.get("audio_base64"):
                with open(save_path, "wb") as f:
                    f.write(base64.b64decode(out["audio_base64"]))
                out["save_path"] = save_path
            return out
        if status in ("FAILED", "CANCELLED"):
            raise RuntimeError(f"Job {status}: {s}")
        time.sleep(poll)
    raise TimeoutError("XTTS job timed out")


# XTTS has a per-call length sweet spot (~250 chars). For long scripts,
# split by sentence, generate per chunk, then concat with ffmpeg.
def split_text(text, max_chars=240):
    import re
    sentences = re.split(r"(?<=[.!?।])\s+", text.strip())
    chunks, cur = [], ""
    for s in sentences:
        if len(cur) + len(s) + 1 <= max_chars:
            cur = (cur + " " + s).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = s
    if cur:
        chunks.append(cur)
    return chunks


if __name__ == "__main__":
    # Example
    VOICE_REF = "https://pub-XXXX.r2.dev/voice-refs/vishal.wav"
    script = "Aaj hum baat karenge ek important geopolitical development ke baare mein."
    res = generate(script, VOICE_REF, language="hi", save_path="out.wav")
    print(res)
