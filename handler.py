"""
RunPod serverless handler for XTTS-v2 voice cloning.

Input (job["input"]):
  {
    "text": "script to speak",
    "language": "hi" | "en",        # default "hi" for Hinglish-as-Hindi
    "speaker_wav_url": "https://.../your_voice_sample.wav",  # your cloned voice ref
    "output_r2_key": "voiceovers/video_123.wav"   # optional; where to upload result
  }

Output:
  { "audio_base64": "...", "r2_url": "https://..." (if uploaded) }

Notes:
- Model is loaded once at cold start (module level) and reused across warm invocations.
- Bake the model into the image OR mount a network volume at /models to avoid
  re-downloading the ~1.8GB model on every cold start (mirror your idm-vton-models setup).
- speaker_wav: 6-30s of clean mono speech of your voice, 22050Hz+ recommended.
"""

import os
import io
import base64
import tempfile
import urllib.request

import torch
from TTS.api import TTS

# ---- Model load (cold start only) ----
# Model is baked into the image at /app/models/tts (see Dockerfile) -> no volume,
# no runtime download. TTS_HOME must match the Dockerfile's build-time path.
os.environ.setdefault("TTS_HOME", "/app/models/tts")
os.environ.setdefault("COQUI_TOS_AGREED", "1")  # accept XTTS license non-interactively

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(DEVICE)
    return _MODEL


def _download(url: str, suffix: str) -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    urllib.request.urlretrieve(url, path)
    return path


def _upload_r2(local_path: str, key: str) -> str:
    """Upload to R2 via boto3 (S3-compatible). Requires env:
    R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET, R2_PUBLIC_BASE
    """
    import boto3
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
    )
    s3.upload_file(local_path, os.environ["R2_BUCKET"], key,
                   ExtraArgs={"ContentType": "audio/wav"})
    base = os.environ.get("R2_PUBLIC_BASE", "").rstrip("/")
    return f"{base}/{key}" if base else key


def handler(job):
    inp = job["input"]
    text = inp["text"]
    language = inp.get("language", "hi")
    speaker_wav_url = inp["speaker_wav_url"]
    output_r2_key = inp.get("output_r2_key")

    model = get_model()

    speaker_wav = _download(speaker_wav_url, ".wav")
    out_path = tempfile.mktemp(suffix=".wav")

    model.tts_to_file(
        text=text,
        speaker_wav=speaker_wav,
        language=language,
        file_path=out_path,
    )

    with open(out_path, "rb") as f:
        audio_bytes = f.read()

    result = {"audio_base64": base64.b64encode(audio_bytes).decode("utf-8")}

    if output_r2_key:
        try:
            result["r2_url"] = _upload_r2(out_path, output_r2_key)
        except Exception as e:
            result["r2_error"] = str(e)

    # cleanup
    for p in (speaker_wav, out_path):
        try:
            os.remove(p)
        except OSError:
            pass

    return result


import runpod  # noqa: E402
runpod.serverless.start({"handler": handler})
