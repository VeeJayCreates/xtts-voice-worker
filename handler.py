"""
RunPod serverless handler for XTTS-v2 voice cloning.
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
    # Cloudflare r2.dev public URLs 403 bare urllib requests (bot protection).
    # Send a browser-like User-Agent so the fetch is allowed.
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                               "AppleWebKit/537.36 (KHTML, like Gecko) "
                               "Chrome/120.0 Safari/537.36"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp, open(path, "wb") as out:
        out.write(resp.read())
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
