#!/usr/bin/env python3
"""Download the pinned ASLP-lab/M5-TTS-50M-ONNX FP32 bundle and assemble a
ttsbench phone pack (separate from make_pack.py: M5 has no INT4/FP16 variants,
no preset speakers, and external .npy embeddings).

Layout produced (models/m5-tts-50m-fp32/):
  graphs/      backbone.onnx, depth_frame.onnx, codec_decoder_cached.onnx
  upstream/    tokenizer.json, codec_cached.json, codec_identity.json,
               model_manifest.json (upstream bundle manifest, renamed),
               text_embeddings.npy, audio_embeddings.npy, voices.json
  reference/   default_voice.wav, voice_provenance.json, checksums.json,
               m5_host_loop.py (mirror of tools/m5_host_loop.py)
  manifest.json  ttsbench pack manifest (type m5-tts-50m-onnx; the app
               sha256-verifies every file against it)

The single reference voice is encoded to codec codes HERE, at pack time,
with codec_encoder.onnx (not shipped, matching upstream's Android packager).
Parity gates fail hard (checksums, bundle-manifest shape, vocab/embedding
sizes, encoder identity) rather than shipping a silently-broken pack.

Example:
  python tools/make_m5_pack.py
  python tools/make_m5_pack.py --voice-wav my_voice.wav --voice-text "transcript"
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HF_REPO = "ASLP-lab/M5-TTS-50M-ONNX"
PINNED_REVISION = "6a009494173b36257c1dc8611625956de08b27f3"
# Pinned GitHub commit that supplies the default reference voice wav.
UPSTREAM_CODE_REPO = "ASLP-lab/M5-TTS"
PINNED_CODE_REVISION = "7b82cece14214243c444ae857260b60f41c169b7"
DEFAULT_VOICE_TEXT = "猪携带该疾病，然后通过蚊子传染给人类。"

DOWNLOAD_FILES = [
    "manifest.json", "tokenizer.json", "text_embeddings.npy", "audio_embeddings.npy",
    "backbone.onnx", "depth_frame.onnx", "codec_encoder.onnx", "codec_decoder_cached.onnx",
    "codec_cached.json", "codec_identity.json", "checksums.json",
]
GRAPH_FILES = ["backbone.onnx", "depth_frame.onnx", "codec_decoder_cached.onnx"]
UPSTREAM_FILES = {  # pack upstream/ name -> downloaded name
    "tokenizer.json": "tokenizer.json",
    "codec_cached.json": "codec_cached.json",
    "codec_identity.json": "codec_identity.json",
    "model_manifest.json": "manifest.json",
    "text_embeddings.npy": "text_embeddings.npy",
    "audio_embeddings.npy": "audio_embeddings.npy",
}
EXPECTED_BUNDLE_MANIFEST = {
    "format_version": 1, "architecture": "m5-llama-rq16-qwen3-12hz", "layers": 8,
    "kv_heads": 2, "head_dim": 64, "hidden_size": 512, "codebooks": 16,
    "audio_vocab": 2051, "sample_rate": 24000, "hop_length": 1920,
    "topk": 10, "temperature": 0.9, "min_frames": 6, "max_sequence": 2048,
}


def sha256_hex(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fail(msg: str) -> int:
    print(f"make_m5_pack: {msg}", file=sys.stderr)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="m5-tts-50m-fp32")
    ap.add_argument("--out-root", default="models")
    ap.add_argument("--revision", default=PINNED_REVISION, help=f"pin HF revision (default: pinned {PINNED_REVISION[:12]}...)")
    ap.add_argument("--voice-wav", default=None, help="reference wav (default: upstream aslp_default_voice.wav at the pinned code revision)")
    ap.add_argument("--voice-text", default=DEFAULT_VOICE_TEXT, help="exact transcript of the reference wav")
    ap.add_argument("--voice-name", default="ASLP default voice")
    ap.add_argument("--threads", type=int, default=4, help="threads for pack-time voice encoding")
    args = ap.parse_args()

    if not args.voice_text.strip():
        return fail("--voice-text must be non-empty (the transcript conditions the voice)")

    from huggingface_hub import HfApi, snapshot_download
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from m5_host_loop import encode_reference_audio

    api = HfApi()
    sha = api.model_info(HF_REPO, revision=args.revision).sha
    print(f"hf repo {HF_REPO}@{sha[:12]} (requested {args.revision[:12]})")
    src = Path(snapshot_download(HF_REPO, revision=sha, allow_patterns=DOWNLOAD_FILES))

    # Gate 1: upstream checksums.json (size+sha256). It also covers the
    # window codec_decoder.onnx, which this pack deliberately excludes
    # (only the cached decoder ships), so verify every downloaded file and
    # require every pack-required file to be covered.
    checks = json.loads((src / "checksums.json").read_text(encoding="utf-8"))
    required = [n for n in DOWNLOAD_FILES if n != "checksums.json"]
    for name in required:
        if name not in checks:
            return fail(f"checksums.json does not cover required file {name}")
    verified = 0
    for name in required:
        spec = checks[name]
        path = src / name
        if path.stat().st_size != spec["bytes"] or sha256_hex(path) != spec["sha256"]:
            return fail(f"checksum mismatch for {name}")
        verified += 1
    skipped = sorted(set(checks) - set(required))
    print(f"checksums.json verified ({verified} shipped files; excluded upstream-only: {skipped})")

    # Gate 2: bundle manifest shape (sampling is baked into depth_frame.onnx).
    bundle = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    for key, expected in EXPECTED_BUNDLE_MANIFEST.items():
        if bundle.get(key) != expected:
            return fail(f"bundle manifest {key}={bundle.get(key)!r} != expected {expected!r}")
    if not bundle.get("checkpoint_sha256"):
        return fail("bundle manifest has no checkpoint_sha256")
    print("bundle manifest OK (m5-llama-rq16-qwen3-12hz, topk/temperature baked in)")

    # Gate 3: embedding shapes vs tokenizer vocab / audio vocab.
    import numpy as np
    text_emb_shape = np.load(src / "text_embeddings.npy", mmap_mode="r", allow_pickle=False).shape
    audio_emb_shape = np.load(src / "audio_embeddings.npy", mmap_mode="r", allow_pickle=False).shape
    from tokenizers import Tokenizer
    vocab_size = Tokenizer.from_file(str(src / "tokenizer.json")).get_vocab_size()
    if text_emb_shape != (vocab_size, EXPECTED_BUNDLE_MANIFEST["hidden_size"]):
        return fail(f"text_embeddings shape {text_emb_shape} != tokenizer vocab ({vocab_size}, 512)")
    if audio_emb_shape != (16 * EXPECTED_BUNDLE_MANIFEST["audio_vocab"], EXPECTED_BUNDLE_MANIFEST["hidden_size"]):
        return fail(f"audio_embeddings shape {audio_emb_shape} != (32816, 512)")
    print(f"embeddings OK (text {text_emb_shape}, audio {audio_emb_shape})")

    # Gate 4: encoder identity (voices encoded with a foreign encoder are
    # silently wrong for this codec; never ship them).
    identity = json.loads((src / "codec_identity.json").read_text(encoding="utf-8"))["encoder_sha256"]
    encoder_sha = sha256_hex(src / "codec_encoder.onnx")
    if identity != encoder_sha:
        return fail(f"codec_identity encoder_sha256 != sha256(codec_encoder.onnx) ({identity[:12]} vs {encoder_sha[:12]})")
    print("encoder identity OK")

    pack = Path(args.out_root) / args.name
    (pack / "graphs").mkdir(parents=True, exist_ok=True)
    (pack / "upstream").mkdir(parents=True, exist_ok=True)
    (pack / "reference").mkdir(parents=True, exist_ok=True)
    import shutil
    for name in GRAPH_FILES:
        shutil.copy2(src / name, pack / "graphs" / name)
        print(f"  graph {name} {(src / name).stat().st_size / 1e6:.1f} MB")
    for dest_name, src_name in UPSTREAM_FILES.items():
        shutil.copy2(src / src_name, pack / "upstream" / dest_name)
    shutil.copy2(src / "checksums.json", pack / "reference" / "checksums.json")

    # Reference voice: supplied wav, or the pinned upstream default.
    if args.voice_wav:
        voice_src = Path(args.voice_wav)
        voice_origin = f"local file {voice_src}"
        if not voice_src.is_file():
            return fail(f"--voice-wav not found: {voice_src}")
    else:
        voice_src = pack / "reference" / "default_voice.wav"
        url = (f"https://raw.githubusercontent.com/{UPSTREAM_CODE_REPO}/"
               f"{PINNED_CODE_REVISION}/assets/aslp_default_voice.wav")
        print(f"downloading default reference voice from {url}")
        with urllib.request.urlopen(url) as r, open(voice_src, "wb") as f:
            shutil.copyfileobj(r, f)
        voice_origin = f"{UPSTREAM_CODE_REPO}@{PINNED_CODE_REVISION[:12]} assets/aslp_default_voice.wav"
    if args.voice_wav and Path(args.voice_wav).resolve() != (pack / "reference" / "default_voice.wav").resolve():
        shutil.copy2(voice_src, pack / "reference" / "default_voice.wav")

    try:
        codes = encode_reference_audio(src / "codec_encoder.onnx", voice_src, threads=args.threads)
    except Exception as e:
        return fail(f"voice encoding failed: {e}")
    print(f"voice encoded: {len(codes)} frames x 16 codebooks")

    voices = {"encoder_sha256": identity, "voices": [{
        "name": args.voice_name,
        "reference_text": args.voice_text,
        "codes": codes.astype(int).tolist(),
    }]}
    (pack / "upstream" / "voices.json").write_text(
        json.dumps(voices, ensure_ascii=False, indent=2), encoding="utf-8")
    (pack / "reference" / "voice_provenance.json").write_text(json.dumps({
        "voiceName": args.voice_name,
        "voiceText": args.voice_text,
        "voiceWav": voice_origin,
        "encoderSha256": identity,
        "frames": int(len(codes)),
        "note": "reference voice encoded at pack time with codec_encoder.onnx; only its codec codes ship in the pack",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    host_loop = Path(__file__).resolve().parent / "m5_host_loop.py"
    if host_loop.is_file():
        shutil.copy2(host_loop, pack / "reference" / "m5_host_loop.py")

    files = []
    for path in sorted(pack.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            files.append({"path": str(path.relative_to(pack)).replace("\\", "/"),
                          "size": path.stat().st_size, "sha256": sha256_hex(path)})
    manifest = {
        "version": 1,
        "type": "m5-tts-50m-onnx",
        "sourceRepo": HF_REPO,
        "sourceRevision": sha,
        "precisionDir": "fp32",
        "license": "Apache-2.0",
        "upstreamRepo": UPSTREAM_CODE_REPO,
        "upstreamRevision": PINNED_CODE_REVISION,
        "files": files,
    }
    (pack / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total = sum(f["size"] for f in files)
    print(f"pack {pack} total {total / 1e6:.1f} MB, {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
