#!/usr/bin/env python3
"""Download a pinned onnx-community Qwen3-TTS export and assemble a phone pack.

Layout produced (models/<packName>/):
  graphs/      the precision dir's .onnx files + its manifest.json
  upstream/    config/tokenizer files from the HF checkpoint (--tts-dir for inference.py)
  reference/   inference.py + STATUS.md from the ONNX repo (golden-run reference)
  manifest.json  pin record: repos, revisions, per-file sha256/size (app verifies against this)

Example:
  python tools/make_pack.py --precision cpu_int4
  python tools/make_pack.py --precision cpu_fp16
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ONNX_REPO = "onnx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice"
UPSTREAM_REPO = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
# Pinned by default (the revisions the current packs/results were built from).
# Override with --onnx-revision / --upstream-revision only for a deliberate upgrade;
# the resolved SHAs are always recorded in the pack manifest regardless.
PINNED_ONNX_REVISION = "18b0bf898d211718bc33082fadc36a448e0cbc0c"
PINNED_UPSTREAM_REVISION = "85e237c12c027371202489a0ec509ded67b5e4b5"

# Frozen GenerationParams defaults (tts/TtsBackend.kt) mirrored from upstream
# inference.py generate(). generation_config.json agrees on every key except
# max_new_tokens (8192 there vs 2048 in generate()); the Android port follows
# generate(). make_pack/preflight fail if the pinned pack drifts from these.
EXPECTED_GENERATION_DEFAULTS = {
    "do_sample": True,
    "top_k": 50,
    "top_p": 1.0,
    "temperature": 0.9,
    "repetition_penalty": 1.05,
    "sub_do_sample": True,
    "sub_top_k": 50,
    "sub_top_p": 1.0,
    "sub_temperature": 0.9,
    "seed": 0,
    "max_new_tokens": 2048,
}
GENERATION_CONFIG_KEYS = [k for k in EXPECTED_GENERATION_DEFAULTS if k != "seed"]
UPSTREAM_FILES = [
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.json", "merges.txt",
    "special_tokens_map.json", "added_tokens.json",
]


def resolve_revision(api, repo: str, revision: str) -> str:
    return api.model_info(repo, revision=revision).sha


def check_generation_defaults(pack: Path) -> str | None:
    """Fail (return a message) if the downloaded pack's generation defaults
    drift from the frozen Android GenerationParams. Checks
    upstream/generation_config.json (all keys except max_new_tokens, whose
    generate() default is authoritative) and reference/inference.py's
    generate() signature defaults."""
    gen_path = pack / "upstream" / "generation_config.json"
    if gen_path.is_file():
        gen = json.loads(gen_path.read_text(encoding="utf-8"))
        for key in GENERATION_CONFIG_KEYS:
            if key == "max_new_tokens":
                continue
            if key in gen and gen[key] != EXPECTED_GENERATION_DEFAULTS[key]:
                return (f"generation_config.json {key}={gen[key]!r} != frozen "
                        f"default {EXPECTED_GENERATION_DEFAULTS[key]!r}")
    inf_path = pack / "reference" / "inference.py"
    if inf_path.is_file():
        text = inf_path.read_text(encoding="utf-8", errors="replace")
        start = text.find("def generate(")
        if start >= 0:
            sig = text[start:text.find("):", start)]
            for key, expected in EXPECTED_GENERATION_DEFAULTS.items():
                want = ("True" if expected is True else repr(expected)
                        if isinstance(expected, (int, float)) and not isinstance(expected, bool)
                        else str(expected))
                # Word-boundary key match so sub_top_k=50 cannot mask a top_k drift.
                if not re.search(rf"(?<![A-Za-z0-9_]){key}={re.escape(want)}(?![0-9.])", sig):
                    return f"inference.py generate() default {key}={want} not found (drift from frozen defaults?)"
    return None


def sha256_hex(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--precision", default="cpu_int4", help="onnx repo subdir, e.g. cpu_int4 / cpu_fp16")
    ap.add_argument("--name", default=None, help="pack name (default qwen3cv-<precision suffix>)")
    ap.add_argument("--out-root", default="models")
    ap.add_argument("--onnx-repo", default=ONNX_REPO)
    ap.add_argument("--upstream-repo", default=UPSTREAM_REPO)
    ap.add_argument("--onnx-revision", default=PINNED_ONNX_REVISION, help=f"pin onnx repo revision (default: pinned {PINNED_ONNX_REVISION[:12]}...)")
    ap.add_argument("--upstream-revision", default=PINNED_UPSTREAM_REVISION, help=f"pin upstream repo revision (default: pinned {PINNED_UPSTREAM_REVISION[:12]}...)")
    args = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    onnx_sha = resolve_revision(api, args.onnx_repo, args.onnx_revision)
    up_sha = resolve_revision(api, args.upstream_repo, args.upstream_revision)
    up_files = [f for f in UPSTREAM_FILES if f in set(api.list_repo_files(args.upstream_repo, revision=up_sha))]
    print(f"onnx repo  {args.onnx_repo}@{onnx_sha[:12]} dir={args.precision}")
    print(f"upstream   {args.upstream_repo}@{up_sha[:12]} files={up_files}")

    onnx_dir = Path(snapshot_download(
        args.onnx_repo, revision=onnx_sha,
        allow_patterns=[f"{args.precision}/*", "inference.py", "STATUS.md"],
    ))
    up_dir = Path(snapshot_download(args.upstream_repo, revision=up_sha, allow_patterns=up_files))

    suffix = args.precision.rsplit("_", 1)[-1]
    pack_name = args.name or f"qwen3cv-{suffix}"
    pack = Path(args.out_root) / pack_name
    (pack / "graphs").mkdir(parents=True, exist_ok=True)
    (pack / "upstream").mkdir(parents=True, exist_ok=True)
    (pack / "reference").mkdir(parents=True, exist_ok=True)

    for src in sorted((onnx_dir / args.precision).iterdir()):
        if src.is_file():
            shutil.copy2(src, pack / "graphs" / src.name)
            print(f"  graph {src.name} {src.stat().st_size/1e6:.1f} MB")
    for name in up_files:
        src = up_dir / name
        if src.is_file():
            shutil.copy2(src, pack / "upstream" / name)
    # Upstream Qwen repo ships vocab/merges only (no tokenizer.json). ALWAYS
    # materialize the exact fast-tokenizer JSON via transformers (overwriting
    # any copied file) so the Android BPE port and check_tokenizer.py consume
    # the same artifact transformers itself uses, and generation can never be
    # silently bypassed if upstream ever starts shipping a tokenizer.json.
    tok_json = pack / "upstream" / "tokenizer.json"
    try:
        from transformers import AutoTokenizer
        backend = AutoTokenizer.from_pretrained(str(pack / "upstream"), trust_remote_code=True).backend_tokenizer
        backend.save(str(tok_json))
        print(f"generated upstream/tokenizer.json ({tok_json.stat().st_size/1e6:.1f} MB)")
    except Exception as e:
        # A pack without tokenizer.json cannot run on Android (desktop
        # preflight would mask this) - fail loudly instead.
        print(f"tokenizer.json generation failed: {e}", file=sys.stderr)
        return 1
    for name in ("inference.py", "STATUS.md"):
        src = onnx_dir / name
        if src.is_file():
            shutil.copy2(src, pack / "reference" / name)

    # Parity gate: the Android port hard-codes upstream generate() defaults
    # (GenerationParams). Fail pack creation if this pin drifts from them.
    drift = check_generation_defaults(pack)
    if drift is not None:
        print(f"generation-default parity check failed: {drift}", file=sys.stderr)
        return 1

    files = []
    for path in sorted(pack.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            files.append({
                "path": str(path.relative_to(pack)).replace("\\", "/"),
                "size": path.stat().st_size,
                "sha256": sha256_hex(path),
            })
    total = sum(f["size"] for f in files)
    manifest = {
        "version": 1,
        "type": "qwen3-tts-customvoice-onnx",
        "sourceRepo": args.onnx_repo,
        "sourceRevision": onnx_sha,
        "precisionDir": args.precision,
        "license": "Apache-2.0",
        "upstreamRepo": args.upstream_repo,
        "upstreamRevision": up_sha,
        "files": files,
    }
    (pack / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"pack {pack} total {total/1e6:.1f} MB, {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
