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
import shutil
import sys
from pathlib import Path

ONNX_REPO = "onnx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice"
UPSTREAM_REPO = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
UPSTREAM_FILES = [
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.json", "merges.txt",
    "special_tokens_map.json", "added_tokens.json",
]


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
    ap.add_argument("--onnx-revision", default=None, help="pin onnx repo revision (default: current HEAD, recorded in manifest)")
    ap.add_argument("--upstream-revision", default=None, help="pin upstream repo revision (default: current HEAD, recorded in manifest)")
    args = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    onnx_sha = api.model_info(args.onnx_repo, revision=args.onnx_revision).sha if args.onnx_revision else api.model_info(args.onnx_repo).sha
    up_sha = api.model_info(args.upstream_repo, revision=args.upstream_revision).sha if args.upstream_revision else api.model_info(args.upstream_repo).sha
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
    # Upstream Qwen repo ships vocab/merges only (no tokenizer.json). Materialize
    # the exact fast-tokenizer JSON via transformers so the Android BPE port and
    # check_tokenizer.py consume the same artifact transformers itself uses.
    tok_json = pack / "upstream" / "tokenizer.json"
    if not tok_json.is_file():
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
