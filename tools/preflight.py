#!/usr/bin/env python3
"""Desktop preflight gate: run the repo's inference.py on CPU for the fixed
corpus and save golden WAVs. Proves the int4 graphs load under desktop ORT
(MatMulNBits) before any Android work depends on them.

Golden WAVs are for listening comparison only: the Android port uses
kotlin.random.Random(seed), so sampled outputs are NOT token-identical to
the numpy PCG64 golden run.

  python tools/preflight.py --pack models/qwen3cv-int4
Writes results/golden/<corpusId>.wav + golden.json (wall time, frames, duration).
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path


def load_pipeline_cls(inference_py: Path):
    spec = importlib.util.spec_from_file_location("qwen_onnx_inference", inference_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Pipeline, mod.SR


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", default="models/qwen3cv-int4")
    ap.add_argument("--corpus", default="app/src/main/assets/corpus.json")
    ap.add_argument("--out", default="results/golden")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import numpy as np
    import soundfile as sf

    pack = Path(args.pack)
    manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    # Parity gate: fail before generating if the pack's upstream generation
    # defaults drift from the frozen Android GenerationParams defaults.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_pack import check_generation_defaults
    drift = check_generation_defaults(pack)
    if drift is not None:
        print(f"generation-default parity check failed: {drift}", file=sys.stderr)
        return 1
    Pipeline, SR = load_pipeline_cls(pack / "reference" / "inference.py")
    corpus = json.loads(Path(args.corpus).read_text(encoding="utf-8"))["items"]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(str(pack / "graphs"), tts_dir=str(pack / "upstream"))
    print(f"provider={pipe.provider} model_type={pipe.model_type} precision={manifest.get('precisionDir')}")

    records = []
    for item in corpus:
        t0 = time.time()
        codes = pipe.generate(
            item["text"], language=item["language"], speaker=item["speaker"],
            seed=args.seed, verbose=False,
        )
        gen_ms = int((time.time() - t0) * 1000)
        if codes.shape[0] == 0:
            print(f"{item['id']}: NO FRAMES (immediate EOS)")
            records.append({**item, "status": "NO_FRAMES", "frames": 0})
            continue
        wav = pipe.decode_chunked(codes[None]).reshape(-1)
        wav_path = out_dir / f"{item['id']}.wav"
        sf.write(str(wav_path), wav, SR)
        dur = len(wav) / SR
        rec = {
            "id": item["id"], "language": item["language"], "speaker": item["speaker"],
            "status": "OK", "frames": int(codes.shape[0]), "durationS": round(dur, 3),
            "genWallMs": gen_ms, "rtfWall": round((gen_ms / 1000.0) / dur, 3) if dur else None,
            "wav": wav_path.name,
        }
        records.append(rec)
        print(f"{item['id']}: frames={rec['frames']} dur={dur:.2f}s genWall={gen_ms}ms rtf~{rec['rtfWall']}")

    golden = {
        "pack": str(pack), "precisionDir": manifest.get("precisionDir"),
        "sourceRepo": manifest.get("sourceRepo"), "sourceRevision": manifest.get("sourceRevision"),
        "seed": args.seed,
        "note": "numpy PCG64 sampling; Android kotlin Random(seed) differs - listen comparison only",
        "runs": records,
    }
    (out_dir / "golden.json").write_text(json.dumps(golden, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_dir / 'golden.json'}")
    # Gate: ALL corpus items must generate (a partial pass hides broken texts).
    return 0 if records and all(r["status"] == "OK" for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
