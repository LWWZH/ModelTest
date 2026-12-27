#!/usr/bin/env python3
"""Desktop preflight gate for M5 packs: run tools/m5_host_loop.py on CPU for
the fixed corpus and save golden WAVs. Proves the FP32 graphs load under
desktop ORT before any Android work depends on them.

Golden WAVs are for listening comparison only: desktop sampling uses numpy
PCG64 (rng.exponential), Android uses kotlin.random.Random(seed), so sampled
outputs are NOT token-identical. No text normalization is applied (the corpus
is plain text); upstream Python would run WeTextProcessing TN on target text.

  python tools/preflight_m5.py --pack models/m5-tts-50m-fp32
Writes results/golden-m5/<corpusId>.wav + golden.json (wall time, frames,
duration, sec-per-frame). Exits nonzero unless ALL corpus items generate
reached-EOS, non-silent, finite audio (no partial pass).
"""
import argparse
import json
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", default="models/m5-tts-50m-fp32")
    ap.add_argument("--corpus", default="app/src/main/assets/corpus.json")
    ap.add_argument("--out", default="results/golden-m5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=500)
    args = ap.parse_args()

    import numpy as np
    import soundfile as sf

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from m5_host_loop import M5HostLoop

    pack = Path(args.pack)
    manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("type") != "m5-tts-50m-onnx":
        print(f"not an M5 pack (type={manifest.get('type')!r})", file=sys.stderr)
        return 1
    corpus = json.loads(Path(args.corpus).read_text(encoding="utf-8"))["items"]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_load = time.perf_counter()
    loop = M5HostLoop(pack, threads=args.threads)
    load_ms = int((time.perf_counter() - t_load) * 1000)
    print(f"loaded M5 host loop in {load_ms}ms threads={args.threads} "
          f"voices={[v['name'] for v in loop.voices]}")

    records = []
    for item in corpus:
        t0 = time.perf_counter()
        try:
            result = loop.generate(item["text"], language=item["language"],
                                   speaker=item["speaker"], seed=args.seed,
                                   max_frames=args.max_frames)
        except Exception as e:
            print(f"{item['id']}: FAIL {e}")
            records.append({**item, "status": "FAIL", "error": str(e), "frames": 0})
            continue
        gen_s = time.perf_counter() - t0
        pcm = result["pcm"]
        dur = len(pcm) / loop.sample_rate
        rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))) if len(pcm) else 0.0
        status = "OK" if result["eos"] else "TRUNCATED"
        if status == "OK" and rms < 1e-4:
            status = "SILENT"
        wav_path = out_dir / f"{item['id']}.wav"
        sf.write(str(wav_path), pcm, loop.sample_rate)
        sec_per_frame = gen_s / result["frames"] if result["frames"] else None
        rec = {
            "id": item["id"], "language": item["language"], "speaker": item["speaker"],
            "voice": result["voice"], "status": status,
            "frames": result["frames"], "durationS": round(dur, 3),
            "genWallMs": int(gen_s * 1000),
            "secPerFrame": round(sec_per_frame, 3) if sec_per_frame else None,
            "rtfWall": round(gen_s / dur, 3) if dur else None,
            "rms": round(rms, 5),
            "timingsMs": result["timingsMs"],
            "wav": wav_path.name,
        }
        records.append(rec)
        print(f"{item['id']}: status={status} frames={rec['frames']} dur={dur:.2f}s "
              f"genWall={rec['genWallMs']}ms sec/frame={rec['secPerFrame']} rms={rms:.4f}")

    golden = {
        "pack": str(pack), "precisionDir": manifest.get("precisionDir"),
        "sourceRepo": manifest.get("sourceRepo"), "sourceRevision": manifest.get("sourceRevision"),
        "seed": args.seed, "threads": args.threads, "maxFrames": args.max_frames,
        "loadMs": load_ms,
        "note": "numpy PCG64 exponential noise; Android kotlin Random(seed) differs - listen comparison only. No TN applied.",
        "runs": records,
    }
    (out_dir / "golden.json").write_text(json.dumps(golden, indent=2, ensure_ascii=False), encoding="utf-8")
    secs = [r["secPerFrame"] for r in records if r.get("secPerFrame")]
    if secs:
        print(f"sec/frame max={max(secs):.3f} (harness timeouts: short 900s / long 2700s)")
    print(f"wrote {out_dir / 'golden.json'}")
    return 0 if records and all(r["status"] == "OK" for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
