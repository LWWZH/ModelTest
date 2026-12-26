# ModelTest (ttsbench)

Android benchmark harness (MicMask/Taocrypt issue #40): runs real on-device TTS packs and records raw size/RTF/memory/TTFA data — no pass/fail threshold in this tool. See `README.md` for the full protocol/spec.

## Commands (Windows/PowerShell)

```powershell
.\gradlew.bat :app:testDebugUnitTest                                   # all JVM unit tests (only automated gate; no CI/lint config)
.\gradlew.bat :app:testDebugUnitTest --tests "com.lwwzh.ttsbench.bench.PlannerAndMetricsTest"  # single test class
.\gradlew.bat :app:installDebug                                        # needs adb-visible arm64-v8a device
python tools/make_pack.py --precision cpu_int4                         # assemble pack -> models/qwen3cv-int4 (needs huggingface_hub, transformers)
python tools/preflight.py --pack models/qwen3cv-int4                   # desktop gate -> results/golden/ (needs numpy, soundfile, + ORT via pack's inference.py)
.\tools\push_pack.ps1                                                  # device must be connected; requires debuggable build
.\tools\pull_results.ps1                                               # -> results/device/<timestamp>/
```

- No `requirements.txt`: Python deps are implicit imports in `tools/*.py` (`check_tokenizer.py` also needs `tokenizers`).
- Full-vocab BPE parity test is **skipped unless** you pass `-PqwenTokenizerJson=models\qwen3cv-int4\upstream\tokenizer.json` (or set `QWEN_TOKENIZER_JSON`); wiring is in `app/build.gradle.kts`.

## Pack pipeline (app <-> tools contract)

- `tools/make_pack.py` downloads pinned `onnx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice` + upstream Qwen files into `models/<pack>/` = `graphs/` + `upstream/` + `reference/` (upstream `inference.py`) + `manifest.json` (per-file size+sha256, `type: qwen3-tts-customvoice-onnx`).
- `upstream/tokenizer.json` does not exist upstream — `make_pack.py` generates it via `transformers` and **fails hard** if that fails (a pack without it runs on desktop preflight but not Android). Don't make this optional.
- The app verifies every manifest file (size+sha256, `bench/Manifest.kt`) before trusting a pack. Changing pack layout requires changing both `make_pack.py` and the Kotlin side.
- Run `preflight.py` before any on-device work: it proves INT4 graphs load under desktop ORT and exits nonzero unless **all** corpus items generate (no partial pass). Golden WAVs are listen-only: desktop uses numpy PCG64, Android uses `kotlin.random.Random(seed)` — samples are not token-identical.
- Corpus source of truth is `app/src/main/assets/corpus.json`, shared by app and `preflight.py` (its `length` field drives repeats/timeouts).

## Architecture

- Single module `:app` (`com.lwwzh.ttsbench`, arm64-only, `minSdk 26`, AGP 9.5.0 built-in Kotlin, Gradle 9.8.2). ORT pinned `1.29.0` (`onnxruntime-android-qnn`, CPU EP only, `com.qualcomm.qti` excluded — deliberately no QNN/NNAPI yet); bump only with reason, it's aligned with MicMask production.
- `tts/` — `TtsBackend` interface + `Qwen3Adapter` (sole adapter; Kotlin port of pack's `reference/inference.py`: graphs resolved via `graphs/manifest.json` `sub_models`, defaults to `<name>.onnx`) + BPE tokenizer + sampling.
- `probe/` — `ProbeService` runs in `:probe` process; a **fresh process per (pack, threads) variant** gives a clean VmHWM baseline and crash isolation (`ProbeWire` Messenger protocol; `MSG_EXIT` is handled on a dedicated control thread, not queued behind the worker, so a hung worker can still be killed). Keep inference out of the main process.
- `bench/` — planning/reporting/manifest/memory; `SuiteRunner` (Android-dependent) executes groups sequentially and continues past per-item failures (`OK/FAIL/CRASH/TIMEOUT/SILENT` recorded per item).

## Fidelity constraints (don't "optimize" these away)

- `GenerationParams` defaults are frozen to upstream qwen3-tts `generate()` defaults (`seed=0`) and recorded per run (`tts/TtsBackend.kt`).
- Session options must stay production-shaped: `ALL_OPT` + intra-op threads only, inter-op unset (headline metric = INT4, threads=4 to match MicMask).
- Per-item timeouts are 900s (short) / 2700s (long) in `SuitePlanner.timeoutMsFor` — preflight measured ~3.3s/frame on desktop CPU; perftest-style 180s limits mis-kill real runs.
- Protocol: 1 warmup per (pack, threads) load (first corpus item, discarded), then short×3 / long×2 repeats, median reported (`SuitePlanner`).

## Platform gotchas

- **Pack delivery:** direct `adb push` into `Android/data/<pkg>/files/packs/` is invisible to the app (FUSE uid isolation). `push_pack.ps1` goes via `/data/local/tmp/` + `run-as` copy into internal `files/packs/`; the app scans external packs root first, internal as fallback (same order as MicMask's TtsAssetStore).
- **Android-only failures JVM tests miss:** ICU regex rejects `(?U)` / `UNICODE_CHARACTER_CLASS` (see `BpeTokenizer.kt`) and `org.json` otherwise relies on the real `org.json:json` test dependency (android.jar stubs throw "not mocked"). Regex/native changes need on-device smoke, not just green unit tests.
- `models/` and `results/device/` are gitignored local artifacts — don't commit packs or device results.

## Adding a model adapter

Implement `TtsBackend`, register its manifest `type` in the `when` in `probe/ProbeService.kt` (currently only `Qwen3Adapter.TYPE`), and emit that `type` from the pack-maker script. Model-specific prompt assembly/stopping rules stay inside the adapter.
