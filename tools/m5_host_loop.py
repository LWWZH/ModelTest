#!/usr/bin/env python3
"""M5-TTS-50M-ONNX host loop (desktop mirror of the Android M5Adapter).

Pure generation with a pre-encoded reference voice (voice cloning): the pack
ships reference codes in upstream/voices.json, so no codec_encoder graph is
needed at run time. Sampling parameters (topk/temperature) are baked into
depth_frame.onnx; the host only supplies exponential (Gumbel) noise, exactly
like upstream infer_onnx.py. No text normalization: the harness corpus is
plain text (upstream Python applies WeTextProcessing TN; see README).
"""
import json
import time
from pathlib import Path

import numpy as np

CONTROL_TOKENS = ("<|caption_begin|>", "<|caption_end|>", "<|lang_begin|>", "<|lang_end|>",
                  "<|accent_begin|>", "<|accent_end|>", "<|speaker_start|>", "<|speaker_end|>")


def conditioned_text(reference_text: str, text: str, lang: str) -> str:
    combined = reference_text.strip() + text.strip()
    for token in CONTROL_TOKENS:
        if token in combined:
            raise ValueError("text contains a reserved control token")
    lang = (lang or "").strip()
    if not lang or lang.lower() == "auto":
        raise ValueError("M5 requires an explicit language (Auto unsupported)")
    return ("<|caption_begin|><|caption_end|><|accent_begin|><|accent_end|>"
            "<|speaker_start|>None<|speaker_end|>"
            f"<|lang_begin|>{lang}<|lang_end|>{combined}")


def resolve_voice(voices: list, speaker: str | None) -> dict:
    """Exact (case-insensitive) speaker match; single-voice packs accept any
    speaker label (the shared Qwen corpus names Vivian/Ryan, which are not
    M5 voices); otherwise fail loudly listing the available voices."""
    names = [v["name"] for v in voices]
    if speaker:
        for v in voices:
            if v["name"].lower() == speaker.lower():
                return v
        if len(voices) == 1:
            return voices[0]
        raise ValueError(f"unknown speaker {speaker!r}; available voices: {names}")
    if len(voices) == 1:
        return voices[0]
    raise ValueError(f"speaker required; available voices: {names}")


def _read_wav_float32(path):
    """Read a ref wav as mono float32 (soundfile preferred, stdlib fallback
    for 16-bit PCM which covers the bundled default voice)."""
    try:
        import soundfile as sf
        audio, sr = sf.read(str(path), dtype="float32")
    except Exception:
        import wave
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2:
                raise ValueError(f"stdlib wav fallback needs 16-bit PCM: {path}")
            raw = w.readframes(w.getnframes())
            audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            if w.getnchannels() == 2:
                audio = audio.reshape(-1, 2).mean(axis=1)
            sr = w.getframerate()
    if getattr(audio, "ndim", 1) == 2:
        audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32), sr


def read_reference(path, sample_rate=24000):
    """Port of upstream infer_onnx.read_reference (mono, resample to 24k,
    peak-normalize, silence trimming). Used only at pack time to encode the
    reference voice; the Android adapter never sees reference audio."""
    from math import gcd
    audio, sr = _read_wav_float32(path)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"empty or invalid reference audio: {path}")
    if sr != sample_rate:
        from scipy.signal import resample_poly
        divisor = gcd(sr, sample_rate)
        audio = resample_poly(audio, sample_rate // divisor, sr // divisor).astype(np.float32)
    audio = audio / (np.max(np.abs(audio)) + 1e-8)
    threshold = 0.02 if len(audio) > 10 * sample_rate else 0.015
    speech = np.flatnonzero(np.abs(audio) > threshold)
    if len(speech):
        cuts = np.flatnonzero(np.diff(speech) > int(0.15 * sample_rate))
        starts = np.r_[speech[0], speech[cuts + 1]]
        final_end = speech[-1] + 1 if len(audio) - speech[-1] - 1 >= int(0.15 * sample_rate) else len(audio)
        ends = np.r_[speech[cuts] + 1, final_end]
        audio = np.concatenate([audio[max(0, a - 1200):min(len(audio), b + 1200)] for a, b in zip(starts, ends)])
    return np.ascontiguousarray(audio, dtype=np.float32)


def encode_reference_audio(encoder_onnx: Path, wav_path, threads=4, sample_rate=24000, hop_length=1920):
    """Encode a reference wav to [frames, 16] codec codes with codec_encoder.onnx."""
    import onnxruntime as ort
    audio = read_reference(wav_path, sample_rate)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(encoder_onnx), sess_options=options, providers=["CPUExecutionProvider"])
    codes = session.run(None, {"audio": audio[None]})[0]
    frames = int(np.ceil(len(audio) / hop_length))
    codes = codes[0, :, :frames].T.copy()
    if codes.ndim != 2 or codes.shape[1] != 16 or not len(codes) or np.any(codes < 0) or np.any(codes > 2047):
        raise ValueError(f"invalid reference codec output: shape={getattr(codes, 'shape', None)}")
    return codes.astype(np.int64)


class M5HostLoop:
    """Single-request-at-a-time runtime over a ttsbench M5 pack directory."""

    def __init__(self, pack_dir, threads=4):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.pack = Path(pack_dir)
        graphs = self.pack / "graphs"
        upstream = self.pack / "upstream"
        self.meta = json.loads((upstream / "model_manifest.json").read_text(encoding="utf-8"))
        self.codec_meta = json.loads((upstream / "codec_cached.json").read_text(encoding="utf-8"))
        self.voices = json.loads((upstream / "voices.json").read_text(encoding="utf-8"))["voices"]
        if not self.voices:
            raise ValueError("pack has no voices")
        self.tokenizer = Tokenizer.from_file(str(upstream / "tokenizer.json"))
        self.text_embeddings = np.load(upstream / "text_embeddings.npy", mmap_mode="r", allow_pickle=False)
        self.audio_embeddings = np.load(upstream / "audio_embeddings.npy", mmap_mode="r", allow_pickle=False)
        self.hidden = int(self.meta["hidden_size"])
        self.audio_vocab = int(self.meta["audio_vocab"])
        self.codebooks = int(self.meta["codebooks"])
        self.sample_rate = int(self.meta["sample_rate"])
        self.hop_length = int(self.meta["hop_length"])
        self.offsets = np.arange(self.codebooks) * self.audio_vocab

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = threads
        self.sessions = {}
        for name in ("backbone", "depth_frame", "codec_decoder_cached"):
            path = graphs / f"{name}.onnx"
            if not path.is_file():
                raise FileNotFoundError(f"missing graph {path}")
            self.sessions[name] = ort.InferenceSession(str(path), sess_options=options,
                                                       providers=["CPUExecutionProvider"])

    # -- codec (cached decoder) -------------------------------------------
    def _reset_codec(self):
        meta = self.codec_meta
        self._codec_offset = 0
        self._codec_past = np.zeros((meta["layers"], 2, 1, meta["kv_heads"], 0, meta["head_dim"]), np.float32)
        self._codec_states = [np.zeros(spec["shape"], np.float32) for spec in meta["states"]]

    def _decode(self, codes):
        """codes: [frames, 16] int -> float32 PCM for those frames (stateful)."""
        meta = self.codec_meta
        feed = {"codes": np.ascontiguousarray(codes.T[None], dtype=np.int64),
                "offset": np.array([self._codec_offset], np.int64),
                "past": self._codec_past}
        for i, name in enumerate(meta["inputs"][3:]):
            feed[name] = self._codec_states[i]
        out = self.sessions["codec_decoder_cached"].run(None, feed)
        by_name = dict(zip(meta["outputs"], out))
        self._codec_past = by_name["present"]
        self._codec_states = [by_name[name] for name in meta["outputs"][2:]]
        self._codec_offset += codes.shape[0]
        return by_name["audio"].reshape(-1)

    # -- synthesis ----------------------------------------------------------
    def generate(self, text, language="Chinese", speaker=None, seed=0, max_frames=500):
        """Return dict(pcm float32, frames, eos, truncated, timingsMs)."""
        voice = resolve_voice(self.voices, speaker)
        prompt = np.asarray(voice["codes"], dtype=np.int64)
        sentence = conditioned_text(voice["reference_text"], text, language)
        ids = np.array(self.tokenizer.encode(sentence).ids, dtype=np.int64)
        if len(ids) + len(prompt) + max_frames > int(self.meta["max_sequence"]):
            raise ValueError("reference plus text and generation budget exceed max_sequence")
        timings = {}
        t0 = time.perf_counter()
        text_rows = self.text_embeddings[ids]
        audio_rows = self.audio_embeddings[prompt + 1 + self.offsets].sum(axis=1)
        hidden = np.concatenate((text_rows, audio_rows), axis=0)[None].astype(np.float32)
        timings["frontendMs"] = int((time.perf_counter() - t0) * 1000)

        backbone = self.sessions["backbone"]
        depth = self.sessions["depth_frame"]
        bb_out = [o.name for o in backbone.get_outputs()]
        dep_out = [o.name for o in depth.get_outputs()]
        past = np.empty((self.meta["layers"], 2, 1, self.meta["kv_heads"], 0, self.meta["head_dim"]), np.float32)
        positions = np.arange(hidden.shape[1], dtype=np.int64)[None]
        rng = np.random.default_rng(seed)
        generated = []
        eos = False
        t_prefill = time.perf_counter()
        vocoder_ms = 0
        for index in range(max_frames):
            out = backbone.run(None, dict(hidden=hidden, positions=positions, past=past))
            by_name = dict(zip(bb_out, out))
            if index == 0:
                timings["prefillMs"] = int((time.perf_counter() - t_prefill) * 1000)
            past = by_name.get("present", out[-1])
            last = by_name.get("last_hidden", out[0])
            noise = rng.exponential(size=(self.codebooks, 1, self.audio_vocab)).astype(np.float32)
            noise = np.maximum(noise, np.finfo(np.float32).tiny)
            dout = depth.run(None, dict(hidden=last, noise=noise,
                                        allow_eos=np.array([index > int(self.meta["min_frames"])])))
            dmap = dict(zip(dep_out, dout))
            codes = dmap.get("codes", dout[0])
            hidden = dmap.get("next_hidden", dout[1] if len(dout) > 1 else dout[0])
            if np.all(codes == 0):
                eos = True
                break
            generated.append(np.clip(codes[0] - 1, 0, 2047).astype(np.int64))
            positions = positions[:, -1:] + 1

        if not generated:
            raise RuntimeError("M5 EOS before first frame (no audio generated)")

        # Decode: prime the cached codec with prompt codes, then generated
        # codes in 32-frame chunks; trim the 100 ms (2400-sample) tail,
        # matching upstream (infer_onnx.py streaming / Android M5Engine.decode).
        t_dec = time.perf_counter()
        self._reset_codec()
        for start in range(0, len(prompt), 16):
            self._decode(prompt[start:start + 16])
        pieces = []
        gen = np.stack(generated)
        for start in range(0, len(gen), 32):
            pieces.append(self._decode(gen[start:start + 32]))
        vocoder_ms = int((time.perf_counter() - t_dec) * 1000)
        pcm = np.concatenate(pieces) if pieces else np.empty(0, np.float32)
        keep = max(0, len(gen) * self.hop_length - 2400)
        pcm = pcm[:keep].astype(np.float32)
        if not np.isfinite(pcm).all():
            raise RuntimeError("codec returned non-finite PCM")
        timings["vocoderMs"] = vocoder_ms
        timings["totalMs"] = int((time.perf_counter() - t0) * 1000)
        timings["decodeMs"] = max(0, timings["totalMs"] - timings["frontendMs"]
                                  - timings.get("prefillMs", 0) - vocoder_ms)
        return {"pcm": pcm, "frames": int(len(gen)), "eos": eos, "truncated": not eos,
                "voice": voice["name"], "timingsMs": timings}
