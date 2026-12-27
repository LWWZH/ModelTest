#!/usr/bin/env python3
"""Generate expected token-id vectors from the reference `tokenizers`
library for the JVM BPE parity test (independent source of truth).

  pip install tokenizers
  python tools/check_tokenizer.py --tokenizer models/qwen3cv-int4/upstream/tokenizer.json
  python tools/check_tokenizer.py --m5   # M5 vectors -> tools/m5-tokenizer-vectors.json

Writes tools/tokenizer-vectors.json (or m5-tokenizer-vectors.json with --m5);
the JVM parity tests hard-code the same vectors - update both together when
the tokenizer pin changes.
"""
import argparse
import json
from pathlib import Path

TEXTS = [
    "Hello world.",
    "<|im_start|>assistant\n你好。",
    "傍晚的风从山口吹过来，远处的云慢慢染成了金色。",
    "<|im_start|>assistant\nThe evening wind is blowing softly over the hills.<|im_end|>\n<|im_start|>assistant\n",
    "In 2026 the price is 3.50 dollars.",
]

# M5 (Llama-style): BOS/EOS are added by the post-processor; the conditioned
# sentence exercises every control token plus reference+target text.
M5_TEXTS = [
    "Hello world.",
    "<|caption_begin|><|caption_end|><|accent_begin|><|accent_end|>"
    "<|speaker_start|>None<|speaker_end|><|lang_begin|>Chinese<|lang_end|>"
    "猪携带该疾病，然后通过蚊子传染给人类。傍晚的风从山口吹过来，远处的云慢慢染成了金色。",
    "傍晚的风从山口吹过来，远处的云慢慢染成了金色。",
    "The evening wind is blowing softly over the hills.",
    "In 2026 the price is 3.50 dollars.",
    "  leading  spaces  and\ttabs\nnewlines  ",
    "1234567890",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", default=None, help="default depends on --m5")
    ap.add_argument("--m5", action="store_true", help="M5 vectors (pack tokenizer in models/m5-tts-50m-fp32)")
    ap.add_argument("--out", default=None, help="default depends on --m5")
    args = ap.parse_args()
    from tokenizers import Tokenizer

    tokenizer_path = args.tokenizer or (
        "models/m5-tts-50m-fp32/upstream/tokenizer.json" if args.m5
        else "models/qwen3cv-int4/upstream/tokenizer.json")
    out_path = args.out or ("tools/m5-tokenizer-vectors.json" if args.m5 else "tools/tokenizer-vectors.json")
    texts = M5_TEXTS if args.m5 else TEXTS

    tok = Tokenizer.from_file(tokenizer_path)
    out = []
    for text in texts:
        ids = tok.encode(text).ids
        out.append({"text": text, "ids": ids})
        print(json.dumps({"text": text, "ids": ids}, ensure_ascii=False))
    Path(out_path).write_text(
        json.dumps({"vectors": out}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
