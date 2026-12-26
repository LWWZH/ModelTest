#!/usr/bin/env python3
"""Generate expected token-id vectors from the reference `tokenizers`
library for the JVM BPE parity test (independent source of truth).

  pip install tokenizers
  python tools/check_tokenizer.py --tokenizer models/qwen3cv-int4/upstream/tokenizer.json

Writes tools/tokenizer-vectors.json; the JVM parity test hard-codes the same
vectors (SamplingAndBpeTest.bpeMatchesRealQwenTokenizerWhenAvailable) - update
both together when the tokenizer pin changes.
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", default="models/qwen3cv-int4/upstream/tokenizer.json")
    args = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.tokenizer)
    out = []
    for text in TEXTS:
        ids = tok.encode(text).ids
        out.append({"text": text, "ids": ids})
        print(json.dumps({"text": text, "ids": ids}, ensure_ascii=False))
    Path("tools/tokenizer-vectors.json").write_text(
        json.dumps({"vectors": out}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote tools/tokenizer-vectors.json")


if __name__ == "__main__":
    main()
