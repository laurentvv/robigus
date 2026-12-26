#!/usr/bin/env python3
"""Tokenize random text slices with robigus and llama-tokenize and diff the ids.

The pattern is llama.blood's check_tokenizer.py: beyond fixed reference cases, both tokenizers must
agree on arbitrary text, because a prompt that splits differently makes the whole comparison of the
two engines meaningless. The reference cases live in crates/robigus-tok/tests/llama_vocab_golden.rs;
this script is the live differential, for any model file.

usage: ci/tok_diff.py MODEL [--corpus FILE] [--slices 200] [--min 1] [--max 400] [--seed 42]
       [--llama-tokenize PATH] [--robigus PATH]

Env: LLAMA_TOKENIZE (default: llama-tokenize on PATH or C:/llama.cpp/llama-tokenize.exe),
ROBIGUS (default: $CARGO_TARGET_DIR/debug/robigus.exe or target/debug/robigus.exe — build it first).
Both tools run with their defaults: BOS added when the model asks for it, special tokens parsed,
no escape processing. Exit 0 only when every slice gives identical ids.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile

# ASCII, code, whitespace runs, apostrophes, digits, and the scripts of the reference prompts:
# Hindi, Japanese, Hebrew, Arabic, Thai, emoji, combining marks, and special-token text.
CORPUS = (
    "The quick brown fox jumps over the lazy dog.\n\n"
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)\n\n"
    "Counting: 1, 2, 3, 12345, 3.14159, 1_000_000, 0xFF, (a+b)*c, x[i] = {y: z};\n\n"
    "I'll DON'T we'Ve a'lL y'all — it's 100% done, isn't it?\n\n"
    "नमस्ते दुनिया। भारतीय संविधान\n"
    "日本語のテキストです。東京タワーへ行く。\n"
    "שלום עולם, מדינת ישראל\n"
    "مرحبا بالعالم، هذه جملة عربية طويلة بعض الشيء\n"
    "สวัสดีชาวโลก ภาษาไทยมีวรรณยุกต์\n"
    "🚀 (normal) 😶‍🌫️ (multiple emojis concatenated) ✅ 🦙.cpp 😀 éàü ñ\n"
    "  leading spaces and  double  spaces\n\t\ttabs\tand\tnewlines\n\n\n\n"
    "trailing space   \n\n"
    "<|im_start|>user\nhi<|im_end|>\n<s> [INST] [/INST] </s> <|eot_id|>\n\n"
    "Cửa Việt  ﬀ ½ Ⅵ 〇 \uFEFF BOM\n"
)


def last_ids(cmd):
    """Runs cmd and parses its last stdout line as a JSON list of ids."""
    r = subprocess.run(cmd, capture_output=True, text=True)
    lines = r.stdout.strip().splitlines()
    if r.returncode != 0 or not lines:
        raise RuntimeError(f"exit {r.returncode}: {(r.stderr or r.stdout).strip()[-300:]}")
    ids = json.loads(lines[-1])
    if not isinstance(ids, list) or not all(isinstance(x, int) for x in ids):
        raise RuntimeError(f"not a list of ints: {lines[-1][:200]}")
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--corpus", default=None, help="text to slice (default: a built-in multilingual sample)")
    ap.add_argument("--slices", type=int, default=200)
    ap.add_argument("--min", dest="mn", type=int, default=1, help="shortest slice in characters")
    ap.add_argument("--max", dest="mx", type=int, default=400, help="longest slice in characters")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--llama-tokenize", default=os.environ.get("LLAMA_TOKENIZE"))
    ap.add_argument("--robigus", default=os.environ.get("ROBIGUS"))
    a = ap.parse_args()

    llama = a.llama_tokenize or "llama-tokenize"
    robigus = a.robigus
    if not robigus:
        cand = os.path.join(os.environ.get("CARGO_TARGET_DIR", "target"), "debug",
                            "robigus.exe" if os.name == "nt" else "robigus")
        robigus = cand if os.path.exists(cand) else "robigus"

    text = open(a.corpus, encoding="utf-8").read() if a.corpus else CORPUS
    rng = random.Random(a.seed)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(a.slices):
            size = rng.randint(max(1, a.mn), max(1, a.mx))
            start = rng.randrange(0, max(1, len(text) - size))
            s = text[start:start + size]
            path = os.path.join(tmp, f"case{k}.txt")
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(s)
            want = last_ids([llama, "-m", a.model, "-f", path, "--ids", "--no-escape", "--log-disable"])
            try:
                got = last_ids([robigus, "tokenize", "--model", a.model, "--file", path])
            except Exception as ex:  # a crash or unparsable output is a difference like any other
                bad += 1
                print(f"FAIL slice {k} {s[:60]!r}: robigus error: {ex}")
                continue
            if got != want:
                bad += 1
                at = next((j for j, (x, y) in enumerate(zip(want, got)) if x != y), min(len(want), len(got)))
                print(f"FAIL slice {k} {s[:60]!r}: first difference at {at}, want {len(want)} ids, got {len(got)}")
                print(f"  want {want[max(0, at - 3):at + 5]}")
                print(f"  got  {got[max(0, at - 3):at + 5]}")
    if bad:
        print(f"tok_diff FAILED: {bad} of {a.slices} slices differ ({a.model})")
        sys.exit(1)
    print(f"tok_diff ok: {a.slices} slices ({a.model})")


if __name__ == "__main__":
    main()
