#!/usr/bin/env python3
"""Compare transcription accuracy: whisper4j vs whisper.cpp vs Python whisper.
Reads JSON output files produced by each runtime and computes word-level metrics
using whisper.cpp as the reference baseline."""
import json, re, sys, os

def normalize(text):
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def word_error_rate(ref_words, hyp_words):
    """Compute WER via Levenshtein on word sequences."""
    n, m = len(ref_words), len(hyp_words)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = 0 if ref_words[i-1] == hyp_words[j-1] else 1
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)
    edits = dp[n][m]
    return edits, n  # edits, ref_length

def compare(ref_text, hyp_text):
    ref_words = normalize(ref_text).split()
    hyp_words = normalize(hyp_text).split()
    edits, ref_len = word_error_rate(ref_words, hyp_words)
    wer = edits / max(1, ref_len) * 100
    match_pct = max(0, 100 - wer)
    return {"wer": round(wer, 1), "match": round(match_pct, 1),
            "ref_words": ref_len, "hyp_words": len(hyp_words), "edits": edits}

def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/accuracy"
    models = ["tiny.en", "base.en", "small.en", "medium.en", "large-v3-turbo"]

    print(f"{'Model':<18} {'whisper4j vs cpp':<20} {'Python vs cpp':<20} {'whisper4j vs Python':<20}")
    print("-" * 78)

    for model in models:
        cpp_file = os.path.join(results_dir, f"cpp_{model}.txt")
        java_file = os.path.join(results_dir, f"java_{model}.txt")
        python_file = os.path.join(results_dir, f"python_{model}.txt")

        if not all(os.path.exists(f) for f in [cpp_file, java_file, python_file]):
            print(f"{model:<18} MISSING FILES")
            continue

        cpp_text = open(cpp_file).read().strip()
        java_text = open(java_file).read().strip()
        python_text = open(python_file).read().strip()

        jc = compare(cpp_text, java_text)
        pc = compare(cpp_text, python_text)
        jp = compare(java_text, python_text)

        print(f"{model:<18} {jc['match']:5.1f}% (WER {jc['wer']:4.1f}%)  "
              f"{pc['match']:5.1f}% (WER {pc['wer']:4.1f}%)  "
              f"{jp['match']:5.1f}% (WER {jp['wer']:4.1f}%)")

if __name__ == "__main__":
    main()
