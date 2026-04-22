#!/usr/bin/env bash
# Generate reference values from whisper.cpp for cross-validation with Java.
# Usage: tools/generate_reference_values_cpp.sh <model_path> <audio_path>
# Outputs JSON to stdout with mel, per-chunk logits, and full transcription text.
# Requires the instrumented whisper.cpp build at /tmp/whisper-debug/build/bin/whisper-cli
set -euo pipefail

MODEL="$1"
AUDIO="$2"
CLI="/tmp/whisper-debug/build/bin/whisper-cli"

if [ ! -x "$CLI" ]; then
  echo "ERROR: instrumented whisper-cli not found at $CLI" >&2
  exit 1
fi

TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT

# Run whisper.cpp: stdout=text, stderr=debug
"$CLI" -m "$MODEL" -f "$AUDIO" -l en -bs 1 -nt -np -t 8 \
  >"$TMPDIR/stdout.txt" 2>"$TMPDIR/stderr.txt"

python3 -c "
import json, re, sys, os

with open('$TMPDIR/stderr.txt') as f:
    stderr = f.read()
with open('$TMPDIR/stdout.txt') as f:
    text = f.read().strip()

# Clean text: collapse whitespace
text = ' '.join(text.split())

# Extract mel first4
mel_m = re.search(r'mel computed.*first4=\[(.*?)\]', stderr)
mel_first4 = [float(x) for x in mel_m.group(1).split(',')] if mel_m else []

# Extract per-chunk logits
chunks = []
for m in re.finditer(r'CPP logits\[0,:4\]=\[(.*?)\] no_speech=([\d.]+) seek=(\d+)', stderr):
    chunks.append({
        'logits_first4': [float(x) for x in m.group(1).split(',')],
        'no_speech': float(m.group(2)),
        'seek': int(m.group(3)),
    })

result = {
    'metadata': {
        'model': os.path.basename('$MODEL'),
        'audio': os.path.basename('$AUDIO'),
        'whisper_cpp_version': '1.8.4',
    },
    'stages': {
        'mel': {'first4': mel_first4},
        'chunks': chunks,
    },
    'text': text,
}
json.dump(result, sys.stdout, indent=2)
print()
"
