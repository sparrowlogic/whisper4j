#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

AUDIO="src/test/resources/data/physicsworks.wav"
CP="target/classes"
MOD="com.sparrowlogic.whisper4j/com.sparrowlogic.whisper4j.WhisperCli"
CORRETTO="$HOME/.sdkman/candidates/java/26-amzn/bin/java"
VALHALLA="$HOME/code/jackdpeterson/openjdk-valhalla/build/macosx-aarch64-server-release/jdk/bin/java"
GRAALVM_JAVA="$HOME/.sdkman/candidates/java/26.ea.13-graal/bin/java"
VENV=".venv/bin/python"
OUT="/tmp/whisper4j-full-bench.txt"

MODELS=(
  "ggml-tiny.en.bin"
  "ggml-base.en.bin"
  "ggml-small.en.bin"
  "ggml-medium.en.bin"
  "ggml-large-v3-turbo.bin"
)

> "$OUT"

run_java() {
  local label="$1"; shift
  echo "$label" >> "$OUT"
  echo "--- $label ---"
  for m in "${MODELS[@]}"; do
    echo "  $m ..."
    "$@" "/Volumes/RAMDisk/$m" "$AUDIO" 1 2>/dev/null >> "$OUT"
  done
}

# ── Java platforms ──────────────────────────────────────────────────

run_java "Corretto26" \
  "$CORRETTO" -XX:+UnlockDiagnosticVMOptions -XX:-UseSuperWord \
  --enable-native-access=ALL-UNNAMED -p "$CP" -m "$MOD"

run_java "Corretto26+Vec" \
  "$CORRETTO" --enable-preview --add-modules jdk.incubator.vector \
  --enable-native-access=ALL-UNNAMED -p "$CP:$CP/META-INF/versions/26" -m "$MOD"

run_java "Valhalla" \
  "$VALHALLA" -XX:+UnlockDiagnosticVMOptions -XX:-UseSuperWord \
  --enable-native-access=ALL-UNNAMED -p "$CP" -m "$MOD"

run_java "Valhalla+Vec" \
  "$VALHALLA" --enable-preview --add-modules jdk.incubator.vector \
  --enable-native-access=ALL-UNNAMED -p "$CP:$CP/META-INF/versions/26" -m "$MOD"

# ── GraalVM native-image ────────────────────────────────────────────

if [ -x "./target/whisper4j" ]; then
  echo "GraalVM" >> "$OUT"
  echo "--- GraalVM ---"
  for m in "${MODELS[@]}"; do
    echo "  $m ..."
    timeout 600 ./target/whisper4j "/Volumes/RAMDisk/$m" "$AUDIO" 1 2>/dev/null >> "$OUT" || echo "{\"model\":\"$m\",\"error\":\"timeout\"}" >> "$OUT"
  done
else
  echo "SKIP: GraalVM native binary not found at ./target/whisper4j"
fi

# ── Python whisper (CPU) ────────────────────────────────────────────

echo "Python" >> "$OUT"
echo "--- Python ---"
$VENV tools/benchmark_python.py 2>/dev/null >> "$OUT"

# ── whisper.cpp (Metal GPU — default) ──────────────────────────────

echo "whisper.cpp(GPU)" >> "$OUT"
echo "--- whisper.cpp (Metal GPU) ---"
for m in "${MODELS[@]}"; do
  echo "  $m ..."
  START=$(python3 -c "import time; print(time.time())")
  whisper-cli -m "/Volumes/RAMDisk/$m" -f "$AUDIO" -l en -bs 1 -nt -np -t 8 2>/dev/null > /tmp/wcpp_out.txt
  END=$(python3 -c "import time; print(time.time())")
  MS=$(python3 -c "print(int(($END - $START) * 1000))")
  TEXT=$(cat /tmp/wcpp_out.txt | tr '\n' ' ' | sed 's/^ *//;s/ *$//' | sed 's/"/\\"/g')
  echo "{\"model\":\"$m\",\"total_ms\":$MS,\"text\":\"$TEXT\"}" >> "$OUT"
done

# ── whisper.cpp (CPU only — no GPU) ────────────────────────────────

echo "whisper.cpp(CPU)" >> "$OUT"
echo "--- whisper.cpp (CPU only) ---"
for m in "${MODELS[@]}"; do
  echo "  $m ..."
  START=$(python3 -c "import time; print(time.time())")
  whisper-cli -m "/Volumes/RAMDisk/$m" -f "$AUDIO" -l en -bs 1 -nt -np -t 8 --no-gpu 2>/dev/null > /tmp/wcpp_out.txt
  END=$(python3 -c "import time; print(time.time())")
  MS=$(python3 -c "print(int(($END - $START) * 1000))")
  TEXT=$(cat /tmp/wcpp_out.txt | tr '\n' ' ' | sed 's/^ *//;s/ *$//' | sed 's/"/\\"/g')
  echo "{\"model\":\"$m\",\"total_ms\":$MS,\"text\":\"$TEXT\"}" >> "$OUT"
done

echo "=== DONE ==="
cat "$OUT"
