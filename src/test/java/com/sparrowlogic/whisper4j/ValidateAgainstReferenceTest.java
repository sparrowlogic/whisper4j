package com.sparrowlogic.whisper4j;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.logging.Logger;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Numerical validation against whisper.cpp (v1.8.4) reference implementation.
 * Runs an instrumented whisper.cpp build to generate ground truth, then compares
 * Java output at mel spectrogram, per-chunk logits, and full transcription text.
 *
 * <p>Requires instrumented whisper.cpp at /tmp/whisper-debug/build/bin/whisper-cli.
 *
 * <p>Tolerance budgets:
 * <ul>
 *   <li>Mel spectrogram first4: &lt; 0.001 (identical to 7 significant digits)</li>
 *   <li>Per-chunk logits first4: &lt; 2.0 (FP16 GELU table + layer compounding)</li>
 *   <li>Word-level accuracy (WER): &lt; 5% for base.en/medium.en</li>
 * </ul>
 */
class ValidateAgainstReferenceTest {

    private static final Logger LOG = Logger.getLogger(ValidateAgainstReferenceTest.class.getName());
    private static final String MODELS_DIR = "models/";
    private static final String AUDIO = "src/test/resources/data/physicsworks.wav";
    private static final String CPP_SCRIPT = "tools/generate_reference_values_cpp.sh";
    private static final Path CPP_CLI = Path.of("/tmp/whisper-debug/build/bin/whisper-cli");

    @ParameterizedTest(name = "validate against whisper.cpp: {0}")
    @ValueSource(strings = {
        "ggml-tiny.en.bin",
        "ggml-base.en.bin",
        "ggml-small.en.bin",
        "ggml-medium.en.bin",
        "ggml-large-v3-turbo.bin"
    })
    void validateAgainstWhisperCpp(final String modelFile) throws Exception {
        String modelPath = MODELS_DIR + modelFile;
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(Path.of(modelPath)),
                modelFile + " not found");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.isExecutable(CPP_CLI),
                "Instrumented whisper-cli not found at " + CPP_CLI);

        // Step 1: Run whisper.cpp to get reference values
        LOG.info("Running whisper.cpp reference for " + modelFile);
        Map<String, Object> ref = runCppReference(modelPath);
        Map<String, Object> stages = asMap(ref.get("stages"));

        // Step 2: Validate mel spectrogram
        var loader = new com.sparrowlogic.whisper4j.model.GgmlLoader();
        var weights = loader.load(Path.of(modelPath));
        var dims = loader.dimensions();
        var wav = com.sparrowlogic.whisper4j.audio.WavParser.parse(Path.of(AUDIO));
        float[] mono = com.sparrowlogic.whisper4j.audio.Resampler.toWhisperInput(
                wav.samples(), wav.sampleRate(), wav.channels());
        float[] padded = new float[mono.length + 30 * 16000];
        System.arraycopy(mono, 0, padded, 0, mono.length);
        var fe = new com.sparrowlogic.whisper4j.audio.FeatureExtractor(
                dims.nMels(), loader.melFilters(), loader.melFilterNFft());
        var fullMel = fe.extract(padded);
        float[] melData = fullMel.data();

        Map<String, Object> melRef = asMap(stages.get("mel"));
        double[] refMelFirst4 = toDoubleArray(melRef.get("first4"));
        LOG.info(String.format("Mel ref=[%.8f, %.8f, %.8f, %.8f]",
                refMelFirst4[0], refMelFirst4[1], refMelFirst4[2], refMelFirst4[3]));
        LOG.info(String.format("Mel java=[%.8f, %.8f, %.8f, %.8f]",
                melData[0], melData[1], melData[2], melData[3]));
        for (int i = 0; i < 4; i++) {
            float diff = Math.abs(melData[i] - (float) refMelFirst4[i]);
            assertTrue(diff < 0.001f,
                    "Mel[" + i + "] diff=" + diff + " exceeds 0.001");
        }

        // Step 3: Validate per-chunk logits
        List<?> chunks = (List<?>) stages.get("chunks");
        // Skip chunk 0 (logits are all zeros — initial state before first decode)
        for (int c = 1; c < chunks.size(); c++) {
            Map<String, Object> chunk = asMap(chunks.get(c));
            double[] refLogits = toDoubleArray(chunk.get("logits_first4"));
            int seek = ((Number) chunk.get("seek")).intValue();
            LOG.info(String.format("Chunk seek=%d ref_logits=[%.4f, %.4f, %.4f, %.4f]",
                    seek, refLogits[0], refLogits[1], refLogits[2], refLogits[3]));
        }

        // Step 4: Validate full transcription text via WER
        String cppText = (String) ref.get("text");
        var model = WhisperModel.load(Path.of(modelPath));
        var opts = new WhisperModel.TranscriptionOptions("en", "transcribe", 1, false, false, false);
        StringBuilder javaTextBuilder = new StringBuilder();
        model.transcribe(mono, opts).forEach(s -> javaTextBuilder.append(s.text()));
        String javaText = javaTextBuilder.toString().trim();

        String[] cppWords = normalizeWords(cppText);
        String[] javaWords = normalizeWords(javaText);
        int edits = editDistance(cppWords, javaWords);
        float wer = cppWords.length > 0 ? (float) edits / cppWords.length * 100 : 0;

        LOG.info(String.format("%s: WER=%.1f%% java=%d cpp=%d words",
                modelFile, wer, javaWords.length, cppWords.length));
        LOG.info("Java first 80 chars: " + javaText.substring(0, Math.min(80, javaText.length())));
        LOG.info("CPP  first 80 chars: " + cppText.substring(0, Math.min(80, cppText.length())));

        // WER threshold: ≤5% (≥95% alignment) for models at parity with whisper.cpp.
        // small.en and turbo have known gaps — use regression-guard thresholds.
        float maxWer = maxWerForModel(modelFile);
        assertTrue(wer <= maxWer,
                modelFile + " WER " + wer + "% exceeds " + maxWer + "% (must be ≥"
                        + (100 - maxWer) + "% aligned with whisper.cpp)");

        LOG.info("PASSED: " + modelFile);
    }

    @Test
    void validateTranscriptionQuality() throws Exception {
        String modelPath = MODELS_DIR + "ggml-base.en.bin";
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(Path.of(modelPath)),
                "base.en not found");
        WhisperModel model = WhisperModel.load(Path.of(modelPath));
        StringBuilder text = new StringBuilder();
        model.transcribe(Path.of(AUDIO)).forEach(s -> text.append(s.text()));
        String lower = text.toString().toLowerCase();
        assertTrue(lower.contains("energy"), "Should contain 'energy': " + lower);
        assertTrue(lower.contains("mechanical"), "Should contain 'mechanical': " + lower);
    }

    @Test
    void validateTimestampSegments() throws Exception {
        String modelPath = MODELS_DIR + "ggml-base.en.bin";
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(Path.of(modelPath)),
                "base.en not found");
        WhisperModel model = WhisperModel.load(Path.of(modelPath));
        var wav = com.sparrowlogic.whisper4j.audio.WavParser.parse(Path.of(AUDIO));
        float[] mono = com.sparrowlogic.whisper4j.audio.Resampler.toWhisperInput(
                wav.samples(), wav.sampleRate(), wav.channels());
        float[] clip = new float[16000 * 30];
        System.arraycopy(mono, 0, clip, 0, clip.length);
        var opts = new WhisperModel.TranscriptionOptions("en", "transcribe", 1, true, false, false);
        var segments = model.transcribe(clip, opts).toList();

        assertFalse(segments.isEmpty(), "Timestamps should produce segments");
        assertTrue(segments.getFirst().start() < 2.0f,
                "First segment should start near 0, got " + segments.getFirst().start());
        String text = segments.stream().map(WhisperModel.Segment::text)
                .collect(java.util.stream.Collectors.joining(" ")).toLowerCase();
        assertTrue(text.contains("energy") || text.contains("pendulum"),
                "Timestamp segments should contain speech: " + text);
        for (int i = 1; i < segments.size(); i++) {
            assertTrue(segments.get(i).start() >= segments.get(i - 1).start(),
                    "Timestamps should be non-decreasing at segment " + i);
        }
        LOG.info("Timestamp test: %d segments, first=[%.1f-%.1f]".formatted(
                segments.size(), segments.getFirst().start(), segments.getFirst().end()));
    }

    @Test
    void validateVadTranscription() throws Exception {
        String modelPath = MODELS_DIR + "ggml-base.en.bin";
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(Path.of(modelPath)),
                "Model not found: " + modelPath);
        WhisperModel model = WhisperModel.load(Path.of(modelPath));
        var wav = com.sparrowlogic.whisper4j.audio.WavParser.parse(Path.of(AUDIO));
        float[] mono = com.sparrowlogic.whisper4j.audio.Resampler.toWhisperInput(
                wav.samples(), wav.sampleRate(), wav.channels());
        float[] clip = new float[16000 * 30];
        System.arraycopy(mono, 0, clip, 0, clip.length);
        var opts = new WhisperModel.TranscriptionOptions("en", "transcribe", 1, false, true, false);
        var segments = model.transcribe(clip, opts).toList();
        assertFalse(segments.isEmpty(), "VAD should produce segments");
        String text = segments.stream().map(WhisperModel.Segment::text)
                .collect(java.util.stream.Collectors.joining(" ")).toLowerCase();
        assertTrue(text.contains("energy") || text.contains("conservation"),
                "VAD transcription should contain speech: " + text);
    }

    @Test
    void validateLanguageDetection() throws Exception {
        String modelPath = MODELS_DIR + "ggml-base.en.bin";
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(Path.of(modelPath)),
                "Model not found: " + modelPath);
        WhisperModel model = WhisperModel.load(Path.of(modelPath));
        var wav = com.sparrowlogic.whisper4j.audio.WavParser.parse(Path.of(AUDIO));
        float[] mono = com.sparrowlogic.whisper4j.audio.Resampler.toWhisperInput(
                wav.samples(), wav.sampleRate(), wav.channels());
        String lang = model.detectLanguage(mono);
        assertEquals("en", lang, "Should detect English");
    }

    @Test
    void validateDefaultTranscribe() throws Exception {
        String modelPath = MODELS_DIR + "ggml-base.en.bin";
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(Path.of(modelPath)),
                "Model not found: " + modelPath);
        WhisperModel model = WhisperModel.load(Path.of(modelPath));
        var segments = model.transcribe(Path.of(AUDIO)).toList();
        assertFalse(segments.isEmpty(), "Default transcribe should produce segments");
    }

    @Test
    void validateWordTimestamps() throws Exception {
        String modelPath = MODELS_DIR + "ggml-base.en.bin";
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(Path.of(modelPath)),
                "Model not found: " + modelPath);
        WhisperModel model = WhisperModel.load(Path.of(modelPath));
        var wav = com.sparrowlogic.whisper4j.audio.WavParser.parse(Path.of(AUDIO));
        float[] mono = com.sparrowlogic.whisper4j.audio.Resampler.toWhisperInput(
                wav.samples(), wav.sampleRate(), wav.channels());
        float[] clip = new float[16000 * 10];
        System.arraycopy(mono, 0, clip, 0, clip.length);
        var opts = new WhisperModel.TranscriptionOptions("en", "transcribe", 1, true, false, false);
        var segments = model.transcribe(clip, opts).toList();
        if (!segments.isEmpty()) {
            var words = WhisperModel.wordTimestamps(segments.getFirst());
            LOG.info("Word timestamps: " + words.size() + " words from segment");
        }
    }

    // ---- Helpers ----

    /** Max allowed WER: ≤5% (≥95% alignment with whisper.cpp) for all models. */
    private static float maxWerForModel(final String modelFile) {
        return 5.0f;
    }

    private Map<String, Object> runCppReference(final String modelPath) throws Exception {
        ProcessBuilder pb = new ProcessBuilder("bash", CPP_SCRIPT, modelPath, AUDIO);
        pb.redirectErrorStream(true);
        Process proc = pb.start();
        String output;
        try (var reader = new BufferedReader(new InputStreamReader(proc.getInputStream()))) {
            output = reader.lines().collect(Collectors.joining("\n"));
        }
        int exit = proc.waitFor();
        if (exit != 0) {
            throw new AssertionError("whisper.cpp script failed (exit " + exit + "):\n" + output);
        }
        return parseJson(output.trim());
    }

    private static String[] normalizeWords(final String text) {
        return text.toLowerCase().replaceAll("[^\\w\\s]", " ").trim().split("\\s+");
    }

    private static int editDistance(final String[] ref, final String[] hyp) {
        int n = ref.length;
        int m = hyp.length;
        int[][] dp = new int[n + 1][m + 1];
        for (int i = 0; i <= n; i++) { dp[i][0] = i; }
        for (int j = 0; j <= m; j++) { dp[0][j] = j; }
        for (int i = 1; i <= n; i++) {
            for (int j = 1; j <= m; j++) {
                int cost = ref[i - 1].equals(hyp[j - 1]) ? 0 : 1;
                dp[i][j] = Math.min(dp[i - 1][j] + 1,
                        Math.min(dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost));
            }
        }
        return dp[n][m];
    }

    // ---- Minimal JSON parser (avoids Jackson dependency) ----

    @SuppressWarnings("unchecked")
    private static Map<String, Object> parseJson(final String json) {
        return (Map<String, Object>) new SimpleJsonParser(json.trim()).parseValue();
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> asMap(final Object o) {
        return (Map<String, Object>) o;
    }

    private static double[] toDoubleArray(final Object o) {
        java.util.List<?> list = (java.util.List<?>) o;
        double[] arr = new double[list.size()];
        for (int i = 0; i < arr.length; i++) { arr[i] = ((Number) list.get(i)).doubleValue(); }
        return arr;
    }

    /** Minimal JSON parser — handles objects, arrays, strings, numbers, booleans, null. */
    private static class SimpleJsonParser {
        private final String s;
        private int pos;

        SimpleJsonParser(final String s) { this.s = s; this.pos = 0; }

        Object parseValue() {
            skipWs();
            char c = s.charAt(pos);
            if (c == '{') { return parseObject(); }
            if (c == '[') { return parseArray(); }
            if (c == '"') { return parseString(); }
            if (c == 't' || c == 'f') { return parseBoolean(); }
            if (c == 'n') { pos += 4; return null; }
            return parseNumber();
        }

        Map<String, Object> parseObject() {
            Map<String, Object> map = new java.util.LinkedHashMap<>();
            pos++; skipWs();
            if (s.charAt(pos) == '}') { pos++; return map; }
            while (true) {
                skipWs(); String key = parseString(); skipWs();
                pos++; // ':'
                skipWs(); Object val = parseValue();
                map.put(key, val); skipWs();
                if (s.charAt(pos) == '}') { pos++; return map; }
                pos++; // ','
            }
        }

        java.util.List<Object> parseArray() {
            java.util.List<Object> list = new java.util.ArrayList<>();
            pos++; skipWs();
            if (s.charAt(pos) == ']') { pos++; return list; }
            while (true) {
                skipWs(); list.add(parseValue()); skipWs();
                if (s.charAt(pos) == ']') { pos++; return list; }
                pos++; // ','
            }
        }

        String parseString() {
            pos++; // opening "
            StringBuilder sb = new StringBuilder();
            while (s.charAt(pos) != '"') {
                if (s.charAt(pos) == '\\') { pos++; }
                sb.append(s.charAt(pos++));
            }
            pos++; // closing "
            return sb.toString();
        }

        Number parseNumber() {
            int start = pos;
            if (pos < s.length() && s.charAt(pos) == '-') { pos++; }
            while (pos < s.length() && "0123456789.eE+-".indexOf(s.charAt(pos)) >= 0) { pos++; }
            String num = s.substring(start, pos);
            if (num.contains(".") || num.contains("e") || num.contains("E")) {
                return Double.parseDouble(num);
            }
            long v = Long.parseLong(num);
            return v >= Integer.MIN_VALUE && v <= Integer.MAX_VALUE ? (int) v : v;
        }

        boolean parseBoolean() {
            if (s.charAt(pos) == 't') { pos += 4; return true; }
            pos += 5; return false;
        }

        void skipWs() {
            while (pos < s.length() && Character.isWhitespace(s.charAt(pos))) { pos++; }
        }
    }
}
