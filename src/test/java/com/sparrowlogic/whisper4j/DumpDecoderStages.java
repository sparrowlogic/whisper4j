package com.sparrowlogic.whisper4j;

import com.sparrowlogic.whisper4j.audio.FeatureExtractor;
import com.sparrowlogic.whisper4j.audio.Resampler;
import com.sparrowlogic.whisper4j.audio.WavParser;
import com.sparrowlogic.whisper4j.nn.WhisperDecoder;
import com.sparrowlogic.whisper4j.nn.WhisperEncoder;
import com.sparrowlogic.whisper4j.tensor.Tensor;
import java.nio.file.Path;
import java.util.HashMap;

/**
 * Dump decoder intermediate values at every stage for comparison with Python reference.
 * Usage: DumpDecoderStages model.bin audio.wav
 */
public final class DumpDecoderStages {

    private DumpDecoderStages() { }

    public static void main(final String[] args) throws Exception {
        Path modelPath = Path.of(args.length > 0 ? args[0] : "models/ggml-medium.en.bin");
        Path audioPath = Path.of(args.length > 1 ? args[1] : "src/test/resources/data/physicsworks.wav");

        WhisperModel model = WhisperModel.load(modelPath);
        var wav = WavParser.parse(audioPath);
        float[] mono = Resampler.toWhisperInput(wav.samples(), wav.sampleRate(), wav.channels());

        // First 30s chunk
        float[] chunk = new float[480000];
        System.arraycopy(mono, 0, chunk, 0, Math.min(mono.length, chunk.length));

        // Access internals via reflection for stage comparison
        var encoderField = WhisperModel.class.getDeclaredField("encoder");
        encoderField.setAccessible(true);
        var encoder = (WhisperEncoder) encoderField.get(model);

        var decoderField = WhisperModel.class.getDeclaredField("decoder");
        decoderField.setAccessible(true);
        var decoder = (WhisperDecoder) decoderField.get(model);

        var feField = WhisperModel.class.getDeclaredField("featureExtractor");
        feField.setAccessible(true);
        var fe = (FeatureExtractor) feField.get(model);

        var dimsField = WhisperModel.class.getDeclaredField("dims");
        dimsField.setAccessible(true);
        var dims = (com.sparrowlogic.whisper4j.model.ModelDimensions) dimsField.get(model);

        // Mel spectrogram
        Tensor features = fe.extract(chunk);
        features = fe.padOrTrim(features);

        // Print mel details before reshape
        var fl = java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED
                .withOrder(java.nio.ByteOrder.LITTLE_ENDIAN);
        int nMel = features.dim(0);
        int nFrames2 = features.dim(1);
        System.out.printf("mel shape=[%d, %d]%n", nMel, nFrames2);
        // mel[0,:4] - first mel bin, first 4 frames
        System.out.printf("mel[0,:4]: [%.8f, %.8f, %.8f, %.8f]%n",
                features.segment().get(fl, 0),
                features.segment().get(fl, 4),
                features.segment().get(fl, 8),
                features.segment().get(fl, 12));
        // mel[0,100:104]
        System.out.printf("mel[0,100:104]: [%.8f, %.8f, %.8f, %.8f]%n",
                features.segment().get(fl, 400),
                features.segment().get(fl, 404),
                features.segment().get(fl, 408),
                features.segment().get(fl, 412));
        // mel[40,:4]
        long off40 = (long) 40 * nFrames2 * 4;
        System.out.printf("mel[40,:4]: [%.8f, %.8f, %.8f, %.8f]%n",
                features.segment().get(fl, off40),
                features.segment().get(fl, off40 + 4),
                features.segment().get(fl, off40 + 8),
                features.segment().get(fl, off40 + 12));

        // Also print raw audio
        System.out.printf("audio[:4]: [%e, %e, %e, %e]%n", chunk[0], chunk[1], chunk[2], chunk[3]);
        System.out.printf("audio[1000:1004]: [%e, %e, %e, %e]%n",
                chunk[1000], chunk[1001], chunk[1002], chunk[1003]);

        features = features.reshape(1, dims.nMels(), fe.maxFrames());
        System.out.printf("mel shape=[1, %d, %d] first4=[%s]%n",
                dims.nMels(), fe.maxFrames(), first4(features, 0));

        // Encoder
        Tensor enc = encoder.forward(features);
        System.out.printf("encoder_out shape=[1, %d, %d] first4=[%s]%n",
                enc.dim(1), enc.dim(2), first4(enc, 0));

        // Decoder forward - single token SOT
        var tokField = WhisperModel.class.getDeclaredField("tokenizer");
        tokField.setAccessible(true);
        var tokenizer = (com.sparrowlogic.whisper4j.tokenizer.WhisperTokenizer) tokField.get(model);

        int[] sotSeq = tokenizer.sotSequence();
        System.out.printf("sot_sequence=%s eot=%d ts_begin=%d%n",
                java.util.Arrays.toString(sotSeq), tokenizer.eot(), tokenizer.timestampBegin());

        // Check weight values
        var blocksField = WhisperDecoder.class.getDeclaredField("blocks");
        blocksField.setAccessible(true);
        var blocks = (Object[]) blocksField.get(decoder);
        var block0 = blocks[0];
        var attnField = block0.getClass().getDeclaredField("attn");
        attnField.setAccessible(true);
        var attn = attnField.get(block0);
        var queryField = attn.getClass().getDeclaredField("query");
        queryField.setAccessible(true);
        var query = (com.sparrowlogic.whisper4j.nn.Linear) queryField.get(attn);
        var wt = query.weightT();
        // weightT is the pre-transposed weight (inF, outF)
        // Row 0 of weightT = column 0 of original weight
        var fl2 = java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED
                .withOrder(java.nio.ByteOrder.LITTLE_ENDIAN);
        int inF = wt.dim(0);
        int outF = wt.dim(1);
        System.out.printf("dec.block0.attn.query.weightT shape=[%d,%d]%n", inF, outF);
        System.out.printf("  weightT[0,:4]=[%.8f, %.8f, %.8f, %.8f]%n",
                wt.segment().get(fl2, 0), wt.segment().get(fl2, 4),
                wt.segment().get(fl2, 8), wt.segment().get(fl2, 12));
        // Row 1
        long row1 = (long) outF * 4;
        System.out.printf("  weightT[1,:4]=[%.8f, %.8f, %.8f, %.8f]%n",
                wt.segment().get(fl2, row1), wt.segment().get(fl2, row1 + 4),
                wt.segment().get(fl2, row1 + 8), wt.segment().get(fl2, row1 + 12));

        // Forward through decoder
        var kvCache = new HashMap<String, Tensor>();
        Tensor logits = decoder.forward(sotSeq, enc, kvCache);
        System.out.printf("logits shape=[1, %d, %d] first4=[%s]%n",
                logits.dim(1), logits.dim(2), first4Logits(logits));

        // Top-5 at last position
        float[] lastLogits = logits.getRow(logits.dim(1) - 1);
        int[] top5 = topk(lastLogits, 5);
        float[] probs = softmax(lastLogits);
        System.out.print("top5_tokens: [");
        for (int i = 0; i < 5; i++) {
            System.out.printf("(%d, %.4f)", top5[i], probs[top5[i]]);
            if (i < 4) { System.out.print(", "); }
        }
        System.out.println("]");
    }

    private static String first4(final Tensor t, final int pos) {
        StringBuilder sb = new StringBuilder();
        int nState = t.dim(t.rank() - 1);
        long baseOff = (long) pos * nState * Float.BYTES;
        for (int i = 0; i < 4; i++) {
            if (i > 0) { sb.append(", "); }
            float v = t.segment().get(
                    java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(java.nio.ByteOrder.LITTLE_ENDIAN),
                    baseOff + (long) i * Float.BYTES);
            sb.append(String.format("%.8f", v));
        }
        return sb.toString();
    }

    private static String first4Logits(final Tensor t) {
        int lastPos = t.dim(1) - 1;
        float[] row = t.getRow(lastPos);
        return String.format("%.7f, %.7f, %.7f, %.7f", row[0], row[1], row[2], row[3]);
    }

    private static int[] topk(final float[] values, final int k) {
        int[] indices = new int[k];
        float[] topVals = new float[k];
        java.util.Arrays.fill(topVals, Float.NEGATIVE_INFINITY);
        for (int i = 0; i < values.length; i++) {
            if (values[i] > topVals[k - 1]) {
                int pos = k - 1;
                while (pos > 0 && values[i] > topVals[pos - 1]) { pos--; }
                System.arraycopy(topVals, pos, topVals, pos + 1, k - 1 - pos);
                System.arraycopy(indices, pos, indices, pos + 1, k - 1 - pos);
                topVals[pos] = values[i];
                indices[pos] = i;
            }
        }
        return indices;
    }

    private static float[] softmax(final float[] logits) {
        float max = Float.NEGATIVE_INFINITY;
        for (float v : logits) { if (v > max) { max = v; } }
        double sum = 0;
        float[] out = new float[logits.length];
        for (int i = 0; i < logits.length; i++) {
            out[i] = (float) Math.exp(logits[i] - max);
            sum += out[i];
        }
        for (int i = 0; i < out.length; i++) { out[i] /= (float) sum; }
        return out;
    }
}
