package com.sparrowlogic.whisper4j.audio;

import com.sparrowlogic.whisper4j.tensor.Tensor;
import java.util.logging.Logger;

/**
 * Computes log-mel spectrogram features from raw audio, matching OpenAI Whisper's
 * feature extraction (ported from faster-whisper's FeatureExtractor).
 */
@SuppressWarnings({"checkstyle:ExecutableStatementCount", "checkstyle:MethodCount"})
public final class FeatureExtractor {

    private static final Logger LOG = Logger.getLogger(FeatureExtractor.class.getName());

    private final int nFft;
    private final int hopLength;
    private final int chunkLength;
    private final int samplingRate;
    private final int nMels;
    private final float[][] melFilters;

    public FeatureExtractor(final int nMels) {
        this(nMels, 16000, 160, 30, 400);
    }

    public FeatureExtractor(final int nMels, final int samplingRate, final int hopLength,
                            final int chunkLength, final int nFft) {
        this.nMels = nMels;
        this.samplingRate = samplingRate;
        this.hopLength = hopLength;
        this.chunkLength = chunkLength;
        this.nFft = nFft;
        this.melFilters = computeMelFilters(samplingRate, nFft, nMels);
    }

    /** Use pre-computed mel filters (e.g. from GGML model file). */
    public FeatureExtractor(final int nMels, final float[] melFilterData, final int nFftBins) {
        this.nMels = nMels;
        this.samplingRate = 16000;
        this.hopLength = 160;
        this.chunkLength = 30;
        this.nFft = (nFftBins - 1) * 2; // nFftBins = nFft/2 + 1, so nFft = (nFftBins-1)*2
        this.melFilters = new float[nMels][nFftBins];
        for (int m = 0; m < nMels; m++) {
            System.arraycopy(melFilterData, m * nFftBins, this.melFilters[m], 0, nFftBins);
        }
    }

    public int nSamples() {
        return this.chunkLength * this.samplingRate;
    }

    public int maxFrames() {
        return this.nSamples() / this.hopLength;
    }

    public int nMels() {
        return this.nMels;
    }

    /**
     * Compute log-mel spectrogram from raw audio.
     *
     * @param audio 16 kHz mono float PCM (should be {@link #nSamples()} long for a full chunk)
     * @return tensor of shape (nMels, frames)
     */
    @SuppressWarnings("checkstyle:NestedForDepth")
    public Tensor extract(final float[] audio) {
        float[] input = audio;
        LOG.fine("Extracting features: %d samples (%.2fs at %dHz), %d mels"
                .formatted(input.length, input.length / (float) this.samplingRate,
                        this.samplingRate, this.nMels));
        // pad to at least nFft
        if (input.length < this.nFft) {
            float[] tmp = new float[this.nFft];
            System.arraycopy(input, 0, tmp, 0, input.length);
            input = tmp;
        }

        // Padding matching whisper.cpp log_mel_spectrogram():
        // [reflect_left(200) | audio | zeros_right(200)]
        // whisper.cpp only reflects on the left; right side stays zero.
        int pad = this.nFft / 2;
        float[] padded = new float[input.length + 2 * pad];
        System.arraycopy(input, 0, padded, pad, input.length);
        // Reflect left: padded[pad-1-i] = input[i+1] for i in [0, pad)
        for (int i = 0; i < pad; i++) {
            padded[pad - 1 - i] = input[Math.min(i + 1, input.length - 1)];
        }
        // Right side: zeros (already zero from array init) — matching whisper.cpp

        // STFT
        float[] window = hannWindow(this.nFft);
        int nFrames = 1 + (padded.length - this.nFft) / this.hopLength;
        int fftBins = this.nFft / 2 + 1;

        // magnitudes squared: (fftBins, nFrames)
        float[][] magnitudes = new float[fftBins][nFrames];

        for (int t = 0; t < nFrames; t++) {
            // windowed frame
            float[] re = new float[this.nFft];
            float[] im = new float[this.nFft];
            for (int i = 0; i < this.nFft; i++) {
                re[i] = padded[t * this.hopLength + i] * window[i];
            }
            fft(re, im);
            for (int f = 0; f < fftBins; f++) {
                magnitudes[f][t] = re[f] * re[f] + im[f] * im[f];
            }
        }

        // mel spectrogram: (nMels, nFrames)
        float[] logSpec = new float[this.nMels * nFrames];
        float globalMax = Float.NEGATIVE_INFINITY;

        for (int m = 0; m < this.nMels; m++) {
            for (int t = 0; t < nFrames; t++) {
                // Double precision accumulation matching whisper.cpp
                double sum = 0.0;
                for (int f = 0; f < fftBins; f++) {
                    sum += (double) this.melFilters[m][f] * magnitudes[f][t];
                }
                float val = (float) Math.log10(Math.max(sum, 1e-10));
                logSpec[m * nFrames + t] = val;
                if (val > globalMax) {
                    globalMax = val;
                }
            }
        }

        // clamp and normalize
        float floor = globalMax - 8.0f;
        for (int i = 0; i < logSpec.length; i++) {
            logSpec[i] = (Math.max(logSpec[i], floor) + 4.0f) / 4.0f;
        }

        LOG.fine("Features extracted: shape=(%d, %d)".formatted(this.nMels, nFrames));
        return Tensor.of(logSpec, this.nMels, nFrames);
    }

    /**
     * Pad or trim features to {@link #maxFrames()} along the last dimension.
     * Pads with the mel floor value (minimum in the spectrogram).
     *
     * @param features tensor of shape (nMels, frames)
     * @return tensor of shape (nMels, maxFrames)
     */
    public Tensor padOrTrim(final Tensor features) {
        int frames = features.dim(-1);
        int target = this.maxFrames();
        if (frames == target) {
            return features;
        }
        // Find floor value (minimum in the mel spectrogram)
        float[] fData = features.data();
        float floor = fData[0];
        for (float v : fData) {
            if (v < floor) { floor = v; }
        }
        float[] out = new float[this.nMels * target];
        java.util.Arrays.fill(out, floor);
        int copyFrames = Math.min(frames, target);
        for (int m = 0; m < this.nMels; m++) {
            System.arraycopy(fData, m * frames, out, m * target, copyFrames);
        }
        return Tensor.of(out, this.nMels, target);
    }

    // ---- Mel filter bank (Slaney-style, matching faster-whisper) ----

    @SuppressWarnings("checkstyle:MethodName")
    static float[][] computeMelFilters(final int sr, final int nFft, final int nMels) {
        int fftBins = nFft / 2 + 1;
        float[] fftFreqs = new float[fftBins];
        for (int i = 0; i < fftBins; i++) {
            fftFreqs[i] = (float) i * sr / nFft;
        }

        float[] mels = new float[nMels + 2];
        float minMel = 0.0f;
        float maxMel = 45.245640471924965f;
        for (int i = 0; i <= nMels + 1; i++) {
            mels[i] = minMel + (maxMel - minMel) * i / (nMels + 1);
        }

        float[] freqs = new float[nMels + 2];
        float fMin = 0.0f;
        float fSp = 200.0f / 3.0f;
        float minLogHz = 1000.0f;
        float minLogMel = (minLogHz - fMin) / fSp;
        float logStep = (float) (Math.log(6.4) / 27.0);
        for (int i = 0; i < freqs.length; i++) {
            if (mels[i] < minLogMel) {
                freqs[i] = fMin + fSp * mels[i];
            } else {
                freqs[i] = minLogHz * (float) Math.exp(logStep * (mels[i] - minLogMel));
            }
        }

        float[][] weights = new float[nMels][fftBins];
        for (int m = 0; m < nMels; m++) {
            float fDiffLow = freqs[m + 1] - freqs[m];
            float fDiffHigh = freqs[m + 2] - freqs[m + 1];
            for (int f = 0; f < fftBins; f++) {
                float lower = (fftFreqs[f] - freqs[m]) / fDiffLow;
                float upper = (freqs[m + 2] - fftFreqs[f]) / fDiffHigh;
                weights[m][f] = Math.max(0, Math.min(lower, upper));
            }
            // Slaney normalization
            float enorm = 2.0f / (freqs[m + 2] - freqs[m]);
            for (int f = 0; f < fftBins; f++) {
                weights[m][f] *= enorm;
            }
        }
        return weights;
    }

    // ---- FFT / DFT ----

    /** Compute real FFT: returns (re, im) for bins 0..n/2. Radix-2 FFT or Bluestein for non-power-of-2. */
    @SuppressWarnings("checkstyle:ModifiedControlVariable")
    /** Precomputed sin/cos table loaded from binary resource for bit-parity with whisper.cpp's sinf/cosf. */
    private static final int SIN_COS_N_COUNT = 400;
    private static final float[] SIN_TABLE;
    private static final float[] COS_TABLE;

    static {
        SIN_TABLE = new float[SIN_COS_N_COUNT];
        COS_TABLE = new float[SIN_COS_N_COUNT];
        try (var is = FeatureExtractor.class.getResourceAsStream("/data/fft_sincos_400.bin")) {
            if (is != null) {
                byte[] data = is.readAllBytes();
                var buf = java.nio.ByteBuffer.wrap(data).order(java.nio.ByteOrder.LITTLE_ENDIAN);
                for (int i = 0; i < SIN_COS_N_COUNT; i++) {
                    SIN_TABLE[i] = buf.getFloat();
                    COS_TABLE[i] = buf.getFloat();
                }
            } else {
                // Fallback: compute (won't be bit-identical to whisper.cpp)
                for (int i = 0; i < SIN_COS_N_COUNT; i++) {
                    double theta = (2.0 * Math.PI * i) / SIN_COS_N_COUNT;
                    SIN_TABLE[i] = (float) Math.sin(theta);
                    COS_TABLE[i] = (float) Math.cos(theta);
                }
            }
        } catch (java.io.IOException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    /**
     * FFT matching whisper.cpp's fft() exactly: recursive Cooley-Tukey with DFT fallback for odd N.
     * Uses the same precomputed sin/cos table for bit-parity.
     * Input: re[0..N-1] (real), im ignored (assumed zero for initial call).
     * Output: re[0..N-1] = real parts, im[0..N-1] = imaginary parts.
     */
    static void fft(final float[] re, final float[] im) {
        int n = re.length;
        // whisper.cpp's fft uses interleaved complex output and in-place workspace.
        // We replicate its exact algorithm using a flat float[] workspace.
        float[] in = new float[n * 2]; // real input padded for workspace
        System.arraycopy(re, 0, in, 0, n);
        float[] out = new float[n * 2 * 2 * 2]; // workspace matching whisper.cpp
        fftCpp(in, n, out);
        for (int i = 0; i < n; i++) {
            re[i] = out[2 * i];
            im[i] = out[2 * i + 1];
        }
    }

    /** Exact port of whisper.cpp's fft(float* in, int N, float* out). */
    private static void fftCpp(final float[] in, final int n, final float[] out) {
        if (n == 1) {
            out[0] = in[0];
            out[1] = 0;
            return;
        }
        int halfN = n / 2;
        if (n - halfN * 2 == 1) {
            // Odd N: fall back to DFT
            dftCpp(in, n, out);
            return;
        }
        // Split even/odd — whisper.cpp uses in+N as workspace for even
        float[] even = new float[halfN * 2]; // workspace
        for (int i = 0; i < halfN; i++) {
            even[i] = in[2 * i];
        }
        float[] evenFft = new float[halfN * 2 * 2 * 2];
        fftCpp(even, halfN, evenFft);

        float[] odd = new float[halfN * 2];
        for (int i = 0; i < halfN; i++) {
            odd[i] = in[2 * i + 1];
        }
        float[] oddFft = new float[halfN * 2 * 2 * 2];
        fftCpp(odd, halfN, oddFft);

        int step = SIN_COS_N_COUNT / n;
        for (int k = 0; k < halfN; k++) {
            int idx = k * step;
            float cosVal = COS_TABLE[idx];
            float sinVal = -SIN_TABLE[idx];

            float reOdd = oddFft[2 * k];
            float imOdd = oddFft[2 * k + 1];

            out[2 * k] = evenFft[2 * k] + cosVal * reOdd - sinVal * imOdd;
            out[2 * k + 1] = evenFft[2 * k + 1] + cosVal * imOdd + sinVal * reOdd;

            out[2 * (k + halfN)] = evenFft[2 * k] - cosVal * reOdd + sinVal * imOdd;
            out[2 * (k + halfN) + 1] = evenFft[2 * k + 1] - cosVal * imOdd - sinVal * reOdd;
        }
    }

    /** Exact port of whisper.cpp's dft(). */
    private static void dftCpp(final float[] in, final int n, final float[] out) {
        int step = SIN_COS_N_COUNT / n;
        for (int k = 0; k < n; k++) {
            float sumRe = 0;
            float sumIm = 0;
            for (int j = 0; j < n; j++) {
                int idx = (int) ((long) k * j * step % SIN_COS_N_COUNT);
                sumRe += in[j] * COS_TABLE[idx];
                sumIm -= in[j] * SIN_TABLE[idx];
            }
            out[2 * k] = sumRe;
            out[2 * k + 1] = sumIm;
        }
    }

    static float[] hannWindow(final int n) {
        float[] w = new float[n];
        for (int i = 0; i < n; i++) {
            // Match whisper.cpp: 0.5 * (1.0 - cosf(2*PI*i/n))
            // Use COS_TABLE for bit-parity with whisper.cpp's cosf
            float cosVal = (n == SIN_COS_N_COUNT) ? COS_TABLE[i] : (float) Math.cos(2.0 * Math.PI * i / n);
            w[i] = (float) (0.5 * (1.0 - cosVal));
        }
        return w;
    }
}
