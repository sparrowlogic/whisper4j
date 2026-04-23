package com.sparrowlogic.whisper4j.nn;

import com.sparrowlogic.whisper4j.annotation.Nullable;
import com.sparrowlogic.whisper4j.tensor.Tensor;

/**
 * y = x @ W^T + b.
 * Uses CblasTrans on the original weight to match whisper.cpp's BLAS calling convention.
 * Also stores the pre-transposed weight for MultiHeadAttention's fused QKV construction.
 */
public final class Linear {
    /** Original weight: (outFeatures, inFeatures). */
    private final Tensor weight;
    /** Pre-transposed weight: (inFeatures, outFeatures) for fused QKV. */
    private final Tensor weightT;
    private final @Nullable Tensor bias;

    public Linear(final Tensor weight, final @Nullable Tensor bias) {
        this.weight = weight;
        this.weightT = weight.transposeNative();
        this.bias = bias;
    }

    /** Pre-transposed weight for fused QKV construction. */
    public Tensor weightT() {
        return this.weightT;
    }

    public @Nullable Tensor bias() {
        return this.bias;
    }

    /** Compute {@code x @ W^T + b} using CblasTrans to match whisper.cpp. */
    public Tensor forward(final Tensor x) {
        Tensor out = x.matmulTransB(this.weight, 1.0f);
        return this.bias != null ? out.addInPlace(this.bias) : out;
    }
}
