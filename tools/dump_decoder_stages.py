#!/usr/bin/env python3
"""Dump decoder intermediate values at every stage for medium.en.
Prints first 4 values at each layer boundary for comparison with Java."""
import whisper, torch, numpy as np, sys

MODEL = sys.argv[1] if len(sys.argv) > 1 else "medium.en"
AUDIO = "src/test/resources/data/physicsworks.wav"

model = whisper.load_model(MODEL, device="cpu")
audio = whisper.load_audio(AUDIO)

# First 30s chunk
mel = whisper.log_mel_spectrogram(audio[:480000], n_mels=model.dims.n_mels)
mel = whisper.pad_or_trim(mel, 3000).unsqueeze(0)
print(f"mel shape={list(mel.shape)} first4={mel[0,0,:4].numpy()}")

with torch.no_grad():
    # Encoder
    enc = model.encoder(mel)
    print(f"encoder_out shape={list(enc.shape)} first4={enc[0,0,:4].numpy()}")

    # Decoder - manual forward to capture intermediates
    # SOT sequence for medium.en (English-only): [50257]
    # For multilingual: [50258, lang, task]
    from whisper.tokenizer import get_tokenizer
    is_ml = model.is_multilingual
    tok = get_tokenizer(is_ml, num_languages=model.num_languages, language="en", task="transcribe")
    sot_seq = list(tok.sot_sequence)
    print(f"sot_sequence={sot_seq} eot={tok.eot} ts_begin={tok.timestamp_begin}")

    tokens = torch.tensor([sot_seq])

    # Token embedding + positional embedding
    d = model.decoder
    x = d.token_embedding(tokens)
    print(f"token_embed first4={x[0,0,:4].numpy()}")

    offset = 0
    x = x + d.positional_embedding[:tokens.shape[1]]
    print(f"after_pos_embed first4={x[0,0,:4].numpy()}")

    # Each decoder block
    for i, block in enumerate(d.blocks):
        x_in = x.clone()
        # Self-attention
        attn_ln = block.attn_ln(x)
        print(f"block{i}_attn_ln first4={attn_ln[0,0,:4].numpy()}")

        attn_out = block.attn(attn_ln, mask=d.mask[:tokens.shape[1], :tokens.shape[1]])
        if isinstance(attn_out, tuple): attn_out = attn_out[0]
        x = x + attn_out
        print(f"block{i}_after_self_attn first4={x[0,0,:4].numpy()}")

        # Cross-attention
        cross_ln = block.cross_attn_ln(x)
        cross_out = block.cross_attn(cross_ln, enc, enc)
        if isinstance(cross_out, tuple): cross_out = cross_out[0]
        x = x + cross_out
        print(f"block{i}_after_cross_attn first4={x[0,0,:4].numpy()}")

        # MLP
        mlp_ln = block.mlp_ln(x)
        mlp_out = block.mlp(mlp_ln)
        x = x + mlp_out
        print(f"block{i}_output first4={x[0,0,:4].numpy()}")

        # Max absolute difference from input
        diff = (x - x_in).abs().max().item()
        print(f"block{i}_max_change={diff:.6f}")

        if i >= 3:  # Only print first 4 blocks in detail
            # Print summary for remaining blocks
            pass

    # Final layer norm
    x = d.ln(x)
    print(f"final_ln first4={x[0,0,:4].numpy()}")

    # Logits
    logits = (x @ d.token_embedding.weight.T)
    print(f"logits shape={list(logits.shape)} first4={logits[0,-1,:4].numpy()}")

    # Top-5 at last position
    probs = torch.softmax(logits[0, -1], dim=-1)
    top5 = torch.topk(probs, 5)
    print("top5_tokens:", [(top5.indices[i].item(), f"{top5.values[i].item():.4f}") for i in range(5)])
