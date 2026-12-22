/*
 * Generates gelu_table_f16.bin — whisper.cpp's GELU lookup table.
 * For each of 65536 FP16 bit patterns: compute GELU using tanhf (float),
 * round-trip result through FP16, store as float32.
 *
 * Build:  cc -o gen_gelu_table gen_gelu_table.c -lm
 * Run:    ./gen_gelu_table gelu_table_f16.bin
 */
#include <stdio.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* FP16 <-> FP32 conversion matching ggml */
static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) { f = sign; }
        else {
            exp = 1;
            while (!(mant & 0x400)) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000 | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float result;
    memcpy(&result, &f, 4);
    return result;
}

static uint16_t fp32_to_fp16(float val) {
    uint32_t f;
    memcpy(&f, &val, 4);
    uint16_t sign = (f >> 16) & 0x8000;
    int32_t exp = ((f >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = f & 0x7FFFFF;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant = (mant | 0x800000) >> (1 - exp);
        return sign | (mant >> 13);
    } else if (exp >= 31) {
        return sign | 0x7C00;
    }
    return sign | (exp << 10) | (mant >> 13);
}

#define SQRT_2_OVER_PI 0.79788456080286535587989211986876f
#define GELU_COEF_A    0.044715f

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "gelu_table_f16.bin";
    FILE *out = fopen(path, "wb");
    if (!out) { perror("open"); return 1; }
    for (int i = 0; i < 65536; i++) {
        float x = fp16_to_fp32((uint16_t)i);
        float gelu = 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x)));
        /* Round-trip through FP16 to match ggml_table_gelu_f16 */
        float result = fp16_to_fp32(fp32_to_fp16(gelu));
        fwrite(&result, 4, 1, out);
    }
    fclose(out);
    printf("wrote 65536 entries (262144 bytes) to %s\n", path);
    return 0;
}
