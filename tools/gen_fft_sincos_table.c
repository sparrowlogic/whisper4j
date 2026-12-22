/*
 * Generates fft_sincos_400.bin — a binary table of C sinf/cosf values
 * used by FeatureExtractor for bit-parity with whisper.cpp's FFT.
 *
 * Build:  cc -o gen_fft_sincos_table tools/gen_fft_sincos_table.c -lm
 * Run:    ./gen_fft_sincos_table src/main/resources/data/fft_sincos_400.bin
 *
 * Format: 400 entries, each 8 bytes (float32 sin, float32 cos), little-endian.
 */
#include <stdio.h>
#include <math.h>

#define N 400

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "fft_sincos_400.bin";
    FILE *f = fopen(path, "wb");
    if (!f) { perror("open"); return 1; }
    for (int i = 0; i < N; i++) {
        double theta = (2.0 * M_PI * i) / N;
        float s = sinf(theta);
        float c = cosf(theta);
        fwrite(&s, 4, 1, f);
        fwrite(&c, 4, 1, f);
    }
    fclose(f);
    printf("wrote %d entries (3200 bytes) to %s\n", N, path);
    return 0;
}
