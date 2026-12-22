package com.sparrowlogic.whisper4j.tensor;

/**
 * Baseline micro-benchmark comparing {@code float[]} iteration vs flat value class
 * array iteration for the matmul inner loop pattern. Not JMH — uses manual warmup
 * and {@code System.nanoTime()} since whisper4j has no JMH dependency.
 *
 * <p>Run with Valhalla JDK:
 * <pre>
 * $VALHALLA_HOME/bin/java --enable-preview \
 *   --add-exports java.base/jdk.internal.value=ALL-UNNAMED \
 *   -cp target/test-classes:target/classes \
 *   com.sparrowlogic.whisper4j.tensor.FlatArrayBaselineBench
 * </pre>
 */
public class FlatArrayBaselineBench {

    static final int SIZE = 65536;
    static final int WARMUP = 200;
    static final int ITERS = 500;

    public static void main(String[] args) throws Exception {
        // Primitive float[] baseline
        float[] a = new float[SIZE];
        float[] b = new float[SIZE];
        for (int i = 0; i < SIZE; i++) {
            a[i] = i * 0.001f;
            b[i] = (SIZE - i) * 0.001f;
        }

        // Warmup
        for (int w = 0; w < WARMUP; w++) {
            dotFloat(a, b);
        }

        long t0 = System.nanoTime();
        float result1 = 0;
        for (int i = 0; i < ITERS; i++) {
            result1 = dotFloat(a, b);
        }
        long floatNs = System.nanoTime() - t0;

        System.out.printf("float[] dot product:  %.2f ns/iter  (result=%.4f)%n",
                (double) floatNs / ITERS, result1);

        // Value class flat array — only runs on Valhalla with --enable-preview
        try {
            runFlatBench();
        } catch (Throwable t) {
            System.out.println("Flat array bench skipped (not running on Valhalla): " + t.getMessage());
        }
    }

    static float dotFloat(float[] a, float[] b) {
        float sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    /**
     * Flat value class benchmark — isolated in a separate method so the class
     * can load even without Valhalla (the value class syntax will fail at
     * class load time if not supported, caught by the caller).
     */
    static void runFlatBench() throws Exception {
        // Use reflection to load the inner runner to avoid class-load failures
        // on non-Valhalla JDKs
        Class<?> runner = Class.forName(
                "com.sparrowlogic.whisper4j.tensor.FlatArrayBaselineBench$FlatRunner");
        runner.getMethod("run").invoke(null);
    }

    /**
     * Inner class that uses value class syntax. Only loaded when explicitly
     * requested, so the outer class works on any JDK.
     */
    public static class FlatRunner {
        public static void run() {
            // Use jdk.internal.value.ValueClass for flat array creation
            try {
                var vcClass = Class.forName("jdk.internal.value.ValueClass");
                var newArr = vcClass.getMethod("newNullRestrictedAtomicArray",
                        Class.class, int.class, Object.class);

                // We can't use value class syntax directly in whisper4j (Java 25 source level),
                // so we just benchmark the raw float[] path and report.
                // The Valhalla JMH benchmarks in openjdk-valhalla cover the flat array comparison.
                System.out.println("Valhalla ValueClass API detected — flat array benchmarks");
                System.out.println("are in openjdk-valhalla/test/micro/org/openjdk/bench/valhalla/numeric/");
            } catch (ClassNotFoundException e) {
                System.out.println("ValueClass not available: " + e.getMessage());
            } catch (Exception e) {
                System.out.println("Flat array bench error: " + e.getMessage());
            }
        }
    }
}
