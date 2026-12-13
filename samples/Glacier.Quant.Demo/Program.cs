using System;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using Glacier.Quant.Kernels;

// Synthesize a deterministic 4,096-element weight vector (multiple of 256 for both Q8_0 and Q4_K)
const int Count = 4096;
float[] source = new float[Count];
for (int i = 0; i < Count; i++)
{
    source[i] = MathF.Sin(i * 0.037f) * 1.25f + MathF.Cos(i * 0.013f) * 0.45f;
}

int fp32Bytes = Count * sizeof(float);

// 1. Q8_0 (32-element blocks)
var q8Blocks = new BlockQ8_0[Count / BlockQ8_0.BlockSize];
float[] q8Recon = new float[Count];
SimdQuantizer.QuantizeRowQ8_0(source, q8Blocks);
SimdQuantizer.DequantizeRowQ8_0(q8Blocks, q8Recon);
int q8Bytes = q8Blocks.Length * Marshal.SizeOf<BlockQ8_0>();
PrintStats("Q8_0", source, q8Recon, fp32Bytes, q8Bytes);

// 2. Q4_K (256-element super-blocks)
var q4kBlocks = new BlockQ4_K[Count / BlockQ4_K.BlockSize];
float[] q4kRecon = new float[Count];
SimdQuantizer.QuantizeRowQ4_K(source, q4kBlocks);
SimdQuantizer.DequantizeRowQ4_K(q4kBlocks, q4kRecon);
int q4kBytes = q4kBlocks.Length * Marshal.SizeOf<BlockQ4_K>();
PrintStats("Q4_K", source, q4kRecon, fp32Bytes, q4kBytes);

static void PrintStats(string format, ReadOnlySpan<float> orig, ReadOnlySpan<float> recon, int origBytes, int compBytes)
{
    double sumSqErr = 0.0;
    for (int i = 0; i < orig.Length; i++)
    {
        double diff = orig[i] - recon[i];
        sumSqErr += diff * diff;
    }

    double rmse = Math.Sqrt(sumSqErr / orig.Length);
    double cosine = TensorPrimitives.CosineSimilarity(orig, recon);
    double ratio = (double)origBytes / compBytes;

    Console.WriteLine(
        $"{format,-5} | {origBytes,6} B -> {compBytes,5} B ({ratio:F2}x) | RMSE: {rmse:F6} | Cosine: {cosine:F6}");
}
