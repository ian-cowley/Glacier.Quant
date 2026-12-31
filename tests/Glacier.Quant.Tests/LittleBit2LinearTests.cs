namespace Glacier.Quant.Tests;

using System;
using System.IO;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using Glacier.Quant.Kernels;
using Xunit;
using Xunit.Abstractions;

public sealed class LittleBit2LinearTests
{
    private readonly ITestOutputHelper _output;

    public LittleBit2LinearTests(ITestOutputHelper output) => _output = output;

    [Theory]
    [InlineData(1)]
    [InlineData(63)]
    [InlineData(64)]
    [InlineData(65)]
    [InlineData(255)]
    [InlineData(512)]
    [InlineData(1024)]
    [InlineData(1337)]
    [InlineData(4096)]
    public unsafe void BinaryDotXnorPopcount_MatchesExactBitReference_AcrossAllSimdPaths(int length)
    {
        var rng = new Random(2026 + length);
        int words = (length + 63) >> 6;
        ulong[] a = new ulong[words];
        ulong[] b = new ulong[words];
        for (int w = 0; w < words; w++)
        {
            a[w] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();
            b[w] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();
        }

        // Put deliberate garbage in tail bits beyond logical length to verify exact tail masking!
        int tail = length & 63;
        if (tail > 0)
        {
            ulong garbageMask = ~((1UL << tail) - 1UL);
            a[words - 1] |= garbageMask;
            b[words - 1] &= ~garbageMask;
        }

        int expected = 0;
        for (int k = 0; k < length; k++)
        {
            int sa = ((a[k >> 6] >> (k & 63)) & 1UL) != 0UL ? 1 : -1;
            int sb = ((b[k >> 6] >> (k & 63)) & 1UL) != 0UL ? 1 : -1;
            expected += sa * sb;
        }

        int actual = LittleBit2Linear.BinaryDotXnorPopcount(a, b, length);
        Assert.Equal(expected, actual);

        // Verify direct scalar unrolled vs AVX2 / AdvSimd match identically on full words.
        int fullWords = length >> 6;
        fixed (ulong* pA = a)
        fixed (ulong* pB = b)
        {
            int scalarMatches = LittleBit2Linear.PopCountXnorScalarUnrolled(pA, pB, fullWords);
            if (Avx2.IsSupported)
            {
                int avx2Matches = LittleBit2Linear.PopCountXnorAvx2(pA, pB, fullWords);
                Assert.Equal(scalarMatches, avx2Matches);
            }
            if (AdvSimd.IsSupported)
            {
                int neonMatches = LittleBit2Linear.PopCountXnorAdvSimd(pA, pB, fullWords);
                Assert.Equal(scalarMatches, neonMatches);
            }
        }
    }

    [Theory]
    [InlineData(64, 64, 0.85, true)]
    [InlineData(127, 193, 0.75, true)]
    [InlineData(256, 512, 0.60, true)]
    [InlineData(192, 128, 0.80, false)]
    public void Forward_And_BitPlaneXnor_MatchFp32ReferenceWithHighCosineParity(
        int rows,
        int cols,
        double targetBpw,
        bool useResidual)
    {
        var rng = new Random(9001 + rows * 17 + cols);
        float[] weights = new float[rows * cols];
        float[] bias = new float[rows];
        float[] x = new float[cols];
        for (int i = 0; i < weights.Length; i++) weights[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.15f;
        for (int r = 0; r < rows; r++) bias[r] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.05f;
        for (int c = 0; c < cols; c++) x[c] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var opts = new LittleBit2Options
        {
            BitsPerWeight = targetBpw,
            UseResidualCompensation = useResidual,
            JointItqIterations = 15,
            Seed = 42
        };

        LittleBit2Linear layer = LittleBit2Linear.EncodeDualSvid(weights, rows, cols, opts, bias);
        double minExpectedCompression = (rows * cols >= 16384) ? 10.0 : 3.5;
        Assert.True(layer.CompressionRatioVsFp16 > minExpectedCompression, $"Expected >{minExpectedCompression:F1}x compression vs FP16, got {layer.CompressionRatioVsFp16:F2}x");

        // Exact FP32 reference: W_dequant * x + bias
        float[] wDequant = layer.DecodeToFloat();
        float[] yRef = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            double sum = bias[r];
            int rowOff = r * cols;
            for (int c = 0; c < cols; c++)
                sum += (double)wDequant[rowOff + c] * x[c];
            yRef[r] = (float)sum;
        }

        // 1. Exact Sign-XOR SIMD Forward
        float[] ySignXor = new float[rows];
        layer.Forward(x, ySignXor);
        double cosSignXor = ComputeCosine(yRef, ySignXor);
        Assert.True(cosSignXor >= 0.999999, $"Sign-XOR GEMV cosine parity too low: {cosSignXor:F8}");

        // 2. Exact Sign-XOR Batched GEMM (batch=5)
        const int batch = 5;
        float[] xBatch = new float[batch * cols];
        for (int t = 0; t < batch; t++)
            Array.Copy(x, 0, xBatch, t * cols, cols);
        float[] yBatch = new float[batch * rows];
        layer.ForwardBatch(xBatch, batch, yBatch);
        for (int t = 0; t < batch; t++)
        {
            double cosBatch = ComputeCosine(yRef, yBatch.AsSpan(t * rows, rows));
            Assert.True(cosBatch >= 0.999999, $"Batched Sign-XOR parity too low on token {t}: {cosBatch:F8}");
        }

        // 3. 8-bit & 10-bit Bit-Plane Pure ulong XNOR-Popcount Forward
        float[] yBp8 = new float[rows];
        layer.ForwardBitPlaneXnor(x, yBp8, bitPlanes: 8);
        double cosBp8 = ComputeCosine(yRef, yBp8);
        Assert.True(cosBp8 >= 0.9999, $"8-bit Bit-Plane XNOR-popcount cosine parity too low: {cosBp8:F6}");

        float[] yBp10 = new float[rows];
        layer.ForwardBitPlaneXnor(x, yBp10, bitPlanes: 10);
        double cosBp10 = ComputeCosine(yRef, yBp10);
        Assert.True(cosBp10 >= 0.99999, $"10-bit Bit-Plane XNOR-popcount cosine parity too low: {cosBp10:F7}");

        // 4. 1-bit Binary-Activation Pure ulong XNOR-Popcount Forward matches exact reference binary-activation matmul (cos == 1.0)
        float[] yBin = new float[rows];
        layer.ForwardBinaryXnor(x, yBin);
        float[] yBinRef = ComputeBinaryActivationReference(layer, x);
        double cosBin = ComputeCosine(yBinRef, yBin);
        Assert.True(cosBin >= 0.999999, $"1-bit Binary XNOR-popcount parity vs exact binary reference too low: {cosBin:F8}");
    }

    [Fact]
    public void Lb2Format_SupportsSignedQatScales_StreamIo_AndZeroInputs()
    {
        const int rows = 73;
        const int cols = 129;
        const int rank = 24;
        var rng = new Random(20261231);
        int uStride = (rank + 63) >> 6;
        int vStride = (cols + 63) >> 6;
        ulong[] uBits = new ulong[rows * uStride];
        ulong[] vBits = new ulong[rank * vStride];
        for (int i = 0; i < uBits.Length; i++) uBits[i] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();
        for (int i = 0; i < vBits.Length; i++) vBits[i] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();

        // Signed scales (as produced by unconstrained STE QAT optimization)
        Half[] sr = new Half[rows];
        Half[] sc = new Half[cols];
        Half[] ell = new Half[rank];
        for (int i = 0; i < rows; i++) sr[i] = (Half)((rng.NextDouble() * 2.0 - 1.0) * 0.4);
        for (int j = 0; j < cols; j++) sc[j] = (Half)((rng.NextDouble() * 2.0 - 1.0) * 0.4);
        for (int k = 0; k < rank; k++) ell[k] = (Half)((rng.NextDouble() * 2.0 - 1.0) * 0.25);

        var path = new LittleBit2Path(rows, cols, rank, uBits, vBits, sr, sc, ell);
        var layer = new LittleBit2Linear(new LittleBit2Tensor(rows, cols, path), bias: null, LittleBit2Lb2RotationTag.QatLearned);

        // Stream roundtrip without CRC-32
        using var ms = new MemoryStream();
        layer.WriteLb2(ms, includeCrc32: false);
        ms.Position = 0;
        LittleBit2Linear loaded = LittleBit2Linear.ReadLb2(ms);
        Assert.Equal(LittleBit2Lb2RotationTag.QatLearned, loaded.RotationTag);
        Assert.False(loaded.HasBias);

        // Exact parity against dequantized FP32 reference with signed QAT scales
        float[] x = new float[cols];
        for (int j = 0; j < cols; j++) x[j] = (float)(rng.NextDouble() * 2.0 - 1.0);
        float[] wDec = loaded.DecodeToFloat();
        float[] yRef = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            double acc = 0.0;
            for (int c = 0; c < cols; c++) acc += (double)wDec[r * cols + c] * x[c];
            yRef[r] = (float)acc;
        }

        float[] yActual = new float[rows];
        loaded.Forward(x, yActual);
        Assert.True(ComputeCosine(yRef, yActual) >= 0.999999);

        // Zero input produces exact zero output across all 3 kernels
        float[] xZero = new float[cols];
        float[] yZero = new float[rows];
        Array.Fill(yZero, 123.0f);
        loaded.Forward(xZero, yZero);
        Assert.All(yZero, v => Assert.Equal(0.0f, v));

        Array.Fill(yZero, 123.0f);
        loaded.ForwardBinaryXnor(xZero, yZero);
        Assert.All(yZero, v => Assert.Equal(0.0f, v));

        Array.Fill(yZero, 123.0f);
        loaded.ForwardBitPlaneXnor(xZero, yZero, bitPlanes: 8);
        Assert.All(yZero, v => Assert.Equal(0.0f, v));
    }

    [Fact]
    public void Lb2BinaryFormat_RoundTripsBitExact_AndRejectsCorruption()
    {
        const int rows = 97;
        const int cols = 131;
        var rng = new Random(777);
        float[] w = new float[rows * cols];
        float[] bias = new float[rows];
        float[] x = new float[cols];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int r = 0; r < rows; r++) bias[r] = (float)(rng.NextDouble() * 0.2 - 0.1);
        for (int c = 0; c < cols; c++) x[c] = (float)(rng.NextDouble() * 2.0 - 1.0);

        LittleBit2Linear orig = LittleBit2Linear.EncodeDualSvid(
            w, rows, cols,
            new LittleBit2Options { BitsPerWeight = 0.85, UseResidualCompensation = true, JointItqIterations = 10, Seed = 11 },
            bias);

        byte[] lb2Bytes = orig.ToLb2Bytes(includeCrc32: true);
        LittleBit2Linear loaded = LittleBit2Linear.FromLb2Bytes(lb2Bytes);

        Assert.Equal(orig.Rows, loaded.Rows);
        Assert.Equal(orig.Cols, loaded.Cols);
        Assert.Equal(orig.PrimaryRank, loaded.PrimaryRank);
        Assert.Equal(orig.ResidualRank, loaded.ResidualRank);
        Assert.Equal(orig.RotationTag, loaded.RotationTag);
        Assert.Equal(orig.Bias, loaded.Bias);

        float[] yOrig = new float[rows];
        float[] yLoaded = new float[rows];
        orig.Forward(x, yOrig);
        loaded.Forward(x, yLoaded);
        Assert.Equal(yOrig, yLoaded);

        // Stream & disk round-trip
        string tmpPath = Path.Combine(Path.GetTempPath(), $"glacier_lb2_{Guid.NewGuid():N}.lb2");
        try
        {
            orig.SaveLb2(tmpPath, includeCrc32: true);
            LittleBit2Linear fromDisk = LittleBit2Linear.LoadLb2(tmpPath);
            float[] yDisk = new float[rows];
            fromDisk.Forward(x, yDisk);
            Assert.Equal(yOrig, yDisk);
        }
        finally
        {
            if (File.Exists(tmpPath)) File.Delete(tmpPath);
        }

        // Flip 1 bit in payload -> CRC-32 MUST reject!
        byte[] corrupted = (byte[])lb2Bytes.Clone();
        corrupted[Lb2HeaderFlipIndex(corrupted.Length)] ^= 0x04;
        Assert.Throws<InvalidDataException>(() => LittleBit2Linear.FromLb2Bytes(corrupted));

        // Truncated payload -> MUST reject!
        Assert.Throws<InvalidDataException>(() => LittleBit2Linear.FromLb2Bytes(lb2Bytes.AsSpan(0, lb2Bytes.Length - 5)));

        // Bad magic -> MUST reject!
        byte[] badMagic = (byte[])lb2Bytes.Clone();
        badMagic[0] = 0xFF;
        Assert.Throws<InvalidDataException>(() => LittleBit2Linear.FromLb2Bytes(badMagic));
    }

    [Theory]
    [InlineData(1024, 1024, 0.85)]
    [InlineData(4864, 896, 0.85)]
    [InlineData(4096, 4096, 0.60)]
    [InlineData(4096, 4096, 0.85)]
    public void BenchmarkThroughput_ReportsRealCompressionAndSimdGops(int rows, int cols, double targetBpw)
    {
        // Construct packed LittleBit-2 layer directly for fast LLM-scale microbenchmarking without slow SVD setup
        int rank = LittleBit2Quantizer.ComputeRankForBpw(rows, cols, targetBpw, useResidualCompensation: true);
        LittleBit2Path pri = CreateDeterministicPath(rows, cols, rank, seed: 42 + rows);
        LittleBit2Path res = CreateDeterministicPath(rows, cols, rank, seed: 99 + cols);
        var layer = new LittleBit2Linear(new LittleBit2Tensor(rows, cols, pri, res), bias: null, LittleBit2Lb2RotationTag.QatLearned);

        LittleBit2ThroughputSummary summary = layer.BenchmarkThroughput(warmupIterations: 5, timedIterations: 30);
        Assert.True(summary.CompressionRatioVsFp16 > 15.0, $"Expected >15x compression, got {summary.CompressionRatioVsFp16:F2}x");
        Assert.True(summary.SignXorEffectiveGops > 0.0);
        Assert.True(summary.BinaryXnorEffectiveGops > 0.0);
        Assert.True(summary.BitPlane8XnorCosineParity >= 0.9999, $"Expected cos >= 0.9999, got {summary.BitPlane8XnorCosineParity:F6}");

        _output.WriteLine(
            $"LittleBit2Linear [{summary.Rows}x{summary.Cols}] r=({summary.PrimaryRank}+{summary.ResidualRank}) | " +
            $"{summary.EffectiveBitsPerWeight:F3} BPW | FP16={summary.Fp16ByteSize / 1048576.0:F2}MB -> LB2={summary.Lb2PackedByteSize / 1048576.0:F3}MB ({summary.CompressionRatioVsFp16:F2}x) | " +
            $"SignXOR: {summary.SignXorGemvMs:F3}ms ({summary.SignXorEffectiveGops:F1} GOPS, {summary.SignXorFp16EquivGbPerSec:F1} GB/s eq) | " +
            $"BinXNOR: {summary.BinaryXnorGemvMs:F3}ms ({summary.BinaryXnorEffectiveGops:F1} GOPS, {summary.BinaryXnorFp16EquivGbPerSec:F1} GB/s eq) | " +
            $"BP8-XNOR: {summary.BitPlane8XnorGemvMs:F3}ms ({summary.BitPlane8XnorEffectiveGops:F1} GOPS, cos={summary.BitPlane8XnorCosineParity:F6})");
    }

    private static LittleBit2Path CreateDeterministicPath(int rows, int cols, int rank, int seed)
    {
        var rng = new Random(seed);
        int uStride = (rank + 63) >> 6;
        int vStride = (cols + 63) >> 6;
        ulong[] uBits = new ulong[rows * uStride];
        ulong[] vBits = new ulong[rank * vStride];
        for (int i = 0; i < uBits.Length; i++) uBits[i] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();
        for (int i = 0; i < vBits.Length; i++) vBits[i] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();

        Half[] sr = new Half[rows];
        Half[] sc = new Half[cols];
        Half[] ell = new Half[rank];
        for (int i = 0; i < rows; i++) sr[i] = (Half)(0.05 + rng.NextDouble() * 0.15);
        for (int j = 0; j < cols; j++) sc[j] = (Half)(0.05 + rng.NextDouble() * 0.15);
        for (int k = 0; k < rank; k++) ell[k] = (Half)(0.02 + rng.NextDouble() * 0.08);
        return new LittleBit2Path(rows, cols, rank, uBits, vBits, sr, sc, ell);
    }

    private static int Lb2HeaderFlipIndex(int len) => Math.Min(len - 5, LittleBit2Linear.Lb2HeaderByteSize + 10);

    private static float[] ComputeBinaryActivationReference(LittleBit2Linear layer, ReadOnlySpan<float> x)
    {
        float[] y = new float[layer.Rows];
        AccumulateBinaryRef(layer.Tensor.Primary, x, y);
        if (layer.Tensor.Residual is { } res)
            AccumulateBinaryRef(res, x, y);
        if (layer.Bias is { } b)
        {
            for (int i = 0; i < y.Length; i++) y[i] += b[i];
        }
        return y;
    }

    private static void AccumulateBinaryRef(LittleBit2Path path, ReadOnlySpan<float> x, float[] y)
    {
        double[] xScaled = new double[path.Cols];
        double absSumX = 0.0;
        for (int j = 0; j < path.Cols; j++)
        {
            xScaled[j] = (float)path.ColScales[j] * x[j];
            absSumX += Math.Abs(xScaled[j]);
        }
        double alphaX = absSumX / path.Cols;

        double[] z = new double[path.Rank];
        double absSumZ = 0.0;
        for (int k = 0; k < path.Rank; k++)
        {
            int dot = 0;
            for (int j = 0; j < path.Cols; j++)
            {
                int sv = ((path.VBits[k * path.VStrideWords + (j >> 6)] >> (j & 63)) & 1UL) != 0UL ? 1 : -1;
                int sx = xScaled[j] >= 0.0 ? 1 : -1;
                dot += sv * sx;
            }
            z[k] = (float)path.LatentScales[k] * alphaX * dot;
            absSumZ += Math.Abs(z[k]);
        }
        double alphaZ = absSumZ / path.Rank;

        for (int i = 0; i < path.Rows; i++)
        {
            int dot = 0;
            for (int k = 0; k < path.Rank; k++)
            {
                int su = ((path.UBits[i * path.UStrideWords + (k >> 6)] >> (k & 63)) & 1UL) != 0UL ? 1 : -1;
                int sz = z[k] >= 0.0 ? 1 : -1;
                dot += su * sz;
            }
            y[i] += (float)((float)path.RowScales[i] * alphaZ * dot);
        }
    }

    private static double ComputeCosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double va = a[i], vb = b[i];
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        return dot / (Math.Sqrt(na) * Math.Sqrt(nb));
    }
}
