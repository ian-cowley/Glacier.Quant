namespace Glacier.Quant.Tests;

using System;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using CsCheck;
using Glacier.Quant.Kernels;
using Xunit;

public sealed class Htq2Htq3SimdKernelsTests
{
    private static readonly int[] PrimeRows = [1, 2, 3, 7, 15, 17, 33, 65, 129];
    private static readonly int[] TestCols = [64, 128, 192, 256, 512, 768, 1024];

    private static readonly float[] RefHtq2Codebook = [-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f];
    private static readonly float[] RefHtq3Codebook =
    [
        -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
         0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f
    ];
    private static readonly float[] RefHtq3Thresholds = [0.5005498f, 1.0499573f, 1.7479510f];
    private const float RefHtq2Threshold = 0.9815988f;

    [Fact]
    public void Constants_And_SizeHelpers_Match_Htq2FormatHeader()
    {
        Assert.Equal(64, Htq2Htq3SimdKernels.BlockSize);
        Assert.Equal(RefHtq2Threshold, Htq2Htq3SimdKernels.Htq2Threshold);
        Assert.Equal(RefHtq2Codebook, Htq2Htq3SimdKernels.Htq2Codebook.ToArray());
        Assert.Equal(RefHtq3Codebook, Htq2Htq3SimdKernels.Htq3Codebook.ToArray());
        Assert.Equal(RefHtq3Thresholds, Htq2Htq3SimdKernels.Htq3PositiveThresholds.ToArray());

        // DeepSeek-V4.1-Flash-1214 dimensions cited in htq2_format.h:
        // gate/up: 2304 x 5120 -> 184,320 blocks; down: 5120 x 2304 -> 184,320 blocks
        Assert.Equal(184_320, Htq2Htq3SimdKernels.GetScaleCount(2304, 5120));
        Assert.Equal(184_320, Htq2Htq3SimdKernels.GetScaleCount(5120, 2304));
        Assert.Equal(184_320 * 16, Htq2Htq3SimdKernels.GetHtq2Q2Bytes(2304, 5120));
        Assert.Equal(184_320 * 24, Htq2Htq3SimdKernels.GetHtq3Q3Bytes(2304, 5120));

        // 2.25 BPW for HTQ2, 3.25 BPW for HTQ3 (including 2-byte FP16 scale per 64 weights)
        Assert.Equal(18, Htq2Htq3SimdKernels.GetHtq2Q2Bytes(1, 64) + Htq2Htq3SimdKernels.GetScaleCount(1, 64) * 2);
        Assert.Equal(26, Htq2Htq3SimdKernels.GetHtq3Q3Bytes(1, 64) + Htq2Htq3SimdKernels.GetScaleCount(1, 64) * 2);
    }

    [Fact]
    public void PackHtq2_BitLayout_Matches_Htq2FormatHeader_And_ContiguousSoaBuffer()
    {
        const int rows = 5;
        const int cols = 192;
        int totalCodes = rows * cols;
        int totalScales = Htq2Htq3SimdKernels.GetScaleCount(rows, cols);
        int q2Bytes = Htq2Htq3SimdKernels.GetHtq2Q2Bytes(rows, cols);

        var codes = new byte[totalCodes];
        var scales = new Half[totalScales];
        var rng = new Random(20261220);
        for (int i = 0; i < totalCodes; i++) codes[i] = (byte)(i & 3);
        for (int i = 0; i < totalScales; i++) scales[i] = (Half)((rng.NextDouble() * 2.0) - 1.0);

        // Single contiguous SOA buffer: [ q2 | scales ] matching htq2_soa_mat_bytes
        var backing = new byte[q2Bytes + totalScales * sizeof(ushort) + 13];
        backing.AsSpan().Fill(0xA5);
        Span<byte> q2Out = backing.AsSpan(0, q2Bytes);
        Span<Half> scOut = MemoryMarshal.Cast<byte, Half>(backing.AsSpan(q2Bytes, totalScales * sizeof(ushort)));

        Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes, scales, rows, cols, q2Out, scOut);

        // Verify trailing sentinel bytes untouched
        for (int i = q2Bytes + totalScales * sizeof(ushort); i < backing.Length; i++)
            Assert.Equal(0xA5, backing[i]);

        // Cross-check exact LSB-first bit packing from htq2_format.h: out_q2[i >> 2] |= c << ((i & 3) * 2)
        int blocksPerRow = cols / 64;
        for (int r = 0; r < rows; r++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int blkIdx = r * blocksPerRow + b;
                Assert.Equal(scales[blkIdx], scOut[blkIdx]);
                int codeBase = blkIdx * 64;
                int qBase = blkIdx * 16;
                for (int i = 0; i < 64; i++)
                {
                    int unpacked = (q2Out[qBase + (i >> 2)] >> ((i & 3) * 2)) & 0x3;
                    Assert.Equal(codes[codeBase + i], unpacked);
                }
            }
        }
    }

    [Fact]
    public void PackHtq3_BitLayout_Matches_Htq2FormatHeader_And_ContiguousSoaBuffer()
    {
        const int rows = 5;
        const int cols = 192;
        int totalCodes = rows * cols;
        int totalScales = Htq2Htq3SimdKernels.GetScaleCount(rows, cols);
        int q3Bytes = Htq2Htq3SimdKernels.GetHtq3Q3Bytes(rows, cols);

        var codes = new byte[totalCodes];
        var scales = new Half[totalScales];
        var rng = new Random(20261221);
        for (int i = 0; i < totalCodes; i++) codes[i] = (byte)((i * 5 + 3) & 7);
        for (int i = 0; i < totalScales; i++) scales[i] = (Half)((rng.NextDouble() * 4.0) - 2.0);

        var backing = new byte[q3Bytes + totalScales * sizeof(ushort) + 11];
        backing.AsSpan().Fill(0x5A);
        Span<byte> q3Out = backing.AsSpan(0, q3Bytes);
        Span<Half> scOut = MemoryMarshal.Cast<byte, Half>(backing.AsSpan(q3Bytes, totalScales * sizeof(ushort)));

        Htq2Htq3SimdKernels.PackHtq3SoaMatrix(codes, scales, rows, cols, q3Out, scOut);

        for (int i = q3Bytes + totalScales * sizeof(ushort); i < backing.Length; i++)
            Assert.Equal(0x5A, backing[i]);

        int blocksPerRow = cols / 64;
        for (int r = 0; r < rows; r++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int blkIdx = r * blocksPerRow + b;
                Assert.Equal(scales[blkIdx], scOut[blkIdx]);
                int codeBase = blkIdx * 64;
                int qBase = blkIdx * 24;
                for (int g = 0; g < 8; g++)
                {
                    uint packed24 =
                        (uint)q3Out[qBase + g * 3 + 0] |
                        ((uint)q3Out[qBase + g * 3 + 1] << 8) |
                        ((uint)q3Out[qBase + g * 3 + 2] << 16);
                    for (int i = 0; i < 8; i++)
                    {
                        uint unpacked = (packed24 >> (i * 3)) & 0x7u;
                        Assert.Equal((uint)codes[codeBase + g * 8 + i], unpacked);
                    }
                }
            }
        }
    }

    [Fact]
    public void Pack_AllowsInPlaceAndOverlappingScaleCopy()
    {
        const int rows = 2;
        const int cols = 128;
        int scCount = Htq2Htq3SimdKernels.GetScaleCount(rows, cols);
        var codes = new byte[rows * cols];
        for (int i = 0; i < codes.Length; i++) codes[i] = (byte)(i & 3);

        var scaleBuf = new Half[scCount + 1];
        for (int i = 0; i < scCount; i++) scaleBuf[i] = (Half)(0.25f * (i + 1));
        var expected = scaleBuf[..scCount].ToArray();

        // Exact same span
        var q2 = new byte[Htq2Htq3SimdKernels.GetHtq2Q2Bytes(rows, cols)];
        Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes, scaleBuf.AsSpan(0, scCount), rows, cols, q2, scaleBuf.AsSpan(0, scCount));
        Assert.Equal(expected, scaleBuf[..scCount]);

        // Forward overlapping shifted span (requires memmove semantics)
        var q3 = new byte[Htq2Htq3SimdKernels.GetHtq3Q3Bytes(rows, cols)];
        Htq2Htq3SimdKernels.PackHtq3SoaMatrix(codes, scaleBuf.AsSpan(0, scCount), rows, cols, q3, scaleBuf.AsSpan(1, scCount));
        Assert.Equal(expected, scaleBuf.AsSpan(1, scCount).ToArray());
    }

    [Fact]
    public void GemvHtq2_And_Htq3_SimdVsScalar_And_ParallelRows_Parity_PrimeShapes()
    {
        var rng = new Random(1337);
        foreach (int rows in PrimeRows)
        {
            foreach (int cols in TestCols)
            {
                int totalCodes = rows * cols;
                int scaleCount = Htq2Htq3SimdKernels.GetScaleCount(rows, cols);
                var codes2 = new byte[totalCodes];
                var codes3 = new byte[totalCodes];
                var scales = new Half[scaleCount];
                var xRot = new float[cols];

                for (int i = 0; i < totalCodes; i++)
                {
                    codes2[i] = (byte)rng.Next(4);
                    codes3[i] = (byte)rng.Next(8);
                }
                for (int i = 0; i < scaleCount; i++)
                    scales[i] = (Half)(float)(rng.NextDouble() * 3.0 - 1.5);
                for (int i = 0; i < cols; i++)
                    xRot[i] = (float)(rng.NextDouble() * 4.0 - 2.0);

                // HTQ2
                var q2 = new byte[Htq2Htq3SimdKernels.GetHtq2Q2Bytes(rows, cols)];
                var sc2 = new Half[scaleCount];
                Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes2, scales, rows, cols, q2, sc2);

                var y2Scalar = new float[rows];
                var y2Simd = new float[rows];
                var y2Par = new float[rows];
                var y2Ref = ReferenceGemvHtq2(q2, sc2, xRot, rows, cols);

                Htq2Htq3SimdKernels.GemvHtq2SoaScalar(q2, sc2, xRot, y2Scalar, rows, cols);
                Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(q2, sc2, xRot, y2Simd, rows, cols, parallelRows: false);
                Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(q2, sc2, xRot, y2Par, rows, cols, parallelRows: true);

                AssertClose(y2Ref, y2Scalar, 1e-4f, $"HTQ2 ref/scalar r={rows} c={cols}");
                AssertClose(y2Scalar, y2Simd, 1e-4f, $"HTQ2 scalar/simd r={rows} c={cols}");
                AssertClose(y2Simd, y2Par, 0f, $"HTQ2 simd/parallel r={rows} c={cols}");

                // HTQ3
                var q3 = new byte[Htq2Htq3SimdKernels.GetHtq3Q3Bytes(rows, cols)];
                var sc3 = new Half[scaleCount];
                Htq2Htq3SimdKernels.PackHtq3SoaMatrix(codes3, scales, rows, cols, q3, sc3);

                var y3Scalar = new float[rows];
                var y3Simd = new float[rows];
                var y3Par = new float[rows];
                var y3Ref = ReferenceGemvHtq3(q3, sc3, xRot, rows, cols);

                Htq2Htq3SimdKernels.GemvHtq3SoaScalar(q3, sc3, xRot, y3Scalar, rows, cols);
                Htq2Htq3SimdKernels.GemvHtq3SoaAvx2(q3, sc3, xRot, y3Simd, rows, cols, parallelRows: false);
                Htq2Htq3SimdKernels.GemvHtq3SoaAvx2(q3, sc3, xRot, y3Par, rows, cols, parallelRows: true);

                AssertClose(y3Ref, y3Scalar, 1e-4f, $"HTQ3 ref/scalar r={rows} c={cols}");
                AssertClose(y3Scalar, y3Simd, 1e-4f, $"HTQ3 scalar/simd r={rows} c={cols}");
                AssertClose(y3Simd, y3Par, 0f, $"HTQ3 simd/parallel r={rows} c={cols}");
            }
        }
    }

    [Fact]
    public void ConvertFourHalfToSingleSse41_ExhaustiveAll65536BitPatterns_MatchesIEEE754Half()
    {
        if (!Sse41.IsSupported)
            return;

        for (int i = 0; i <= 0xFFFF; i += 4)
        {
            ushort h0 = (ushort)i;
            ushort h1 = (ushort)(i + 1);
            ushort h2 = (ushort)(i + 2);
            ushort h3 = (ushort)(i + 3);
            Vector128<float> got = Htq2Htq3SimdKernels.ConvertFourHalfToSingleSse41(h0, h1, h2, h3);
            ushort[] inputs = [h0, h1, h2, h3];
            for (int lane = 0; lane < 4; lane++)
            {
                float expected = (float)BitConverter.UInt16BitsToHalf(inputs[lane]);
                float actual = got.GetElement(lane);
                if (float.IsNaN(expected))
                {
                    Assert.True(float.IsNaN(actual), $"Expected NaN for FP16 bits 0x{inputs[lane]:X4}, got {actual}");
                }
                else
                {
                    Assert.Equal(BitConverter.SingleToUInt32Bits(expected), BitConverter.SingleToUInt32Bits(actual));
                }
            }
        }
    }

    [Fact]
    public void Gemv_LargeMatrix_ExercisesMultiWorkerParallelFor_BitExactParity()
    {
        const int cols = 2048; // 32 blocks/row -> 256*32 = 8192 blocks crosses workers > 1 threshold.
        int[] largeRows = [256, 257, 521];
        var rng = new Random(20261222);

        foreach (int rows in largeRows)
        {
            int scaleCount = Htq2Htq3SimdKernels.GetScaleCount(rows, cols);
            var codes2 = new byte[rows * cols];
            var codes3 = new byte[rows * cols];
            var scales = new Half[scaleCount];
            var xRot = new float[cols];

            for (int i = 0; i < codes2.Length; i++)
            {
                codes2[i] = (byte)rng.Next(4);
                codes3[i] = (byte)rng.Next(8);
            }
            for (int i = 0; i < scaleCount; i++)
            {
                scales[i] = (i % 11) switch
                {
                    0 => Half.Zero,
                    1 => Half.Epsilon,
                    2 => -Half.Epsilon,
                    _ => (Half)(float)(rng.NextDouble() * 2.0 - 1.0)
                };
            }
            for (int i = 0; i < cols; i++)
                xRot[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

            // HTQ2
            var q2 = new byte[Htq2Htq3SimdKernels.GetHtq2Q2Bytes(rows, cols)];
            var sc2 = new Half[scaleCount];
            Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes2, scales, rows, cols, q2, sc2);

            var y2Scalar = new float[rows];
            var y2Simd = new float[rows];
            var y2Par = new float[rows];
            Array.Fill(y2Par, float.NaN);

            Htq2Htq3SimdKernels.GemvHtq2SoaScalar(q2, sc2, xRot, y2Scalar, rows, cols);
            Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(q2, sc2, xRot, y2Simd, rows, cols, parallelRows: false);
            Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(q2, sc2, xRot, y2Par, rows, cols, parallelRows: true);

            AssertClose(y2Scalar, y2Simd, 1e-3f, $"HTQ2 large scalar/simd r={rows} c={cols}");
            AssertClose(y2Simd, y2Par, 0f, $"HTQ2 large simd/parallel r={rows} c={cols}");

            // HTQ3
            var q3 = new byte[Htq2Htq3SimdKernels.GetHtq3Q3Bytes(rows, cols)];
            var sc3 = new Half[scaleCount];
            Htq2Htq3SimdKernels.PackHtq3SoaMatrix(codes3, scales, rows, cols, q3, sc3);

            var y3Scalar = new float[rows];
            var y3Simd = new float[rows];
            var y3Par = new float[rows];
            Array.Fill(y3Par, float.NaN);

            Htq2Htq3SimdKernels.GemvHtq3SoaScalar(q3, sc3, xRot, y3Scalar, rows, cols);
            Htq2Htq3SimdKernels.GemvHtq3SoaAvx2(q3, sc3, xRot, y3Simd, rows, cols, parallelRows: false);
            Htq2Htq3SimdKernels.GemvHtq3SoaAvx2(q3, sc3, xRot, y3Par, rows, cols, parallelRows: true);

            AssertClose(y3Scalar, y3Simd, 1e-3f, $"HTQ3 large scalar/simd r={rows} c={cols}");
            AssertClose(y3Simd, y3Par, 0f, $"HTQ3 large simd/parallel r={rows} c={cols}");
        }
    }

    [Fact]
    public void Gemv_ParallelRows_TailCoverage_And_SubnormalScales()
    {
        int[] bigPrimeRows = [128, 131, 257, 521];
        const int cols = 128;
        var rng = new Random(9001);

        foreach (int rows in bigPrimeRows)
        {
            int scaleCount = Htq2Htq3SimdKernels.GetScaleCount(rows, cols);
            var codes2 = new byte[rows * cols];
            var codes3 = new byte[rows * cols];
            var scales = new Half[scaleCount];
            var xRot = new float[cols];

            for (int i = 0; i < codes2.Length; i++)
            {
                codes2[i] = (byte)rng.Next(4);
                codes3[i] = (byte)rng.Next(8);
            }
            for (int i = 0; i < scaleCount; i++)
            {
                scales[i] = (i % 7) switch
                {
                    0 => Half.Zero,
                    1 => Half.NegativeZero,
                    2 => Half.Epsilon, // smallest positive subnormal FP16
                    3 => -Half.Epsilon,
                    _ => (Half)(float)(rng.NextDouble() * 2.0 - 1.0)
                };
            }
            for (int i = 0; i < cols; i++) xRot[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

            var q2 = new byte[Htq2Htq3SimdKernels.GetHtq2Q2Bytes(rows, cols)];
            var sc2 = new Half[scaleCount];
            Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes2, scales, rows, cols, q2, sc2);
            var y2S = new float[rows];
            var y2P = new float[rows];
            Array.Fill(y2P, float.NaN);
            Htq2Htq3SimdKernels.GemvHtq2SoaScalar(q2, sc2, xRot, y2S, rows, cols);
            Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(q2, sc2, xRot, y2P, rows, cols, parallelRows: true);
            AssertClose(y2S, y2P, 1e-5f, $"HTQ2 parallel tail r={rows}");

            var q3 = new byte[Htq2Htq3SimdKernels.GetHtq3Q3Bytes(rows, cols)];
            var sc3 = new Half[scaleCount];
            Htq2Htq3SimdKernels.PackHtq3SoaMatrix(codes3, scales, rows, cols, q3, sc3);
            var y3S = new float[rows];
            var y3P = new float[rows];
            Array.Fill(y3P, float.NaN);
            Htq2Htq3SimdKernels.GemvHtq3SoaScalar(q3, sc3, xRot, y3S, rows, cols);
            Htq2Htq3SimdKernels.GemvHtq3SoaAvx2(q3, sc3, xRot, y3P, rows, cols, parallelRows: true);
            AssertClose(y3S, y3P, 1e-5f, $"HTQ3 parallel tail r={rows}");
        }
    }

    [Fact]
    public void RotateInputActivationWht64_Equilibration_InPlace_And_Wht64Equivalence()
    {
        const int cols = 256;
        var rng = new Random(4242);
        var x = new float[cols];
        var invS = new float[cols];
        for (int i = 0; i < cols; i++)
        {
            x[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            invS[i] = (float)(0.25 + rng.NextDouble() * 3.0);
        }

        // Empty invS matches reference WHT64
        var xRotEmpty = new float[cols];
        Htq2Htq3SimdKernels.RotateInputActivationWht64(x, ReadOnlySpan<float>.Empty, xRotEmpty);
        var xRef = (float[])x.Clone();
        ReferenceWht64Vector(xRef);
        AssertClose(xRef, xRotEmpty, 1e-5f, "WHT64 empty invS");

        // Non-empty invS matches reference scale + WHT64
        var xRot = new float[cols];
        Htq2Htq3SimdKernels.RotateInputActivationWht64(x, invS, xRot);
        var scaledRef = new float[cols];
        for (int i = 0; i < cols; i++) scaledRef[i] = x[i] * invS[i];
        ReferenceWht64Vector(scaledRef);
        AssertClose(scaledRef, xRot, 1e-5f, "WHT64 with invS");

        // In-place (x == xRot) and (invS == xRot)
        var xInPlace = (float[])x.Clone();
        Htq2Htq3SimdKernels.RotateInputActivationWht64(xInPlace, invS, xInPlace);
        AssertClose(xRot, xInPlace, 0f, "WHT64 in-place x == xRot");

        var sInPlace = (float[])invS.Clone();
        Htq2Htq3SimdKernels.RotateInputActivationWht64(x, sInPlace, sInPlace);
        AssertClose(xRot, sInPlace, 0f, "WHT64 in-place invS == xRot");

        // Empty length is a no-op
        Htq2Htq3SimdKernels.RotateInputActivationWht64(ReadOnlySpan<float>.Empty, ReadOnlySpan<float>.Empty, Span<float>.Empty);

        // Orthogonality check: <W_rot, x_rot> == <W * S, invS * x> == <W, x>
        var w = new float[cols];
        var wScaled = new float[cols];
        for (int i = 0; i < cols; i++)
        {
            w[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            wScaled[i] = w[i] / invS[i];
        }
        ReferenceWht64Vector(wScaled);
        double dotOrig = 0.0, dotRot = 0.0;
        for (int i = 0; i < cols; i++)
        {
            dotOrig += (double)w[i] * x[i];
            dotRot += (double)wScaled[i] * xRot[i];
        }
        Assert.InRange(Math.Abs(dotOrig - dotRot), 0.0, 1e-3);
    }

    [Fact]
    public void SnrDb_Gaussian_And_HeavyTailedOutliers_Htq3BeatsHtq2_And_InvSHelpsOutliers()
    {
        const int rows = 64;
        const int cols = 512;
        var rng = new Random(2026);

        // 1. Standard Gaussian weights and activations
        var wGauss = SampleGaussian(rng, rows * cols);
        var xGauss = SampleGaussian(rng, cols);
        var xGaussRot = new float[cols];
        Htq2Htq3SimdKernels.RotateInputActivationWht64(xGauss, ReadOnlySpan<float>.Empty, xGaussRot);

        var yExactG = ReferenceGemvFp32(wGauss, xGauss, rows, cols);
        var yHtq2G = EncodeAndGemvHtq2(wGauss, xGaussRot, rows, cols);
        var yHtq3G = EncodeAndGemvHtq3(wGauss, xGaussRot, rows, cols);

        double snr2G = ComputeSnrDb(yExactG, yHtq2G);
        double snr3G = ComputeSnrDb(yExactG, yHtq3G);

        // Lloyd-Max optimal Gaussian 2-bit ~9.3 dB SQNR, 3-bit ~14.6 dB SQNR
        Assert.True(snr2G > 7.5, $"Gaussian HTQ2 SNR too low: {snr2G:F2} dB");
        Assert.True(snr3G > 12.5, $"Gaussian HTQ3 SNR too low: {snr3G:F2} dB");
        Assert.True(snr3G > snr2G + 3.0, $"Expected HTQ3 ({snr3G:F2} dB) > HTQ2 ({snr2G:F2} dB) + 3 dB");

        // 2. Heavy-tailed outlier activation channels: x has 20x spikes on every 64th channel,
        // equilibrated down via invS = 1/20 while W_eq = W * diag(20) spreads smoothly under WHT64.
        var wOutlier = SampleGaussian(rng, rows * cols);
        var xOut = SampleGaussian(rng, cols);
        var invS = new float[cols];
        for (int c = 0; c < cols; c++)
        {
            if ((c & 63) == 7)
            {
                xOut[c] *= 20.0f;
                invS[c] = 1.0f / 20.0f;
            }
            else
            {
                invS[c] = 1.0f;
            }
        }
        var yExactO = ReferenceGemvFp32(wOutlier, xOut, rows, cols);

        // Without equilibration (invS = empty)
        var xNoEqRot = new float[cols];
        Htq2Htq3SimdKernels.RotateInputActivationWht64(xOut, ReadOnlySpan<float>.Empty, xNoEqRot);
        var y2NoEq = EncodeAndGemvHtq2(wOutlier, xNoEqRot, rows, cols);
        double snr2NoEq = ComputeSnrDb(yExactO, y2NoEq);

        // With equilibration: W_eq = W * diag(1/invS), x_eq = invS * x
        var wEq = new float[rows * cols];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                wEq[r * cols + c] = wOutlier[r * cols + c] / invS[c];
        var xEqRot = new float[cols];
        Htq2Htq3SimdKernels.RotateInputActivationWht64(xOut, invS, xEqRot);
        var y2Eq = EncodeAndGemvHtq2(wEq, xEqRot, rows, cols);
        var y3Eq = EncodeAndGemvHtq3(wEq, xEqRot, rows, cols);

        double snr2Eq = ComputeSnrDb(yExactO, y2Eq);
        double snr3Eq = ComputeSnrDb(yExactO, y3Eq);

        Assert.True(snr2Eq > snr2NoEq + 2.0, $"Expected invS equilibration to improve outlier HTQ2 SNR: eq={snr2Eq:F2} dB vs noEq={snr2NoEq:F2} dB");
        Assert.True(snr3Eq > snr2Eq + 3.0, $"Expected outlier equilibrated HTQ3 ({snr3Eq:F2} dB) > HTQ2 ({snr2Eq:F2} dB) + 3 dB");
    }

    [Fact]
    public void InvalidArguments_CodeRange_NonFiniteScales_Overflow_And_StrongExceptionSafety()
    {
        // Dimension checks
        Assert.Throws<ArgumentOutOfRangeException>(() => Htq2Htq3SimdKernels.GetHtq2Q2Bytes(0, 64));
        Assert.Throws<ArgumentOutOfRangeException>(() => Htq2Htq3SimdKernels.GetHtq2Q2Bytes(-1, 64));
        Assert.Throws<ArgumentOutOfRangeException>(() => Htq2Htq3SimdKernels.GetHtq2Q2Bytes(1, 0));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.GetHtq2Q2Bytes(1, 63));
        Assert.Throws<ArgumentOutOfRangeException>(() => Htq2Htq3SimdKernels.GetHtq3Q3Bytes(0, 64));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.GetHtq3Q3Bytes(1, 96));
        Assert.Throws<ArgumentOutOfRangeException>(() => Htq2Htq3SimdKernels.GetScaleCount(1, -64));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.GetScaleCount(1, 32));

        // Integer overflow checks
        Assert.Throws<OverflowException>(() => Htq2Htq3SimdKernels.GetHtq2Q2Bytes(1_000_000, 65_536));
        Assert.Throws<OverflowException>(() => Htq2Htq3SimdKernels.GetHtq3Q3Bytes(1_000_000, 65_536));
        Assert.Throws<OverflowException>(() => Htq2Htq3SimdKernels.GetScaleCount(int.MaxValue, 128));

        // Pack validation & strong exception safety (outputs remain untouched on failure)
        var codes = new byte[128];
        var scales = new Half[] { Half.One, Half.One };
        var q2Out = new byte[32];
        var q3Out = new byte[48];
        var scOut = new Half[2];
        Array.Fill(q2Out, (byte)0xCC);
        Array.Fill(q3Out, (byte)0xDD);
        Array.Fill(scOut, (Half)3.0f);

        // Out-of-range HTQ2 code at the very last element
        codes[127] = 4;
        Assert.Throws<ArgumentOutOfRangeException>(() => Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes, scales, 1, 128, q2Out, scOut));
        Assert.All(q2Out, b => Assert.Equal(0xCC, b));
        Assert.All(scOut, h => Assert.Equal((Half)3.0f, h));

        // Out-of-range HTQ3 code at the very last element
        codes[127] = 8;
        Assert.Throws<ArgumentOutOfRangeException>(() => Htq2Htq3SimdKernels.PackHtq3SoaMatrix(codes, scales, 1, 128, q3Out, scOut));
        Assert.All(q3Out, b => Assert.Equal(0xDD, b));
        Assert.All(scOut, h => Assert.Equal((Half)3.0f, h));

        // Non-finite scale rejection in Pack*
        codes[127] = 0;
        foreach (Half badScale in new[] { Half.NaN, Half.PositiveInfinity, Half.NegativeInfinity })
        {
            var badScales = new Half[] { Half.One, badScale };
            Assert.Throws<ArgumentOutOfRangeException>(() => Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes, badScales, 1, 128, q2Out, scOut));
            Assert.Throws<ArgumentOutOfRangeException>(() => Htq2Htq3SimdKernels.PackHtq3SoaMatrix(codes, badScales, 1, 128, q3Out, scOut));
            Assert.All(q2Out, b => Assert.Equal(0xCC, b));
            Assert.All(q3Out, b => Assert.Equal(0xDD, b));
            Assert.All(scOut, h => Assert.Equal((Half)3.0f, h));
        }

        // Short spans for Pack*
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes.AsSpan(0, 127), scales, 1, 128, q2Out, scOut));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes, scales.AsSpan(0, 1), 1, 128, q2Out, scOut));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes, scales, 1, 128, q2Out.AsSpan(0, 31), scOut));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes, scales, 1, 128, q2Out, scOut.AsSpan(0, 1)));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.PackHtq3SoaMatrix(codes, scales, 1, 128, q3Out.AsSpan(0, 47), scOut));

        // Short spans & bad dims for RotateInputActivationWht64
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.RotateInputActivationWht64(new float[64], [], new float[63]));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.RotateInputActivationWht64(new float[65], [], new float[65]));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.RotateInputActivationWht64(new float[64], new float[63], new float[64]));

        // Short spans & overflow dims for Gemv*
        var x = new float[64];
        var y = new float[1];
        Assert.Throws<ArgumentOutOfRangeException>(() => Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(new byte[16], new Half[1], x, y, 0, 64));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(new byte[16], new Half[1], x, y, 1, 63));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(new byte[15], new Half[1], x, y, 1, 64));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(new byte[16], new Half[0], x, y, 1, 64));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(new byte[16], new Half[1], new float[63], y, 1, 64));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(new byte[16], new Half[1], x, new float[0], 1, 64));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.GemvHtq3SoaAvx2(new byte[23], new Half[1], x, y, 1, 64));
        Assert.Throws<ArgumentException>(() => Htq2Htq3SimdKernels.GemvHtq2SoaScalar(new byte[16], new Half[1], new float[65_536], new float[1_000_000], 1_000_000, 65_536));
    }

    [Fact]
    public void SpanOverlaps_RejectedSafely()
    {
        // PackHtq2 overlaps
        var big = new byte[256];
        var scBuf = new Half[8];
        Assert.Throws<ArgumentException>(() =>
            Htq2Htq3SimdKernels.PackHtq2SoaMatrix(big.AsSpan(0, 64), scBuf.AsSpan(0, 1), 1, 64, big.AsSpan(8, 16), scBuf.AsSpan(1, 1)));
        Assert.Throws<ArgumentException>(() =>
            Htq2Htq3SimdKernels.PackHtq2SoaMatrix(big.AsSpan(0, 64), scBuf.AsSpan(0, 1), 1, 64, big.AsSpan(64, 16), MemoryMarshal.Cast<byte, Half>(big.AsSpan(64, 2))));
        Assert.Throws<ArgumentException>(() =>
            Htq2Htq3SimdKernels.PackHtq2SoaMatrix(big.AsSpan(0, 64), scBuf.AsSpan(0, 1), 1, 64, big.AsSpan(64, 16), MemoryMarshal.Cast<byte, Half>(big.AsSpan(0, 2))));
        Assert.Throws<ArgumentException>(() =>
            Htq2Htq3SimdKernels.PackHtq2SoaMatrix(big.AsSpan(0, 64), MemoryMarshal.Cast<byte, Half>(big.AsSpan(64, 2)), 1, 64, big.AsSpan(64, 16), scBuf.AsSpan(0, 1)));

        // RotateInputActivationWht64 partial overlaps
        var rotBuf = new float[128];
        var invS = new float[64];
        Assert.Throws<ArgumentException>(() =>
            Htq2Htq3SimdKernels.RotateInputActivationWht64(rotBuf.AsSpan(0, 64), invS, rotBuf.AsSpan(1, 64)));
        Assert.Throws<ArgumentException>(() =>
            Htq2Htq3SimdKernels.RotateInputActivationWht64(invS, rotBuf.AsSpan(0, 64), rotBuf.AsSpan(1, 64)));

        // Gemv yOut overlapping xRot, qSoa, or scales
        var gemvBuf = new byte[256];
        var q2 = new byte[16];
        var q3 = new byte[24];
        var sc = new Half[1] { Half.One };
        var xy = new float[65];
        Assert.Throws<ArgumentException>(() =>
            Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(q2, sc, xy.AsSpan(0, 64), xy.AsSpan(0, 1), 1, 64));
        Assert.Throws<ArgumentException>(() =>
            Htq2Htq3SimdKernels.GemvHtq3SoaScalar(q3, sc, xy.AsSpan(0, 64), xy.AsSpan(4, 1), 1, 64));
        Assert.Throws<ArgumentException>(() =>
            Htq2Htq3SimdKernels.GemvHtq2SoaScalar(gemvBuf.AsSpan(0, 16), sc, xy.AsSpan(0, 64), MemoryMarshal.Cast<byte, float>(gemvBuf.AsSpan(0, 4)), 1, 64));
        Assert.Throws<ArgumentException>(() =>
            Htq2Htq3SimdKernels.GemvHtq3SoaAvx2(q3, MemoryMarshal.Cast<byte, Half>(gemvBuf.AsSpan(0, 2)), xy.AsSpan(0, 64), MemoryMarshal.Cast<byte, float>(gemvBuf.AsSpan(0, 4)), 1, 64));
    }

    [Fact]
    public void Gemv_NonFiniteInputs_PropagateConsistently_BetweenScalarAndAvx2()
    {
        const int rows = 4;
        const int cols = 64;
        var q2 = new byte[Htq2Htq3SimdKernels.GetHtq2Q2Bytes(rows, cols)];
        var q3 = new byte[Htq2Htq3SimdKernels.GetHtq3Q3Bytes(rows, cols)];
        q2[0] = 0b11_10_01_00;
        q3[0] = 0b11_100_000;

        float[][] badXs =
        [
            MakeVecWith(cols, 0, float.NaN),
            MakeVecWith(cols, 0, float.PositiveInfinity),
            MakeVecWith(cols, 0, float.NegativeInfinity)
        ];

        foreach (float[] x in badXs)
        {
            var sc = new Half[] { Half.One, Half.One, Half.One, Half.One };
            var y2S = new float[rows];
            var y2V = new float[rows];
            var y3S = new float[rows];
            var y3V = new float[rows];

            Htq2Htq3SimdKernels.GemvHtq2SoaScalar(q2, sc, x, y2S, rows, cols);
            Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(q2, sc, x, y2V, rows, cols);
            Htq2Htq3SimdKernels.GemvHtq3SoaScalar(q3, sc, x, y3S, rows, cols);
            Htq2Htq3SimdKernels.GemvHtq3SoaAvx2(q3, sc, x, y3V, rows, cols);

            for (int r = 0; r < rows; r++)
            {
                AssertSameNonFiniteOrClose(y2S[r], y2V[r]);
                AssertSameNonFiniteOrClose(y3S[r], y3V[r]);
            }
        }

        // Non-finite Half scale directly passed to GEMV propagates consistently
        Half[] badScales = [Half.NaN, Half.PositiveInfinity, Half.NegativeInfinity];
        var xOnes = new float[cols];
        Array.Fill(xOnes, 1.0f);
        foreach (Half badSc in badScales)
        {
            var sc = new Half[] { badSc, Half.One, Half.Zero, -Half.One };
            var y2S = new float[rows];
            var y2V = new float[rows];
            var y3S = new float[rows];
            var y3V = new float[rows];

            Htq2Htq3SimdKernels.GemvHtq2SoaScalar(q2, sc, xOnes, y2S, rows, cols);
            Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(q2, sc, xOnes, y2V, rows, cols);
            Htq2Htq3SimdKernels.GemvHtq3SoaScalar(q3, sc, xOnes, y3S, rows, cols);
            Htq2Htq3SimdKernels.GemvHtq3SoaAvx2(q3, sc, xOnes, y3V, rows, cols);

            for (int r = 0; r < rows; r++)
            {
                AssertSameNonFiniteOrClose(y2S[r], y2V[r]);
                AssertSameNonFiniteOrClose(y3S[r], y3V[r]);
            }
        }
    }

    [Fact]
    public void CsCheck_Htq2_PackUnpack_And_GemvParity()
    {
        var rowGen = Gen.OneOf(1, 2, 3, 7, 15, 17, 33, 129);
        var colGen = Gen.OneOf(64, 128, 192, 256);
        var codeGen = Gen.Byte[0, 3];
        var scGen = Gen.Float[-4f, 4f].Select(f => (Half)f);
        var xGen = Gen.Float[-4f, 4f];

        rowGen.SelectMany(rows => colGen.SelectMany(cols =>
            Gen.Select(
                Gen.Const(rows),
                Gen.Const(cols),
                codeGen.Array[rows * cols],
                scGen.Array[rows * (cols / 64)],
                xGen.Array[cols],
                Gen.Bool)))
            .Sample(t =>
            {
                var (rows, cols, codes, scales, xRot, parallel) = t;
                var q2 = new byte[Htq2Htq3SimdKernels.GetHtq2Q2Bytes(rows, cols)];
                var scOut = new Half[Htq2Htq3SimdKernels.GetScaleCount(rows, cols)];
                Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes, scales, rows, cols, q2, scOut);

                // Bit-level unpack round-trip
                for (int i = 0; i < codes.Length; i++)
                {
                    if (((q2[i >> 2] >> ((i & 3) * 2)) & 3) != codes[i])
                        return false;
                }

                var yScalar = new float[rows];
                var yAvx2 = new float[rows];
                Htq2Htq3SimdKernels.GemvHtq2SoaScalar(q2, scOut, xRot, yScalar, rows, cols);
                Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(q2, scOut, xRot, yAvx2, rows, cols, parallelRows: parallel);

                for (int r = 0; r < rows; r++)
                {
                    float tol = MathF.Max(1e-4f, MathF.Abs(yScalar[r]) * 1e-4f);
                    if (MathF.Abs(yScalar[r] - yAvx2[r]) > tol)
                        return false;
                }
                return true;
            }, iter: 80, seed: "000000000162");
    }

    [Fact]
    public void CsCheck_Htq3_PackUnpack_And_GemvParity()
    {
        var rowGen = Gen.OneOf(1, 2, 3, 7, 15, 17, 33, 129);
        var colGen = Gen.OneOf(64, 128, 192, 256);
        var codeGen = Gen.Byte[0, 7];
        var scGen = Gen.Float[-4f, 4f].Select(f => (Half)f);
        var xGen = Gen.Float[-4f, 4f];

        rowGen.SelectMany(rows => colGen.SelectMany(cols =>
            Gen.Select(
                Gen.Const(rows),
                Gen.Const(cols),
                codeGen.Array[rows * cols],
                scGen.Array[rows * (cols / 64)],
                xGen.Array[cols],
                Gen.Bool)))
            .Sample(t =>
            {
                var (rows, cols, codes, scales, xRot, parallel) = t;
                var q3 = new byte[Htq2Htq3SimdKernels.GetHtq3Q3Bytes(rows, cols)];
                var scOut = new Half[Htq2Htq3SimdKernels.GetScaleCount(rows, cols)];
                Htq2Htq3SimdKernels.PackHtq3SoaMatrix(codes, scales, rows, cols, q3, scOut);

                int groups8 = codes.Length >> 3;
                for (int g = 0; g < groups8; g++)
                {
                    uint p = (uint)q3[g * 3] | ((uint)q3[g * 3 + 1] << 8) | ((uint)q3[g * 3 + 2] << 16);
                    for (int i = 0; i < 8; i++)
                    {
                        if (((p >> (i * 3)) & 7u) != codes[g * 8 + i])
                            return false;
                    }
                }

                var yScalar = new float[rows];
                var yAvx2 = new float[rows];
                Htq2Htq3SimdKernels.GemvHtq3SoaScalar(q3, scOut, xRot, yScalar, rows, cols);
                Htq2Htq3SimdKernels.GemvHtq3SoaAvx2(q3, scOut, xRot, yAvx2, rows, cols, parallelRows: parallel);

                for (int r = 0; r < rows; r++)
                {
                    float tol = MathF.Max(1e-4f, MathF.Abs(yScalar[r]) * 1e-4f);
                    if (MathF.Abs(yScalar[r] - yAvx2[r]) > tol)
                        return false;
                }
                return true;
            }, iter: 80, seed: "000000000163");
    }

    [Fact]
    public void CsCheck_RotateInputActivationWht64_Parseval_And_Involution()
    {
        var colGen = Gen.OneOf(64, 128, 192, 256);
        colGen.SelectMany(cols => Gen.Select(Gen.Const(cols), Gen.Float[-8f, 8f].Array[cols]))
            .Sample(t =>
            {
                var (cols, src) = t;
                var y = new float[cols];
                var back = new float[cols];
                Htq2Htq3SimdKernels.RotateInputActivationWht64(src, ReadOnlySpan<float>.Empty, y);

                double eIn = 0.0, eOut = 0.0;
                for (int i = 0; i < cols; i++)
                {
                    eIn += (double)src[i] * src[i];
                    eOut += (double)y[i] * y[i];
                }
                if (Math.Abs(eIn - eOut) > Math.Max(1e-4, eIn * 1e-4))
                    return false;

                Htq2Htq3SimdKernels.RotateInputActivationWht64(y, ReadOnlySpan<float>.Empty, back);
                for (int i = 0; i < cols; i++)
                {
                    if (MathF.Abs(back[i] - src[i]) > MathF.Max(1e-4f, MathF.Abs(src[i]) * 1e-4f))
                        return false;
                }
                return true;
            }, iter: 80, seed: "000000000164");
    }

    private static float[] EncodeAndGemvHtq2(float[] w, float[] xRot, int rows, int cols)
    {
        int blocksPerRow = cols / 64;
        var codes = new byte[rows * cols];
        var scales = new Half[rows * blocksPerRow];
        var wrot = new float[64];

        for (int r = 0; r < rows; r++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int off = r * cols + b * 64;
                Array.Copy(w, off, wrot, 0, 64);
                ReferenceWht64InPlace(wrot);

                float sum2 = 0f;
                for (int i = 0; i < 64; i++) sum2 += wrot[i] * wrot[i];
                float sigma = MathF.Sqrt(sum2 / 64f);
                if (sigma > 1e-12f)
                {
                    float num = 0f, den = 0f, inv = 1f / sigma;
                    for (int i = 0; i < 64; i++)
                    {
                        float u = wrot[i] * inv;
                        byte c = u < -RefHtq2Threshold ? (byte)0 : (u < 0f ? (byte)1 : (u < RefHtq2Threshold ? (byte)2 : (byte)3));
                        float q = RefHtq2Codebook[c];
                        num += wrot[i] * q;
                        den += q * q;
                    }
                    if (den > 1e-12f) sigma = num / den;
                }
                Half scH = (Half)sigma;
                scales[r * blocksPerRow + b] = scH;
                float scQ = (float)scH;
                float invS = MathF.Abs(scQ) > 1e-12f ? 1f / scQ : 0f;
                for (int i = 0; i < 64; i++)
                {
                    float u = wrot[i] * invS;
                    codes[off + i] = u < -RefHtq2Threshold ? (byte)0 : (u < 0f ? (byte)1 : (u < RefHtq2Threshold ? (byte)2 : (byte)3));
                }
            }
        }

        var q2 = new byte[Htq2Htq3SimdKernels.GetHtq2Q2Bytes(rows, cols)];
        var scOut = new Half[scales.Length];
        Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes, scales, rows, cols, q2, scOut);
        var y = new float[rows];
        Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(q2, scOut, xRot, y, rows, cols);
        return y;
    }

    private static float[] EncodeAndGemvHtq3(float[] w, float[] xRot, int rows, int cols)
    {
        int blocksPerRow = cols / 64;
        var codes = new byte[rows * cols];
        var scales = new Half[rows * blocksPerRow];
        var wrot = new float[64];

        for (int r = 0; r < rows; r++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int off = r * cols + b * 64;
                Array.Copy(w, off, wrot, 0, 64);
                ReferenceWht64InPlace(wrot);

                float sum2 = 0f;
                for (int i = 0; i < 64; i++) sum2 += wrot[i] * wrot[i];
                float sigma = MathF.Sqrt(sum2 / 64f);
                if (sigma > 1e-12f)
                {
                    float num = 0f, den = 0f, inv = 1f / sigma;
                    for (int i = 0; i < 64; i++)
                    {
                        byte c = ClassifyHtq3(wrot[i] * inv);
                        float q = RefHtq3Codebook[c];
                        num += wrot[i] * q;
                        den += q * q;
                    }
                    if (den > 1e-12f) sigma = num / den;
                }
                Half scH = (Half)sigma;
                scales[r * blocksPerRow + b] = scH;
                float scQ = (float)scH;
                float invS = MathF.Abs(scQ) > 1e-12f ? 1f / scQ : 0f;
                for (int i = 0; i < 64; i++)
                    codes[off + i] = ClassifyHtq3(wrot[i] * invS);
            }
        }

        var q3 = new byte[Htq2Htq3SimdKernels.GetHtq3Q3Bytes(rows, cols)];
        var scOut = new Half[scales.Length];
        Htq2Htq3SimdKernels.PackHtq3SoaMatrix(codes, scales, rows, cols, q3, scOut);
        var y = new float[rows];
        Htq2Htq3SimdKernels.GemvHtq3SoaAvx2(q3, scOut, xRot, y, rows, cols);
        return y;
    }

    private static byte ClassifyHtq3(float u)
    {
        if (u >= 0f)
        {
            if (u < RefHtq3Thresholds[0]) return 4;
            if (u < RefHtq3Thresholds[1]) return 5;
            if (u < RefHtq3Thresholds[2]) return 6;
            return 7;
        }
        float au = -u;
        if (au < RefHtq3Thresholds[0]) return 3;
        if (au < RefHtq3Thresholds[1]) return 2;
        if (au < RefHtq3Thresholds[2]) return 1;
        return 0;
    }

    private static float[] ReferenceGemvHtq2(byte[] q2, Half[] sc, float[] xRot, int rows, int cols)
    {
        int nb = cols / 64;
        var y = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            double total = 0.0;
            for (int b = 0; b < nb; b++)
            {
                int blk = r * nb + b;
                double bsum = 0.0;
                for (int i = 0; i < 64; i++)
                {
                    int c = (q2[blk * 16 + (i >> 2)] >> ((i & 3) * 2)) & 0x3;
                    bsum += RefHtq2Codebook[c] * xRot[b * 64 + i];
                }
                total += (float)sc[blk] * bsum;
            }
            y[r] = (float)total;
        }
        return y;
    }

    private static float[] ReferenceGemvHtq3(byte[] q3, Half[] sc, float[] xRot, int rows, int cols)
    {
        int nb = cols / 64;
        var y = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            double total = 0.0;
            for (int b = 0; b < nb; b++)
            {
                int blk = r * nb + b;
                double bsum = 0.0;
                for (int g = 0; g < 8; g++)
                {
                    int qb = blk * 24 + g * 3;
                    uint p = (uint)q3[qb] | ((uint)q3[qb + 1] << 8) | ((uint)q3[qb + 2] << 16);
                    for (int i = 0; i < 8; i++)
                    {
                        uint c = (p >> (i * 3)) & 0x7u;
                        bsum += RefHtq3Codebook[c] * xRot[b * 64 + g * 8 + i];
                    }
                }
                total += (float)sc[blk] * bsum;
            }
            y[r] = (float)total;
        }
        return y;
    }

    private static float[] ReferenceGemvFp32(float[] w, float[] x, int rows, int cols)
    {
        var y = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            double sum = 0.0;
            for (int c = 0; c < cols; c++) sum += (double)w[r * cols + c] * x[c];
            y[r] = (float)sum;
        }
        return y;
    }

    private static void ReferenceWht64Vector(float[] data)
    {
        var buf = new float[64];
        for (int off = 0; off < data.Length; off += 64)
        {
            Array.Copy(data, off, buf, 0, 64);
            ReferenceWht64InPlace(buf);
            Array.Copy(buf, 0, data, off, 64);
        }
    }

    private static void ReferenceWht64InPlace(float[] x)
    {
        for (int len = 1; len < 64; len <<= 1)
        {
            for (int i = 0; i < 64; i += len << 1)
            {
                for (int j = 0; j < len; j++)
                {
                    float u = x[i + j];
                    float v = x[i + j + len];
                    x[i + j] = u + v;
                    x[i + j + len] = u - v;
                }
            }
        }
        for (int i = 0; i < 64; i++) x[i] *= 0.125f;
    }

    private static float[] SampleGaussian(Random rng, int count)
    {
        var arr = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            double mag = Math.Sqrt(-2.0 * Math.Log(u1));
            arr[i] = (float)(mag * Math.Cos(2.0 * Math.PI * u2));
            if (i + 1 < count)
                arr[i + 1] = (float)(mag * Math.Sin(2.0 * Math.PI * u2));
        }
        return arr;
    }

    private static double ComputeSnrDb(float[] signal, float[] approx)
    {
        double sigPow = 0.0, errPow = 0.0;
        for (int i = 0; i < signal.Length; i++)
        {
            double s = signal[i];
            double e = s - approx[i];
            sigPow += s * s;
            errPow += e * e;
        }
        return errPow == 0.0 ? double.PositiveInfinity : 10.0 * Math.Log10(sigPow / errPow);
    }

    private static float[] MakeVecWith(int len, int idx, float value)
    {
        var v = new float[len];
        for (int i = 0; i < len; i++) v[i] = 0.5f;
        v[idx] = value;
        return v;
    }

    private static void AssertClose(float[] expected, float[] actual, float relTol, string context)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            float tol = relTol == 0f ? 0f : MathF.Max(relTol, MathF.Abs(expected[i]) * relTol);
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= tol, $"{context} idx={i}: expected {expected[i]}, actual {actual[i]}");
        }
    }

    private static void AssertSameNonFiniteOrClose(float expected, float actual)
    {
        if (float.IsNaN(expected))
            Assert.True(float.IsNaN(actual), $"Expected NaN, got {actual}");
        else if (float.IsPositiveInfinity(expected))
            Assert.True(float.IsPositiveInfinity(actual), $"Expected +Inf, got {actual}");
        else if (float.IsNegativeInfinity(expected))
            Assert.True(float.IsNegativeInfinity(actual), $"Expected -Inf, got {actual}");
        else
            Assert.True(MathF.Abs(expected - actual) <= MathF.Max(1e-5f, MathF.Abs(expected) * 1e-5f),
                $"Expected {expected}, got {actual}");
    }
}
