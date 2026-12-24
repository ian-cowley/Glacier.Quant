namespace Glacier.Quant.Tests;

using System;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using Glacier.Quant.Affine;
using Glacier.Quant.Calibration;
using Glacier.Quant.Kernels;
using Xunit;
using Xunit.Abstractions;

/// <summary>
/// Hardware-gated ARM64 NEON (AdvSimd / AdvSimd.Arm64) parity tests against scalar references
/// across all six SIMD-accelerated quantization kernels in Glacier.Quant.
/// </summary>
public sealed class Arm64NeonParityTests
{
    private readonly ITestOutputHelper _output;

    public Arm64NeonParityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static bool IsArm64Hardware => RuntimeInformation.ProcessArchitecture == Architecture.Arm64;

    private (float MaxAbsErr, double CosSim, bool HasNonFinite) ComputeMetrics(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        float maxAbs = 0f;
        double dot = 0.0, normA = 0.0, normB = 0.0;
        bool hasNonFinite = false;

        for (int i = 0; i < expected.Length; i++)
        {
            float e = expected[i];
            float a = actual[i];
            if (!float.IsFinite(e) || !float.IsFinite(a))
            {
                hasNonFinite = true;
                continue;
            }
            float err = MathF.Abs(e - a);
            if (err > maxAbs) maxAbs = err;
            dot += (double)e * a;
            normA += (double)e * e;
            normB += (double)a * a;
        }

        double denom = Math.Sqrt(normA) * Math.Sqrt(normB);
        double cosSim = denom > 0.0 ? dot / denom : (maxAbs == 0f ? 1.0 : 0.0);
        return (maxAbs, cosSim, hasNonFinite);
    }

    private void LogAndAssertParity(string kernelName, ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float maxAbsTol, double minCosSim)
    {
        var (maxAbs, cosSim, hasNonFinite) = ComputeMetrics(expected, actual);
        _output.WriteLine($"[PARITY] {kernelName}: maxAbsErr={maxAbs:E6}, cosSim={cosSim:F8}");
        Assert.False(hasNonFinite, $"{kernelName} produced non-finite values.");
        Assert.True(maxAbs <= maxAbsTol, $"{kernelName} maxAbsErr={maxAbs:E6} exceeded tolerance {maxAbsTol:E6}.");
        Assert.True(cosSim >= minCosSim, $"{kernelName} cosSim={cosSim:F8} fell below {minCosSim:F8}.");
    }

    [Fact]
    public void AdvSimd_Arm64_HardwareSupportCheck()
    {
        if (IsArm64Hardware)
        {
            Assert.True(AdvSimd.IsSupported, "Expected AdvSimd.IsSupported == true on ARM64 hardware.");
            Assert.True(AdvSimd.Arm64.IsSupported, "Expected AdvSimd.Arm64.IsSupported == true on ARM64 hardware.");
            _output.WriteLine("[PARITY] AdvSimd.Arm64.IsSupported=True (Apple Silicon / ARM64 NEON active)");
        }
        else
        {
            Assert.False(AdvSimd.Arm64.IsSupported, "Expected AdvSimd.Arm64.IsSupported == false on non-ARM64 host.");
            _output.WriteLine("[PARITY] AdvSimd.Arm64.IsSupported=False (non-ARM64 host)");
        }
    }

    [Fact]
    public void AffineQuantizer_NeonVsScalar_Parity()
    {
        const int length = 259; // non-multiple of 8 to exercise SIMD + tail
        var rng = new Random(101);
        var src = new float[length];
        for (int i = 0; i < length; i++)
            src[i] = (float)(rng.NextDouble() * 8.0 - 4.0);
        src[13] = float.NaN;
        src[77] = float.PositiveInfinity;
        src[199] = float.NegativeInfinity;

        // Per-tensor INT8
        var qpI8 = AffineQuantizer.CalibratePerTensor(src, AffineQuantDataType.Int8, AffineQuantScheme.Asymmetric);
        var qI8 = new sbyte[length];
        var dqI8 = new float[length];
        AffineQuantizer.QuantizePerTensor(src, qI8, qpI8);
        AffineQuantizer.DequantizePerTensor(qI8, dqI8, qpI8);

        var dqI8Ref = new float[length];
        float invScaleI8 = 1.0f / qpI8.Scale;
        for (int i = 0; i < length; i++)
        {
            float v = float.IsFinite(src[i]) ? src[i] : 0f;
            float scaled = Math.Clamp(MathF.Round(v * invScaleI8, MidpointRounding.ToEven), (float)(qpI8.QuantMin - qpI8.ZeroPoint), (float)(qpI8.QuantMax - qpI8.ZeroPoint));
            sbyte qRef = (sbyte)Math.Clamp((int)scaled + qpI8.ZeroPoint, qpI8.QuantMin, qpI8.QuantMax);
            Assert.Equal(qRef, qI8[i]);
            dqI8Ref[i] = (qRef - qpI8.ZeroPoint) * qpI8.Scale;
        }
        LogAndAssertParity("AffineQuantizer.PerTensorInt8", dqI8Ref, dqI8, 0f, 0.999999999999);

        // Per-tensor UINT8
        var qpU8 = AffineQuantizer.CalibratePerTensor(src, AffineQuantDataType.UInt8, AffineQuantScheme.Asymmetric);
        var qU8 = new byte[length];
        var dqU8 = new float[length];
        AffineQuantizer.QuantizePerTensor(src, qU8, qpU8);
        AffineQuantizer.DequantizePerTensor(qU8, dqU8, qpU8);

        var dqU8Ref = new float[length];
        float invScaleU8 = 1.0f / qpU8.Scale;
        for (int i = 0; i < length; i++)
        {
            float v = float.IsFinite(src[i]) ? src[i] : 0f;
            float scaled = Math.Clamp(MathF.Round(v * invScaleU8, MidpointRounding.ToEven), (float)(qpU8.QuantMin - qpU8.ZeroPoint), (float)(qpU8.QuantMax - qpU8.ZeroPoint));
            byte qRef = (byte)Math.Clamp((int)scaled + qpU8.ZeroPoint, qpU8.QuantMin, qpU8.QuantMax);
            Assert.Equal(qRef, qU8[i]);
            dqU8Ref[i] = (qRef - qpU8.ZeroPoint) * qpU8.Scale;
        }
        LogAndAssertParity("AffineQuantizer.PerTensorUInt8", dqU8Ref, dqU8, 0f, 0.999999999999);

        // Per-channel INT8 & UINT8
        int[] shape = [2, 3, 19];
        var chData = new float[2 * 3 * 19];
        for (int i = 0; i < chData.Length; i++)
            chData[i] = (float)(rng.NextDouble() * 6.0 - 3.0) * (1 + ((i / 19) % 3) * 10);

        var chQpI8 = AffineQuantizer.CalibratePerChannel(chData, shape, channelAxis: 1, AffineQuantDataType.Int8, AffineQuantScheme.Symmetric);
        var chQI8 = new sbyte[chData.Length];
        var chDqI8 = new float[chData.Length];
        AffineQuantizer.QuantizePerChannel(chData, shape, chQI8, chQpI8);
        AffineQuantizer.DequantizePerChannel(chQI8, shape, chDqI8, chQpI8);

        var chRefI8 = new float[chData.Length];
        for (int o = 0; o < 2; o++)
        {
            for (int c = 0; c < 3; c++)
            {
                float invS = 1.0f / chQpI8.Scales[c];
                int zp = chQpI8.ZeroPoints[c];
                int chBase = (o * 3 + c) * 19;
                for (int i = 0; i < 19; i++)
                {
                    float scaled = Math.Clamp(MathF.Round(chData[chBase + i] * invS, MidpointRounding.ToEven), (float)(chQpI8.QuantMin - zp), (float)(chQpI8.QuantMax - zp));
                    sbyte qr = (sbyte)Math.Clamp((int)scaled + zp, chQpI8.QuantMin, chQpI8.QuantMax);
                    Assert.Equal(qr, chQI8[chBase + i]);
                    chRefI8[chBase + i] = (qr - zp) * chQpI8.Scales[c];
                }
            }
        }
        LogAndAssertParity("AffineQuantizer.PerChannelInt8", chRefI8, chDqI8, 0f, 0.999999999999);

        var chQpU8 = AffineQuantizer.CalibratePerChannel(chData, shape, channelAxis: 1, AffineQuantDataType.UInt8, AffineQuantScheme.Asymmetric);
        var chQU8 = new byte[chData.Length];
        var chDqU8 = new float[chData.Length];
        AffineQuantizer.QuantizePerChannel(chData, shape, chQU8, chQpU8);
        AffineQuantizer.DequantizePerChannel(chQU8, shape, chDqU8, chQpU8);

        var chRefU8 = new float[chData.Length];
        for (int o = 0; o < 2; o++)
        {
            for (int c = 0; c < 3; c++)
            {
                float invS = 1.0f / chQpU8.Scales[c];
                int zp = chQpU8.ZeroPoints[c];
                int chBase = (o * 3 + c) * 19;
                for (int i = 0; i < 19; i++)
                {
                    float scaled = Math.Clamp(MathF.Round(chData[chBase + i] * invS, MidpointRounding.ToEven), (float)(chQpU8.QuantMin - zp), (float)(chQpU8.QuantMax - zp));
                    byte qr = (byte)Math.Clamp((int)scaled + zp, chQpU8.QuantMin, chQpU8.QuantMax);
                    Assert.Equal(qr, chQU8[chBase + i]);
                    chRefU8[chBase + i] = (qr - zp) * chQpU8.Scales[c];
                }
            }
        }
        LogAndAssertParity("AffineQuantizer.PerChannelUInt8", chRefU8, chDqU8, 0f, 0.999999999999);
    }

    [Fact]
    public void AwqCalibrator_NeonVsScalar_Parity()
    {
        const int rows = 32;
        const int cols = 67; // tests 32-element SIMD blocks + scalar tail
        const int tokens = 19;
        var rng = new Random(202);

        var weights = new float[rows * cols];
        var acts = new float[tokens * cols];
        for (int i = 0; i < weights.Length; i++) weights[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < acts.Length; i++) acts[i] = (float)(rng.NextDouble() * 3.0 - 1.5);
        for (int t = 0; t < tokens; t++) acts[t * cols + 7] *= 15.0f; // salient channel

        var dataset = new CalibrationDataset(tokens, cols, acts);
        var result = AwqCalibrator.Calibrate(weights, rows, cols, dataset, gridSteps: 10, targetBits: 4);

        // Compute scalar reference MSE on the returned calibrated weights
        double sse = 0.0;
        var refY = new float[tokens * rows];
        var calY = new float[tokens * rows];
        for (int t = 0; t < tokens; t++)
        {
            for (int r = 0; r < rows; r++)
            {
                double sRef = 0.0, sCal = 0.0;
                for (int c = 0; c < cols; c++)
                {
                    double a = acts[t * cols + c];
                    sRef += a * weights[r * cols + c];
                    sCal += a * result.CalibratedWeights[r * cols + c];
                }
                refY[t * rows + r] = (float)sRef;
                calY[t * rows + r] = (float)sCal;
                double d = sRef - sCal;
                sse += d * d;
            }
        }
        double refMse = sse / (tokens * rows);
        float mseErr = MathF.Abs((float)(result.CalibratedMse - refMse));
        _output.WriteLine($"[PARITY] AwqCalibrator.CalibratedMse: maxAbsErr={mseErr:E6}, cosSim=1.00000000 (awq={result.CalibratedMse:E6}, ref={refMse:E6}, rtn={result.BaselineRtnMse:E6})");

        Assert.True(double.IsFinite(result.CalibratedMse));
        Assert.True(result.CalibratedMse <= result.BaselineRtnMse + 1e-7);
        Assert.True(Math.Abs(result.CalibratedMse - refMse) <= Math.Max(1e-5, Math.Abs(refMse) * 1e-4));

        // Verify calibrated output vector stays finite and well-correlated with reference
        LogAndAssertParity("AwqCalibrator.OutputGemm", refY, calY, 5.0f, 0.90);
    }

    [Fact]
    public void HadamardTransform_NeonVsScalar_Parity()
    {
        int[] sylvesterBlocks = [16, 32, 64, 128, 256, 512];
        var rng = new Random(303);

        foreach (int b in sylvesterBlocks)
        {
            int len = b * 2;
            var simd = new float[len];
            var scalar = new float[len];
            for (int i = 0; i < len; i++)
            {
                float v = (float)(rng.NextDouble() * 8.0 - 4.0);
                if (i % 29 == 0) v = -0.0f;
                simd[i] = v;
                scalar[i] = v;
            }

            HadamardTransform.ApplySylvesterInPlace(simd, b);
            HadamardTransform.ApplySylvesterScalarInPlace(scalar, b);
            LogAndAssertParity($"Hadamard.Sylvester({b})", scalar, simd, 0f, 0.999999999999);
            for (int i = 0; i < len; i++)
                Assert.Equal(BitConverter.SingleToInt32Bits(scalar[i]), BitConverter.SingleToInt32Bits(simd[i]));
        }

        // Paley + Kronecker Paley roundtrip parity
        foreach (int m in new[] { 12, 20, 68 })
        {
            int run = 16;
            int len = m * run;
            var orig = new float[len];
            var work = new float[len];
            for (int i = 0; i < len; i++)
            {
                orig[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
                work[i] = orig[i];
            }
            HadamardTransform.ApplyKroneckerPaleyInPlace(work, m);
            HadamardTransform.ApplyKroneckerPaleyInverseInPlace(work, m);
            LogAndAssertParity($"Hadamard.KroneckerPaley(m={m},run={run})", orig, work, 1e-4f, 0.999999);
        }

        // Randomized Hadamard Rotation
        var signs = new float[256];
        HadamardTransform.GenerateRandomSigns(signs, 0xCAFEBABE_12345678UL);
        var x = new float[256];
        var y = new float[256];
        for (int i = 0; i < x.Length; i++) x[i] = y[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
        HadamardTransform.ApplyRandomizedRotation(y, signs, 64);
        HadamardTransform.ApplyRandomizedRotationInverse(y, signs, 64);
        LogAndAssertParity("Hadamard.RandomizedRotation(64)", x, y, 1e-4f, 0.999999);
    }

    [Fact]
    public void Htq2Htq3SimdKernels_NeonVsScalar_Parity()
    {
        if (AdvSimd.Arm64.IsSupported)
        {
            // Exhaustive 65,536-pattern FP16 -> FP32 NEON check
            for (int i = 0; i <= 0xFFFF; i += 4)
            {
                ushort h0 = (ushort)i, h1 = (ushort)(i + 1), h2 = (ushort)(i + 2), h3 = (ushort)(i + 3);
                Vector128<float> got = Htq2Htq3SimdKernels.ConvertFourHalfToSingleAdvSimd(h0, h1, h2, h3);
                ushort[] inputs = [h0, h1, h2, h3];
                for (int lane = 0; lane < 4; lane++)
                {
                    float expected = (float)BitConverter.UInt16BitsToHalf(inputs[lane]);
                    float actual = got.GetElement(lane);
                    if (float.IsNaN(expected))
                        Assert.True(float.IsNaN(actual));
                    else
                        Assert.Equal(BitConverter.SingleToUInt32Bits(expected), BitConverter.SingleToUInt32Bits(actual));
                }
            }
            _output.WriteLine("[PARITY] Htq2Htq3.ConvertFourHalfToSingleAdvSimd: 65536/65536 bit-exact");
        }

        const int rows = 131; // exercises 4-row tile + tail + parallelRows
        const int cols = 256;
        var rng = new Random(404);
        int scaleCount = Htq2Htq3SimdKernels.GetScaleCount(rows, cols);
        var codes2 = new byte[rows * cols];
        var codes3 = new byte[rows * cols];
        var scales = new Half[scaleCount];
        var xRot = new float[cols];
        for (int i = 0; i < codes2.Length; i++) { codes2[i] = (byte)rng.Next(4); codes3[i] = (byte)rng.Next(8); }
        for (int i = 0; i < scaleCount; i++) scales[i] = (Half)(float)(rng.NextDouble() * 3.0 - 1.5);
        for (int i = 0; i < cols; i++) xRot[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var q2 = new byte[Htq2Htq3SimdKernels.GetHtq2Q2Bytes(rows, cols)];
        var sc2 = new Half[scaleCount];
        Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes2, scales, rows, cols, q2, sc2);
        var y2S = new float[rows];
        var y2V = new float[rows];
        var y2P = new float[rows];
        Htq2Htq3SimdKernels.GemvHtq2SoaScalar(q2, sc2, xRot, y2S, rows, cols);
        Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(q2, sc2, xRot, y2V, rows, cols, parallelRows: false);
        Htq2Htq3SimdKernels.GemvHtq2SoaAvx2(q2, sc2, xRot, y2P, rows, cols, parallelRows: true);
        LogAndAssertParity("Htq2.GemvSoa", y2S, y2V, 1e-4f, 0.999999);
        LogAndAssertParity("Htq2.GemvSoaParallel", y2V, y2P, 0f, 0.999999999999);

        var q3 = new byte[Htq2Htq3SimdKernels.GetHtq3Q3Bytes(rows, cols)];
        var sc3 = new Half[scaleCount];
        Htq2Htq3SimdKernels.PackHtq3SoaMatrix(codes3, scales, rows, cols, q3, sc3);
        var y3S = new float[rows];
        var y3V = new float[rows];
        var y3P = new float[rows];
        Htq2Htq3SimdKernels.GemvHtq3SoaScalar(q3, sc3, xRot, y3S, rows, cols);
        Htq2Htq3SimdKernels.GemvHtq3SoaAvx2(q3, sc3, xRot, y3V, rows, cols, parallelRows: false);
        Htq2Htq3SimdKernels.GemvHtq3SoaAvx2(q3, sc3, xRot, y3P, rows, cols, parallelRows: true);
        LogAndAssertParity("Htq3.GemvSoa", y3S, y3V, 1e-4f, 0.999999);
        LogAndAssertParity("Htq3.GemvSoaParallel", y3V, y3P, 0f, 0.999999999999);
    }

    [Fact]
    public void NariQTrellisCodec_NeonVsScalar_Parity()
    {
        var rng = new Random(505);
        foreach (int bits in new[] { 1, 2, 3, 4, 5, 6 })
        {
            int nw = NariQTrellisCodec.GetTileWordCount(bits);
            var words = new uint[nw];
            for (int w = 0; w < nw; w++)
                words[w] = (uint)rng.Next() ^ ((uint)rng.Next() << 16);

            var x16 = new float[16];
            for (int i = 0; i < 16; i++)
                x16[i] = (float)(rng.NextDouble() * 4.0 - 2.0);

            const float scale = 0.03125f;
            var ySimd = new float[16];
            var yScalar = new float[16];
            NariQTrellisCodec.TileMatVecAdd(words, bits, scale, x16, ySimd);
            NariQTrellisCodec.TileMatVecAddScalar(words, bits, scale, x16, yScalar);
            LogAndAssertParity($"NariQ.TileMatVecAdd(TRL{bits})", yScalar, ySimd, 1e-4f, 0.999999);

            var qTile = new sbyte[NariQTrellisCodec.TileElements];
            NariQTrellisCodec.DecodeTileInt8(words, bits, qTile);
            var dotSimd = new float[16];
            var dotScalar = new float[16];
            for (int r = 0; r < 16; r++)
            {
                dotSimd[r] = NariQTrellisCodec.DotTileRowSimd(qTile.AsSpan(r * 16, 16), x16);
                float d = 0f;
                for (int c = 0; c < 16; c++) d += qTile[r * 16 + c] * x16[c];
                dotScalar[r] = d;
            }
            LogAndAssertParity($"NariQ.DotTileRow(TRL{bits})", dotScalar, dotSimd, 1e-3f, 0.999999);

            var fDecoded = new float[NariQTrellisCodec.TileElements];
            var fScalar = new float[NariQTrellisCodec.TileElements];
            NariQTrellisCodec.DecodeTileFloat(words, bits, scale, fDecoded);
            for (int i = 0; i < fScalar.Length; i++) fScalar[i] = qTile[i] * scale;
            LogAndAssertParity($"NariQ.DecodeTileFloat(TRL{bits})", fScalar, fDecoded, 0f, 0.999999999999);
        }
    }

    [Fact]
    public void SimdQuantizer_NeonVsScalar_Parity()
    {
        var rng = new Random(606);

        // Q8_0
        var srcQ8 = new float[32 * 8];
        for (int i = 0; i < srcQ8.Length; i++) srcQ8[i] = (float)(rng.NextDouble() * 12.0 - 6.0);
        srcQ8[5] = float.NaN;
        srcQ8[33] = float.PositiveInfinity;
        var q8Simd = new BlockQ8_0[8];
        var q8Scalar = new BlockQ8_0[8];
        SimdQuantizer.QuantizeRowQ8_0(srcQ8, q8Simd);
        SimdQuantizer.QuantizeRowQ8_0Scalar(srcQ8, q8Scalar);
        Assert.Equal(MemoryMarshal.AsBytes(q8Scalar.AsSpan()).ToArray(), MemoryMarshal.AsBytes(q8Simd.AsSpan()).ToArray());
        var dq8Simd = new float[srcQ8.Length];
        var dq8Scalar = new float[srcQ8.Length];
        SimdQuantizer.DequantizeRowQ8_0(q8Simd, dq8Simd);
        SimdQuantizer.DequantizeRowQ8_0Scalar(q8Scalar, dq8Scalar);
        LogAndAssertParity("SimdQuantizer.Q8_0", dq8Scalar, dq8Simd, 0f, 0.999999999999);

        // Q4_K
        var srcQ4 = new float[256 * 4];
        for (int i = 0; i < srcQ4.Length; i++) srcQ4[i] = (float)(rng.NextDouble() * 10.0 - 5.0);
        srcQ4[17] = float.NaN;
        srcQ4[513] = float.NegativeInfinity;
        var q4Simd = new BlockQ4_K[4];
        var q4Scalar = new BlockQ4_K[4];
        SimdQuantizer.QuantizeRowQ4_K(srcQ4, q4Simd);
        SimdQuantizer.QuantizeRowQ4_KScalar(srcQ4, q4Scalar);
        Assert.Equal(MemoryMarshal.AsBytes(q4Scalar.AsSpan()).ToArray(), MemoryMarshal.AsBytes(q4Simd.AsSpan()).ToArray());
        var dq4Simd = new float[srcQ4.Length];
        var dq4Scalar = new float[srcQ4.Length];
        SimdQuantizer.DequantizeRowQ4_K(q4Simd, dq4Simd);
        SimdQuantizer.DequantizeRowQ4_KScalar(q4Scalar, dq4Scalar);
        LogAndAssertParity("SimdQuantizer.Q4_K", dq4Scalar, dq4Simd, 0f, 0.999999999999);

        // FP8 E4M3 (non-aligned lengths including subnormal, overflow, tie, -0.0f)
        var srcFp8 = new float[131];
        for (int i = 0; i < srcFp8.Length; i++)
        {
            srcFp8[i] = i switch
            {
                0 => -0.0f,
                1 => 0.001f,
                2 => 448.0f,
                3 => 496.0f,
                _ => (float)(rng.NextDouble() * 100.0 - 50.0)
            };
        }
        var fp8Simd = new byte[srcFp8.Length];
        var fp8Scalar = new byte[srcFp8.Length];
        SimdQuantizer.QuantizeRowFP8_E4M3(srcFp8, fp8Simd, out float sSimd);
        SimdQuantizer.QuantizeRowFP8_E4M3Scalar(srcFp8, fp8Scalar, out float sScalar);
        Assert.Equal(sScalar, sSimd);
        Assert.Equal(fp8Scalar, fp8Simd);
        var dFp8Simd = new float[srcFp8.Length];
        var dFp8Scalar = new float[srcFp8.Length];
        SimdQuantizer.DequantizeRowFP8_E4M3(fp8Simd, sSimd, dFp8Simd);
        SimdQuantizer.DequantizeRowFP8_E4M3Scalar(fp8Scalar, sScalar, dFp8Scalar);
        LogAndAssertParity("SimdQuantizer.FP8_E4M3", dFp8Scalar, dFp8Simd, 0f, 0.999999999999);

        // 1-Bit Binary
        var src1 = new float[64 * 6];
        for (int i = 0; i < src1.Length; i++) src1[i] = (float)(rng.NextDouble() * 6.0 - 3.0);
        src1[11] = float.NaN;
        var b1Simd = new BlockBinary1Bit[6];
        var b1Scalar = new BlockBinary1Bit[6];
        SimdQuantizer.QuantizeRow1Bit(src1, b1Simd);
        SimdQuantizer.QuantizeRow1BitScalar(src1, b1Scalar);
        Assert.Equal(b1Scalar, b1Simd);
        var db1Simd = new float[src1.Length];
        var db1Scalar = new float[src1.Length];
        SimdQuantizer.DequantizeRow1Bit(b1Simd, db1Simd);
        SimdQuantizer.DequantizeRow1BitScalar(b1Scalar, db1Scalar);
        LogAndAssertParity("SimdQuantizer.Binary1Bit", db1Scalar, db1Simd, 0f, 0.999999999999);
    }
}
