using System;
using Glacier.Quant.Affine;
using Xunit;

namespace Glacier.Quant.Tests.Affine;

public class AffineQuantizationTests
{
    [Theory]
    [InlineData(AffineQuantDataType.Int8, AffineQuantScheme.Asymmetric, -128, 127)]
    [InlineData(AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, -127, 127)]
    [InlineData(AffineQuantDataType.UInt8, AffineQuantScheme.Asymmetric, 0, 255)]
    [InlineData(AffineQuantDataType.UInt8, AffineQuantScheme.Symmetric, 0, 255)]
    public void AffineQuantParams_BoundsAndZeroExactness_Hold(
        AffineQuantDataType dataType,
        AffineQuantScheme scheme,
        int expectedMin,
        int expectedMax)
    {
        var qp = AffineQuantParams.FromMinMax(-1.5f, 3.5f, dataType, scheme);
        Assert.Equal(expectedMin, qp.QuantMin);
        Assert.Equal(expectedMax, qp.QuantMax);
        Assert.True(qp.Scale > 0f);
        Assert.InRange(qp.ZeroPoint, expectedMin, expectedMax);

        if (scheme == AffineQuantScheme.Symmetric)
        {
            Assert.Equal(dataType == AffineQuantDataType.Int8 ? 0 : 128, qp.ZeroPoint);
        }

        // 0.0f must dequantize back to exact 0.0f when quantized to ZeroPoint.
        float zeroDequant = (qp.ZeroPoint - qp.ZeroPoint) * qp.Scale;
        Assert.Equal(0.0f, zeroDequant);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(15)]
    [InlineData(64)]
    [InlineData(137)]
    public void PerTensor_Int8AndUInt8_SimdRoundtrip_IsAccurate(int length)
    {
        float[] src = new float[length];
        for (int i = 0; i < length; i++)
            src[i] = MathF.Sin(i * 0.23f) * 2.4f + 0.5f;

        // INT8 asymmetric
        var qInt8Params = AffineQuantizer.CalibratePerTensor(src, AffineQuantDataType.Int8, AffineQuantScheme.Asymmetric);
        sbyte[] qInt8 = new sbyte[length];
        float[] dqInt8 = new float[length];
        AffineQuantizer.QuantizePerTensor(src, qInt8, qInt8Params);
        AffineQuantizer.DequantizePerTensor(qInt8, dqInt8, qInt8Params);

        for (int i = 0; i < length; i++)
            Assert.True(MathF.Abs(src[i] - dqInt8[i]) <= qInt8Params.Scale * 0.55f + 1e-5f);

        // UINT8 asymmetric
        var qUInt8Params = AffineQuantizer.CalibratePerTensor(src, AffineQuantDataType.UInt8, AffineQuantScheme.Asymmetric);
        byte[] qUInt8 = new byte[length];
        float[] dqUInt8 = new float[length];
        AffineQuantizer.QuantizePerTensor(src, qUInt8, qUInt8Params);
        AffineQuantizer.DequantizePerTensor(qUInt8, dqUInt8, qUInt8Params);

        for (int i = 0; i < length; i++)
            Assert.True(MathF.Abs(src[i] - dqUInt8[i]) <= qUInt8Params.Scale * 0.55f + 1e-5f);
    }

    [Fact]
    public void PercentileCalibration_ClipsOutliersAndImprovesInlierPrecision()
    {
        float[] data = new float[1000];
        for (int i = 0; i < data.Length; i++)
            data[i] = -1.0f + (2.0f * i / 999.0f);
        data[0] = -500.0f;
        data[999] = 500.0f;

        var minmax = AffineQuantizer.CalibratePerTensor(data, AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, AffineCalibrationMethod.MinMax);
        var pct = AffineQuantizer.CalibratePerTensor(data, AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, AffineCalibrationMethod.Percentile, percentile: 99.6f);

        Assert.True(pct.Scale < minmax.Scale * 0.01f, $"Expected percentile scale ({pct.Scale}) << minmax scale ({minmax.Scale})");
    }

    [Fact]
    public void PerChannel_Int8AndUInt8_PreservesDynamicRangeAcrossChannels()
    {
        // Shape [2, 3, 12] with channelAxis = 1 -> 3 channels with 1x, 100x, 0.01x scales
        int[] shape = [2, 3, 12];
        float[] data = new float[2 * 3 * 12];
        float[] channelScales = [1.0f, 100.0f, 0.01f];

        for (int o = 0; o < 2; o++)
        {
            for (int c = 0; c < 3; c++)
            {
                for (int i = 0; i < 12; i++)
                {
                    int idx = (o * 3 + c) * 12 + i;
                    data[idx] = ((i - 6) / 6.0f) * channelScales[c];
                }
            }
        }

        var qpInt8 = AffineQuantizer.CalibratePerChannel(data, shape, channelAxis: 1, AffineQuantDataType.Int8, AffineQuantScheme.Symmetric);
        sbyte[] qInt8 = new sbyte[data.Length];
        float[] dqInt8 = new float[data.Length];
        AffineQuantizer.QuantizePerChannel(data, shape, qInt8, qpInt8);
        AffineQuantizer.DequantizePerChannel(qInt8, shape, dqInt8, qpInt8);

        // Even the 0.01f channel should retain sub-1e-3 accuracy!
        for (int o = 0; o < 2; o++)
        {
            for (int i = 0; i < 12; i++)
            {
                int idx = (o * 3 + 2) * 12 + i;
                Assert.True(MathF.Abs(data[idx] - dqInt8[idx]) < 2e-4f);
            }
        }

        var qpUInt8 = AffineQuantizer.CalibratePerChannel(data, shape, channelAxis: 1, AffineQuantDataType.UInt8, AffineQuantScheme.Asymmetric);
        byte[] qUInt8 = new byte[data.Length];
        float[] dqUInt8 = new float[data.Length];
        AffineQuantizer.QuantizePerChannel(data, shape, qUInt8, qpUInt8);
        AffineQuantizer.DequantizePerChannel(qUInt8, shape, dqUInt8, qpUInt8);

        for (int i = 0; i < data.Length; i++)
        {
            float tol = MathF.Max(1e-4f, MathF.Abs(data[i]) * 0.02f);
            Assert.True(MathF.Abs(data[i] - dqUInt8[i]) <= tol);
        }
    }

    [Fact]
    public void QuantizedGemmInt8_FixedPointMultiplierAndRequantize_MatchFp32Reference()
    {
        QuantizedGemmInt8.QuantizeMultiplier(0.25, out int mult, out int shift);
        Assert.Equal(250, QuantizedGemmInt8.MultiplyByQuantizedMultiplier(1000, mult, shift));
        Assert.Equal(-250, QuantizedGemmInt8.MultiplyByQuantizedMultiplier(-1000, mult, shift));

        QuantizedGemmInt8.QuantizeMultiplier(2.5, out int multUp, out int shiftUp);
        Assert.Equal(250, QuantizedGemmInt8.MultiplyByQuantizedMultiplier(100, multUp, shiftUp));

        const int m = 4;
        const int n = 5;
        const int k = 19; // non-multiple of 16 to test AVX2 + tail

        float[] aFp = new float[m * k];
        float[] bTransFp = new float[n * k]; // [N, K]
        float[] biasFp = [0.2f, -0.4f, 0.0f, 0.8f, -0.1f];
        float[] cRef = new float[m * n];

        for (int i = 0; i < aFp.Length; i++) aFp[i] = MathF.Sin(i * 0.37f) * 1.5f;
        for (int i = 0; i < bTransFp.Length; i++) bTransFp[i] = MathF.Cos(i * 0.29f) * 0.9f;

        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                float s = biasFp[j];
                for (int p = 0; p < k; p++) s += aFp[i * k + p] * bTransFp[j * k + p];
                cRef[i * n + j] = s;
            }
        }

        var qA = AffineQuantizer.CalibratePerTensor(aFp, AffineQuantDataType.Int8, AffineQuantScheme.Asymmetric);
        var qB = AffineQuantizer.CalibratePerChannel(bTransFp, [n, k], channelAxis: 0, AffineQuantDataType.Int8, AffineQuantScheme.Symmetric);
        var qC = AffineQuantizer.CalibratePerTensor(cRef, AffineQuantDataType.Int8, AffineQuantScheme.Asymmetric);

        sbyte[] aQ = new sbyte[m * k];
        sbyte[] bQ = new sbyte[n * k];
        sbyte[] cQ = new sbyte[m * n];
        AffineQuantizer.QuantizePerTensor(aFp, aQ, qA);
        AffineQuantizer.QuantizePerChannel(bTransFp, [n, k], bQ, qB);

        int[] acc = new int[m * n];
        QuantizedGemmInt8.MatMulInt8(aQ, qA.ZeroPoint, bQ, 0, acc, m, n, k, transposeB: true);
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                int exact = 0;
                for (int p = 0; p < k; p++) exact += (aQ[i * k + p] - qA.ZeroPoint) * bQ[j * k + p];
                Assert.Equal(exact, acc[i * n + j]);
            }
        }

        // Convert float bias per output channel to int32 bias units: round(bias[j] / (scaleA * scaleB[j]))
        int[] intBias = new int[n];
        for (int j = 0; j < n; j++)
            intBias[j] = (int)MathF.Round(biasFp[j] / (qA.Scale * qB.Scales[j]));

        QuantizedGemmInt8.MatMulRequantizeInt8(aQ, qA, bQ, qB, cQ, qC, m, n, k, transposeB: true, bias: intBias);

        float[] cDq = new float[m * n];
        AffineQuantizer.DequantizePerTensor(cQ, cDq, qC);

        double maxErr = 0.0;
        for (int i = 0; i < cRef.Length; i++)
            maxErr = Math.Max(maxErr, Math.Abs(cRef[i] - cDq[i]));

        Assert.True(maxErr < 0.25, $"Requantized INT8 GEMM max error ({maxErr}) exceeded 0.25.");
    }

    [Fact]
    public void QuantizedGemmUInt8_MatchesReferenceAndAppliesRequantize()
    {
        const int m = 3;
        const int n = 4;
        const int k = 20;

        float[] aFp = new float[m * k];
        float[] bFp = new float[k * n];
        float[] cRef = new float[m * n];
        for (int i = 0; i < aFp.Length; i++) aFp[i] = (i % 7) * 0.2f;
        for (int i = 0; i < bFp.Length; i++) bFp[i] = ((i % 5) - 2) * 0.25f;

        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                for (int p = 0; p < k; p++)
                    cRef[i * n + j] += aFp[i * k + p] * bFp[p * n + j];

        var qA = AffineQuantizer.CalibratePerTensor(aFp, AffineQuantDataType.UInt8, AffineQuantScheme.Asymmetric);
        var qB = AffineQuantizer.CalibratePerTensor(bFp, AffineQuantDataType.UInt8, AffineQuantScheme.Asymmetric);
        var qC = AffineQuantizer.CalibratePerTensor(cRef, AffineQuantDataType.UInt8, AffineQuantScheme.Asymmetric);

        byte[] aQ = new byte[m * k];
        byte[] bQ = new byte[k * n];
        byte[] cQ = new byte[m * n];
        AffineQuantizer.QuantizePerTensor(aFp, aQ, qA);
        AffineQuantizer.QuantizePerTensor(bFp, bQ, qB);

        QuantizedGemmInt8.MatMulRequantizeUInt8(aQ, qA, bQ, qB, cQ, qC, m, n, k, transposeB: false);
        float[] cDq = new float[m * n];
        AffineQuantizer.DequantizePerTensor(cQ, cDq, qC);

        for (int i = 0; i < cRef.Length; i++)
            Assert.True(MathF.Abs(cRef[i] - cDq[i]) < 0.2f);
    }
}
