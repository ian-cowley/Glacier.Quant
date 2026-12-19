using System;
using System.Buffers.Binary;
using System.IO;
using Glacier.Quant.Affine;
using Glacier.Quant.Calibration;
using Glacier.Quant.Formats;
using Glacier.Quant.Kernels;
using Xunit;

namespace Glacier.Quant.Tests;

public sealed unsafe class RemediationSafetyTests
{
    [Fact]
    public void AffineQuantizer_HandlesInfinityAndExtremeFiniteOverflow()
    {
        float[] src = new float[16];
        src[0] = float.PositiveInfinity;
        src[1] = float.NegativeInfinity;
        src[2] = float.NaN;
        src[3] = 1e30f;
        src[4] = -1e30f;
        for (int i = 5; i < src.Length; i++) src[i] = (i - 8) * 0.5f;

        var qpI8 = new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Asymmetric, scale: 1.0f, zeroPoint: 3);
        sbyte[] dstI8 = new sbyte[src.Length];
        AffineQuantizer.QuantizePerTensor(src, dstI8, qpI8);
        Assert.Equal((sbyte)3, dstI8[0]);
        Assert.Equal((sbyte)3, dstI8[1]);
        Assert.Equal((sbyte)3, dstI8[2]);
        Assert.Equal((sbyte)127, dstI8[3]);
        Assert.Equal((sbyte)-128, dstI8[4]);

        var qpU8 = new AffineQuantParams(AffineQuantDataType.UInt8, AffineQuantScheme.Asymmetric, scale: 1.0f, zeroPoint: 10);
        byte[] dstU8 = new byte[src.Length];
        AffineQuantizer.QuantizePerTensor(src, dstU8, qpU8);
        Assert.Equal((byte)10, dstU8[0]);
        Assert.Equal((byte)10, dstU8[1]);
        Assert.Equal((byte)10, dstU8[2]);
        Assert.Equal((byte)255, dstU8[3]);
        Assert.Equal((byte)0, dstU8[4]);
    }

    [Fact]
    public void SimdQuantizer_Q8_0_And_1Bit_RejectNonFiniteAndClampHalfScale()
    {
        float[] q8Src = new float[32];
        q8Src[0] = float.PositiveInfinity;
        q8Src[1] = float.NegativeInfinity;
        q8Src[2] = float.NaN;
        q8Src[3] = 1.0f;
        q8Src[4] = -1.0f;
        BlockQ8_0[] q8Dst = new BlockQ8_0[1];
        SimdQuantizer.QuantizeRowQ8_0(q8Src, q8Dst);
        Assert.True(float.IsFinite((float)q8Dst[0].Scale) && (float)q8Dst[0].Scale > 0f);
        Assert.Equal(0, q8Dst[0].Quants[0]);
        Assert.Equal(0, q8Dst[0].Quants[1]);
        Assert.Equal(0, q8Dst[0].Quants[2]);
        Assert.Equal(127, q8Dst[0].Quants[3]);
        Assert.Equal(-127, q8Dst[0].Quants[4]);

        float[] huge = new float[32];
        huge[0] = 1e30f;
        huge[1] = -1e30f;
        SimdQuantizer.QuantizeRowQ8_0(huge, q8Dst);
        Assert.Equal(Half.MaxValue, q8Dst[0].Scale);
        Assert.Equal(127, q8Dst[0].Quants[0]);
        Assert.Equal(-128, q8Dst[0].Quants[1]);

        float[] bitSrc = new float[64];
        bitSrc[0] = float.PositiveInfinity;
        bitSrc[1] = float.NaN;
        bitSrc[2] = 2.0f;
        BlockBinary1Bit[] bitDst = new BlockBinary1Bit[1];
        SimdQuantizer.QuantizeRow1Bit(bitSrc, bitDst);
        Assert.True(float.IsFinite(bitDst[0].Bias));
        Assert.True(float.IsFinite(bitDst[0].Scale));
    }

    [Fact]
    public void Sidecars_RejectCraftedHugeHeadersWithoutOom()
    {
        byte[] csvHdr = new byte[64];
        "STXCSV64"u8.CopyTo(csvHdr);
        BinaryPrimitives.WriteUInt32LittleEndian(csvHdr.AsSpan(8, 4), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(csvHdr.AsSpan(12, 4), 10_000);
        BinaryPrimitives.WriteUInt32LittleEndian(csvHdr.AsSpan(16, 4), 4096);
        BinaryPrimitives.WriteUInt32LittleEndian(csvHdr.AsSpan(20, 4), 64);
        BinaryPrimitives.WriteUInt32LittleEndian(csvHdr.AsSpan(24, 4), 64);
        BinaryPrimitives.WriteUInt32LittleEndian(csvHdr.AsSpan(28, 4), 100_000);
        using (var ms = new MemoryStream(csvHdr))
        {
            Assert.Throws<InvalidDataException>(() => CsvSvdSidecar.ReadFromStream(ms));
        }

        byte[] triHdr = new byte[64];
        "GLTRIA01"u8.CopyTo(triHdr);
        BinaryPrimitives.WriteUInt32LittleEndian(triHdr.AsSpan(8, 4), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(triHdr.AsSpan(12, 4), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(triHdr.AsSpan(16, 4), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(triHdr.AsSpan(20, 4), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(triHdr.AsSpan(24, 4), 128);
        BinaryPrimitives.WriteUInt32LittleEndian(triHdr.AsSpan(28, 4), 100_000_000);
        BinaryPrimitives.WriteUInt32LittleEndian(triHdr.AsSpan(32, 4), 50_000_000);
        using (var ms = new MemoryStream(triHdr))
        {
            Assert.Throws<InvalidDataException>(() => TriAttentionCalibrationResult.ReadSidecar(ms));
        }
    }

    [Fact]
    public void PtqAndFp8_RejectIntegerOverflowDimensions()
    {
        Assert.Throws<ArgumentException>(() => new CalibrationDataset(65_536, 65_536, []));
        float[] means = new float[16];
        Assert.Throws<ArgumentOutOfRangeException>(() => Fp8DynamicScaler.SmoothKeyChannelMeans([], -1, 16, means));
        Assert.Throws<ArgumentException>(() => Fp8DynamicScaler.SmoothKeyChannelMeans([], 65_536, 65_536, means));
    }
}
