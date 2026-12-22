namespace Glacier.Quant.Tests;

using System;
using System.Buffers.Binary;
using Glacier.Quant.Kernels;
using Xunit;

public sealed class Q4NxCodecTests
{
    [Fact]
    public void FlmDtype_GetQuantizationByteSize_MatchesFastFlowLmWeightDescExactly()
    {
        const long oneChunk = 32 * 256; // 8192 elements

        Assert.True(Q4NxCodec.IsQuantized(FlmDtype.Q4_0));
        Assert.True(Q4NxCodec.IsQuantized(FlmDtype.Q4_K));
        Assert.False(Q4NxCodec.IsQuantized(FlmDtype.U8));
        Assert.False(Q4NxCodec.IsQuantized(FlmDtype.BF16));

        // Exact slice sizes from ROCm/FastFlowLM src/include/weight_desc.hpp
        Assert.Equal(4608, Q4NxCodec.GetQuantizationByteSize(oneChunk, FlmDtype.Q4_0));   // 9 slices
        Assert.Equal(5120, Q4NxCodec.GetQuantizationByteSize(oneChunk, FlmDtype.Q4_0B));  // 10 slices
        Assert.Equal(5120, Q4NxCodec.GetQuantizationByteSize(oneChunk, FlmDtype.Q4_1));   // 10 slices
        Assert.Equal(5632, Q4NxCodec.GetQuantizationByteSize(oneChunk, FlmDtype.Q4_1B));  // 11 slices
        Assert.Equal(8704, Q4NxCodec.GetQuantizationByteSize(oneChunk, FlmDtype.Q8_0));   // 17 slices
        Assert.Equal(9216, Q4NxCodec.GetQuantizationByteSize(oneChunk, FlmDtype.Q8_0B));  // 18 slices
        Assert.Equal(9216, Q4NxCodec.GetQuantizationByteSize(oneChunk, FlmDtype.Q8_1));   // 18 slices
        Assert.Equal(9728, Q4NxCodec.GetQuantizationByteSize(oneChunk, FlmDtype.Q8_1B));  // 19 slices
        Assert.Equal(4736, Q4NxCodec.GetQuantizationByteSize(oneChunk, FlmDtype.Q4_K));   // 9.25 slices (4.625 bpw)
        Assert.Equal(4736 * 4, Q4NxCodec.GetQuantizationByteSize(oneChunk * 4, FlmDtype.Q4_K));

        Assert.Equal(4736, Q4NxCodec.Q4KBlockBytes);
        Assert.Equal(5120, Q4NxCodec.Q41BlockBytes);
        Assert.Equal(1152, Q4NxCodec.Q10BlockBytes);

        Assert.Throws<ArgumentException>(() => Q4NxCodec.GetQuantizationByteSize(oneChunk, FlmDtype.BF16));
        Assert.Throws<ArgumentOutOfRangeException>(() => Q4NxCodec.GetQuantizationByteSize(100, FlmDtype.Q4_K));
    }

    [Fact]
    public void Q4Nx_Q4K_DequantizeBlock_MatchesFastFlowLmLayoutFormulaBitForBit()
    {
        // Construct a synthetic 4736-byte Q4NX Q4_K block manually using the exact offsets in q4k_layout.hpp
        var block = new byte[Q4NxCodec.Q4KBlockBytes];

        for (int r = 0; r < 32; r++)
        {
            ushort sBits = Q4NxCodec.FloatToBFloat16(0.01f * (r + 1));
            ushort mBits = Q4NxCodec.FloatToBFloat16(-0.02f * (r + 1));
            BinaryPrimitives.WriteUInt16LittleEndian(block.AsSpan(Q4NxCodec.Q4KSOffset + r * 2, 2), sBits);
            BinaryPrimitives.WriteUInt16LittleEndian(block.AsSpan(Q4NxCodec.Q4KMOffset + r * 2, 2), mBits);

            for (int g = 0; g < 8; g++)
            {
                block[Q4NxCodec.Q4KScalesOffset + g * 32 + r] = (byte)(1 + ((r * 3 + g * 7) % 250));
                block[Q4NxCodec.Q4KMinsOffset + g * 32 + r] = (byte)((r * 5 + g * 11) % 200);
            }
        }

        for (int c = 0; c < 256; c++)
        {
            for (int rb = 0; rb < 16; rb++)
            {
                int qLo = (c + rb * 2) & 0x0F;
                int qHi = (c + rb * 2 + 1) & 0x0F;
                block[Q4NxCodec.Q4KQsOffset + c * 16 + rb] = (byte)(qLo | (qHi << 4));
            }
        }

        var decoded = new float[32 * 256];
        Q4NxCodec.DequantizeBlockQ4K(block, decoded, dstStride: 256, roundOutputToBf16: true);

        // Verify every single element matches dequant_q4k_block_ref in q4k_layout.hpp to 0 ULP
        for (int r = 0; r < 32; r++)
        {
            float s = Q4NxCodec.BFloat16ToFloat(BinaryPrimitives.ReadUInt16LittleEndian(block.AsSpan(4608 + r * 2, 2)));
            float m = Q4NxCodec.BFloat16ToFloat(BinaryPrimitives.ReadUInt16LittleEndian(block.AsSpan(4672 + r * 2, 2)));
            for (int c = 0; c < 256; c++)
            {
                int g = c / 32;
                byte sc = block[g * 32 + r];
                byte mn = block[256 + g * 32 + r];
                byte qByte = block[512 + c * 16 + (r / 2)];
                int q = (r & 1) != 0 ? (qByte >> 4) : (qByte & 0x0F);
                float expected = Q4NxCodec.RoundToBFloat16(s * sc * q + m * mn);
                Assert.Equal(expected, decoded[r * 256 + c]);
            }
        }
    }

    [Fact]
    public void Q4Nx_Q4K_TensorRoundTrip_AndGgufBlockConversion_AchieveHighNumericalParity()
    {
        var rng = new Random(1017);
        const int rows = 64;
        const int cols = 512;
        var src = new float[rows * cols];
        for (int i = 0; i < src.Length; i++)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            src[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2) * 0.5);
        }

        // 1. Direct float -> Q4NX Q4_K -> float round-trip
        var packed = new byte[Q4NxCodec.GetQuantizationByteSize(src.Length, FlmDtype.Q4_K)];
        var decoded = new float[src.Length];
        Q4NxCodec.QuantizeAndPackTensorQ4K(src, rows, cols, packed);
        Q4NxCodec.DequantizeTensorQ4K(packed, rows, cols, decoded);

        double cosineDirect = ComputeCosineSimilarity(src, decoded);
        Assert.True(cosineDirect > 0.995, $"Expected Q4NX Q4_K direct cosine > 0.995, got {cosineDirect:F6}");

        // 2. GGUF BlockQ4_K -> Q4NX Q4_K direct conversion parity against GGUF dequant
        var ggufRowBlocks = new BlockQ4_K[32];
        var ggufReference = new float[32 * 256];
        for (int r = 0; r < 32; r++)
        {
            SimdQuantizer.QuantizeRowQ4_K(src.AsSpan(r * cols, 256), ggufRowBlocks.AsSpan(r, 1));
            SimdQuantizer.DequantizeRowQ4_K(ggufRowBlocks.AsSpan(r, 1), ggufReference.AsSpan(r * 256, 256));
        }

        var q4nxBlock = new byte[Q4NxCodec.Q4KBlockBytes];
        var q4nxDecoded = new float[32 * 256];
        Q4NxCodec.ConvertGgufQ4KRowsToQ4NxBlock(ggufRowBlocks, q4nxBlock);
        Q4NxCodec.DequantizeBlockQ4K(q4nxBlock, q4nxDecoded, dstStride: 256);

        double cosineGgufToQ4Nx = ComputeCosineSimilarity(ggufReference, q4nxDecoded);
        Assert.True(cosineGgufToQ4Nx > 0.9999, $"Expected GGUF Q4_K -> Q4NX Q4_K cosine > 0.9999, got {cosineGgufToQ4Nx:F6}");
    }

    [Fact]
    public void Q4Nx_Q41_LeastSquaresRefinement_ImprovesOrMatchesNaiveQuantization()
    {
        var rng = new Random(4242);
        var tile = new float[32 * 256];
        for (int i = 0; i < tile.Length; i++)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            tile[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
        }

        var blockNaive = new byte[Q4NxCodec.Q41BlockBytes];
        var blockRefined = new byte[Q4NxCodec.Q41BlockBytes];
        var decNaive = new float[tile.Length];
        var decRefined = new float[tile.Length];

        Q4NxCodec.QuantizeAndPackBlockQ41(tile, srcStride: 256, blockNaive, refineIterations: 0);
        Q4NxCodec.QuantizeAndPackBlockQ41(tile, srcStride: 256, blockRefined, refineIterations: 3);

        Q4NxCodec.DequantizeBlockQ41(blockNaive, decNaive, dstStride: 256);
        Q4NxCodec.DequantizeBlockQ41(blockRefined, decRefined, dstStride: 256);

        double rmseNaive = ComputeRmse(tile, decNaive);
        double rmseRefined = ComputeRmse(tile, decRefined);
        Assert.True(rmseRefined <= rmseNaive, $"Refined Q4_1 RMSE ({rmseRefined:F6}) should be <= naive ({rmseNaive:F6}).");
        Assert.True(ComputeCosineSimilarity(tile, decRefined) > 0.995);
    }

    [Fact]
    public void Q4Nx_Q1_0_Bonsai1BitLayout_ExactSignBitMapping_ScaleGuards_AndPairReorderRoundTrip()
    {
        var rng = new Random(8008);
        var tile = new float[32 * 256];
        for (int r = 0; r < 32; r++)
        {
            for (int c = 0; c < 256; c++)
            {
                float mag = 0.25f + (r % 5) * 0.1f + (c / 128) * 0.2f;
                bool pos = ((r * 13 + c * 7) & 3) != 0 || rng.NextDouble() > 0.5;
                tile[r * 256 + c] = pos ? mag : -mag;
            }
        }

        var block = new byte[Q4NxCodec.Q10BlockBytes];
        Q4NxCodec.QuantizeAndPackBlockQ1_0(tile, srcStride: 256, block, enforceBf16CompatibleScales: true);

        Assert.True(Q4NxCodec.ValidateQ10ScalesNormal(block));
        Assert.True(Q4NxCodec.ValidateQ10ScalesBf16Compatible(block));

        var decoded = new float[32 * 256];
        Q4NxCodec.DequantizeBlockQ1_0(block, decoded, dstStride: 256);

        // Every single sign bit must survive exact round-trip through the interleaved uint32 layout
        for (int i = 0; i < tile.Length; i++)
        {
            Assert.Equal(tile[i] >= 0f, decoded[i] >= 0f);
            Assert.True(MathF.Abs(decoded[i]) > 0f);
        }

        // Verify scale guard catches subnormal/zero and non-BF16 FP16 scales
        var badBlock = (byte[])block.Clone();
        BinaryPrimitives.WriteUInt16LittleEndian(badBlock.AsSpan(0, 2), 0x0001); // subnormal FP16
        Assert.False(Q4NxCodec.ValidateQ10ScalesNormal(badBlock));
        Assert.False(Q4NxCodec.ValidateQ10ScalesBf16Compatible(badBlock));

        // Verify DDR pair-reorder and inverse round-trip across [4 rowBlocks x 2 colBlocks]
        const int rowBlocks = 4;
        const int colBlocks = 2;
        const int blkBytes = Q4NxCodec.Q10BlockBytes;
        var rowMajor = new byte[rowBlocks * colBlocks * blkBytes];
        for (int b = 0; b < rowBlocks * colBlocks; b++)
            rowMajor[b * blkBytes] = (byte)(b + 1);

        var ddr = new byte[rowMajor.Length];
        var restored = new byte[rowMajor.Length];
        Q4NxCodec.PairReorderToDdrOrder(rowMajor, ddr, rowBlocks, colBlocks, blkBytes);

        // Expected DDR order for pair 0 (rb=0,1): (0,0), (1,0), (0,1), (1,1) => markers 1, 3, 2, 4
        Assert.Equal(1, ddr[0 * blkBytes]);
        Assert.Equal(3, ddr[1 * blkBytes]);
        Assert.Equal(2, ddr[2 * blkBytes]);
        Assert.Equal(4, ddr[3 * blkBytes]);

        Q4NxCodec.InversePairReorderFromDdrOrder(ddr, restored, rowBlocks, colBlocks, blkBytes);
        Assert.Equal(rowMajor, restored);
    }

    private static double ComputeCosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return dot / (Math.Sqrt(na) * Math.Sqrt(nb));
    }

    private static double ComputeRmse(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double sumSq = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double diff = a[i] - b[i];
            sumSq += diff * diff;
        }
        return Math.Sqrt(sumSq / a.Length);
    }
}
