// <copyright file="Q4NxCodec.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Quant.Kernels;

using System;
using System.Buffers.Binary;
using System.Runtime.CompilerServices;

/// <summary>
/// FastFlowLM v1.0.17 MIT <c>flm_dtype_t</c> weight format tags (<c>src/include/weight_desc.hpp</c>).
/// Bit flags: <c>IS_Q8_MASK = 0x1</c>, <c>HAS_ZP_MASK = 0x2</c>, <c>HAS_BIAS_MASK = 0x4</c>.
/// </summary>
public enum FlmDtype : byte
{
    Q4_0 = 0,
    Q8_0 = 1,
    Q4_1 = 2,
    Q8_1 = 3,
    Q4_0B = 4,
    Q8_0B = 5,
    Q4_1B = 6,
    Q8_1B = 7,
    Q4_K = 8,
    U8 = 9,
    I8 = 10,
    U16 = 11,
    I16 = 12,
    U32 = 13,
    I32 = 14,
    U64 = 15,
    I64 = 16,
    F32 = 17,
    BF16 = 18,
    Unknown = 19
}

/// <summary>
/// Pure C#, Native AOT-compatible codec for AMD FastFlowLM v1.0.17 MIT-licensed XDNA 2 (AIE2P) NPU
/// <c>Q4NX</c> weight block formats:
/// <list type="bullet">
///   <item><description><b>Q4NX Q4_K</b> (4736 B per 32x256 block, 4.625 bpw — <c>q4k_layout.hpp</c>): uint8 group scales/mins + column-major uint4 nibbles + bf16 super-block S/M (M stored negated).</description></item>
///   <item><description><b>Q4NX Q4_1</b> (5120 B per 32x256 block, 5.0 bpw — <c>q41_npu.py</c>): bf16 group scales/mins + column-major uint4 nibbles with BF16-first least-squares refinement.</description></item>
///   <item><description><b>Q4NX Q1_0</b> (1152 B per 32x256 block, 1.125 bpw — <c>q1_npu.py</c>, Bonsai-8B): fp16 128-col scales + 256 interleaved uint32 sign words + DDR pair-band reordering.</description></item>
///   <item><description>Direct GGUF <see cref="BlockQ4_K"/> -&gt; Q4NX Q4_K conversion with BF16/uint8 super-scale search refit.</description></item>
/// </list>
/// </summary>
public static class Q4NxCodec
{
    public const byte IsQ8Mask = 0x1;
    public const byte HasZpMask = 0x2;
    public const byte HasBiasMask = 0x4;

    /// <summary>Hardware tiling granularity along rows (Dout) for all QXNX formats.</summary>
    public const int RowBlockSize = 32;

    /// <summary>Hardware tiling granularity along columns (Din) for all QXNX formats.</summary>
    public const int ColBlockSize = 256;

    /// <summary>Elements per 32x256 QXNX tile chunk (8192).</summary>
    public const int ChunkElements = RowBlockSize * ColBlockSize;

    /// <summary>Elements per quantization group in Q4_0 / Q4_1 / Q4_K / Q8_* (32).</summary>
    public const int GroupSize = 32;

    /// <summary>Groups per 256-column row inside one QXNX tile (8).</summary>
    public const int GroupsPerRowBlock = ColBlockSize / GroupSize;

    /// <summary>Total groups per 32x256 chunk (256).</summary>
    public const int ChunkGroups = ChunkElements / GroupSize;

    /// <summary>Super-blocks per 32x256 chunk (32, one per row).</summary>
    public const int ChunkSuperBlocks = ChunkElements / ColBlockSize;

    /// <summary>Standard 512-byte slice alignment used by Q4_0/Q4_1/Q8_0/Q8_1.</summary>
    public const int SliceSizeBytes = 512;

    // -------------------------------------------------------------------------
    // Q4NX Q4_K block layout (4736 B per 32x256 tile — q4k_layout.hpp)
    // -------------------------------------------------------------------------
    public const int Q4KScalesOffset = 0;
    public const int Q4KScalesBytes = GroupsPerRowBlock * RowBlockSize;          // 256
    public const int Q4KMinsOffset = Q4KScalesOffset + Q4KScalesBytes;           // 256
    public const int Q4KMinsBytes = GroupsPerRowBlock * RowBlockSize;            // 256
    public const int Q4KQsOffset = Q4KMinsOffset + Q4KMinsBytes;                 // 512
    public const int Q4KQsBytes = RowBlockSize * ColBlockSize / 2;               // 4096
    public const int Q4KSOffset = Q4KQsOffset + Q4KQsBytes;                      // 4608
    public const int Q4KSBytes = RowBlockSize * sizeof(ushort);                  // 64
    public const int Q4KMOffset = Q4KSOffset + Q4KSBytes;                        // 4672
    public const int Q4KMBytes = RowBlockSize * sizeof(ushort);                  // 64
    public const int Q4KBlockBytes = Q4KMOffset + Q4KMBytes;                     // 4736

    // -------------------------------------------------------------------------
    // Q4NX Q4_1 block layout (5120 B per 32x256 tile — q41_npu.py)
    // -------------------------------------------------------------------------
    public const int Q41ScalesOffset = 0;
    public const int Q41ScalesBytes = GroupsPerRowBlock * RowBlockSize * sizeof(ushort); // 512
    public const int Q41MinsOffset = Q41ScalesOffset + Q41ScalesBytes;                   // 512
    public const int Q41MinsBytes = GroupsPerRowBlock * RowBlockSize * sizeof(ushort);   // 512
    public const int Q41QsOffset = Q41MinsOffset + Q41MinsBytes;                         // 1024
    public const int Q41QsBytes = RowBlockSize * ColBlockSize / 2;                       // 4096
    public const int Q41BlockBytes = Q41QsOffset + Q41QsBytes;                           // 5120

    // -------------------------------------------------------------------------
    // Q4NX Q1_0 block layout (1152 B per 32x256 tile — q1_npu.py, Bonsai-8B)
    // -------------------------------------------------------------------------
    public const int Q10GroupSize = 128;
    public const int Q10GroupsPerRowBlock = ColBlockSize / Q10GroupSize;         // 2
    public const int Q10ScalesOffset = 0;
    public const int Q10ScalesBytes = Q10GroupsPerRowBlock * RowBlockSize * sizeof(ushort); // 128
    public const int Q10WordsOffset = Q10ScalesOffset + Q10ScalesBytes;          // 128
    public const int Q10WordCount = 256;
    public const int Q10WordsBytes = Q10WordCount * sizeof(uint);                // 1024
    public const int Q10BlockBytes = Q10WordsOffset + Q10WordsBytes;             // 1152

    /// <summary>Returns true if <paramref name="dtype"/> is one of the quantized <c>flm_q*</c> types.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsQuantized(FlmDtype dtype) => dtype < FlmDtype.U8;

    /// <summary>
    /// Computes the exact on-device byte footprint for <paramref name="elementCount"/> quantized weights,
    /// matching FastFlowLM <c>get_quantization_byte_size</c> (<c>weight_desc.hpp</c>) bit-for-bit.
    /// </summary>
    public static long GetQuantizationByteSize(long elementCount, FlmDtype dtype)
    {
        if (!IsQuantized(dtype))
            throw new ArgumentException($"Dtype '{dtype}' is not a quantized FLM format.", nameof(dtype));
        if (elementCount < 0 || (elementCount % ChunkElements) != 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), $"Element count ({elementCount}) must be a non-negative multiple of {ChunkElements} (32x256).");

        long chunks = elementCount / ChunkElements;
        if (dtype == FlmDtype.Q4_K)
            return checked(chunks * Q4KBlockBytes);

        byte raw = (byte)dtype;
        long slices = (raw & IsQ8Mask) != 0
            ? (ChunkElements + ChunkGroups * sizeof(ushort)) / SliceSizeBytes       // 17 slices (8704 B)
            : ((ChunkElements / 2) + ChunkGroups * sizeof(ushort)) / SliceSizeBytes; // 9 slices (4608 B)

        if ((raw & HasZpMask) != 0)
            slices += 1;
        if ((raw & HasBiasMask) != 0)
            slices += 1;

        return checked(chunks * slices * SliceSizeBytes);
    }

    // =========================================================================
    // Exact IEEE-754 BFloat16 Round-to-Nearest-Even Helpers
    // =========================================================================

    /// <summary>
    /// Converts a single-precision float to IEEE-754 BFloat16 bits using round-to-nearest-even (RNE).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort FloatToBFloat16(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u)
            return 0x7FC0; // Quiet NaN

        uint roundingBias = 0x7FFFu + ((bits >> 16) & 1u);
        return (ushort)((bits + roundingBias) >> 16);
    }

    /// <summary>
    /// Widens IEEE-754 BFloat16 bits back to single-precision float (exact zero-extension).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float BFloat16ToFloat(ushort bf16Bits) =>
        BitConverter.UInt32BitsToSingle((uint)bf16Bits << 16);

    /// <summary>
    /// Rounds a single-precision float to the nearest representable BFloat16 value (returned as float).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float RoundToBFloat16(float value) =>
        BFloat16ToFloat(FloatToBFloat16(value));

    // =========================================================================
    // 1. Q4NX Q4_K (4736 B per 32x256 block, 4.625 bpw)
    // =========================================================================

    /// <summary>
    /// Scalar reference decode of one 4736-byte Q4NX Q4_K 32x256 block into a row-major float destination,
    /// matching <c>dequant_q4k_block_ref</c> (<c>q4k_layout.hpp</c>) bit-for-bit.
    /// </summary>
    public static void DequantizeBlockQ4K(
        ReadOnlySpan<byte> block,
        Span<float> dst,
        int dstStride,
        bool roundOutputToBf16 = false)
    {
        if (block.Length < Q4KBlockBytes)
            throw new ArgumentException($"Q4NX Q4_K block must be at least {Q4KBlockBytes} bytes.", nameof(block));
        ValidateMatrixStride(dst.Length, RowBlockSize, ColBlockSize, dstStride, nameof(dst));

        ReadOnlySpan<byte> scales = block.Slice(Q4KScalesOffset, Q4KScalesBytes);
        ReadOnlySpan<byte> mins = block.Slice(Q4KMinsOffset, Q4KMinsBytes);
        ReadOnlySpan<byte> qs = block.Slice(Q4KQsOffset, Q4KQsBytes);
        ReadOnlySpan<byte> sBytes = block.Slice(Q4KSOffset, Q4KSBytes);
        ReadOnlySpan<byte> mBytes = block.Slice(Q4KMOffset, Q4KMBytes);

        for (int r = 0; r < RowBlockSize; r++)
        {
            float sSuper = BFloat16ToFloat(BinaryPrimitives.ReadUInt16LittleEndian(sBytes.Slice(r * 2, 2)));
            float mSuper = BFloat16ToFloat(BinaryPrimitives.ReadUInt16LittleEndian(mBytes.Slice(r * 2, 2)));
            int rowBase = r * dstStride;
            int nibbleRowByte = r >> 1;
            bool isHighNibble = (r & 1) != 0;

            for (int c = 0; c < ColBlockSize; c++)
            {
                int g = c >> 5; // c / 32
                byte packed = qs[c * (RowBlockSize / 2) + nibbleRowByte];
                int q = isHighNibble ? (packed >> 4) : (packed & 0x0F);

                int gmIdx = g * RowBlockSize + r;
                float w = (sSuper * scales[gmIdx] * q) + (mSuper * mins[gmIdx]);
                dst[rowBase + c] = roundOutputToBf16 ? RoundToBFloat16(w) : w;
            }
        }
    }

    /// <summary>
    /// Quantizes and packs one 32x256 row-major float tile into a 4736-byte Q4NX Q4_K block
    /// with BF16/uint8 super-scale search refit.
    /// </summary>
    public static void QuantizeAndPackBlockQ4K(
        ReadOnlySpan<float> src,
        int srcStride,
        Span<byte> dstBlock)
    {
        ValidateMatrixStride(src.Length, RowBlockSize, ColBlockSize, srcStride, nameof(src));
        if (dstBlock.Length < Q4KBlockBytes)
            throw new ArgumentException($"Destination block must be at least {Q4KBlockBytes} bytes.", nameof(dstBlock));

        Span<byte> block = dstBlock[..Q4KBlockBytes];
        block.Clear();

        Span<byte> scales = block.Slice(Q4KScalesOffset, Q4KScalesBytes);
        Span<byte> mins = block.Slice(Q4KMinsOffset, Q4KMinsBytes);
        Span<byte> qs = block.Slice(Q4KQsOffset, Q4KQsBytes);
        Span<byte> sBytes = block.Slice(Q4KSOffset, Q4KSBytes);
        Span<byte> mBytes = block.Slice(Q4KMOffset, Q4KMBytes);

        Span<float> targetScales = stackalloc float[GroupsPerRowBlock];
        Span<float> targetMins = stackalloc float[GroupsPerRowBlock];
        Span<byte> rowScales = stackalloc byte[GroupsPerRowBlock];
        Span<byte> rowMins = stackalloc byte[GroupsPerRowBlock];

        for (int r = 0; r < RowBlockSize; r++)
        {
            int rowBase = r * srcStride;
            for (int g = 0; g < GroupsPerRowBlock; g++)
            {
                int colBase = rowBase + g * GroupSize;
                float lo = float.PositiveInfinity;
                float hi = float.NegativeInfinity;
                for (int i = 0; i < GroupSize; i++)
                {
                    float v = src[colBase + i];
                    if (!float.IsFinite(v)) continue;
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }

                if (float.IsPositiveInfinity(lo) || float.IsNegativeInfinity(hi))
                {
                    lo = 0f;
                    hi = 0f;
                }

                // Ensure non-negative min-magnitude (-lo >= 0) so all 8 groups share negated M[r] <= 0
                if (lo > 0f) lo = 0f;
                targetScales[g] = (hi - lo) / 15.0f;
                targetMins[g] = -lo;
            }

            FitSuperBlockBf16U8(targetScales, out ushort sBf16, rowScales);
            FitSuperBlockBf16U8(targetMins, out ushort mMagBf16, rowMins);

            // M is stored negated in Q4NX Q4_K (w = S * scale * q + M * min)
            ushort mNegBf16 = mMagBf16 == 0 ? (ushort)0 : (ushort)(mMagBf16 | 0x8000u);
            BinaryPrimitives.WriteUInt16LittleEndian(sBytes.Slice(r * 2, 2), sBf16);
            BinaryPrimitives.WriteUInt16LittleEndian(mBytes.Slice(r * 2, 2), mNegBf16);

            float sSuper = BFloat16ToFloat(sBf16);
            float mSuper = BFloat16ToFloat(mNegBf16);
            int nibbleRowByte = r >> 1;
            bool isHighNibble = (r & 1) != 0;

            for (int g = 0; g < GroupsPerRowBlock; g++)
            {
                scales[g * RowBlockSize + r] = rowScales[g];
                mins[g * RowBlockSize + r] = rowMins[g];

                float dEff = sSuper * rowScales[g];
                float mEff = mSuper * rowMins[g]; // <= 0
                float invD = dEff > 0f ? 1.0f / dEff : 0f;

                int cStart = g * GroupSize;
                for (int i = 0; i < GroupSize; i++)
                {
                    int c = cStart + i;
                    float raw = src[rowBase + c];
                    if (!float.IsFinite(raw)) raw = 0f;
                    int q = invD > 0f ? (int)Math.Clamp(MathF.Round((raw - mEff) * invD), 0f, 15f) : 0;
                    int qIdx = c * (RowBlockSize / 2) + nibbleRowByte;
                    if (isHighNibble)
                        qs[qIdx] = (byte)((qs[qIdx] & 0x0F) | ((q & 0x0F) << 4));
                    else
                        qs[qIdx] = (byte)((qs[qIdx] & 0xF0) | (q & 0x0F));
                }
            }
        }
    }

    /// <summary>
    /// Converts 32 GGUF <see cref="BlockQ4_K"/> super-blocks (one 256-column super-block per row in a 32-row band)
    /// directly into a single 4736-byte Q4NX Q4_K block without re-quantizing nibbles, applying BF16/uint8
    /// super-scale refit search (<c>quant.md</c>) to preserve accuracy.
    /// </summary>
    public static unsafe void ConvertGgufQ4KRowsToQ4NxBlock(
        ReadOnlySpan<BlockQ4_K> ggufRowBlocks,
        Span<byte> dstBlock)
    {
        if (ggufRowBlocks.Length < RowBlockSize)
            throw new ArgumentException($"Expected at least {RowBlockSize} GGUF Q4_K row super-blocks.", nameof(ggufRowBlocks));
        if (dstBlock.Length < Q4KBlockBytes)
            throw new ArgumentException($"Destination block must be at least {Q4KBlockBytes} bytes.", nameof(dstBlock));

        Span<byte> block = dstBlock[..Q4KBlockBytes];
        block.Clear();

        Span<byte> scales = block.Slice(Q4KScalesOffset, Q4KScalesBytes);
        Span<byte> mins = block.Slice(Q4KMinsOffset, Q4KMinsBytes);
        Span<byte> qs = block.Slice(Q4KQsOffset, Q4KQsBytes);
        Span<byte> sBytes = block.Slice(Q4KSOffset, Q4KSBytes);
        Span<byte> mBytes = block.Slice(Q4KMOffset, Q4KMBytes);

        Span<float> targetScales = stackalloc float[GroupsPerRowBlock];
        Span<float> targetMins = stackalloc float[GroupsPerRowBlock];
        Span<byte> rowScales = stackalloc byte[GroupsPerRowBlock];
        Span<byte> rowMins = stackalloc byte[GroupsPerRowBlock];

        fixed (BlockQ4_K* pRows = ggufRowBlocks)
        {
            for (int r = 0; r < RowBlockSize; r++)
            {
                BlockQ4_K* sb = pRows + r;
                float d = (float)sb->D;
                float dmin = (float)sb->DMin;

                for (int g = 0; g < GroupsPerRowBlock; g++)
                {
                    GetGgufScaleMinK4(g, sb->Scales, out byte sc6, out byte m6);
                    targetScales[g] = d * sc6;
                    targetMins[g] = dmin * m6;
                }

                FitSuperBlockBf16U8(targetScales, out ushort sBf16, rowScales);
                FitSuperBlockBf16U8(targetMins, out ushort mMagBf16, rowMins);

                ushort mNegBf16 = mMagBf16 == 0 ? (ushort)0 : (ushort)(mMagBf16 | 0x8000u);
                BinaryPrimitives.WriteUInt16LittleEndian(sBytes.Slice(r * 2, 2), sBf16);
                BinaryPrimitives.WriteUInt16LittleEndian(mBytes.Slice(r * 2, 2), mNegBf16);

                for (int g = 0; g < GroupsPerRowBlock; g++)
                {
                    scales[g * RowBlockSize + r] = rowScales[g];
                    mins[g * RowBlockSize + r] = rowMins[g];
                }

                // Transpose GGUF 64-col nibble pairs into Q4NX column-major (row 2b low, row 2b+1 high)
                int nibbleRowByte = r >> 1;
                bool isHighNibble = (r & 1) != 0;
                for (int pair = 0; pair < 4; pair++)
                {
                    int cBase = pair * 64;
                    byte* qPair = sb->Quants + pair * 32;
                    for (int l = 0; l < 32; l++)
                    {
                        byte packed = qPair[l];
                        int qLo = packed & 0x0F;
                        int qHi = (packed >> 4) & 0x0F;

                        int idx0 = (cBase + l) * (RowBlockSize / 2) + nibbleRowByte;
                        int idx1 = (cBase + 32 + l) * (RowBlockSize / 2) + nibbleRowByte;

                        if (isHighNibble)
                        {
                            qs[idx0] = (byte)((qs[idx0] & 0x0F) | (qLo << 4));
                            qs[idx1] = (byte)((qs[idx1] & 0x0F) | (qHi << 4));
                        }
                        else
                        {
                            qs[idx0] = (byte)((qs[idx0] & 0xF0) | qLo);
                            qs[idx1] = (byte)((qs[idx1] & 0xF0) | qHi);
                        }
                    }
                }
            }
        }
    }

    /// <summary>
    /// Quantizes and packs a full <c>(rows, cols)</c> row-major float tensor into Q4NX Q4_K file order
    /// (row-block major: block <c>(rb, cb)</c> at <c>(rb * (cols / 256) + cb) * 4736</c>).
    /// </summary>
    public static void QuantizeAndPackTensorQ4K(
        ReadOnlySpan<float> src,
        int rows,
        int cols,
        Span<byte> dst)
    {
        ValidateTensorShape(rows, cols, src.Length, Q4KBlockBytes, dst.Length);
        int rowBlocks = rows / RowBlockSize;
        int colBlocks = cols / ColBlockSize;

        for (int rb = 0; rb < rowBlocks; rb++)
        {
            for (int cb = 0; cb < colBlocks; cb++)
            {
                int srcOffset = rb * RowBlockSize * cols + cb * ColBlockSize;
                int dstOffset = (rb * colBlocks + cb) * Q4KBlockBytes;
                QuantizeAndPackBlockQ4K(src[srcOffset..], cols, dst.Slice(dstOffset, Q4KBlockBytes));
            }
        }
    }

    /// <summary>
    /// Decodes a full Q4NX Q4_K tensor in file order into a row-major float destination <c>(rows, cols)</c>.
    /// </summary>
    public static void DequantizeTensorQ4K(
        ReadOnlySpan<byte> src,
        int rows,
        int cols,
        Span<float> dst,
        bool roundOutputToBf16 = false)
    {
        ValidateTensorShape(rows, cols, dst.Length, Q4KBlockBytes, src.Length);
        int rowBlocks = rows / RowBlockSize;
        int colBlocks = cols / ColBlockSize;

        for (int rb = 0; rb < rowBlocks; rb++)
        {
            for (int cb = 0; cb < colBlocks; cb++)
            {
                int srcOffset = (rb * colBlocks + cb) * Q4KBlockBytes;
                int dstOffset = rb * RowBlockSize * cols + cb * ColBlockSize;
                DequantizeBlockQ4K(src.Slice(srcOffset, Q4KBlockBytes), dst[dstOffset..], cols, roundOutputToBf16);
            }
        }
    }

    // =========================================================================
    // 2. Q4NX Q4_1 (5120 B per 32x256 block, 5.0 bpw — q41_npu.py)
    // =========================================================================

    /// <summary>
    /// Quantizes and packs one 32x256 row-major float tile into a 5120-byte Q4NX Q4_1 block
    /// using FastFlowLM's BF16-first least-squares refinement (<c>q41_npu.py</c>).
    /// </summary>
    public static void QuantizeAndPackBlockQ41(
        ReadOnlySpan<float> src,
        int srcStride,
        Span<byte> dstBlock,
        int refineIterations = 3)
    {
        ValidateMatrixStride(src.Length, RowBlockSize, ColBlockSize, srcStride, nameof(src));
        if (dstBlock.Length < Q41BlockBytes)
            throw new ArgumentException($"Destination block must be at least {Q41BlockBytes} bytes.", nameof(dstBlock));
        if (refineIterations < 0)
            throw new ArgumentOutOfRangeException(nameof(refineIterations));

        Span<byte> block = dstBlock[..Q41BlockBytes];
        block.Clear();

        Span<byte> scales = block.Slice(Q41ScalesOffset, Q41ScalesBytes);
        Span<byte> mins = block.Slice(Q41MinsOffset, Q41MinsBytes);
        Span<byte> qs = block.Slice(Q41QsOffset, Q41QsBytes);

        Span<float> x = stackalloc float[GroupSize];
        Span<int> qBest = stackalloc int[GroupSize];
        Span<int> qCand = stackalloc int[GroupSize];

        for (int r = 0; r < RowBlockSize; r++)
        {
            int rowBase = r * srcStride;
            int nibbleRowByte = r >> 1;
            bool isHighNibble = (r & 1) != 0;

            for (int g = 0; g < GroupsPerRowBlock; g++)
            {
                int colStart = g * GroupSize;
                float lo = float.PositiveInfinity;
                float hi = float.NegativeInfinity;
                for (int i = 0; i < GroupSize; i++)
                {
                    float v = src[rowBase + colStart + i];
                    if (!float.IsFinite(v)) v = 0f;
                    x[i] = v;
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }

                ushort dBf16 = FloatToBFloat16((hi - lo) / 15.0f);
                ushort mBf16 = FloatToBFloat16(lo);
                float d = BFloat16ToFloat(dBf16);
                float m = BFloat16ToFloat(mBf16);

                float bestErr = ComputeQ41CodesAndError(x, d, m, qBest);

                for (int iter = 0; iter < refineIterations; iter++)
                {
                    float qMean = 0f;
                    float xMean = 0f;
                    for (int i = 0; i < GroupSize; i++)
                    {
                        qMean += qBest[i];
                        xMean += x[i];
                    }
                    qMean /= GroupSize;
                    xMean /= GroupSize;

                    float var = 0f;
                    float cov = 0f;
                    for (int i = 0; i < GroupSize; i++)
                    {
                        float dq = qBest[i] - qMean;
                        var += dq * dq;
                        cov += dq * (x[i] - xMean);
                    }

                    if (var <= 1e-30f)
                        break;

                    float dNextRaw = cov / var;
                    if (dNextRaw < 0f)
                        break;

                    ushort dCandBf16 = FloatToBFloat16(dNextRaw);
                    float dCand = BFloat16ToFloat(dCandBf16);
                    ushort mCandBf16 = FloatToBFloat16(xMean - dCand * qMean);
                    float mCand = BFloat16ToFloat(mCandBf16);

                    float candErr = ComputeQ41CodesAndError(x, dCand, mCand, qCand);
                    if (candErr < bestErr)
                    {
                        bestErr = candErr;
                        dBf16 = dCandBf16;
                        mBf16 = mCandBf16;
                        qCand.CopyTo(qBest);
                    }
                    else
                    {
                        break;
                    }
                }

                int metaOffset = (g * RowBlockSize + r) * sizeof(ushort);
                BinaryPrimitives.WriteUInt16LittleEndian(scales.Slice(metaOffset, 2), dBf16);
                BinaryPrimitives.WriteUInt16LittleEndian(mins.Slice(metaOffset, 2), mBf16);

                for (int i = 0; i < GroupSize; i++)
                {
                    int c = colStart + i;
                    int qIdx = c * (RowBlockSize / 2) + nibbleRowByte;
                    int q = qBest[i] & 0x0F;
                    if (isHighNibble)
                        qs[qIdx] = (byte)((qs[qIdx] & 0x0F) | (q << 4));
                    else
                        qs[qIdx] = (byte)((qs[qIdx] & 0xF0) | q);
                }
            }
        }
    }

    /// <summary>
    /// Scalar decode of one 5120-byte Q4NX Q4_1 32x256 block into a row-major float destination.
    /// </summary>
    public static void DequantizeBlockQ41(
        ReadOnlySpan<byte> block,
        Span<float> dst,
        int dstStride,
        bool roundOutputToBf16 = false)
    {
        if (block.Length < Q41BlockBytes)
            throw new ArgumentException($"Q4NX Q4_1 block must be at least {Q41BlockBytes} bytes.", nameof(block));
        ValidateMatrixStride(dst.Length, RowBlockSize, ColBlockSize, dstStride, nameof(dst));

        ReadOnlySpan<byte> scales = block.Slice(Q41ScalesOffset, Q41ScalesBytes);
        ReadOnlySpan<byte> mins = block.Slice(Q41MinsOffset, Q41MinsBytes);
        ReadOnlySpan<byte> qs = block.Slice(Q41QsOffset, Q41QsBytes);

        for (int r = 0; r < RowBlockSize; r++)
        {
            int rowBase = r * dstStride;
            int nibbleRowByte = r >> 1;
            bool isHighNibble = (r & 1) != 0;

            for (int g = 0; g < GroupsPerRowBlock; g++)
            {
                int metaOffset = (g * RowBlockSize + r) * sizeof(ushort);
                float d = BFloat16ToFloat(BinaryPrimitives.ReadUInt16LittleEndian(scales.Slice(metaOffset, 2)));
                float m = BFloat16ToFloat(BinaryPrimitives.ReadUInt16LittleEndian(mins.Slice(metaOffset, 2)));

                int cStart = g * GroupSize;
                for (int i = 0; i < GroupSize; i++)
                {
                    int c = cStart + i;
                    byte packed = qs[c * (RowBlockSize / 2) + nibbleRowByte];
                    int q = isHighNibble ? (packed >> 4) : (packed & 0x0F);
                    float w = d * q + m;
                    dst[rowBase + c] = roundOutputToBf16 ? RoundToBFloat16(w) : w;
                }
            }
        }
    }

    // =========================================================================
    // 3. Q4NX Q1_0 (1152 B per 32x256 block, 1.125 bpw — Bonsai-8B q1_npu.py)
    // =========================================================================

    /// <summary>
    /// Quantizes and packs one 32x256 row-major float tile into a 1152-byte Q4NX Q1_0 block
    /// matching <c>FLM_Q4NX_Converter/q4nx/q1_npu.py</c>:
    /// <list type="bullet">
    ///   <item><description>Bytes 0..127: FP16 scales <c>[g][r]</c> (<c>g in {0,1}</c>, <c>r in [0..31]</c>).</description></item>
    ///   <item><description>Bytes 128..1151: 256 little-endian <c>uint32</c> words where word <c>p*8 + g*4 + q</c>, bit <c>4*i + j</c> encodes the sign of row <c>8*q + i</c>, col <c>128*g + 4*p + j</c> (<c>1 = +d</c>, <c>0 = -d</c>).</description></item>
    /// </list>
    /// When <paramref name="enforceBf16CompatibleScales"/> is true, FP16 scales clear their low 3 mantissa bits
    /// (matching FastFlowLM's <c>check_bf16_scales</c> prefill kernel constraint).
    /// </summary>
    public static void QuantizeAndPackBlockQ1_0(
        ReadOnlySpan<float> src,
        int srcStride,
        Span<byte> dstBlock,
        bool enforceBf16CompatibleScales = true)
    {
        ValidateMatrixStride(src.Length, RowBlockSize, ColBlockSize, srcStride, nameof(src));
        if (dstBlock.Length < Q10BlockBytes)
            throw new ArgumentException($"Destination block must be at least {Q10BlockBytes} bytes.", nameof(dstBlock));

        Span<byte> block = dstBlock[..Q10BlockBytes];
        block.Clear();

        Span<byte> scaleBytes = block.Slice(Q10ScalesOffset, Q10ScalesBytes);
        Span<byte> wordBytes = block.Slice(Q10WordsOffset, Q10WordsBytes);

        // 1. Compute positive mean-abs scale per (group g in 0..1, row r in 0..31)
        for (int g = 0; g < Q10GroupsPerRowBlock; g++)
        {
            int colStart = g * Q10GroupSize;
            for (int r = 0; r < RowBlockSize; r++)
            {
                int rowBase = r * srcStride + colStart;
                float sumAbs = 0f;
                for (int i = 0; i < Q10GroupSize; i++)
                {
                    float v = src[rowBase + i];
                    if (float.IsFinite(v))
                        sumAbs += MathF.Abs(v);
                }

                float scale = sumAbs / Q10GroupSize;
                // Keep scale strictly normal FP16 (>= 2^-14) so AIE2P kernel never hits exponent 0
                const float MinNormalFp16 = 6.103515625e-5f; // 2^-14
                scale = Math.Clamp(scale, MinNormalFp16, (float)Half.MaxValue);

                ushort fp16Bits = BitConverter.HalfToUInt16Bits((Half)scale);
                if (enforceBf16CompatibleScales)
                {
                    // Round to nearest multiple of 8 in FP16 mantissa (clears low 3 bits)
                    uint rounded = ((uint)fp16Bits + 4u) & ~7u;
                    if (((rounded >> 10) & 0x1Fu) >= 31u)
                        rounded = 0x7BF8u; // Max finite BF16-aligned FP16
                    fp16Bits = (ushort)rounded;
                }

                int sOffset = (g * RowBlockSize + r) * sizeof(ushort);
                BinaryPrimitives.WriteUInt16LittleEndian(scaleBytes.Slice(sOffset, 2), fp16Bits);
            }
        }

        // 2. Pack interleaved sign words: word[p * 8 + g * 4 + q], bit[4 * i + j]
        for (int p = 0; p < 32; p++)
        {
            for (int g = 0; g < Q10GroupsPerRowBlock; g++)
            {
                int colBase = g * Q10GroupSize + p * 4;
                for (int q = 0; q < 4; q++)
                {
                    uint word = 0u;
                    int rowGroupBase = q * 8;
                    for (int i = 0; i < 8; i++)
                    {
                        int rowOffset = (rowGroupBase + i) * srcStride + colBase;
                        for (int j = 0; j < 4; j++)
                        {
                            float v = src[rowOffset + j];
                            if (float.IsFinite(v) && v >= 0f)
                                word |= 1u << (4 * i + j);
                        }
                    }

                    int wordIndex = p * 8 + g * 4 + q;
                    BinaryPrimitives.WriteUInt32LittleEndian(wordBytes.Slice(wordIndex * sizeof(uint), sizeof(uint)), word);
                }
            }
        }
    }

    /// <summary>
    /// Decodes one 1152-byte Q4NX Q1_0 32x256 block into a row-major float destination.
    /// </summary>
    public static void DequantizeBlockQ1_0(
        ReadOnlySpan<byte> block,
        Span<float> dst,
        int dstStride)
    {
        if (block.Length < Q10BlockBytes)
            throw new ArgumentException($"Q4NX Q1_0 block must be at least {Q10BlockBytes} bytes.", nameof(block));
        ValidateMatrixStride(dst.Length, RowBlockSize, ColBlockSize, dstStride, nameof(dst));

        ReadOnlySpan<byte> scaleBytes = block.Slice(Q10ScalesOffset, Q10ScalesBytes);
        ReadOnlySpan<byte> wordBytes = block.Slice(Q10WordsOffset, Q10WordsBytes);

        Span<float> scales = stackalloc float[Q10GroupsPerRowBlock * RowBlockSize];
        for (int idx = 0; idx < scales.Length; idx++)
        {
            ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(scaleBytes.Slice(idx * 2, 2));
            scales[idx] = (float)BitConverter.UInt16BitsToHalf(bits);
        }

        for (int p = 0; p < 32; p++)
        {
            for (int g = 0; g < Q10GroupsPerRowBlock; g++)
            {
                int colBase = g * Q10GroupSize + p * 4;
                for (int q = 0; q < 4; q++)
                {
                    int wordIndex = p * 8 + g * 4 + q;
                    uint word = BinaryPrimitives.ReadUInt32LittleEndian(wordBytes.Slice(wordIndex * sizeof(uint), sizeof(uint)));
                    int rowGroupBase = q * 8;

                    for (int i = 0; i < 8; i++)
                    {
                        int r = rowGroupBase + i;
                        float d = scales[g * RowBlockSize + r];
                        int dstRow = r * dstStride + colBase;
                        for (int j = 0; j < 4; j++)
                        {
                            bool positive = ((word >> (4 * i + j)) & 1u) != 0;
                            dst[dstRow + j] = positive ? d : -d;
                        }
                    }
                }
            }
        }
    }

    /// <summary>
    /// Validates that every FP16 scale in a Q4NX Q1_0 block is a normal FP16 number (exponent 1..30),
    /// matching FastFlowLM <c>q1_npu.py:check_normal_scales</c>.
    /// </summary>
    public static bool ValidateQ10ScalesNormal(ReadOnlySpan<byte> block)
    {
        if (block.Length < Q10ScalesBytes)
            return false;

        for (int idx = 0; idx < Q10GroupsPerRowBlock * RowBlockSize; idx++)
        {
            ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(block.Slice(idx * 2, 2));
            int exponent = (bits >> 10) & 0x1F;
            if (exponent == 0 || exponent == 31)
                return false;
        }
        return true;
    }

    /// <summary>
    /// Validates that every FP16 scale in a Q4NX Q1_0 block is also exact in BF16 (low 3 FP16 mantissa bits are 0),
    /// matching FastFlowLM <c>q1_npu.py:check_bf16_scales</c>.
    /// </summary>
    public static bool ValidateQ10ScalesBf16Compatible(ReadOnlySpan<byte> block)
    {
        if (block.Length < Q10ScalesBytes)
            return false;

        for (int idx = 0; idx < Q10GroupsPerRowBlock * RowBlockSize; idx++)
        {
            ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(block.Slice(idx * 2, 2));
            if ((bits & 0x7) != 0)
                return false;
        }
        return true;
    }

    /// <summary>
    /// Reorders row-block-major blocks <c>[rowBlocks, colBlocks, blockBytes]</c> into FastFlowLM DDR pair order
    /// (<c>[rowBlocks / 2, colBlocks, 2, blockBytes]</c>), matching <c>q1_npu.py:pair_reorder</c>.
    /// </summary>
    public static void PairReorderToDdrOrder(
        ReadOnlySpan<byte> rowBlockMajorSrc,
        Span<byte> ddrOrderDst,
        int rowBlocks,
        int colBlocks,
        int blockBytes)
    {
        ValidatePairReorderArgs(rowBlockMajorSrc.Length, ddrOrderDst.Length, rowBlocks, colBlocks, blockBytes);
        int pairCount = rowBlocks / 2;
        for (int pair = 0; pair < pairCount; pair++)
        {
            int rb0 = pair * 2;
            int rb1 = rb0 + 1;
            for (int cb = 0; cb < colBlocks; cb++)
            {
                int src0 = (rb0 * colBlocks + cb) * blockBytes;
                int src1 = (rb1 * colBlocks + cb) * blockBytes;
                int dstBase = (pair * colBlocks + cb) * 2 * blockBytes;
                rowBlockMajorSrc.Slice(src0, blockBytes).CopyTo(ddrOrderDst.Slice(dstBase, blockBytes));
                rowBlockMajorSrc.Slice(src1, blockBytes).CopyTo(ddrOrderDst.Slice(dstBase + blockBytes, blockBytes));
            }
        }
    }

    /// <summary>
    /// Inverse of <see cref="PairReorderToDdrOrder"/>: converts FastFlowLM DDR pair order back to row-block-major order.
    /// </summary>
    public static void InversePairReorderFromDdrOrder(
        ReadOnlySpan<byte> ddrOrderSrc,
        Span<byte> rowBlockMajorDst,
        int rowBlocks,
        int colBlocks,
        int blockBytes)
    {
        ValidatePairReorderArgs(ddrOrderSrc.Length, rowBlockMajorDst.Length, rowBlocks, colBlocks, blockBytes);
        int pairCount = rowBlocks / 2;
        for (int pair = 0; pair < pairCount; pair++)
        {
            int rb0 = pair * 2;
            int rb1 = rb0 + 1;
            for (int cb = 0; cb < colBlocks; cb++)
            {
                int srcBase = (pair * colBlocks + cb) * 2 * blockBytes;
                int dst0 = (rb0 * colBlocks + cb) * blockBytes;
                int dst1 = (rb1 * colBlocks + cb) * blockBytes;
                ddrOrderSrc.Slice(srcBase, blockBytes).CopyTo(rowBlockMajorDst.Slice(dst0, blockBytes));
                ddrOrderSrc.Slice(srcBase + blockBytes, blockBytes).CopyTo(rowBlockMajorDst.Slice(dst1, blockBytes));
            }
        }
    }

    // =========================================================================
    // Internal Helpers
    // =========================================================================

    /// <summary>
    /// Refits 8 non-negative group target values <c>t[0..7]</c> into a BF16 super-scale <c>S</c>
    /// and 8 <c>uint8</c> sub-scales <c>u[0..7]</c> minimizing <c>sum((S * u[g] - t[g])^2)</c>,
    /// following FastFlowLM's <c>quant.md</c> uint8+BF16 search strategy.
    /// </summary>
    private static void FitSuperBlockBf16U8(
        ReadOnlySpan<float> targets,
        out ushort bestSuperBf16,
        Span<byte> bestSubScales)
    {
        float maxVal = 0f;
        for (int g = 0; g < GroupsPerRowBlock; g++)
        {
            if (targets[g] > maxVal)
                maxVal = targets[g];
        }

        if (maxVal <= 0f || !float.IsFinite(maxVal))
        {
            bestSuperBf16 = 0;
            bestSubScales.Clear();
            return;
        }

        float baseSuper = maxVal / 255.0f;
        ushort baseBf16 = FloatToBFloat16(baseSuper);

        bestSuperBf16 = baseBf16;
        float bestErr = EvaluateSuperCandidate(targets, baseBf16, bestSubScales);

        Span<byte> candSubs = stackalloc byte[GroupsPerRowBlock];

        // 1. Search fine BF16 ULP neighborhood around maxVal / 255
        for (int delta = -3; delta <= 6; delta++)
        {
            if (delta == 0) continue;
            int candInt = baseBf16 + delta;
            if (candInt <= 0 || candInt >= 0x7F80) continue;
            ushort candBf16 = (ushort)candInt;
            float err = EvaluateSuperCandidate(targets, candBf16, candSubs);
            if (err < bestErr)
            {
                bestErr = err;
                bestSuperBf16 = candBf16;
                candSubs.CopyTo(bestSubScales);
            }
        }

        // 2. Search divisor grid (254 down to 224) to exploit uint8 rounding alignment across all 8 groups
        for (int div = 254; div >= 224; div -= 2)
        {
            ushort candBf16 = FloatToBFloat16(maxVal / div);
            if (candBf16 == 0 || candBf16 >= 0x7F80) continue;
            float err = EvaluateSuperCandidate(targets, candBf16, candSubs);
            if (err < bestErr)
            {
                bestErr = err;
                bestSuperBf16 = candBf16;
                candSubs.CopyTo(bestSubScales);
            }
        }
    }

    private static float EvaluateSuperCandidate(
        ReadOnlySpan<float> targets,
        ushort superBf16,
        Span<byte> subOut)
    {
        float s = BFloat16ToFloat(superBf16);
        if (s <= 0f)
        {
            subOut.Clear();
            return float.PositiveInfinity;
        }

        float invS = 1.0f / s;
        float err = 0f;
        for (int g = 0; g < GroupsPerRowBlock; g++)
        {
            int u = (int)Math.Clamp(MathF.Round(targets[g] * invS), 0f, 255f);
            subOut[g] = (byte)u;
            float diff = (s * u) - targets[g];
            err += diff * diff;
        }
        return err;
    }

    private static float ComputeQ41CodesAndError(ReadOnlySpan<float> x, float d, float m, Span<int> qOut)
    {
        float invD = d > 0f ? 1.0f / d : 0f;
        float err = 0f;
        for (int i = 0; i < GroupSize; i++)
        {
            int q = invD > 0f ? (int)Math.Clamp(MathF.Floor((x[i] - m) * invD + 0.5f), 0f, 15f) : 0;
            qOut[i] = q;
            float diff = (q * d + m) - x[i];
            err += diff * diff;
        }
        return err;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void GetGgufScaleMinK4(int j, byte* q, out byte d, out byte m)
    {
        if (j < 4)
        {
            d = (byte)(q[j] & 63);
            m = (byte)(q[j + 4] & 63);
        }
        else
        {
            d = (byte)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
            m = (byte)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
    }

    private static void ValidateMatrixStride(int spanLength, int rows, int cols, int stride, string paramName)
    {
        if (stride < cols)
            throw new ArgumentOutOfRangeException(nameof(stride), $"Stride ({stride}) must be >= {cols}.");
        long required = (long)(rows - 1) * stride + cols;
        if (spanLength < required)
            throw new ArgumentException($"Span length ({spanLength}) is smaller than required {required} elements.", paramName);
    }

    private static void ValidateTensorShape(int rows, int cols, int floatLen, int blockBytes, int byteLen)
    {
        if (rows <= 0 || (rows % RowBlockSize) != 0)
            throw new ArgumentOutOfRangeException(nameof(rows), $"Rows ({rows}) must be a positive multiple of {RowBlockSize}.");
        if (cols <= 0 || (cols % ColBlockSize) != 0)
            throw new ArgumentOutOfRangeException(nameof(cols), $"Cols ({cols}) must be a positive multiple of {ColBlockSize}.");

        long elems = (long)rows * cols;
        if (floatLen < elems)
            throw new ArgumentException($"Float buffer length ({floatLen}) is smaller than {elems}.");

        long expectedBytes = (elems / ChunkElements) * blockBytes;
        if (byteLen < expectedBytes)
            throw new ArgumentException($"Byte buffer length ({byteLen}) is smaller than {expectedBytes}.");
    }

    private static void ValidatePairReorderArgs(int srcLen, int dstLen, int rowBlocks, int colBlocks, int blockBytes)
    {
        if (rowBlocks <= 0 || (rowBlocks & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(rowBlocks), "Row block count must be a positive even integer (multiple of 64 rows).");
        if (colBlocks <= 0)
            throw new ArgumentOutOfRangeException(nameof(colBlocks));
        if (blockBytes <= 0)
            throw new ArgumentOutOfRangeException(nameof(blockBytes));

        long totalBytes = (long)rowBlocks * colBlocks * blockBytes;
        if (srcLen < totalBytes || dstLen < totalBytes)
            throw new ArgumentException($"Buffers must hold at least {totalBytes} bytes.");
    }
}
