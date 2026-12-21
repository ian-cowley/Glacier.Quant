namespace Glacier.Quant.Kernels;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;

/// <summary>
/// High-throughput SIMD-accelerated Hadamard-rotated Gaussian 2-bit (HTQ2, 2.25 BPW) and
/// 3-bit (HTQ3, 3.25 BPW) SOA GEMV and bit-packing kernels matching <c>Glacier.Engine/include/strix/htq2_format.h</c>.
/// Channel equilibration (<c>invS</c>) and orthonormal WHT64 rotation are applied once per token on <c>x</c>.
/// </summary>
public static unsafe class Htq2Htq3SimdKernels
{
    public const int BlockSize = 64;

    private static readonly float[] s_htq2Codebook = [-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f];
    private static readonly float[] s_htq3Codebook =
    [
        -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
         0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f
    ];
    private static readonly float[] s_htq3PositiveThresholds = [0.5005498f, 1.0499573f, 1.7479510f];

    /// <summary>Normalized 4-level Lloyd-Max centroids for N(0, 1) (immutable view).</summary>
    public static ReadOnlySpan<float> Htq2Codebook => s_htq2Codebook;

    /// <summary>Decision midpoint for unit-variance HTQ2 quantization.</summary>
    public const float Htq2Threshold = 0.9815988f;

    /// <summary>Normalized 8-level Lloyd-Max centroids for N(0, 1) (immutable view).</summary>
    public static ReadOnlySpan<float> Htq3Codebook => s_htq3Codebook;

    /// <summary>Positive-half decision midpoints for unit-variance HTQ3 quantization (immutable view).</summary>
    public static ReadOnlySpan<float> Htq3PositiveThresholds => s_htq3PositiveThresholds;

    public static int GetHtq2Q2Bytes(int rows, int cols)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        if ((cols & 63) != 0)
            throw new ArgumentException($"Cols ({cols}) must be a multiple of 64.", nameof(cols));
        return checked((int)((long)rows * (cols >> 2)));
    }

    public static int GetHtq3Q3Bytes(int rows, int cols)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        if ((cols & 63) != 0)
            throw new ArgumentException($"Cols ({cols}) must be a multiple of 64.", nameof(cols));
        return checked((int)((long)rows * (cols >> 6) * 24L));
    }

    public static int GetScaleCount(int rows, int cols)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        if ((cols & 63) != 0)
            throw new ArgumentException($"Cols ({cols}) must be a multiple of 64.", nameof(cols));
        return checked((int)((long)rows * (cols >> 6)));
    }

    /// <summary>
    /// Packs row-major 2-bit codes (<c>0..3</c>) and finite per-64-block FP16 scales into SOA layout (2.25 BPW).
    /// Four consecutive codes are packed LSB-first per byte matching <c>htq2_format.h</c>.
    /// All codes and scales are validated before writing outputs (strong exception safety).
    /// </summary>
    public static void PackHtq2SoaMatrix(
        ReadOnlySpan<byte> codes,
        ReadOnlySpan<Half> scales,
        int rows,
        int cols,
        Span<byte> q2Out,
        Span<Half> scOut)
    {
        ValidatePackArgs(
            codes, scales, rows, cols, q2Out, scOut,
            bytesPerBlock: 16L, maxCode: 3, formatName: "HTQ2", qParamName: nameof(q2Out),
            out int expectedScales, out int expectedCodes);

        int byteCount = expectedCodes >> 2;
        scales.Slice(0, expectedScales).CopyTo(scOut);

        for (int b = 0; b < byteCount; b++)
        {
            int cOff = b << 2;
            byte c0 = codes[cOff + 0];
            byte c1 = codes[cOff + 1];
            byte c2 = codes[cOff + 2];
            byte c3 = codes[cOff + 3];
            q2Out[b] = (byte)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
        }
    }

    /// <summary>
    /// Packs row-major 3-bit codes (<c>0..7</c>) and finite per-64-block FP16 scales into SOA layout (3.25 BPW).
    /// Eight consecutive codes are packed little-endian into 3 bytes (24 bits) matching <c>htq2_format.h</c>.
    /// All codes and scales are validated before writing outputs (strong exception safety).
    /// </summary>
    public static void PackHtq3SoaMatrix(
        ReadOnlySpan<byte> codes,
        ReadOnlySpan<Half> scales,
        int rows,
        int cols,
        Span<byte> q3Out,
        Span<Half> scOut)
    {
        ValidatePackArgs(
            codes, scales, rows, cols, q3Out, scOut,
            bytesPerBlock: 24L, maxCode: 7, formatName: "HTQ3", qParamName: nameof(q3Out),
            out int expectedScales, out int expectedCodes);

        int groups8 = expectedCodes >> 3;
        scales.Slice(0, expectedScales).CopyTo(scOut);

        for (int g = 0; g < groups8; g++)
        {
            int cOff = g << 3;
            byte c0 = codes[cOff + 0], c1 = codes[cOff + 1], c2 = codes[cOff + 2], c3 = codes[cOff + 3];
            byte c4 = codes[cOff + 4], c5 = codes[cOff + 5], c6 = codes[cOff + 6], c7 = codes[cOff + 7];

            uint packed24 =
                (uint)c0 |
                ((uint)c1 << 3) |
                ((uint)c2 << 6) |
                ((uint)c3 << 9) |
                ((uint)c4 << 12) |
                ((uint)c5 << 15) |
                ((uint)c6 << 18) |
                ((uint)c7 << 21);

            int dst = g * 3;
            q3Out[dst + 0] = (byte)(packed24 & 0xFFu);
            q3Out[dst + 1] = (byte)((packed24 >> 8) & 0xFFu);
            q3Out[dst + 2] = (byte)((packed24 >> 16) & 0xFFu);
        }
    }

    private static void ValidatePackArgs(
        ReadOnlySpan<byte> codes,
        ReadOnlySpan<Half> scales,
        int rows,
        int cols,
        Span<byte> qOut,
        Span<Half> scOut,
        long bytesPerBlock,
        byte maxCode,
        string formatName,
        string qParamName,
        out int expectedScales,
        out int expectedCodes)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        if ((cols & 63) != 0)
            throw new ArgumentException($"Cols ({cols}) must be a multiple of 64.", nameof(cols));

        long expectedCodesL = checked((long)rows * cols);
        long expectedScalesL = checked((long)rows * (cols >> 6));
        long expectedQL = checked(expectedScalesL * bytesPerBlock);
        if (codes.Length < expectedCodesL) throw new ArgumentException("Codes span too small.", nameof(codes));
        if (scales.Length < expectedScalesL) throw new ArgumentException("Scales span too small.", nameof(scales));
        if (qOut.Length < expectedQL) throw new ArgumentException($"{formatName} output span too small.", qParamName);
        if (scOut.Length < expectedScalesL) throw new ArgumentException("Scale output span too small.", nameof(scOut));

        expectedCodes = checked((int)expectedCodesL);
        expectedScales = checked((int)expectedScalesL);
        int expectedQ = checked((int)expectedQL);

        ReadOnlySpan<byte> activeCodes = codes.Slice(0, expectedCodes);
        Span<byte> activeQOut = qOut.Slice(0, expectedQ);
        ReadOnlySpan<byte> activeScaleBytes = MemoryMarshal.AsBytes(scales.Slice(0, expectedScales));
        Span<byte> activeScOutBytes = MemoryMarshal.AsBytes(scOut.Slice(0, expectedScales));

        if (activeQOut.Overlaps(activeCodes))
            throw new ArgumentException($"{qParamName} must not overlap codes.", qParamName);
        if (activeQOut.Overlaps(activeScaleBytes))
            throw new ArgumentException($"{qParamName} must not overlap scales.", qParamName);
        if (activeScOutBytes.Overlaps(activeCodes))
            throw new ArgumentException("scOut must not overlap codes.", nameof(scOut));
        if (activeScOutBytes.Overlaps(activeQOut))
            throw new ArgumentException($"scOut must not overlap {qParamName}.", nameof(scOut));

        for (int i = 0; i < expectedScales; i++)
        {
            if (!Half.IsFinite(scales[i]))
                throw new ArgumentOutOfRangeException(nameof(scales), $"{formatName} scale values must be finite.");
        }

        for (int i = 0; i < expectedCodes; i++)
        {
            if (activeCodes[i] > maxCode)
                throw new ArgumentOutOfRangeException(nameof(codes), $"{formatName} code values must be in [0, {maxCode}].");
        }
    }

    /// <summary>
    /// Applies channel scaling (<c>x[c] * invS[c]</c> when non-empty) followed by orthonormal WHT64 once per token.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RotateInputActivationWht64(ReadOnlySpan<float> x, ReadOnlySpan<float> invS, Span<float> xRot)
    {
        if (xRot.Length < x.Length)
            throw new ArgumentException("xRot span smaller than x.", nameof(xRot));
        if (x.Length == 0)
            return;
        if ((x.Length & 63) != 0)
            throw new ArgumentException($"Input length ({x.Length}) must be multiple of 64.", nameof(x));

        if (!invS.IsEmpty)
        {
            if (invS.Length < x.Length)
                throw new ArgumentException("invS span smaller than x.", nameof(invS));
            Span<float> activeOut = xRot.Slice(0, x.Length);
            if (x.Overlaps(activeOut, out int xOffset) && xOffset != 0)
                throw new ArgumentException("xRot must not partially overlap x.", nameof(xRot));
            if (invS.Slice(0, x.Length).Overlaps(activeOut, out int sOffset) && sOffset != 0)
                throw new ArgumentException("xRot must not partially overlap invS.", nameof(xRot));
            for (int i = 0; i < x.Length; i++)
                activeOut[i] = x[i] * invS[i];
        }
        else
        {
            x.CopyTo(xRot);
        }

        HadamardTransform.ApplySylvesterInPlace(xRot.Slice(0, x.Length), BlockSize);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GemvHtq2SoaScalar(
        ReadOnlySpan<byte> q2Soa,
        ReadOnlySpan<Half> scales,
        ReadOnlySpan<float> xRot,
        Span<float> yOut,
        int rows,
        int cols)
    {
        ValidateGemvArgs(q2Soa, scales, xRot, yOut, rows, cols, bytesPerBlock: 16L, nameof(q2Soa));
        int blocksPerRow = cols >> 6;
        fixed (byte* pQ2 = q2Soa)
        fixed (Half* pSc = scales)
        fixed (float* pX = xRot)
        fixed (float* pY = yOut)
        {
            GemvHtq2ScalarCore(pQ2, pSc, pX, pY, 0, rows, blocksPerRow);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GemvHtq2SoaAvx2(
        ReadOnlySpan<byte> q2Soa,
        ReadOnlySpan<Half> scales,
        ReadOnlySpan<float> xRot,
        Span<float> yOut,
        int rows,
        int cols,
        bool parallelRows = false)
    {
        ValidateGemvArgs(q2Soa, scales, xRot, yOut, rows, cols, bytesPerBlock: 16L, nameof(q2Soa));
        int blocksPerRow = cols >> 6;
        fixed (byte* pQ2 = q2Soa)
        fixed (Half* pSc = scales)
        fixed (float* pX = xRot)
        fixed (float* pY = yOut)
        {
            bool useAvx2 = Avx2.IsSupported;
            bool useAdvSimd = !useAvx2 && AdvSimd.Arm64.IsSupported;
            int workers = 0;
            if (parallelRows && rows >= 128)
            {
                long totalBlocks = (long)rows * blocksPerRow;
                workers = (int)Math.Min(Environment.ProcessorCount, Math.Min(rows / 32, totalBlocks / 4096L));
            }
            if (workers > 1)
            {
                nint qPtr = (nint)pQ2;
                nint sPtr = (nint)pSc;
                nint xPtr = (nint)pX;
                nint yPtr = (nint)pY;
                // Align chunks to 16 rows (64 B cache line) and a multiple of 4 (SIMD row tile) so simd == par bit-for-bit.
                int chunk = (((rows + workers - 1) / workers) + 15) & ~15;
                int taskCount = (rows + chunk - 1) / chunk;
                Parallel.For(0, taskCount, w =>
                {
                    int r0 = w * chunk;
                    int r1 = Math.Min(rows, r0 + chunk);
                    if (useAvx2)
                        GemvHtq2Avx2Core((byte*)qPtr, (Half*)sPtr, (float*)xPtr, (float*)yPtr, r0, r1, blocksPerRow);
                    else if (useAdvSimd)
                        GemvHtq2AdvSimdCore((byte*)qPtr, (Half*)sPtr, (float*)xPtr, (float*)yPtr, r0, r1, blocksPerRow);
                    else
                        GemvHtq2ScalarCore((byte*)qPtr, (Half*)sPtr, (float*)xPtr, (float*)yPtr, r0, r1, blocksPerRow);
                });
            }
            else if (useAvx2)
            {
                GemvHtq2Avx2Core(pQ2, pSc, pX, pY, 0, rows, blocksPerRow);
            }
            else if (useAdvSimd)
            {
                GemvHtq2AdvSimdCore(pQ2, pSc, pX, pY, 0, rows, blocksPerRow);
            }
            else
            {
                GemvHtq2ScalarCore(pQ2, pSc, pX, pY, 0, rows, blocksPerRow);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GemvHtq3SoaScalar(
        ReadOnlySpan<byte> q3Soa,
        ReadOnlySpan<Half> scales,
        ReadOnlySpan<float> xRot,
        Span<float> yOut,
        int rows,
        int cols)
    {
        ValidateGemvArgs(q3Soa, scales, xRot, yOut, rows, cols, bytesPerBlock: 24L, nameof(q3Soa));
        int blocksPerRow = cols >> 6;
        fixed (byte* pQ3 = q3Soa)
        fixed (Half* pSc = scales)
        fixed (float* pX = xRot)
        fixed (float* pY = yOut)
        {
            GemvHtq3ScalarCore(pQ3, pSc, pX, pY, 0, rows, blocksPerRow);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GemvHtq3SoaAvx2(
        ReadOnlySpan<byte> q3Soa,
        ReadOnlySpan<Half> scales,
        ReadOnlySpan<float> xRot,
        Span<float> yOut,
        int rows,
        int cols,
        bool parallelRows = false)
    {
        ValidateGemvArgs(q3Soa, scales, xRot, yOut, rows, cols, bytesPerBlock: 24L, nameof(q3Soa));
        int blocksPerRow = cols >> 6;
        fixed (byte* pQ3 = q3Soa)
        fixed (Half* pSc = scales)
        fixed (float* pX = xRot)
        fixed (float* pY = yOut)
        {
            bool useAvx2 = Avx2.IsSupported;
            bool useAdvSimd = !useAvx2 && AdvSimd.Arm64.IsSupported;
            int workers = 0;
            if (parallelRows && rows >= 128)
            {
                long totalBlocks = (long)rows * blocksPerRow;
                workers = (int)Math.Min(Environment.ProcessorCount, Math.Min(rows / 32, totalBlocks / 4096L));
            }
            if (workers > 1)
            {
                nint qPtr = (nint)pQ3;
                nint sPtr = (nint)pSc;
                nint xPtr = (nint)pX;
                nint yPtr = (nint)pY;
                // Align chunks to 16 rows (64 B cache line) and a multiple of 4 (SIMD row tile) so simd == par bit-for-bit.
                int chunk = (((rows + workers - 1) / workers) + 15) & ~15;
                int taskCount = (rows + chunk - 1) / chunk;
                Parallel.For(0, taskCount, w =>
                {
                    int r0 = w * chunk;
                    int r1 = Math.Min(rows, r0 + chunk);
                    if (useAvx2)
                        GemvHtq3Avx2Core((byte*)qPtr, (Half*)sPtr, (float*)xPtr, (float*)yPtr, r0, r1, blocksPerRow);
                    else if (useAdvSimd)
                        GemvHtq3AdvSimdCore((byte*)qPtr, (Half*)sPtr, (float*)xPtr, (float*)yPtr, r0, r1, blocksPerRow);
                    else
                        GemvHtq3ScalarCore((byte*)qPtr, (Half*)sPtr, (float*)xPtr, (float*)yPtr, r0, r1, blocksPerRow);
                });
            }
            else if (useAvx2)
            {
                GemvHtq3Avx2Core(pQ3, pSc, pX, pY, 0, rows, blocksPerRow);
            }
            else if (useAdvSimd)
            {
                GemvHtq3AdvSimdCore(pQ3, pSc, pX, pY, 0, rows, blocksPerRow);
            }
            else
            {
                GemvHtq3ScalarCore(pQ3, pSc, pX, pY, 0, rows, blocksPerRow);
            }
        }
    }

    private static void ValidateGemvArgs(
        ReadOnlySpan<byte> qSoa,
        ReadOnlySpan<Half> scales,
        ReadOnlySpan<float> xRot,
        Span<float> yOut,
        int rows,
        int cols,
        long bytesPerBlock,
        string qParamName)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        if ((cols & 63) != 0) throw new ArgumentException($"Cols ({cols}) must be a multiple of 64.", nameof(cols));

        long blocksPerRow = cols >> 6;
        long totalBlocksL = checked((long)rows * blocksPerRow);
        long qBytesNeededL = checked(totalBlocksL * bytesPerBlock);
        if (qSoa.Length < qBytesNeededL) throw new ArgumentException("Quantized payload too short.", qParamName);
        if (scales.Length < totalBlocksL) throw new ArgumentException("Scale array too short.", nameof(scales));
        if (xRot.Length < cols) throw new ArgumentException("Input vector too short.", nameof(xRot));
        if (yOut.Length < rows) throw new ArgumentException("Output vector too short.", nameof(yOut));

        int totalBlocks = checked((int)totalBlocksL);
        int qBytesNeeded = checked((int)qBytesNeededL);
        Span<byte> yBytes = MemoryMarshal.AsBytes(yOut.Slice(0, rows));
        if (yBytes.Overlaps(qSoa.Slice(0, qBytesNeeded)))
            throw new ArgumentException($"yOut must not overlap {qParamName}.", nameof(yOut));
        if (yBytes.Overlaps(MemoryMarshal.AsBytes(scales.Slice(0, totalBlocks))))
            throw new ArgumentException("yOut must not overlap scales.", nameof(yOut));
        if (yBytes.Overlaps(MemoryMarshal.AsBytes(xRot.Slice(0, cols))))
            throw new ArgumentException("yOut must not overlap xRot.", nameof(yOut));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GemvHtq2ScalarCore(byte* pQ2, Half* pSc, float* pX, float* pY, int r0, int r1, int blocksPerRow)
    {
        float* lut = stackalloc float[4];
        lut[0] = s_htq2Codebook[0];
        lut[1] = s_htq2Codebook[1];
        lut[2] = s_htq2Codebook[2];
        lut[3] = s_htq2Codebook[3];

        for (int r = r0; r < r1; r++)
        {
            nint scBase = (nint)r * blocksPerRow;
            byte* qRow = pQ2 + scBase * 16;
            float total = 0f;
            for (int b = 0; b < blocksPerRow; b++)
            {
                float sc = (float)pSc[scBase + b];
                byte* qb = qRow + (nint)b * 16;
                float* xb = pX + ((nint)b << 6);
                float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
                for (int j = 0; j < 16; j++)
                {
                    byte pk = qb[j];
                    int xOff = j << 2;
                    s0 += lut[pk & 3] * xb[xOff];
                    s1 += lut[(pk >> 2) & 3] * xb[xOff + 1];
                    s2 += lut[(pk >> 4) & 3] * xb[xOff + 2];
                    s3 += lut[pk >> 6] * xb[xOff + 3];
                }
                total += sc * ((s0 + s1) + (s2 + s3));
            }
            pY[r] = total;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> DotHtq2BlockAvx2(
        byte* qb,
        float* xb,
        Vector256<byte> vLutBytes,
        Vector128<byte> m0c,
        Vector256<byte> shufLo8,
        Vector256<byte> shufHi8,
        Vector256<byte> byteAdd,
        bool useFma)
    {
        Vector128<byte> q = Sse2.LoadVector128(qb);
        Vector128<byte> p0 = Sse2.And(Sse2.ShiftLeftLogical(q.AsUInt16(), 2).AsByte(), m0c);
        Vector128<byte> p1 = Sse2.And(q, m0c);
        Vector128<byte> p2 = Sse2.And(Sse2.ShiftRightLogical(q.AsUInt16(), 2).AsByte(), m0c);
        Vector128<byte> p3 = Sse2.And(Sse2.ShiftRightLogical(q.AsUInt16(), 4).AsByte(), m0c);

        Vector128<byte> p02Lo = Sse2.UnpackLow(p0, p2);
        Vector128<byte> p13Lo = Sse2.UnpackLow(p1, p3);
        Vector128<byte> c0 = Sse2.UnpackLow(p02Lo, p13Lo);
        Vector128<byte> c1 = Sse2.UnpackHigh(p02Lo, p13Lo);
        Vector128<byte> p02Hi = Sse2.UnpackHigh(p0, p2);
        Vector128<byte> p13Hi = Sse2.UnpackHigh(p1, p3);
        Vector128<byte> c2 = Sse2.UnpackLow(p02Hi, p13Hi);
        Vector128<byte> c3 = Sse2.UnpackHigh(p02Hi, p13Hi);

        Vector256<byte> v0 = Vector256.Create(c0, c0);
        Vector256<float> w0 = Avx2.Shuffle(vLutBytes, Avx2.Or(Avx2.Shuffle(v0, shufLo8), byteAdd)).AsSingle();
        Vector256<float> w1 = Avx2.Shuffle(vLutBytes, Avx2.Or(Avx2.Shuffle(v0, shufHi8), byteAdd)).AsSingle();
        Vector256<float> acc0 = Avx.Multiply(w0, Avx.LoadVector256(xb));
        Vector256<float> acc1 = Avx.Multiply(w1, Avx.LoadVector256(xb + 8));

        Vector256<byte> v1 = Vector256.Create(c1, c1);
        Vector256<float> w2 = Avx2.Shuffle(vLutBytes, Avx2.Or(Avx2.Shuffle(v1, shufLo8), byteAdd)).AsSingle();
        Vector256<float> w3 = Avx2.Shuffle(vLutBytes, Avx2.Or(Avx2.Shuffle(v1, shufHi8), byteAdd)).AsSingle();
        if (useFma)
        {
            acc0 = Fma.MultiplyAdd(w2, Avx.LoadVector256(xb + 16), acc0);
            acc1 = Fma.MultiplyAdd(w3, Avx.LoadVector256(xb + 24), acc1);
        }
        else
        {
            acc0 = Avx.Add(acc0, Avx.Multiply(w2, Avx.LoadVector256(xb + 16)));
            acc1 = Avx.Add(acc1, Avx.Multiply(w3, Avx.LoadVector256(xb + 24)));
        }

        Vector256<byte> v2 = Vector256.Create(c2, c2);
        Vector256<float> w4 = Avx2.Shuffle(vLutBytes, Avx2.Or(Avx2.Shuffle(v2, shufLo8), byteAdd)).AsSingle();
        Vector256<float> w5 = Avx2.Shuffle(vLutBytes, Avx2.Or(Avx2.Shuffle(v2, shufHi8), byteAdd)).AsSingle();
        if (useFma)
        {
            acc0 = Fma.MultiplyAdd(w4, Avx.LoadVector256(xb + 32), acc0);
            acc1 = Fma.MultiplyAdd(w5, Avx.LoadVector256(xb + 40), acc1);
        }
        else
        {
            acc0 = Avx.Add(acc0, Avx.Multiply(w4, Avx.LoadVector256(xb + 32)));
            acc1 = Avx.Add(acc1, Avx.Multiply(w5, Avx.LoadVector256(xb + 40)));
        }

        Vector256<byte> v3 = Vector256.Create(c3, c3);
        Vector256<float> w6 = Avx2.Shuffle(vLutBytes, Avx2.Or(Avx2.Shuffle(v3, shufLo8), byteAdd)).AsSingle();
        Vector256<float> w7 = Avx2.Shuffle(vLutBytes, Avx2.Or(Avx2.Shuffle(v3, shufHi8), byteAdd)).AsSingle();
        if (useFma)
        {
            acc0 = Fma.MultiplyAdd(w6, Avx.LoadVector256(xb + 48), acc0);
            acc1 = Fma.MultiplyAdd(w7, Avx.LoadVector256(xb + 56), acc1);
        }
        else
        {
            acc0 = Avx.Add(acc0, Avx.Multiply(w6, Avx.LoadVector256(xb + 48)));
            acc1 = Avx.Add(acc1, Avx.Multiply(w7, Avx.LoadVector256(xb + 56)));
        }

        return Avx.Add(acc0, acc1);
    }

    /// <summary>
    /// Converts 4 IEEE-754 binary16 values packed in <see cref="ushort"/> bit patterns to FP32 using pure VEX/SSE4.1
    /// instructions (zero function calls, zero <c>vzeroupper</c>, avoiding RyuJIT's non-AVX-512 <c>Half.op_Explicit</c> call path).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<float> ConvertFourHalfToSingleSse41(ushort h0, ushort h1, ushort h2, ushort h3)
    {
        Vector128<int> v = Vector128.Create((int)h0, (int)h1, (int)h2, (int)h3);
        Vector128<int> sign = Sse2.ShiftLeftLogical(Sse2.And(v, Vector128.Create(0x8000)), 16);
        Vector128<int> abs = Sse2.And(v, Vector128.Create(0x7FFF));
        Vector128<int> expMant = Sse2.ShiftLeftLogical(abs, 13);
        Vector128<int> normalBits = Sse2.Add(expMant, Vector128.Create(0x38000000));

        // Zero & subnormal FP16 (exp == 0, abs < 0x0400): FTZ-safe normal FP32 subtraction (2^-14 * (1 + m/1024) - 2^-14).
        Vector128<int> isDenorm = Sse2.CompareLessThan(abs, Vector128.Create(0x0400));
        Vector128<int> denormBiased = Sse2.Add(expMant, Vector128.Create(0x38800000));
        Vector128<float> denormVal = Sse.Subtract(denormBiased.AsSingle(), Vector128.Create(BitConverter.Int32BitsToSingle(0x38800000)));
        Vector128<int> finiteBits = Sse41.BlendVariable(normalBits.AsByte(), denormVal.AsByte(), isDenorm.AsByte()).AsInt32();

        // Inf & NaN FP16 (exp == 31, abs > 0x7BFF): set exponent 0xFF and quiet NaN bit when mantissa != 0.
        Vector128<int> isInfOrNan = Sse2.CompareGreaterThan(abs, Vector128.Create(0x7BFF));
        Vector128<int> isNan = Sse2.CompareGreaterThan(abs, Vector128.Create(0x7C00));
        Vector128<int> specialMask = Sse2.Or(
            Sse2.And(isInfOrNan, Vector128.Create(0x7F800000)),
            Sse2.And(isNan, Vector128.Create(0x00400000)));

        return Sse2.Or(Sse2.Or(finiteBits, specialMask), sign).AsSingle();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GemvHtq2Avx2Core(byte* pQ2, Half* pSc, float* pX, float* pY, int r0, int r1, int blocksPerRow)
    {
        float[] lut = s_htq2Codebook;
        Vector128<byte> lut128 = Vector128.Create(lut[0], lut[1], lut[2], lut[3]).AsByte();
        Vector256<byte> vLutBytes = Vector256.Create(lut128, lut128);
        Vector128<byte> m0c = Vector128.Create((byte)0x0C);
        Vector256<byte> shufLo8 = Vector256.Create(
            (byte)0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
            (byte)4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
        Vector256<byte> shufHi8 = Vector256.Create(
            (byte)8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11,
            (byte)12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15);
        Vector256<byte> byteAdd = Vector256.Create(0x03020100).AsByte();
        ushort* pScBits = (ushort*)pSc;
        bool useFma = Fma.IsSupported;
        nint rowStrideQ = (nint)blocksPerRow * 16;

        int r = r0;
        for (; r + 3 < r1; r += 4)
        {
            nint sc0 = (nint)r * blocksPerRow;
            nint sc1 = sc0 + blocksPerRow;
            nint sc2 = sc1 + blocksPerRow;
            nint sc3 = sc2 + blocksPerRow;
            byte* q0 = pQ2 + sc0 * 16;
            byte* q1 = q0 + rowStrideQ;
            byte* q2 = q1 + rowStrideQ;
            byte* q3 = q2 + rowStrideQ;

            Vector256<float> tot0 = Vector256<float>.Zero;
            Vector256<float> tot1 = Vector256<float>.Zero;
            Vector256<float> tot2 = Vector256<float>.Zero;
            Vector256<float> tot3 = Vector256<float>.Zero;

            for (int b = 0; b < blocksPerRow; b++)
            {
                float* xb = pX + ((nint)b << 6);
                nint qbOff = (nint)b * 16;

                Vector256<float> d0 = DotHtq2BlockAvx2(q0 + qbOff, xb, vLutBytes, m0c, shufLo8, shufHi8, byteAdd, useFma);
                Vector256<float> d1 = DotHtq2BlockAvx2(q1 + qbOff, xb, vLutBytes, m0c, shufLo8, shufHi8, byteAdd, useFma);
                Vector256<float> d2 = DotHtq2BlockAvx2(q2 + qbOff, xb, vLutBytes, m0c, shufLo8, shufHi8, byteAdd, useFma);
                Vector256<float> d3 = DotHtq2BlockAvx2(q3 + qbOff, xb, vLutBytes, m0c, shufLo8, shufHi8, byteAdd, useFma);

                Vector128<float> sc128 = ConvertFourHalfToSingleSse41(
                    pScBits[sc0 + b], pScBits[sc1 + b], pScBits[sc2 + b], pScBits[sc3 + b]);
                Vector256<float> sc256 = Vector256.Create(sc128, sc128);
                Vector256<float> s0 = Avx.Permute(sc256, 0b00_00_00_00);
                Vector256<float> s1 = Avx.Permute(sc256, 0b01_01_01_01);
                Vector256<float> s2 = Avx.Permute(sc256, 0b10_10_10_10);
                Vector256<float> s3 = Avx.Permute(sc256, 0b11_11_11_11);

                if (useFma)
                {
                    tot0 = Fma.MultiplyAdd(d0, s0, tot0);
                    tot1 = Fma.MultiplyAdd(d1, s1, tot1);
                    tot2 = Fma.MultiplyAdd(d2, s2, tot2);
                    tot3 = Fma.MultiplyAdd(d3, s3, tot3);
                }
                else
                {
                    tot0 = Avx.Add(tot0, Avx.Multiply(d0, s0));
                    tot1 = Avx.Add(tot1, Avx.Multiply(d1, s1));
                    tot2 = Avx.Add(tot2, Avx.Multiply(d2, s2));
                    tot3 = Avx.Add(tot3, Avx.Multiply(d3, s3));
                }
            }

            pY[r] = HorizontalSum(tot0);
            pY[r + 1] = HorizontalSum(tot1);
            pY[r + 2] = HorizontalSum(tot2);
            pY[r + 3] = HorizontalSum(tot3);
        }

        for (; r < r1; r++)
        {
            nint scBase = (nint)r * blocksPerRow;
            byte* qRow = pQ2 + scBase * 16;
            Vector256<float> tot = Vector256<float>.Zero;
            for (int b = 0; b < blocksPerRow; b++)
            {
                float* xb = pX + ((nint)b << 6);
                Vector256<float> d = DotHtq2BlockAvx2(qRow + (nint)b * 16, xb, vLutBytes, m0c, shufLo8, shufHi8, byteAdd, useFma);
                ushort h = pScBits[scBase + b];
                Vector128<float> sc128 = ConvertFourHalfToSingleSse41(h, h, h, h);
                Vector256<float> sc = Vector256.Create(sc128, sc128);
                tot = useFma ? Fma.MultiplyAdd(d, sc, tot) : Avx.Add(tot, Avx.Multiply(d, sc));
            }
            pY[r] = HorizontalSum(tot);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GemvHtq3ScalarCore(byte* pQ3, Half* pSc, float* pX, float* pY, int r0, int r1, int blocksPerRow)
    {
        ReadOnlySpan<float> lut = s_htq3Codebook;
        for (int r = r0; r < r1; r++)
        {
            nint scBase = (nint)r * blocksPerRow;
            byte* qRow = pQ3 + scBase * 24;
            float total = 0f;
            for (int b = 0; b < blocksPerRow; b++)
            {
                float sc = (float)pSc[scBase + b];
                byte* qb = qRow + (nint)b * 24;
                float* xb = pX + ((nint)b << 6);
                float bsum = 0f;
                for (int g = 0; g < 8; g++)
                {
                    int qbOff = g * 3;
                    uint packed24 = (uint)qb[qbOff] | ((uint)qb[qbOff + 1] << 8) | ((uint)qb[qbOff + 2] << 16);
                    int xOff = g << 3;
                    for (int i = 0; i < 8; i++)
                        bsum += lut[(int)((packed24 >> (i * 3)) & 0x7u)] * xb[xOff + i];
                }
                total += sc * bsum;
            }
            pY[r] = total;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> DotHtq3BlockAvx2(
        byte* qb,
        float* xb,
        Vector256<float> vLut,
        Vector256<uint> vShifts,
        Vector256<uint> vShifts7,
        Vector256<int> vMask,
        bool useFma)
    {
        // Direct L1 VPBROADCASTD eliminates GPR->YMM stalls and frees 8 YMM mask registers vs vpshufb.
        // For g=0..6, [qb+g*3 .. qb+g*3+3] <= qb[21] < 24. For g=7, [qb+20 .. qb+23] stays strictly in-bounds.
        Vector256<int> i0 = Avx2.And(Avx2.ShiftRightLogicalVariable(Avx2.BroadcastScalarToVector256((int*)(qb + 0)), vShifts), vMask);
        Vector256<int> i1 = Avx2.And(Avx2.ShiftRightLogicalVariable(Avx2.BroadcastScalarToVector256((int*)(qb + 3)), vShifts), vMask);
        Vector256<float> acc0 = Avx.Multiply(Avx2.PermuteVar8x32(vLut, i0), Avx.LoadVector256(xb));
        Vector256<float> acc1 = Avx.Multiply(Avx2.PermuteVar8x32(vLut, i1), Avx.LoadVector256(xb + 8));

        Vector256<int> i2 = Avx2.And(Avx2.ShiftRightLogicalVariable(Avx2.BroadcastScalarToVector256((int*)(qb + 6)), vShifts), vMask);
        Vector256<int> i3 = Avx2.And(Avx2.ShiftRightLogicalVariable(Avx2.BroadcastScalarToVector256((int*)(qb + 9)), vShifts), vMask);
        Vector256<float> w2 = Avx2.PermuteVar8x32(vLut, i2);
        Vector256<float> w3 = Avx2.PermuteVar8x32(vLut, i3);
        if (useFma)
        {
            acc0 = Fma.MultiplyAdd(w2, Avx.LoadVector256(xb + 16), acc0);
            acc1 = Fma.MultiplyAdd(w3, Avx.LoadVector256(xb + 24), acc1);
        }
        else
        {
            acc0 = Avx.Add(acc0, Avx.Multiply(w2, Avx.LoadVector256(xb + 16)));
            acc1 = Avx.Add(acc1, Avx.Multiply(w3, Avx.LoadVector256(xb + 24)));
        }

        Vector256<int> i4 = Avx2.And(Avx2.ShiftRightLogicalVariable(Avx2.BroadcastScalarToVector256((int*)(qb + 12)), vShifts), vMask);
        Vector256<int> i5 = Avx2.And(Avx2.ShiftRightLogicalVariable(Avx2.BroadcastScalarToVector256((int*)(qb + 15)), vShifts), vMask);
        Vector256<float> w4 = Avx2.PermuteVar8x32(vLut, i4);
        Vector256<float> w5 = Avx2.PermuteVar8x32(vLut, i5);
        if (useFma)
        {
            acc0 = Fma.MultiplyAdd(w4, Avx.LoadVector256(xb + 32), acc0);
            acc1 = Fma.MultiplyAdd(w5, Avx.LoadVector256(xb + 40), acc1);
        }
        else
        {
            acc0 = Avx.Add(acc0, Avx.Multiply(w4, Avx.LoadVector256(xb + 32)));
            acc1 = Avx.Add(acc1, Avx.Multiply(w5, Avx.LoadVector256(xb + 40)));
        }

        Vector256<int> i6 = Avx2.And(Avx2.ShiftRightLogicalVariable(Avx2.BroadcastScalarToVector256((int*)(qb + 18)), vShifts), vMask);
        Vector256<int> i7 = Avx2.And(Avx2.ShiftRightLogicalVariable(Avx2.BroadcastScalarToVector256((int*)(qb + 20)), vShifts7), vMask);
        Vector256<float> w6 = Avx2.PermuteVar8x32(vLut, i6);
        Vector256<float> w7 = Avx2.PermuteVar8x32(vLut, i7);
        if (useFma)
        {
            acc0 = Fma.MultiplyAdd(w6, Avx.LoadVector256(xb + 48), acc0);
            acc1 = Fma.MultiplyAdd(w7, Avx.LoadVector256(xb + 56), acc1);
        }
        else
        {
            acc0 = Avx.Add(acc0, Avx.Multiply(w6, Avx.LoadVector256(xb + 48)));
            acc1 = Avx.Add(acc1, Avx.Multiply(w7, Avx.LoadVector256(xb + 56)));
        }

        return Avx.Add(acc0, acc1);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GemvHtq3Avx2Core(byte* pQ3, Half* pSc, float* pX, float* pY, int r0, int r1, int blocksPerRow)
    {
        float[] lut = s_htq3Codebook;
        var vLut = Vector256.Create(lut[0], lut[1], lut[2], lut[3], lut[4], lut[5], lut[6], lut[7]);
        var vShifts = Vector256.Create(0u, 3u, 6u, 9u, 12u, 15u, 18u, 21u);
        var vShifts7 = Vector256.Create(8u, 11u, 14u, 17u, 20u, 23u, 26u, 29u);
        var vMask = Vector256.Create(7);
        ushort* pScBits = (ushort*)pSc;
        bool useFma = Fma.IsSupported;
        nint rowStrideQ = (nint)blocksPerRow * 24;

        int r = r0;
        for (; r + 3 < r1; r += 4)
        {
            nint sc0 = (nint)r * blocksPerRow;
            nint sc1 = sc0 + blocksPerRow;
            nint sc2 = sc1 + blocksPerRow;
            nint sc3 = sc2 + blocksPerRow;
            byte* q0 = pQ3 + sc0 * 24;
            byte* q1 = q0 + rowStrideQ;
            byte* q2 = q1 + rowStrideQ;
            byte* q3 = q2 + rowStrideQ;

            Vector256<float> tot0 = Vector256<float>.Zero;
            Vector256<float> tot1 = Vector256<float>.Zero;
            Vector256<float> tot2 = Vector256<float>.Zero;
            Vector256<float> tot3 = Vector256<float>.Zero;

            for (int b = 0; b < blocksPerRow; b++)
            {
                float* xb = pX + ((nint)b << 6);
                nint qbOff = (nint)b * 24;

                Vector256<float> d0 = DotHtq3BlockAvx2(q0 + qbOff, xb, vLut, vShifts, vShifts7, vMask, useFma);
                Vector256<float> d1 = DotHtq3BlockAvx2(q1 + qbOff, xb, vLut, vShifts, vShifts7, vMask, useFma);
                Vector256<float> d2 = DotHtq3BlockAvx2(q2 + qbOff, xb, vLut, vShifts, vShifts7, vMask, useFma);
                Vector256<float> d3 = DotHtq3BlockAvx2(q3 + qbOff, xb, vLut, vShifts, vShifts7, vMask, useFma);

                Vector128<float> sc128 = ConvertFourHalfToSingleSse41(
                    pScBits[sc0 + b], pScBits[sc1 + b], pScBits[sc2 + b], pScBits[sc3 + b]);
                Vector256<float> sc256 = Vector256.Create(sc128, sc128);
                Vector256<float> s0 = Avx.Permute(sc256, 0b00_00_00_00);
                Vector256<float> s1 = Avx.Permute(sc256, 0b01_01_01_01);
                Vector256<float> s2 = Avx.Permute(sc256, 0b10_10_10_10);
                Vector256<float> s3 = Avx.Permute(sc256, 0b11_11_11_11);

                if (useFma)
                {
                    tot0 = Fma.MultiplyAdd(d0, s0, tot0);
                    tot1 = Fma.MultiplyAdd(d1, s1, tot1);
                    tot2 = Fma.MultiplyAdd(d2, s2, tot2);
                    tot3 = Fma.MultiplyAdd(d3, s3, tot3);
                }
                else
                {
                    tot0 = Avx.Add(tot0, Avx.Multiply(d0, s0));
                    tot1 = Avx.Add(tot1, Avx.Multiply(d1, s1));
                    tot2 = Avx.Add(tot2, Avx.Multiply(d2, s2));
                    tot3 = Avx.Add(tot3, Avx.Multiply(d3, s3));
                }
            }

            pY[r] = HorizontalSum(tot0);
            pY[r + 1] = HorizontalSum(tot1);
            pY[r + 2] = HorizontalSum(tot2);
            pY[r + 3] = HorizontalSum(tot3);
        }

        for (; r < r1; r++)
        {
            nint scBase = (nint)r * blocksPerRow;
            byte* qRow = pQ3 + scBase * 24;
            Vector256<float> tot = Vector256<float>.Zero;
            for (int b = 0; b < blocksPerRow; b++)
            {
                float* xb = pX + ((nint)b << 6);
                Vector256<float> d = DotHtq3BlockAvx2(qRow + (nint)b * 24, xb, vLut, vShifts, vShifts7, vMask, useFma);
                ushort h = pScBits[scBase + b];
                Vector128<float> sc128 = ConvertFourHalfToSingleSse41(h, h, h, h);
                Vector256<float> sc = Vector256.Create(sc128, sc128);
                tot = useFma ? Fma.MultiplyAdd(d, sc, tot) : Avx.Add(tot, Avx.Multiply(d, sc));
            }
            pY[r] = HorizontalSum(tot);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalSum(Vector256<float> v)
    {
        Vector128<float> s = Sse.Add(v.GetLower(), v.GetUpper());
        Vector128<float> shuf = Sse3.MoveHighAndDuplicate(s);
        Vector128<float> sums = Sse.Add(s, shuf);
        return Sse.AddScalar(sums, Sse.MoveHighToLow(shuf, sums)).ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalSumAdvSimd(Vector128<float> v)
    {
        var p = AdvSimd.Arm64.AddPairwise(v, v);
        return AdvSimd.Arm64.AddPairwiseScalar(p.GetLower()).ToScalar();
    }

    /// <summary>
    /// Converts 4 IEEE-754 binary16 values packed in <see cref="ushort"/> bit patterns to FP32 using pure NEON
    /// instructions (zero function calls, FTZ-safe subnormal decoding, exact Inf/NaN handling).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<float> ConvertFourHalfToSingleAdvSimd(ushort h0, ushort h1, ushort h2, ushort h3)
    {
        Vector128<int> v = Vector128.Create((int)h0, (int)h1, (int)h2, (int)h3);
        Vector128<int> sign = Vector128.ShiftLeft(AdvSimd.And(v, Vector128.Create(0x8000)), 16);
        Vector128<int> abs = AdvSimd.And(v, Vector128.Create(0x7FFF));
        Vector128<int> expMant = Vector128.ShiftLeft(abs, 13);
        Vector128<int> normalBits = AdvSimd.Add(expMant, Vector128.Create(0x38000000));

        // Zero & subnormal FP16 (exp == 0, abs < 0x0400): FTZ-safe normal FP32 subtraction (2^-14 * (1 + m/1024) - 2^-14).
        Vector128<int> isDenorm = AdvSimd.CompareLessThan(abs, Vector128.Create(0x0400));
        Vector128<int> denormBiased = AdvSimd.Add(expMant, Vector128.Create(0x38800000));
        Vector128<float> denormVal = AdvSimd.Subtract(denormBiased.AsSingle(), Vector128.Create(BitConverter.Int32BitsToSingle(0x38800000)));
        Vector128<int> finiteBits = AdvSimd.BitwiseSelect(isDenorm, denormVal.AsInt32(), normalBits);

        // Inf & NaN FP16 (exp == 31, abs > 0x7BFF): set exponent 0xFF and quiet NaN bit when mantissa != 0.
        Vector128<int> isInfOrNan = AdvSimd.CompareGreaterThan(abs, Vector128.Create(0x7BFF));
        Vector128<int> isNan = AdvSimd.CompareGreaterThan(abs, Vector128.Create(0x7C00));
        Vector128<int> specialMask = AdvSimd.Or(
            AdvSimd.And(isInfOrNan, Vector128.Create(0x7F800000)),
            AdvSimd.And(isNan, Vector128.Create(0x00400000)));

        return AdvSimd.Or(AdvSimd.Or(finiteBits, specialMask), sign).AsSingle();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> DotHtq2BlockAdvSimd(
        byte* qb,
        float* xb,
        Vector128<byte> lut128,
        Vector128<byte> m0c,
        Vector128<byte> shuf0,
        Vector128<byte> shuf1,
        Vector128<byte> shuf2,
        Vector128<byte> shuf3,
        Vector128<byte> byteAdd)
    {
        Vector128<byte> q = Vector128.Load(qb);
        Vector128<byte> p0 = AdvSimd.And(AdvSimd.ShiftLeftLogical(q.AsUInt16(), 2).AsByte(), m0c);
        Vector128<byte> p1 = AdvSimd.And(q, m0c);
        Vector128<byte> p2 = AdvSimd.And(AdvSimd.ShiftRightLogical(q.AsUInt16(), 2).AsByte(), m0c);
        Vector128<byte> p3 = AdvSimd.And(AdvSimd.ShiftRightLogical(q.AsUInt16(), 4).AsByte(), m0c);

        Vector128<byte> p02Lo = AdvSimd.Arm64.ZipLow(p0, p2);
        Vector128<byte> p13Lo = AdvSimd.Arm64.ZipLow(p1, p3);
        Vector128<byte> c0 = AdvSimd.Arm64.ZipLow(p02Lo, p13Lo);
        Vector128<byte> c1 = AdvSimd.Arm64.ZipHigh(p02Lo, p13Lo);
        Vector128<byte> p02Hi = AdvSimd.Arm64.ZipHigh(p0, p2);
        Vector128<byte> p13Hi = AdvSimd.Arm64.ZipHigh(p1, p3);
        Vector128<byte> c2 = AdvSimd.Arm64.ZipLow(p02Hi, p13Hi);
        Vector128<byte> c3 = AdvSimd.Arm64.ZipHigh(p02Hi, p13Hi);

        Vector128<float> acc0 = AdvSimd.Multiply(
            AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c0, shuf0), byteAdd)).AsSingle(),
            Vector128.Load(xb));
        Vector128<float> acc1 = AdvSimd.Multiply(
            AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c0, shuf1), byteAdd)).AsSingle(),
            Vector128.Load(xb + 4));
        Vector128<float> acc2 = AdvSimd.Multiply(
            AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c0, shuf2), byteAdd)).AsSingle(),
            Vector128.Load(xb + 8));
        Vector128<float> acc3 = AdvSimd.Multiply(
            AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c0, shuf3), byteAdd)).AsSingle(),
            Vector128.Load(xb + 12));

        acc0 = AdvSimd.FusedMultiplyAdd(acc0, AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c1, shuf0), byteAdd)).AsSingle(), Vector128.Load(xb + 16));
        acc1 = AdvSimd.FusedMultiplyAdd(acc1, AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c1, shuf1), byteAdd)).AsSingle(), Vector128.Load(xb + 20));
        acc2 = AdvSimd.FusedMultiplyAdd(acc2, AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c1, shuf2), byteAdd)).AsSingle(), Vector128.Load(xb + 24));
        acc3 = AdvSimd.FusedMultiplyAdd(acc3, AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c1, shuf3), byteAdd)).AsSingle(), Vector128.Load(xb + 28));

        acc0 = AdvSimd.FusedMultiplyAdd(acc0, AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c2, shuf0), byteAdd)).AsSingle(), Vector128.Load(xb + 32));
        acc1 = AdvSimd.FusedMultiplyAdd(acc1, AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c2, shuf1), byteAdd)).AsSingle(), Vector128.Load(xb + 36));
        acc2 = AdvSimd.FusedMultiplyAdd(acc2, AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c2, shuf2), byteAdd)).AsSingle(), Vector128.Load(xb + 40));
        acc3 = AdvSimd.FusedMultiplyAdd(acc3, AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c2, shuf3), byteAdd)).AsSingle(), Vector128.Load(xb + 44));

        acc0 = AdvSimd.FusedMultiplyAdd(acc0, AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c3, shuf0), byteAdd)).AsSingle(), Vector128.Load(xb + 48));
        acc1 = AdvSimd.FusedMultiplyAdd(acc1, AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c3, shuf1), byteAdd)).AsSingle(), Vector128.Load(xb + 52));
        acc2 = AdvSimd.FusedMultiplyAdd(acc2, AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c3, shuf2), byteAdd)).AsSingle(), Vector128.Load(xb + 56));
        acc3 = AdvSimd.FusedMultiplyAdd(acc3, AdvSimd.Arm64.VectorTableLookup(lut128, AdvSimd.Or(AdvSimd.Arm64.VectorTableLookup(c3, shuf3), byteAdd)).AsSingle(), Vector128.Load(xb + 60));

        return AdvSimd.Add(AdvSimd.Add(acc0, acc1), AdvSimd.Add(acc2, acc3));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GemvHtq2AdvSimdCore(byte* pQ2, Half* pSc, float* pX, float* pY, int r0, int r1, int blocksPerRow)
    {
        float[] lut = s_htq2Codebook;
        Vector128<byte> lut128 = Vector128.Create(lut[0], lut[1], lut[2], lut[3]).AsByte();
        Vector128<byte> m0c = Vector128.Create((byte)0x0C);
        Vector128<byte> shuf0 = Vector128.Create((byte)0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        Vector128<byte> shuf1 = Vector128.Create((byte)4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
        Vector128<byte> shuf2 = Vector128.Create((byte)8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11);
        Vector128<byte> shuf3 = Vector128.Create((byte)12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15);
        Vector128<byte> byteAdd = Vector128.Create(0x03020100u).AsByte();
        ushort* pScBits = (ushort*)pSc;
        nint rowStrideQ = (nint)blocksPerRow * 16;

        int r = r0;
        for (; r + 3 < r1; r += 4)
        {
            nint sc0 = (nint)r * blocksPerRow;
            nint sc1 = sc0 + blocksPerRow;
            nint sc2 = sc1 + blocksPerRow;
            nint sc3 = sc2 + blocksPerRow;
            byte* q0 = pQ2 + sc0 * 16;
            byte* q1 = q0 + rowStrideQ;
            byte* q2 = q1 + rowStrideQ;
            byte* q3 = q2 + rowStrideQ;

            Vector128<float> tot0 = Vector128<float>.Zero;
            Vector128<float> tot1 = Vector128<float>.Zero;
            Vector128<float> tot2 = Vector128<float>.Zero;
            Vector128<float> tot3 = Vector128<float>.Zero;

            for (int b = 0; b < blocksPerRow; b++)
            {
                float* xb = pX + ((nint)b << 6);
                nint qbOff = (nint)b * 16;

                Vector128<float> d0 = DotHtq2BlockAdvSimd(q0 + qbOff, xb, lut128, m0c, shuf0, shuf1, shuf2, shuf3, byteAdd);
                Vector128<float> d1 = DotHtq2BlockAdvSimd(q1 + qbOff, xb, lut128, m0c, shuf0, shuf1, shuf2, shuf3, byteAdd);
                Vector128<float> d2 = DotHtq2BlockAdvSimd(q2 + qbOff, xb, lut128, m0c, shuf0, shuf1, shuf2, shuf3, byteAdd);
                Vector128<float> d3 = DotHtq2BlockAdvSimd(q3 + qbOff, xb, lut128, m0c, shuf0, shuf1, shuf2, shuf3, byteAdd);

                Vector128<float> sc128 = ConvertFourHalfToSingleAdvSimd(
                    pScBits[sc0 + b], pScBits[sc1 + b], pScBits[sc2 + b], pScBits[sc3 + b]);

                tot0 = AdvSimd.FusedMultiplyAdd(tot0, d0, Vector128.Create(sc128.GetElement(0)));
                tot1 = AdvSimd.FusedMultiplyAdd(tot1, d1, Vector128.Create(sc128.GetElement(1)));
                tot2 = AdvSimd.FusedMultiplyAdd(tot2, d2, Vector128.Create(sc128.GetElement(2)));
                tot3 = AdvSimd.FusedMultiplyAdd(tot3, d3, Vector128.Create(sc128.GetElement(3)));
            }

            pY[r] = HorizontalSumAdvSimd(tot0);
            pY[r + 1] = HorizontalSumAdvSimd(tot1);
            pY[r + 2] = HorizontalSumAdvSimd(tot2);
            pY[r + 3] = HorizontalSumAdvSimd(tot3);
        }

        for (; r < r1; r++)
        {
            nint scBase = (nint)r * blocksPerRow;
            byte* qRow = pQ2 + scBase * 16;
            Vector128<float> tot = Vector128<float>.Zero;
            for (int b = 0; b < blocksPerRow; b++)
            {
                float* xb = pX + ((nint)b << 6);
                Vector128<float> d = DotHtq2BlockAdvSimd(qRow + (nint)b * 16, xb, lut128, m0c, shuf0, shuf1, shuf2, shuf3, byteAdd);
                ushort h = pScBits[scBase + b];
                float sc = ConvertFourHalfToSingleAdvSimd(h, h, h, h).ToScalar();
                tot = AdvSimd.FusedMultiplyAdd(tot, d, Vector128.Create(sc));
            }
            pY[r] = HorizontalSumAdvSimd(tot);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> LookupHtq3QuadAdvSimd(
        Vector128<uint> packed,
        Vector128<int> negShifts,
        Vector128<uint> vMask7,
        Vector128<uint> vByteRep,
        Vector128<uint> vByteAdd,
        Vector128<byte> vLut0,
        Vector128<byte> vLut1)
    {
        Vector128<uint> codes = AdvSimd.And(AdvSimd.ShiftLogical(packed, negShifts), vMask7);
        Vector128<uint> byteIdx = AdvSimd.Or(AdvSimd.Multiply(AdvSimd.ShiftLeftLogical(codes, 2), vByteRep), vByteAdd);
        return AdvSimd.Arm64.VectorTableLookup((vLut0, vLut1), byteIdx.AsByte()).AsSingle();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> DotHtq3BlockAdvSimd(
        byte* qb,
        float* xb,
        Vector128<byte> vLut0,
        Vector128<byte> vLut1,
        Vector128<int> vShiftsLo,
        Vector128<int> vShiftsHi,
        Vector128<int> vShifts7Lo,
        Vector128<int> vShifts7Hi,
        Vector128<uint> vMask7,
        Vector128<uint> vByteRep,
        Vector128<uint> vByteAdd)
    {
        // For g=0..6, [qb+g*3 .. qb+g*3+3] <= qb[21] < 24. For g=7, [qb+20 .. qb+23] stays strictly in-bounds.
        Vector128<uint> p0 = Vector128.Create(*(uint*)(qb + 0));
        Vector128<float> acc0 = AdvSimd.Multiply(LookupHtq3QuadAdvSimd(p0, vShiftsLo, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb));
        Vector128<float> acc1 = AdvSimd.Multiply(LookupHtq3QuadAdvSimd(p0, vShiftsHi, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 4));

        Vector128<uint> p1 = Vector128.Create(*(uint*)(qb + 3));
        acc0 = AdvSimd.FusedMultiplyAdd(acc0, LookupHtq3QuadAdvSimd(p1, vShiftsLo, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 8));
        acc1 = AdvSimd.FusedMultiplyAdd(acc1, LookupHtq3QuadAdvSimd(p1, vShiftsHi, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 12));

        Vector128<uint> p2 = Vector128.Create(*(uint*)(qb + 6));
        acc0 = AdvSimd.FusedMultiplyAdd(acc0, LookupHtq3QuadAdvSimd(p2, vShiftsLo, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 16));
        acc1 = AdvSimd.FusedMultiplyAdd(acc1, LookupHtq3QuadAdvSimd(p2, vShiftsHi, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 20));

        Vector128<uint> p3 = Vector128.Create(*(uint*)(qb + 9));
        acc0 = AdvSimd.FusedMultiplyAdd(acc0, LookupHtq3QuadAdvSimd(p3, vShiftsLo, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 24));
        acc1 = AdvSimd.FusedMultiplyAdd(acc1, LookupHtq3QuadAdvSimd(p3, vShiftsHi, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 28));

        Vector128<uint> p4 = Vector128.Create(*(uint*)(qb + 12));
        acc0 = AdvSimd.FusedMultiplyAdd(acc0, LookupHtq3QuadAdvSimd(p4, vShiftsLo, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 32));
        acc1 = AdvSimd.FusedMultiplyAdd(acc1, LookupHtq3QuadAdvSimd(p4, vShiftsHi, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 36));

        Vector128<uint> p5 = Vector128.Create(*(uint*)(qb + 15));
        acc0 = AdvSimd.FusedMultiplyAdd(acc0, LookupHtq3QuadAdvSimd(p5, vShiftsLo, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 40));
        acc1 = AdvSimd.FusedMultiplyAdd(acc1, LookupHtq3QuadAdvSimd(p5, vShiftsHi, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 44));

        Vector128<uint> p6 = Vector128.Create(*(uint*)(qb + 18));
        acc0 = AdvSimd.FusedMultiplyAdd(acc0, LookupHtq3QuadAdvSimd(p6, vShiftsLo, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 48));
        acc1 = AdvSimd.FusedMultiplyAdd(acc1, LookupHtq3QuadAdvSimd(p6, vShiftsHi, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 52));

        Vector128<uint> p7 = Vector128.Create(*(uint*)(qb + 20));
        acc0 = AdvSimd.FusedMultiplyAdd(acc0, LookupHtq3QuadAdvSimd(p7, vShifts7Lo, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 56));
        acc1 = AdvSimd.FusedMultiplyAdd(acc1, LookupHtq3QuadAdvSimd(p7, vShifts7Hi, vMask7, vByteRep, vByteAdd, vLut0, vLut1), Vector128.Load(xb + 60));

        return AdvSimd.Add(acc0, acc1);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GemvHtq3AdvSimdCore(byte* pQ3, Half* pSc, float* pX, float* pY, int r0, int r1, int blocksPerRow)
    {
        float[] lut = s_htq3Codebook;
        var vLut0 = Vector128.Create(lut[0], lut[1], lut[2], lut[3]).AsByte();
        var vLut1 = Vector128.Create(lut[4], lut[5], lut[6], lut[7]).AsByte();
        var vShiftsLo = Vector128.Create(0, -3, -6, -9);
        var vShiftsHi = Vector128.Create(-12, -15, -18, -21);
        var vShifts7Lo = Vector128.Create(-8, -11, -14, -17);
        var vShifts7Hi = Vector128.Create(-20, -23, -26, -29);
        var vMask7 = Vector128.Create(7u);
        var vByteRep = Vector128.Create(0x01010101u);
        var vByteAdd = Vector128.Create(0x03020100u);
        ushort* pScBits = (ushort*)pSc;
        nint rowStrideQ = (nint)blocksPerRow * 24;

        int r = r0;
        for (; r + 3 < r1; r += 4)
        {
            nint sc0 = (nint)r * blocksPerRow;
            nint sc1 = sc0 + blocksPerRow;
            nint sc2 = sc1 + blocksPerRow;
            nint sc3 = sc2 + blocksPerRow;
            byte* q0 = pQ3 + sc0 * 24;
            byte* q1 = q0 + rowStrideQ;
            byte* q2 = q1 + rowStrideQ;
            byte* q3 = q2 + rowStrideQ;

            Vector128<float> tot0 = Vector128<float>.Zero;
            Vector128<float> tot1 = Vector128<float>.Zero;
            Vector128<float> tot2 = Vector128<float>.Zero;
            Vector128<float> tot3 = Vector128<float>.Zero;

            for (int b = 0; b < blocksPerRow; b++)
            {
                float* xb = pX + ((nint)b << 6);
                nint qbOff = (nint)b * 24;

                Vector128<float> d0 = DotHtq3BlockAdvSimd(q0 + qbOff, xb, vLut0, vLut1, vShiftsLo, vShiftsHi, vShifts7Lo, vShifts7Hi, vMask7, vByteRep, vByteAdd);
                Vector128<float> d1 = DotHtq3BlockAdvSimd(q1 + qbOff, xb, vLut0, vLut1, vShiftsLo, vShiftsHi, vShifts7Lo, vShifts7Hi, vMask7, vByteRep, vByteAdd);
                Vector128<float> d2 = DotHtq3BlockAdvSimd(q2 + qbOff, xb, vLut0, vLut1, vShiftsLo, vShiftsHi, vShifts7Lo, vShifts7Hi, vMask7, vByteRep, vByteAdd);
                Vector128<float> d3 = DotHtq3BlockAdvSimd(q3 + qbOff, xb, vLut0, vLut1, vShiftsLo, vShiftsHi, vShifts7Lo, vShifts7Hi, vMask7, vByteRep, vByteAdd);

                Vector128<float> sc128 = ConvertFourHalfToSingleAdvSimd(
                    pScBits[sc0 + b], pScBits[sc1 + b], pScBits[sc2 + b], pScBits[sc3 + b]);

                tot0 = AdvSimd.FusedMultiplyAdd(tot0, d0, Vector128.Create(sc128.GetElement(0)));
                tot1 = AdvSimd.FusedMultiplyAdd(tot1, d1, Vector128.Create(sc128.GetElement(1)));
                tot2 = AdvSimd.FusedMultiplyAdd(tot2, d2, Vector128.Create(sc128.GetElement(2)));
                tot3 = AdvSimd.FusedMultiplyAdd(tot3, d3, Vector128.Create(sc128.GetElement(3)));
            }

            pY[r] = HorizontalSumAdvSimd(tot0);
            pY[r + 1] = HorizontalSumAdvSimd(tot1);
            pY[r + 2] = HorizontalSumAdvSimd(tot2);
            pY[r + 3] = HorizontalSumAdvSimd(tot3);
        }

        for (; r < r1; r++)
        {
            nint scBase = (nint)r * blocksPerRow;
            byte* qRow = pQ3 + scBase * 24;
            Vector128<float> tot = Vector128<float>.Zero;
            for (int b = 0; b < blocksPerRow; b++)
            {
                float* xb = pX + ((nint)b << 6);
                Vector128<float> d = DotHtq3BlockAdvSimd(qRow + (nint)b * 24, xb, vLut0, vLut1, vShiftsLo, vShiftsHi, vShifts7Lo, vShifts7Hi, vMask7, vByteRep, vByteAdd);
                ushort h = pScBits[scBase + b];
                float sc = ConvertFourHalfToSingleAdvSimd(h, h, h, h).ToScalar();
                tot = AdvSimd.FusedMultiplyAdd(tot, d, Vector128.Create(sc));
            }
            pY[r] = HorizontalSumAdvSimd(tot);
        }
    }
}
