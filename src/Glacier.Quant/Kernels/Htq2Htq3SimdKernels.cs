namespace Glacier.Quant.Kernels;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;

/// <summary>
/// High-throughput SIMD-accelerated Hadamard-rotated Gaussian 2-bit (HTQ2, 2.25 BPW) and
/// 3-bit (HTQ3, 3.25 BPW) SOA GEMV and bit-packing kernels matching <c>Glacier.Strix/include/strix/htq2_format.h</c>.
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
            if (parallelRows && rows >= 128)
            {
                nint qPtr = (nint)pQ2;
                nint sPtr = (nint)pSc;
                nint xPtr = (nint)pX;
                nint yPtr = (nint)pY;
                int workers = Math.Min(Environment.ProcessorCount, Math.Max(1, rows / 32));
                int chunk = (rows - 1) / workers + 1;
                Parallel.For(0, workers, w =>
                {
                    int r0 = w * chunk;
                    int r1 = Math.Min(rows, r0 + chunk);
                    if (r0 < r1)
                    {
                        if (useAvx2)
                            GemvHtq2Avx2Core((byte*)qPtr, (Half*)sPtr, (float*)xPtr, (float*)yPtr, r0, r1, blocksPerRow);
                        else
                            GemvHtq2ScalarCore((byte*)qPtr, (Half*)sPtr, (float*)xPtr, (float*)yPtr, r0, r1, blocksPerRow);
                    }
                });
            }
            else if (useAvx2)
            {
                GemvHtq2Avx2Core(pQ2, pSc, pX, pY, 0, rows, blocksPerRow);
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
            if (parallelRows && rows >= 128)
            {
                nint qPtr = (nint)pQ3;
                nint sPtr = (nint)pSc;
                nint xPtr = (nint)pX;
                nint yPtr = (nint)pY;
                int workers = Math.Min(Environment.ProcessorCount, Math.Max(1, rows / 32));
                int chunk = (rows - 1) / workers + 1;
                Parallel.For(0, workers, w =>
                {
                    int r0 = w * chunk;
                    int r1 = Math.Min(rows, r0 + chunk);
                    if (r0 < r1)
                    {
                        if (useAvx2)
                            GemvHtq3Avx2Core((byte*)qPtr, (Half*)sPtr, (float*)xPtr, (float*)yPtr, r0, r1, blocksPerRow);
                        else
                            GemvHtq3ScalarCore((byte*)qPtr, (Half*)sPtr, (float*)xPtr, (float*)yPtr, r0, r1, blocksPerRow);
                    }
                });
            }
            else if (useAvx2)
            {
                GemvHtq3Avx2Core(pQ3, pSc, pX, pY, 0, rows, blocksPerRow);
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
        ReadOnlySpan<float> lut = s_htq2Codebook;
        float c0 = lut[0], c1 = lut[1], c2 = lut[2], c3 = lut[3];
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
                float bsum = 0f;
                for (int j = 0; j < 16; j++)
                {
                    byte pk = qb[j];
                    int xOff = j << 2;
                    float w0 = (pk & 3) switch { 0 => c0, 1 => c1, 2 => c2, _ => c3 };
                    float w1 = ((pk >> 2) & 3) switch { 0 => c0, 1 => c1, 2 => c2, _ => c3 };
                    float w2 = ((pk >> 4) & 3) switch { 0 => c0, 1 => c1, 2 => c2, _ => c3 };
                    float w3 = (pk >> 6) switch { 0 => c0, 1 => c1, 2 => c2, _ => c3 };
                    bsum += w0 * xb[xOff] + w1 * xb[xOff + 1] + w2 * xb[xOff + 2] + w3 * xb[xOff + 3];
                }
                total += sc * bsum;
            }
            pY[r] = total;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GemvHtq2Avx2Core(byte* pQ2, Half* pSc, float* pX, float* pY, int r0, int r1, int blocksPerRow)
    {
        float[] lut = s_htq2Codebook;
        var vLut = Vector256.Create(lut[0], lut[1], lut[2], lut[3], lut[0], lut[1], lut[2], lut[3]);
        var vShifts = Vector256.Create(0u, 2u, 4u, 6u, 8u, 10u, 12u, 14u);
        var vMask = Vector256.Create(3);
        bool useFma = Fma.IsSupported;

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
                var bacc = Vector256<float>.Zero;

                for (int g = 0; g < 8; g++)
                {
                    int pk16 = qb[g * 2] | (qb[g * 2 + 1] << 8);
                    var idx = Avx2.And(Avx2.ShiftRightLogicalVariable(Vector256.Create(pk16), vShifts), vMask);
                    var w8 = Avx2.PermuteVar8x32(vLut, idx);
                    var x8 = Avx.LoadVector256(xb + (g << 3));
                    bacc = useFma
                        ? Fma.MultiplyAdd(w8, x8, bacc)
                        : Avx.Add(bacc, Avx.Multiply(w8, x8));
                }

                total += sc * HorizontalSum(bacc);
            }
            pY[r] = total;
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

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GemvHtq3Avx2Core(byte* pQ3, Half* pSc, float* pX, float* pY, int r0, int r1, int blocksPerRow)
    {
        float[] lut = s_htq3Codebook;
        var vLut = Vector256.Create(lut[0], lut[1], lut[2], lut[3], lut[4], lut[5], lut[6], lut[7]);
        var vShifts = Vector256.Create(0u, 3u, 6u, 9u, 12u, 15u, 18u, 21u);
        var vMask = Vector256.Create(7);
        bool useFma = Fma.IsSupported;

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
                var bacc = Vector256<float>.Zero;

                for (int g = 0; g < 8; g++)
                {
                    int qbOff = g * 3;
                    int packed24 = qb[qbOff] | (qb[qbOff + 1] << 8) | (qb[qbOff + 2] << 16);
                    var idx = Avx2.And(Avx2.ShiftRightLogicalVariable(Vector256.Create(packed24), vShifts), vMask);
                    var w8 = Avx2.PermuteVar8x32(vLut, idx);
                    var x8 = Avx.LoadVector256(xb + (g << 3));
                    bacc = useFma
                        ? Fma.MultiplyAdd(w8, x8, bacc)
                        : Avx.Add(bacc, Avx.Multiply(w8, x8));
                }

                total += sc * HorizontalSum(bacc);
            }
            pY[r] = total;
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
}
