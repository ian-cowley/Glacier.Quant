// <copyright file="QuantizedGemmInt8.cs" company="Glacier Software">
// Copyright (c) 2026 Glacier Software. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Glacier.Quant.Affine;

/// <summary>
/// Edge INT8 / UINT8 GEMM kernel with exact <see cref="int"/> (<c>int32</c>) accumulation
/// and Q0.31 fixed-point multiplier requantization (gemmlowp / TFLite compatible).
/// Dispatches across AVX-512 VNNI-INT8 (<c>AvxVnniInt8.V512</c>), AVX-VNNI (<c>AvxVnni</c>),
/// AVX2, ARM64 DotProduct (<c>Dp</c> / <c>AdvSimd.Arm64</c>), and scalar fallback.
/// </summary>
public static unsafe class QuantizedGemmInt8
{
    /// <summary>
    /// Decomposes a positive real multiplier <c>realMultiplier = (scaleA * scaleB) / scaleOut</c>
    /// into a Q0.31 fixed-point <paramref name="quantizedMultiplier"/> in <c>[2^30, 2^31 - 1]</c>
    /// and a binary <paramref name="shift"/> such that <c>realMultiplier ≈ (quantizedMultiplier / 2^31) * 2^shift</c>.
    /// </summary>
    public static void QuantizeMultiplier(double realMultiplier, out int quantizedMultiplier, out int shift)
    {
        if (!double.IsFinite(realMultiplier) || realMultiplier < 0.0)
            throw new ArgumentOutOfRangeException(nameof(realMultiplier), "Multiplier must be finite and non-negative.");

        if (realMultiplier == 0.0)
        {
            quantizedMultiplier = 0;
            shift = 0;
            return;
        }

        int exp = Math.ILogB(realMultiplier) + 1;
        double q = Math.ScaleB(realMultiplier, -exp);
        if (q >= 1.0)
        {
            q *= 0.5;
            exp++;
        }

        long qFixed = (long)Math.Round(q * (1L << 31), MidpointRounding.AwayFromZero);
        if (qFixed == (1L << 31))
        {
            qFixed >>= 1;
            exp++;
        }

        quantizedMultiplier = (int)qFixed;
        shift = exp;
    }

    /// <summary>
    /// Computes <c>round((x * quantizedMultiplier * 2^shift) / 2^31)</c> using exact integer arithmetic
    /// matching gemmlowp <c>SaturatingRoundingDoublingHighMul</c> and <c>RoundingDivideByPOT</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int MultiplyByQuantizedMultiplier(int x, int quantizedMultiplier, int shift)
    {
        int leftShift = shift > 0 ? shift : 0;
        int rightShift = shift < 0 ? -shift : 0;

        if (leftShift > 0)
        {
            long shifted = (long)x << Math.Min(leftShift, 31);
            int clamped = (int)Math.Clamp(shifted, int.MinValue, int.MaxValue);
            return SaturatingRoundingDoublingHighMul(clamped, quantizedMultiplier);
        }

        int highMul = SaturatingRoundingDoublingHighMul(x, quantizedMultiplier);
        return RoundingDivideByPOT(highMul, rightShift);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SaturatingRoundingDoublingHighMul(int a, int b)
    {
        if (a == int.MinValue && b == int.MinValue)
            return int.MaxValue;

        long ab = (long)a * b;
        long result = ab >= 0 ? (ab + (1L << 30)) >> 31 : -((-ab + (1L << 30)) >> 31);
        return (int)result;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int RoundingDivideByPOT(int x, int exponent)
    {
        if (exponent == 0) return x;
        if (exponent >= 32) return 0;

        int mask = (1 << exponent) - 1;
        int remainder = x & mask;
        int threshold = (mask >> 1) + (x < 0 ? 1 : 0);
        return (x >> exponent) + (remainder > threshold ? 1 : 0);
    }

    // =========================================================================
    // INT32 Accumulation Kernels
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MatMulInt8(
        ReadOnlySpan<sbyte> a,
        int zpA,
        ReadOnlySpan<sbyte> b,
        int zpB,
        Span<int> acc,
        int m,
        int n,
        int k,
        bool transposeB = false,
        ReadOnlySpan<int> bias = default)
    {
        ValidateMatMulArgs(a.Length, b.Length, acc.Length, m, n, k, bias);
        if (m == 0 || n == 0) return;

        if (!transposeB)
        {
            int packedLen = checked(n * k);
            sbyte[]? rentedB = packedLen > 16384 ? ArrayPool<sbyte>.Shared.Rent(packedLen) : null;
            Span<sbyte> packedB = rentedB != null ? rentedB.AsSpan(0, packedLen) : stackalloc sbyte[packedLen];
            try
            {
                PackTransposeSByte(b, packedB, k, n);
                MatMulInt8TransposedB(a, zpA, packedB, zpB, acc, m, n, k, bias);
            }
            finally
            {
                if (rentedB != null) ArrayPool<sbyte>.Shared.Return(rentedB);
            }
            return;
        }

        MatMulInt8TransposedB(a, zpA, b, zpB, acc, m, n, k, bias);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MatMulUInt8(
        ReadOnlySpan<byte> a,
        int zpA,
        ReadOnlySpan<byte> b,
        int zpB,
        Span<int> acc,
        int m,
        int n,
        int k,
        bool transposeB = false,
        ReadOnlySpan<int> bias = default)
    {
        ValidateMatMulArgs(a.Length, b.Length, acc.Length, m, n, k, bias);
        if (m == 0 || n == 0) return;

        if (!transposeB)
        {
            int packedLen = checked(n * k);
            byte[]? rentedB = packedLen > 16384 ? ArrayPool<byte>.Shared.Rent(packedLen) : null;
            Span<byte> packedB = rentedB != null ? rentedB.AsSpan(0, packedLen) : stackalloc byte[packedLen];
            try
            {
                PackTransposeByte(b, packedB, k, n);
                MatMulUInt8TransposedB(a, zpA, packedB, zpB, acc, m, n, k, bias);
            }
            finally
            {
                if (rentedB != null) ArrayPool<byte>.Shared.Return(rentedB);
            }
            return;
        }

        MatMulUInt8TransposedB(a, zpA, b, zpB, acc, m, n, k, bias);
    }

    private static void MatMulInt8TransposedB(
        ReadOnlySpan<sbyte> a,
        int zpA,
        ReadOnlySpan<sbyte> bTransposed,
        int zpB,
        Span<int> acc,
        int m,
        int n,
        int k,
        ReadOnlySpan<int> bias)
    {
        // Algebraic decomposition: sum_p (a - zpA)(b - zpB) = sum_p a*b - zpB*sumA - zpA*sumB + k*zpA*zpB
        int[]? rentedSumA = m > 256 ? ArrayPool<int>.Shared.Rent(m) : null;
        int[]? rentedSumB = n > 256 ? ArrayPool<int>.Shared.Rent(n) : null;
        Span<int> sumA = rentedSumA != null ? rentedSumA.AsSpan(0, m) : stackalloc int[m];
        Span<int> sumB = rentedSumB != null ? rentedSumB.AsSpan(0, n) : stackalloc int[n];

        try
        {
            fixed (sbyte* pA = a)
            fixed (sbyte* pB = bTransposed)
            fixed (int* pAcc = acc)
            fixed (int* pSumA = sumA)
            fixed (int* pSumB = sumB)
            {
                if (zpB != 0)
                {
                    for (int i = 0; i < m; i++)
                        pSumA[i] = SumSByteRow(pA + i * k, k);
                }
                else
                {
                    sumA.Clear();
                }

                bool useAvxVnniBias = !AvxVnniInt8.V512.IsSupported && !AvxVnniInt8.IsSupported && AvxVnni.IsSupported && k >= 32;
                bool needSumB = zpA != 0 || useAvxVnniBias;
                if (needSumB)
                {
                    for (int j = 0; j < n; j++)
                        pSumB[j] = SumSByteRow(pB + j * k, k);
                }
                else
                {
                    sumB.Clear();
                }

                int kZp = unchecked(k * zpA * zpB);
                int effectiveZpA = useAvxVnniBias ? unchecked(zpA + 128) : zpA;

                for (int i = 0; i < m; i++)
                {
                    sbyte* rowA = pA + i * k;
                    int zpTermRow = unchecked(kZp - zpB * pSumA[i]);
                    int* accRow = pAcc + i * n;

                    for (int j = 0; j < n; j++)
                    {
                        sbyte* rowB = pB + j * k;
                        int rawDot = RawDotInt8(rowA, rowB, k);
                        int val = unchecked(rawDot + zpTermRow - effectiveZpA * pSumB[j]);
                        if (!bias.IsEmpty) val = unchecked(val + bias[j]);
                        accRow[j] = val;
                    }
                }
            }
        }
        finally
        {
            if (rentedSumA != null) ArrayPool<int>.Shared.Return(rentedSumA);
            if (rentedSumB != null) ArrayPool<int>.Shared.Return(rentedSumB);
        }
    }

    private static void MatMulUInt8TransposedB(
        ReadOnlySpan<byte> a,
        int zpA,
        ReadOnlySpan<byte> bTransposed,
        int zpB,
        Span<int> acc,
        int m,
        int n,
        int k,
        ReadOnlySpan<int> bias)
    {
        int[]? rentedSumA = m > 256 ? ArrayPool<int>.Shared.Rent(m) : null;
        int[]? rentedSumB = n > 256 ? ArrayPool<int>.Shared.Rent(n) : null;
        Span<int> sumA = rentedSumA != null ? rentedSumA.AsSpan(0, m) : stackalloc int[m];
        Span<int> sumB = rentedSumB != null ? rentedSumB.AsSpan(0, n) : stackalloc int[n];

        try
        {
            fixed (byte* pA = a)
            fixed (byte* pB = bTransposed)
            fixed (int* pAcc = acc)
            fixed (int* pSumA = sumA)
            fixed (int* pSumB = sumB)
            {
                bool useAvxVnniBias = !AvxVnniInt8.V512.IsSupported && !AvxVnniInt8.IsSupported && AvxVnni.IsSupported && k >= 32;
                bool needSumA = zpB != 0 || useAvxVnniBias;
                if (needSumA)
                {
                    for (int i = 0; i < m; i++)
                        pSumA[i] = SumByteRow(pA + i * k, k);
                }
                else
                {
                    sumA.Clear();
                }

                if (zpA != 0)
                {
                    for (int j = 0; j < n; j++)
                        pSumB[j] = SumByteRow(pB + j * k, k);
                }
                else
                {
                    sumB.Clear();
                }

                int kZp = unchecked(k * zpA * zpB);
                int effectiveZpB = useAvxVnniBias ? unchecked(zpB - 128) : zpB;

                for (int i = 0; i < m; i++)
                {
                    byte* rowA = pA + i * k;
                    int zpTermRow = unchecked(kZp - effectiveZpB * pSumA[i]);
                    int* accRow = pAcc + i * n;

                    for (int j = 0; j < n; j++)
                    {
                        byte* rowB = pB + j * k;
                        int rawDot = RawDotUInt8(rowA, rowB, k);
                        int val = unchecked(rawDot + zpTermRow - zpA * pSumB[j]);
                        if (!bias.IsEmpty) val = unchecked(val + bias[j]);
                        accRow[j] = val;
                    }
                }
            }
        }
        finally
        {
            if (rentedSumA != null) ArrayPool<int>.Shared.Return(rentedSumA);
            if (rentedSumB != null) ArrayPool<int>.Shared.Return(rentedSumB);
        }
    }

    // =========================================================================
    // Fused MatMul + Vectorized Fixed-Point Multiplier Requantization
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MatMulRequantizeInt8(
        ReadOnlySpan<sbyte> a,
        AffineQuantParams qA,
        ReadOnlySpan<sbyte> b,
        AffineQuantParams qB,
        Span<sbyte> c,
        AffineQuantParams qC,
        int m,
        int n,
        int k,
        bool transposeB = false,
        ReadOnlySpan<int> bias = default,
        int? clampMin = null,
        int? clampMax = null)
    {
        ArgumentNullException.ThrowIfNull(qA);
        ArgumentNullException.ThrowIfNull(qB);
        ArgumentNullException.ThrowIfNull(qC);
        if (qA.DataType != AffineQuantDataType.Int8 || qB.DataType != AffineQuantDataType.Int8 || qC.DataType != AffineQuantDataType.Int8)
            throw new ArgumentException("All QuantParams must be Int8 for MatMulRequantizeInt8.");

        ValidateMatMulArgs(a.Length, b.Length, c.Length, m, n, k, bias);
        if (m == 0 || n == 0) return;

        bool perChannelB = qB.IsPerChannel;
        if (perChannelB && qB.ChannelCount != n)
            throw new ArgumentException($"Per-channel qB length ({qB.ChannelCount}) must match output columns N ({n}).", nameof(qB));

        int outMin = Math.Max(qC.QuantMin, clampMin ?? qC.QuantMin);
        int outMax = Math.Min(qC.QuantMax, clampMax ?? qC.QuantMax);

        // Hoist per-channel multipliers & shifts out of inner loops (stackalloc when n <= 256).
        int[]? rentedMult = n > 256 ? ArrayPool<int>.Shared.Rent(n) : null;
        int[]? rentedLeft = n > 256 ? ArrayPool<int>.Shared.Rent(n) : null;
        int[]? rentedRight = n > 256 ? ArrayPool<int>.Shared.Rent(n) : null;
        Span<int> qMults = rentedMult != null ? rentedMult.AsSpan(0, n) : stackalloc int[n];
        Span<int> qLeftShifts = rentedLeft != null ? rentedLeft.AsSpan(0, n) : stackalloc int[n];
        Span<int> qRightShifts = rentedRight != null ? rentedRight.AsSpan(0, n) : stackalloc int[n];

        int accLen = checked(m * n);
        int[]? rentedAcc = accLen > 4096 ? ArrayPool<int>.Shared.Rent(accLen) : null;
        Span<int> acc = rentedAcc != null ? rentedAcc.AsSpan(0, accLen) : stackalloc int[accLen];

        int[]? rentedSumB = n > 256 ? ArrayPool<int>.Shared.Rent(n) : null;
        Span<int> sumB = rentedSumB != null ? rentedSumB.AsSpan(0, n) : stackalloc int[n];

        int packLen = transposeB ? 0 : checked(n * k);
        sbyte[]? rentedPackB = (!transposeB && packLen > 16384) ? ArrayPool<sbyte>.Shared.Rent(packLen) : null;
        Span<sbyte> packSpan = (!transposeB && packLen <= 16384) ? stackalloc sbyte[packLen] : (rentedPackB != null ? rentedPackB.AsSpan(0, packLen) : default);

        try
        {
            PrecomputeMultipliers(qA.Scale, qB.Scales, qC.Scale, perChannelB, n, qMults, qLeftShifts, qRightShifts);

            if (!transposeB)
            {
                PackTransposeSByte(b, packSpan, k, n);
            }

            if (!perChannelB)
            {
                MatMulInt8TransposedB(a, qA.ZeroPoint, transposeB ? b : packSpan, qB.ZeroPoint, acc, m, n, k, bias);
            }
            else
            {
                ComputeMatMulInt8PerChannelB(a, qA.ZeroPoint, transposeB ? b : packSpan, qB.ZeroPoints, acc, sumB, m, n, k, bias);
            }

            RequantizeToInt8(acc, c, m, n, qMults, qLeftShifts, qRightShifts, qC.ZeroPoint, outMin, outMax);
        }
        finally
        {
            if (rentedPackB != null) ArrayPool<sbyte>.Shared.Return(rentedPackB);
            if (rentedSumB != null) ArrayPool<int>.Shared.Return(rentedSumB);
            if (rentedAcc != null) ArrayPool<int>.Shared.Return(rentedAcc);
            if (rentedRight != null) ArrayPool<int>.Shared.Return(rentedRight);
            if (rentedLeft != null) ArrayPool<int>.Shared.Return(rentedLeft);
            if (rentedMult != null) ArrayPool<int>.Shared.Return(rentedMult);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MatMulRequantizeUInt8(
        ReadOnlySpan<byte> a,
        AffineQuantParams qA,
        ReadOnlySpan<byte> b,
        AffineQuantParams qB,
        Span<byte> c,
        AffineQuantParams qC,
        int m,
        int n,
        int k,
        bool transposeB = false,
        ReadOnlySpan<int> bias = default,
        int? clampMin = null,
        int? clampMax = null)
    {
        ArgumentNullException.ThrowIfNull(qA);
        ArgumentNullException.ThrowIfNull(qB);
        ArgumentNullException.ThrowIfNull(qC);
        if (qA.DataType != AffineQuantDataType.UInt8 || qB.DataType != AffineQuantDataType.UInt8 || qC.DataType != AffineQuantDataType.UInt8)
            throw new ArgumentException("All QuantParams must be UInt8 for MatMulRequantizeUInt8.");

        ValidateMatMulArgs(a.Length, b.Length, c.Length, m, n, k, bias);
        if (m == 0 || n == 0) return;

        bool perChannelB = qB.IsPerChannel;
        if (perChannelB && qB.ChannelCount != n)
            throw new ArgumentException($"Per-channel qB length ({qB.ChannelCount}) must match output columns N ({n}).", nameof(qB));

        int outMin = Math.Max(qC.QuantMin, clampMin ?? qC.QuantMin);
        int outMax = Math.Min(qC.QuantMax, clampMax ?? qC.QuantMax);

        int[]? rentedMult = n > 256 ? ArrayPool<int>.Shared.Rent(n) : null;
        int[]? rentedLeft = n > 256 ? ArrayPool<int>.Shared.Rent(n) : null;
        int[]? rentedRight = n > 256 ? ArrayPool<int>.Shared.Rent(n) : null;
        Span<int> qMults = rentedMult != null ? rentedMult.AsSpan(0, n) : stackalloc int[n];
        Span<int> qLeftShifts = rentedLeft != null ? rentedLeft.AsSpan(0, n) : stackalloc int[n];
        Span<int> qRightShifts = rentedRight != null ? rentedRight.AsSpan(0, n) : stackalloc int[n];

        int accLen = checked(m * n);
        int[]? rentedAcc = accLen > 4096 ? ArrayPool<int>.Shared.Rent(accLen) : null;
        Span<int> acc = rentedAcc != null ? rentedAcc.AsSpan(0, accLen) : stackalloc int[accLen];

        int[]? rentedSumB = n > 256 ? ArrayPool<int>.Shared.Rent(n) : null;
        Span<int> sumB = rentedSumB != null ? rentedSumB.AsSpan(0, n) : stackalloc int[n];

        int packLen = transposeB ? 0 : checked(n * k);
        byte[]? rentedPackB = (!transposeB && packLen > 16384) ? ArrayPool<byte>.Shared.Rent(packLen) : null;
        Span<byte> packSpan = (!transposeB && packLen <= 16384) ? stackalloc byte[packLen] : (rentedPackB != null ? rentedPackB.AsSpan(0, packLen) : default);

        try
        {
            PrecomputeMultipliers(qA.Scale, qB.Scales, qC.Scale, perChannelB, n, qMults, qLeftShifts, qRightShifts);

            if (!transposeB)
            {
                PackTransposeByte(b, packSpan, k, n);
            }

            if (!perChannelB)
            {
                MatMulUInt8TransposedB(a, qA.ZeroPoint, transposeB ? b : packSpan, qB.ZeroPoint, acc, m, n, k, bias);
            }
            else
            {
                ComputeMatMulUInt8PerChannelB(a, qA.ZeroPoint, transposeB ? b : packSpan, qB.ZeroPoints, acc, sumB, m, n, k, bias);
            }

            RequantizeToUInt8(acc, c, m, n, qMults, qLeftShifts, qRightShifts, qC.ZeroPoint, outMin, outMax);
        }
        finally
        {
            if (rentedPackB != null) ArrayPool<byte>.Shared.Return(rentedPackB);
            if (rentedSumB != null) ArrayPool<int>.Shared.Return(rentedSumB);
            if (rentedAcc != null) ArrayPool<int>.Shared.Return(rentedAcc);
            if (rentedRight != null) ArrayPool<int>.Shared.Return(rentedRight);
            if (rentedLeft != null) ArrayPool<int>.Shared.Return(rentedLeft);
            if (rentedMult != null) ArrayPool<int>.Shared.Return(rentedMult);
        }
    }

    // =========================================================================
    // Scalar Reference Kernels (for verification & non-SIMD fallback)
    // =========================================================================

    internal static void MatMulInt8Scalar(
        ReadOnlySpan<sbyte> a,
        int zpA,
        ReadOnlySpan<sbyte> b,
        int zpB,
        Span<int> acc,
        int m,
        int n,
        int k,
        bool transposeB = false,
        ReadOnlySpan<int> bias = default)
    {
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                int sum = 0;
                for (int p = 0; p < k; p++)
                {
                    int bVal = transposeB ? b[j * k + p] : b[p * n + j];
                    sum += (a[i * k + p] - zpA) * (bVal - zpB);
                }
                if (!bias.IsEmpty) sum += bias[j];
                acc[i * n + j] = sum;
            }
        }
    }

    internal static void MatMulUInt8Scalar(
        ReadOnlySpan<byte> a,
        int zpA,
        ReadOnlySpan<byte> b,
        int zpB,
        Span<int> acc,
        int m,
        int n,
        int k,
        bool transposeB = false,
        ReadOnlySpan<int> bias = default)
    {
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                int sum = 0;
                for (int p = 0; p < k; p++)
                {
                    int bVal = transposeB ? b[j * k + p] : b[p * n + j];
                    sum += (a[i * k + p] - zpA) * (bVal - zpB);
                }
                if (!bias.IsEmpty) sum += bias[j];
                acc[i * n + j] = sum;
            }
        }
    }

    internal static void MatMulRequantizeInt8Scalar(
        ReadOnlySpan<sbyte> a,
        AffineQuantParams qA,
        ReadOnlySpan<sbyte> b,
        AffineQuantParams qB,
        Span<sbyte> c,
        AffineQuantParams qC,
        int m,
        int n,
        int k,
        bool transposeB = false,
        ReadOnlySpan<int> bias = default,
        int? clampMin = null,
        int? clampMax = null)
    {
        bool perChannelB = qB.IsPerChannel;
        int outMin = Math.Max(qC.QuantMin, clampMin ?? qC.QuantMin);
        int outMax = Math.Min(qC.QuantMax, clampMax ?? qC.QuantMax);

        int[] qMults = new int[perChannelB ? n : 1];
        int[] qShifts = new int[perChannelB ? n : 1];
        for (int j = 0; j < qMults.Length; j++)
        {
            double realMult = ((double)qA.Scale * qB.Scales[j]) / qC.Scale;
            QuantizeMultiplier(realMult, out qMults[j], out qShifts[j]);
        }

        int zpA = qA.ZeroPoint;
        int zpC = qC.ZeroPoint;

        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                int zpB = perChannelB ? qB.ZeroPoints[j] : qB.ZeroPoint;
                int accVal = 0;
                for (int p = 0; p < k; p++)
                {
                    int bVal = transposeB ? b[j * k + p] : b[p * n + j];
                    accVal += (a[i * k + p] - zpA) * (bVal - zpB);
                }
                if (!bias.IsEmpty) accVal += bias[j];

                int multIdx = perChannelB ? j : 0;
                int scaled = MultiplyByQuantizedMultiplier(accVal, qMults[multIdx], qShifts[multIdx]) + zpC;
                c[i * n + j] = (sbyte)Math.Clamp(scaled, outMin, outMax);
            }
        }
    }

    internal static void MatMulRequantizeUInt8Scalar(
        ReadOnlySpan<byte> a,
        AffineQuantParams qA,
        ReadOnlySpan<byte> b,
        AffineQuantParams qB,
        Span<byte> c,
        AffineQuantParams qC,
        int m,
        int n,
        int k,
        bool transposeB = false,
        ReadOnlySpan<int> bias = default,
        int? clampMin = null,
        int? clampMax = null)
    {
        bool perChannelB = qB.IsPerChannel;
        int outMin = Math.Max(qC.QuantMin, clampMin ?? qC.QuantMin);
        int outMax = Math.Min(qC.QuantMax, clampMax ?? qC.QuantMax);

        int[] qMults = new int[perChannelB ? n : 1];
        int[] qShifts = new int[perChannelB ? n : 1];
        for (int j = 0; j < qMults.Length; j++)
        {
            double realMult = ((double)qA.Scale * qB.Scales[j]) / qC.Scale;
            QuantizeMultiplier(realMult, out qMults[j], out qShifts[j]);
        }

        int zpA = qA.ZeroPoint;
        int zpC = qC.ZeroPoint;

        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                int zpB = perChannelB ? qB.ZeroPoints[j] : qB.ZeroPoint;
                int accVal = 0;
                for (int p = 0; p < k; p++)
                {
                    int bVal = transposeB ? b[j * k + p] : b[p * n + j];
                    accVal += (a[i * k + p] - zpA) * (bVal - zpB);
                }
                if (!bias.IsEmpty) accVal += bias[j];

                int multIdx = perChannelB ? j : 0;
                int scaled = MultiplyByQuantizedMultiplier(accVal, qMults[multIdx], qShifts[multIdx]) + zpC;
                c[i * n + j] = (byte)Math.Clamp(scaled, outMin, outMax);
            }
        }
    }

    // =========================================================================
    // Per-Channel Accumulation Helpers
    // =========================================================================

    private static void ComputeMatMulInt8PerChannelB(
        ReadOnlySpan<sbyte> a,
        int zpA,
        ReadOnlySpan<sbyte> bTransposed,
        int[] zpBs,
        Span<int> acc,
        Span<int> sumB,
        int m,
        int n,
        int k,
        ReadOnlySpan<int> bias)
    {
        fixed (sbyte* pA = a)
        fixed (sbyte* pB = bTransposed)
        fixed (int* pAcc = acc)
        fixed (int* pSumB = sumB)
        fixed (int* pZpB = zpBs)
        {
            bool useAvxVnniBias = !AvxVnniInt8.V512.IsSupported && !AvxVnniInt8.IsSupported && AvxVnni.IsSupported && k >= 32;
            bool needSumB = zpA != 0 || useAvxVnniBias;
            if (needSumB)
            {
                for (int j = 0; j < n; j++)
                    pSumB[j] = SumSByteRow(pB + j * k, k);
            }
            else
            {
                sumB.Clear();
            }

            int effectiveZpA = useAvxVnniBias ? unchecked(zpA + 128) : zpA;

            for (int i = 0; i < m; i++)
            {
                sbyte* rowA = pA + i * k;
                int sumA = SumSByteRow(rowA, k);
                int* accRow = pAcc + i * n;

                for (int j = 0; j < n; j++)
                {
                    int zpB = pZpB[j];
                    int rawDot = RawDotInt8(rowA, pB + j * k, k);
                    int val = unchecked(rawDot - zpB * sumA - effectiveZpA * pSumB[j] + k * zpA * zpB);
                    if (!bias.IsEmpty) val = unchecked(val + bias[j]);
                    accRow[j] = val;
                }
            }
        }
    }

    private static void ComputeMatMulUInt8PerChannelB(
        ReadOnlySpan<byte> a,
        int zpA,
        ReadOnlySpan<byte> bTransposed,
        int[] zpBs,
        Span<int> acc,
        Span<int> sumB,
        int m,
        int n,
        int k,
        ReadOnlySpan<int> bias)
    {
        fixed (byte* pA = a)
        fixed (byte* pB = bTransposed)
        fixed (int* pAcc = acc)
        fixed (int* pSumB = sumB)
        fixed (int* pZpB = zpBs)
        {
            if (zpA != 0)
            {
                for (int j = 0; j < n; j++)
                    pSumB[j] = SumByteRow(pB + j * k, k);
            }
            else
            {
                sumB.Clear();
            }

            bool vnniBiasB = !AvxVnniInt8.V512.IsSupported && !AvxVnniInt8.IsSupported && AvxVnni.IsSupported && k >= 32;

            for (int i = 0; i < m; i++)
            {
                byte* rowA = pA + i * k;
                int sumA = SumByteRow(rowA, k);
                int* accRow = pAcc + i * n;

                for (int j = 0; j < n; j++)
                {
                    int zpB = pZpB[j];
                    int effectiveZpB = vnniBiasB ? unchecked(zpB - 128) : zpB;
                    int rawDot = RawDotUInt8(rowA, pB + j * k, k);
                    int val = unchecked(rawDot - effectiveZpB * sumA - zpA * pSumB[j] + k * zpA * zpB);
                    if (!bias.IsEmpty) val = unchecked(val + bias[j]);
                    accRow[j] = val;
                }
            }
        }
    }

    // =========================================================================
    // Vectorized Requantization (AVX2 + Scalar Tail)
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PrecomputeMultipliers(
        float scaleA,
        float[] scalesB,
        float scaleC,
        bool perChannelB,
        int n,
        Span<int> qMults,
        Span<int> qLeftShifts,
        Span<int> qRightShifts)
    {
        if (!perChannelB)
        {
            double realMult = ((double)scaleA * scalesB[0]) / scaleC;
            QuantizeMultiplier(realMult, out int mult, out int shift);
            int left = shift > 0 ? Math.Min(shift, 31) : 0;
            int right = shift < 0 ? -shift : 0;
            qMults.Fill(mult);
            qLeftShifts.Fill(left);
            qRightShifts.Fill(right);
            return;
        }

        for (int j = 0; j < n; j++)
        {
            double realMult = ((double)scaleA * scalesB[j]) / scaleC;
            QuantizeMultiplier(realMult, out int mult, out int shift);
            qMults[j] = mult;
            qLeftShifts[j] = shift > 0 ? Math.Min(shift, 31) : 0;
            qRightShifts[j] = shift < 0 ? -shift : 0;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RequantizeToInt8(
        ReadOnlySpan<int> acc,
        Span<sbyte> c,
        int m,
        int n,
        ReadOnlySpan<int> qMults,
        ReadOnlySpan<int> qLeftShifts,
        ReadOnlySpan<int> qRightShifts,
        int zpC,
        int outMin,
        int outMax)
    {
        fixed (int* pAcc = acc)
        fixed (sbyte* pC = c)
        fixed (int* pMult = qMults)
        fixed (int* pLeft = qLeftShifts)
        fixed (int* pRight = qRightShifts)
        {
            var vZpC = Vector256.Create(zpC);
            var vMin = Vector256.Create(outMin);
            var vMax = Vector256.Create(outMax);

            for (int i = 0; i < m; i++)
            {
                int* accRow = pAcc + i * n;
                sbyte* cRow = pC + i * n;
                int j = 0;

                if (Avx2.IsSupported && n >= 8)
                {
                    for (; j <= n - 8; j += 8)
                    {
                        var vScaled = Requantize8Avx2(
                            Vector256.Load(accRow + j),
                            Vector256.Load(pMult + j),
                            Vector256.Load(pLeft + j),
                            Vector256.Load(pRight + j));

                        var vClamped = Vector256.Min(Vector256.Max(Vector256.Add(vScaled, vZpC), vMin), vMax);
                        var p16 = Sse2.PackSignedSaturate(vClamped.GetLower(), vClamped.GetUpper());
                        var p8 = Sse2.PackSignedSaturate(p16, p16);
                        *(long*)(cRow + j) = p8.AsInt64().GetElement(0);
                    }
                }

                for (; j < n; j++)
                {
                    int shift = pLeft[j] > 0 ? pLeft[j] : -pRight[j];
                    int val = MultiplyByQuantizedMultiplier(accRow[j], pMult[j], shift) + zpC;
                    cRow[j] = (sbyte)Math.Clamp(val, outMin, outMax);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RequantizeToUInt8(
        ReadOnlySpan<int> acc,
        Span<byte> c,
        int m,
        int n,
        ReadOnlySpan<int> qMults,
        ReadOnlySpan<int> qLeftShifts,
        ReadOnlySpan<int> qRightShifts,
        int zpC,
        int outMin,
        int outMax)
    {
        fixed (int* pAcc = acc)
        fixed (byte* pC = c)
        fixed (int* pMult = qMults)
        fixed (int* pLeft = qLeftShifts)
        fixed (int* pRight = qRightShifts)
        {
            var vZpC = Vector256.Create(zpC);
            var vMin = Vector256.Create(outMin);
            var vMax = Vector256.Create(outMax);

            for (int i = 0; i < m; i++)
            {
                int* accRow = pAcc + i * n;
                byte* cRow = pC + i * n;
                int j = 0;

                if (Avx2.IsSupported && n >= 8)
                {
                    for (; j <= n - 8; j += 8)
                    {
                        var vScaled = Requantize8Avx2(
                            Vector256.Load(accRow + j),
                            Vector256.Load(pMult + j),
                            Vector256.Load(pLeft + j),
                            Vector256.Load(pRight + j));

                        var vClamped = Vector256.Min(Vector256.Max(Vector256.Add(vScaled, vZpC), vMin), vMax);
                        var p16 = Sse2.PackSignedSaturate(vClamped.GetLower(), vClamped.GetUpper());
                        var p8 = Sse2.PackUnsignedSaturate(p16, p16);
                        *(ulong*)(cRow + j) = p8.AsUInt64().GetElement(0);
                    }
                }

                for (; j < n; j++)
                {
                    int shift = pLeft[j] > 0 ? pLeft[j] : -pRight[j];
                    int val = MultiplyByQuantizedMultiplier(accRow[j], pMult[j], shift) + zpC;
                    cRow[j] = (byte)Math.Clamp(val, outMin, outMax);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Requantize8Avx2(
        Vector256<int> vX,
        Vector256<int> vMult,
        Vector256<int> vLeftShift,
        Vector256<int> vRightShift)
    {
        // Step 1: Apply left shift (clamped to int32 bounds) on even/odd 64-bit lanes.
        var vMinInt32 = Vector256.Create((long)int.MinValue);
        var vMaxInt32 = Vector256.Create((long)int.MaxValue);
        var vRoundConst = Vector256.Create(1L << 30);

        var xEven64 = Avx2.ConvertToVector256Int64(vX.GetLower());
        var xOdd64 = Avx2.ConvertToVector256Int64(vX.GetUpper());
        // Wait: ConvertToVector256Int64 expands the lower 4 elements [0,1,2,3], NOT even lanes [0,2,4,6]!
        // Let's keep lanes [0,1,2,3] in lo64 and [4,5,6,7] in hi64 so everything aligns cleanly!
        var mLo64 = Avx2.ConvertToVector256Int64(vMult.GetLower());
        var mHi64 = Avx2.ConvertToVector256Int64(vMult.GetUpper());
        var lLo64 = Avx2.ConvertToVector256Int64(vLeftShift.GetLower()).AsUInt64();
        var lHi64 = Avx2.ConvertToVector256Int64(vLeftShift.GetUpper()).AsUInt64();

        xEven64 = Avx2.ShiftLeftLogicalVariable(xEven64, lLo64);
        xOdd64 = Avx2.ShiftLeftLogicalVariable(xOdd64, lHi64);

        xEven64 = ClampInt64ToInt32(xEven64, vMinInt32, vMaxInt32);
        xOdd64 = ClampInt64ToInt32(xOdd64, vMinInt32, vMaxInt32);

        // SaturatingRoundingDoublingHighMul in 64-bit for lo4 [0..3] and hi4 [4..7]
        var prodLo = Avx2.Multiply(xEven64.AsInt32(), mLo64.AsInt32());
        var prodHi = Avx2.Multiply(xOdd64.AsInt32(), mHi64.AsInt32());

        var hmLo = RoundingDoublingHighMul4(prodLo, vRoundConst, vMaxInt32);
        var hmHi = RoundingDoublingHighMul4(prodHi, vRoundConst, vMaxInt32);

        // Pack 4+4 lower-32-bit ints from hmLo/hmHi back into Vector256<int> [0..7]
        var packed = PackLoHi64ToInt32(hmLo, hmHi);

        // Step 2: RoundingDivideByPOT per lane using vRightShift
        var uRight = vRightShift.AsUInt32();
        var vOne = Vector256.Create(1u);
        var vMask = Vector256.Subtract(Avx2.ShiftLeftLogicalVariable(vOne, uRight).AsInt32(), Vector256.Create(1));
        var vRemainder = Vector256.BitwiseAnd(packed, vMask);
        var vIsNeg = Avx2.ShiftRightArithmetic(packed, 31); // -1 if < 0, 0 if >= 0
        var vThreshold = Vector256.Subtract(Avx2.ShiftRightArithmetic(vMask, 1), vIsNeg);
        var vRoundUp = Vector256.BitwiseAnd(Avx2.CompareGreaterThan(vRemainder, vThreshold), Vector256.Create(1));
        var vDiv = Vector256.Add(Avx2.ShiftRightArithmeticVariable(packed, uRight), vRoundUp);

        // Guard rightShift >= 32 -> 0
        var vLt32 = Avx2.CompareGreaterThan(Vector256.Create(32), vRightShift);
        return Vector256.BitwiseAnd(vDiv, vLt32);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<long> ClampInt64ToInt32(Vector256<long> v, Vector256<long> min32, Vector256<long> max32)
    {
        var tooLow = Avx2.CompareGreaterThan(min32, v);
        v = Vector256.ConditionalSelect(tooLow, min32, v);
        var tooHigh = Avx2.CompareGreaterThan(v, max32);
        return Vector256.ConditionalSelect(tooHigh, max32, v);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<long> RoundingDoublingHighMul4(
        Vector256<long> ab,
        Vector256<long> roundConst,
        Vector256<long> maxInt32)
    {
        var negMask = Avx2.CompareGreaterThan(Vector256<long>.Zero, ab);
        var absAb = Vector256.Subtract(Vector256.Xor(ab, negMask), negMask);
        var shifted = Avx2.ShiftRightLogical(Vector256.Add(absAb, roundConst), 31);
        var tooHigh = Avx2.CompareGreaterThan(shifted, maxInt32);
        shifted = Vector256.ConditionalSelect(tooHigh, maxInt32, shifted);
        return Vector256.Subtract(Vector256.Xor(shifted, negMask), negMask);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> PackLoHi64ToInt32(Vector256<long> lo4, Vector256<long> hi4)
    {
        // lo4 has valid int32 in slots 0, 2, 4, 6; hi4 has valid int32 in slots 0, 2, 4, 6.
        // Shuffle within 128-bit lanes: [0, 2, 0, 2] -> low 64 bits of each 128-bit lane hold [a0, a1] and [a2, a3].
        var loShuf = Avx2.Shuffle(lo4.AsInt32(), 0b10_00_10_00); // [0,2,0,2 | 4,6,4,6]
        var hiShuf = Avx2.Shuffle(hi4.AsInt32(), 0b10_00_10_00); // [0,2,0,2 | 4,6,4,6]
        var loPerm = Avx2.Permute4x64(loShuf.AsInt64(), 0b11_01_10_00).AsInt32(); // [0,2, 4,6 | ...]
        var hiPerm = Avx2.Permute4x64(hiShuf.AsInt64(), 0b11_01_10_00).AsInt32(); // [0,2, 4,6 | ...]
        return Avx2.Permute2x128(loPerm, hiPerm, 0x20); // low 128 of loPerm + low 128 of hiPerm
    }

    // =========================================================================
    // Raw Dot-Product Kernels (AVX-512 VNNI-INT8 -> AVX-VNNI -> AVX2 -> ARM64 Dp/AdvSimd -> Scalar)
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int RawDotInt8(sbyte* a, sbyte* b, int k)
    {
        int sum = 0;
        int p = 0;

        if (AvxVnniInt8.V512.IsSupported && k >= 64)
        {
            var vAcc = Vector512<int>.Zero;
            for (; p <= k - 64; p += 64)
            {
                var va = Vector512.Load(a + p);
                var vb = Vector512.Load(b + p);
                vAcc = AvxVnniInt8.V512.MultiplyWideningAndAdd(vAcc, va, vb);
            }
            sum = Vector512.Sum(vAcc);
        }
        else if (AvxVnniInt8.IsSupported && k >= 32)
        {
            var vAcc = Vector256<int>.Zero;
            for (; p <= k - 32; p += 32)
            {
                var va = Vector256.Load(a + p);
                var vb = Vector256.Load(b + p);
                vAcc = AvxVnniInt8.MultiplyWideningAndAdd(vAcc, va, vb);
            }
            sum = Vector256.Sum(vAcc);
        }
        else if (AvxVnni.IsSupported && k >= 32)
        {
            // vpdpbusd(acc, u8(a ^ 0x80), s8(b)) = sum((a + 128) * b); caller subtracts 128 * sumB.
            var vAcc = Vector256<int>.Zero;
            var vSignFlip = Vector256.Create((byte)0x80);
            for (; p <= k - 32; p += 32)
            {
                var va = Vector256.Xor(Vector256.Load((byte*)(a + p)), vSignFlip);
                var vb = Vector256.Load(b + p);
                vAcc = AvxVnni.MultiplyWideningAndAdd(vAcc, va, vb);
            }
            sum = Vector256.Sum(vAcc);
            for (; p < k; p++)
            {
                sum += ((a[p] + 128) * b[p]);
            }
            return sum;
        }
        else if (Avx2.IsSupported && k >= 16)
        {
            var vAcc = Vector256<int>.Zero;
            for (; p <= k - 16; p += 16)
            {
                var va16 = Avx2.ConvertToVector256Int16(Vector128.Load(a + p));
                var vb16 = Avx2.ConvertToVector256Int16(Vector128.Load(b + p));
                vAcc = Vector256.Add(vAcc, Avx2.MultiplyAddAdjacent(va16, vb16));
            }
            sum = Vector256.Sum(vAcc);
        }
        else if (Dp.IsSupported && k >= 16)
        {
            var vAcc = Vector128<int>.Zero;
            for (; p <= k - 16; p += 16)
            {
                var va = AdvSimd.LoadVector128(a + p);
                var vb = AdvSimd.LoadVector128(b + p);
                vAcc = Dp.DotProduct(vAcc, va, vb);
            }
            sum = Vector128.Sum(vAcc);
        }
        else if (AdvSimd.Arm64.IsSupported && k >= 16)
        {
            var vAcc = Vector128<int>.Zero;
            for (; p <= k - 16; p += 16)
            {
                var va = AdvSimd.LoadVector128(a + p);
                var vb = AdvSimd.LoadVector128(b + p);
                var lo = AdvSimd.MultiplyWideningLower(va.GetLower(), vb.GetLower());
                var hi = AdvSimd.MultiplyWideningUpper(va, vb);
                vAcc = AdvSimd.AddPairwiseWideningAndAdd(vAcc, lo);
                vAcc = AdvSimd.AddPairwiseWideningAndAdd(vAcc, hi);
            }
            sum = Vector128.Sum(vAcc);
        }

        for (; p < k; p++)
        {
            sum += a[p] * b[p];
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int RawDotUInt8(byte* a, byte* b, int k)
    {
        int sum = 0;
        int p = 0;

        if (AvxVnniInt8.V512.IsSupported && k >= 64)
        {
            var vAcc = Vector512<uint>.Zero;
            for (; p <= k - 64; p += 64)
            {
                var va = Vector512.Load(a + p);
                var vb = Vector512.Load(b + p);
                vAcc = AvxVnniInt8.V512.MultiplyWideningAndAdd(vAcc, va, vb);
            }
            sum = unchecked((int)Vector512.Sum(vAcc));
        }
        else if (AvxVnniInt8.IsSupported && k >= 32)
        {
            var vAcc = Vector256<uint>.Zero;
            for (; p <= k - 32; p += 32)
            {
                var va = Vector256.Load(a + p);
                var vb = Vector256.Load(b + p);
                vAcc = AvxVnniInt8.MultiplyWideningAndAdd(vAcc, va, vb);
            }
            sum = unchecked((int)Vector256.Sum(vAcc));
        }
        else if (AvxVnni.IsSupported && k >= 32)
        {
            // vpdpbusd(acc, u8(a), s8(b ^ 0x80)) = sum(a * (b - 128)); caller adds 128 * sumA.
            var vAcc = Vector256<int>.Zero;
            var vSignFlip = Vector256.Create((byte)0x80);
            for (; p <= k - 32; p += 32)
            {
                var va = Vector256.Load(a + p);
                var vb = Vector256.Xor(Vector256.Load(b + p), vSignFlip).AsSByte();
                vAcc = AvxVnni.MultiplyWideningAndAdd(vAcc, va, vb);
            }
            sum = Vector256.Sum(vAcc);
            for (; p < k; p++)
            {
                sum += a[p] * (sbyte)(b[p] ^ 0x80);
            }
            return sum;
        }
        else if (Avx2.IsSupported && k >= 16)
        {
            var vAcc = Vector256<int>.Zero;
            for (; p <= k - 16; p += 16)
            {
                var va16 = Avx2.ConvertToVector256Int16(Vector128.Load(a + p));
                var vb16 = Avx2.ConvertToVector256Int16(Vector128.Load(b + p));
                vAcc = Vector256.Add(vAcc, Avx2.MultiplyAddAdjacent(va16, vb16));
            }
            sum = Vector256.Sum(vAcc);
        }
        else if (Dp.IsSupported && k >= 16)
        {
            var vAcc = Vector128<uint>.Zero;
            for (; p <= k - 16; p += 16)
            {
                var va = AdvSimd.LoadVector128(a + p);
                var vb = AdvSimd.LoadVector128(b + p);
                vAcc = Dp.DotProduct(vAcc, va, vb);
            }
            sum = unchecked((int)Vector128.Sum(vAcc));
        }
        else if (AdvSimd.Arm64.IsSupported && k >= 16)
        {
            var vAcc = Vector128<uint>.Zero;
            for (; p <= k - 16; p += 16)
            {
                var va = AdvSimd.LoadVector128(a + p);
                var vb = AdvSimd.LoadVector128(b + p);
                var lo = AdvSimd.MultiplyWideningLower(va.GetLower(), vb.GetLower());
                var hi = AdvSimd.MultiplyWideningUpper(va, vb);
                vAcc = AdvSimd.AddPairwiseWideningAndAdd(vAcc, lo);
                vAcc = AdvSimd.AddPairwiseWideningAndAdd(vAcc, hi);
            }
            sum = unchecked((int)Vector128.Sum(vAcc));
        }

        for (; p < k; p++)
        {
            sum += a[p] * b[p];
        }
        return sum;
    }

    // =========================================================================
    // Row Sums & Transpose Packing
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int SumSByteRow(sbyte* ptr, int k)
    {
        int sum = 0;
        int p = 0;
        if (Avx2.IsSupported && k >= 32)
        {
            var vAcc = Vector256<int>.Zero;
            var vOnes = Vector256.Create((sbyte)1);
            for (; p <= k - 32; p += 32)
            {
                var v = Vector256.Load(ptr + p);
                if (AvxVnni.IsSupported)
                {
                    vAcc = AvxVnni.MultiplyWideningAndAdd(vAcc, Vector256.Create((byte)1), v);
                }
                else
                {
                    var lo = Avx2.ConvertToVector256Int16(v.GetLower());
                    var hi = Avx2.ConvertToVector256Int16(v.GetUpper());
                    var s = Vector256.Add(lo, hi);
                    vAcc = Vector256.Add(vAcc, Avx2.MultiplyAddAdjacent(s, Vector256.Create((short)1)));
                }
            }
            _ = vOnes;
            sum = Vector256.Sum(vAcc);
        }

        for (; p < k; p++) sum += ptr[p];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int SumByteRow(byte* ptr, int k)
    {
        int sum = 0;
        int p = 0;
        if (Avx2.IsSupported && k >= 32)
        {
            var vAcc = Vector256<long>.Zero;
            for (; p <= k - 32; p += 32)
            {
                var v = Vector256.Load(ptr + p);
                vAcc = Vector256.Add(vAcc, Avx2.SumAbsoluteDifferences(v, Vector256<byte>.Zero).AsInt64());
            }
            sum = (int)Vector256.Sum(vAcc);
        }

        for (; p < k; p++) sum += ptr[p];
        return sum;
    }

    private static void PackTransposeSByte(ReadOnlySpan<sbyte> src, Span<sbyte> dst, int k, int n)
    {
        for (int p = 0; p < k; p++)
        {
            int srcBase = p * n;
            for (int j = 0; j < n; j++)
            {
                dst[j * k + p] = src[srcBase + j];
            }
        }
    }

    private static void PackTransposeByte(ReadOnlySpan<byte> src, Span<byte> dst, int k, int n)
    {
        for (int p = 0; p < k; p++)
        {
            int srcBase = p * n;
            for (int j = 0; j < n; j++)
            {
                dst[j * k + p] = src[srcBase + j];
            }
        }
    }

    private static void ValidateMatMulArgs(int aLen, int bLen, int cLen, int m, int n, int k, ReadOnlySpan<int> bias)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(m);
        ArgumentOutOfRangeException.ThrowIfNegative(n);
        ArgumentOutOfRangeException.ThrowIfNegative(k);

        int reqA = checked(m * k);
        int reqB = checked(k * n);
        int reqC = checked(m * n);

        if (aLen < reqA) throw new ArgumentException($"A length ({aLen}) < M*K ({reqA}).");
        if (bLen < reqB) throw new ArgumentException($"B length ({bLen}) < K*N ({reqB}).");
        if (cLen < reqC) throw new ArgumentException($"C length ({cLen}) < M*N ({reqC}).");
        if (!bias.IsEmpty && bias.Length < n) throw new ArgumentException($"Bias length ({bias.Length}) < N ({n}).");
    }
}
