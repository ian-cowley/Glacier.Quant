// <copyright file="QuantizedGemmInt8.cs" company="Glacier Software">
// Copyright (c) 2026 Glacier Software. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Glacier.Quant.Affine;

/// <summary>
/// Edge INT8 / UINT8 GEMM kernel with exact <see cref="int"/> (<c>int32</c>) accumulation
/// and Q0.31 fixed-point multiplier requantization (gemmlowp / TFLite compatible).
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
        long nudge = ab >= 0 ? (1L << 30) : (1L - (1L << 30));
        long result = ab >= 0 ? (ab + (1L << 30)) >> 31 : -((-ab + (1L << 30)) >> 31);
        _ = nudge;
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

        fixed (sbyte* pA = a)
        fixed (sbyte* pB = b)
        fixed (int* pAcc = acc)
        {
            if (transposeB)
            {
                for (int i = 0; i < m; i++)
                {
                    sbyte* rowA = pA + i * k;
                    for (int j = 0; j < n; j++)
                    {
                        sbyte* rowB = pB + j * k;
                        int sum = DotInt8Avx2(rowA, zpA, rowB, zpB, k);
                        if (!bias.IsEmpty) sum += bias[j];
                        pAcc[i * n + j] = sum;
                    }
                }
            }
            else
            {
                for (int i = 0; i < m; i++)
                {
                    sbyte* rowA = pA + i * k;
                    for (int j = 0; j < n; j++)
                    {
                        int sum = 0;
                        for (int p = 0; p < k; p++)
                        {
                            sum += (rowA[p] - zpA) * (pB[p * n + j] - zpB);
                        }
                        if (!bias.IsEmpty) sum += bias[j];
                        pAcc[i * n + j] = sum;
                    }
                }
            }
        }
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

        fixed (byte* pA = a)
        fixed (byte* pB = b)
        fixed (int* pAcc = acc)
        {
            if (transposeB)
            {
                for (int i = 0; i < m; i++)
                {
                    byte* rowA = pA + i * k;
                    for (int j = 0; j < n; j++)
                    {
                        byte* rowB = pB + j * k;
                        int sum = DotUInt8Avx2(rowA, zpA, rowB, zpB, k);
                        if (!bias.IsEmpty) sum += bias[j];
                        pAcc[i * n + j] = sum;
                    }
                }
            }
            else
            {
                for (int i = 0; i < m; i++)
                {
                    byte* rowA = pA + i * k;
                    for (int j = 0; j < n; j++)
                    {
                        int sum = 0;
                        for (int p = 0; p < k; p++)
                        {
                            sum += (rowA[p] - zpA) * (pB[p * n + j] - zpB);
                        }
                        if (!bias.IsEmpty) sum += bias[j];
                        pAcc[i * n + j] = sum;
                    }
                }
            }
        }
    }

    // =========================================================================
    // Fused MatMul + Fixed-Point Multiplier Requantization
    // =========================================================================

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
                int acc = 0;
                for (int p = 0; p < k; p++)
                {
                    int bVal = transposeB ? b[j * k + p] : b[p * n + j];
                    acc += (a[i * k + p] - zpA) * (bVal - zpB);
                }

                if (!bias.IsEmpty) acc += bias[j];

                int multIdx = perChannelB ? j : 0;
                int scaled = MultiplyByQuantizedMultiplier(acc, qMults[multIdx], qShifts[multIdx]) + zpC;
                c[i * n + j] = (sbyte)Math.Clamp(scaled, outMin, outMax);
            }
        }
    }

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
                int acc = 0;
                for (int p = 0; p < k; p++)
                {
                    int bVal = transposeB ? b[j * k + p] : b[p * n + j];
                    acc += (a[i * k + p] - zpA) * (bVal - zpB);
                }

                if (!bias.IsEmpty) acc += bias[j];

                int multIdx = perChannelB ? j : 0;
                int scaled = MultiplyByQuantizedMultiplier(acc, qMults[multIdx], qShifts[multIdx]) + zpC;
                c[i * n + j] = (byte)Math.Clamp(scaled, outMin, outMax);
            }
        }
    }

    // =========================================================================
    // SIMD Dot-Product Helpers
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int DotInt8Avx2(sbyte* a, int zpA, sbyte* b, int zpB, int k)
    {
        int sum = 0;
        int p = 0;
        if (Avx2.IsSupported && k >= 16)
        {
            var vAcc = Vector256<int>.Zero;
            var vZpA = Vector256.Create((short)zpA);
            var vZpB = Vector256.Create((short)zpB);

            for (; p <= k - 16; p += 16)
            {
                var va16 = Avx2.ConvertToVector256Int16(Vector128.Load(a + p));
                var vb16 = Avx2.ConvertToVector256Int16(Vector128.Load(b + p));
                var da = Vector256.Subtract(va16, vZpA);
                var db = Vector256.Subtract(vb16, vZpB);
                vAcc = Vector256.Add(vAcc, Avx2.MultiplyAddAdjacent(da, db));
            }

            sum = Vector256.Sum(vAcc);
        }

        for (; p < k; p++)
        {
            sum += (a[p] - zpA) * (b[p] - zpB);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int DotUInt8Avx2(byte* a, int zpA, byte* b, int zpB, int k)
    {
        int sum = 0;
        int p = 0;
        if (Avx2.IsSupported && k >= 16)
        {
            var vAcc = Vector256<int>.Zero;
            var vZpA = Vector256.Create((short)zpA);
            var vZpB = Vector256.Create((short)zpB);

            for (; p <= k - 16; p += 16)
            {
                var va16 = Avx2.ConvertToVector256Int16(Vector128.Load(a + p));
                var vb16 = Avx2.ConvertToVector256Int16(Vector128.Load(b + p));
                var da = Vector256.Subtract(va16, vZpA);
                var db = Vector256.Subtract(vb16, vZpB);
                vAcc = Vector256.Add(vAcc, Avx2.MultiplyAddAdjacent(da, db));
            }

            sum = Vector256.Sum(vAcc);
        }

        for (; p < k; p++)
        {
            sum += (a[p] - zpA) * (b[p] - zpB);
        }
        return sum;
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
