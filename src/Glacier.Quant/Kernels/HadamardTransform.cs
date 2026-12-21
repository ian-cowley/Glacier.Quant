namespace Glacier.Quant.Kernels;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

/// <summary>
/// High-throughput SIMD-accelerated Hadamard transforms for post-training quantization pre-processing
/// (QuaRot, SpinQuant, QuIP#, and NariQ):
/// <list type="bullet">
///   <item>Normalized block Sylvester Fast Walsh-Hadamard Transform (self-inverse orthogonal <c>H * H = I</c>, AVX-512 / AVX2 / scalar).</item>
///   <item>Normalized Paley Type-I Hadamard Transform for orders <c>m in {12, 20, 68}</c> (<c>H * H^T = I</c>) plus Kronecker Paley-Sylvester slices.</item>
///   <item>Randomized Hadamard Rotation (<c>H * diag(signs) * x</c>) and its exact inverse (<c>diag(signs) * H * x</c>).</item>
/// </list>
/// </summary>
public static unsafe class HadamardTransform
{
    private const int Paley12Stride = 16;
    private const int Paley20Stride = 32;
    private const int Paley68Stride = 80;

    private static readonly sbyte[] s_paleyS12 = BuildPaleySByte(12);
    private static readonly sbyte[] s_paleyS20 = BuildPaleySByte(20);
    private static readonly sbyte[] s_paleyS68 = BuildPaleySByte(68);

    private static readonly float[] s_paleyFwd12 = BuildPaleyFloatPadded(s_paleyS12, 12, Paley12Stride, transpose: false);
    private static readonly float[] s_paleyInv12 = BuildPaleyFloatPadded(s_paleyS12, 12, Paley12Stride, transpose: true);
    private static readonly float[] s_paleyFwd20 = BuildPaleyFloatPadded(s_paleyS20, 20, Paley20Stride, transpose: false);
    private static readonly float[] s_paleyInv20 = BuildPaleyFloatPadded(s_paleyS20, 20, Paley20Stride, transpose: true);
    private static readonly float[] s_paleyFwd68 = BuildPaleyFloatPadded(s_paleyS68, 68, Paley68Stride, transpose: false);
    private static readonly float[] s_paleyInv68 = BuildPaleyFloatPadded(s_paleyS68, 68, Paley68Stride, transpose: true);

    /// <summary>
    /// Returns <c>true</c> if <paramref name="m"/> is a supported Paley Type-I Hadamard order (12, 20, or 68).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsSupportedPaleyOrder(int m) => m is 12 or 20 or 68;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsPowerOfTwo(int v) => v > 0 && (v & (v - 1)) == 0;

    // =========================================================================
    // 1. SYLVESTER FAST WALSH-HADAMARD TRANSFORM (H * H = I)
    // =========================================================================

    /// <summary>
    /// Applies the normalized block Sylvester Fast Walsh-Hadamard Transform in place with
    /// <c>1 / sqrt(blockLen)</c> scaling so <c>H * H = I</c> (self-inverse orthogonal).
    /// Supports any power-of-2 <paramref name="blockLen"/> &gt;= 2 (SIMD fast paths for <paramref name="blockLen"/> &gt;= 16).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplySylvesterInPlace(Span<float> data, int blockLen)
    {
        ValidateSylvesterArgs(data.Length, blockLen);
        if (data.IsEmpty) return;

        float scale = (float)(1.0 / Math.Sqrt(blockLen));

        fixed (float* pData = data)
        {
            if (Avx512F.IsSupported && blockLen >= 16)
            {
                FwhtSylvesterAllBlocksAvx512(pData, data.Length, blockLen, scale);
            }
            else if (Avx2.IsSupported && blockLen >= 16)
            {
                FwhtSylvesterAllBlocksAvx2(pData, data.Length, blockLen, scale);
            }
            else if (AdvSimd.Arm64.IsSupported && blockLen >= 16)
            {
                FwhtSylvesterAllBlocksAdvSimd(pData, data.Length, blockLen, scale);
            }
            else
            {
                for (int offset = 0; offset < data.Length; offset += blockLen)
                {
                    FwhtBlockScalar(pData + offset, blockLen, scale);
                }
            }
        }
    }

    /// <summary>
    /// Scalar reference implementation of <see cref="ApplySylvesterInPlace"/> used for bit-exact parity testing.
    /// </summary>
    internal static void ApplySylvesterScalarInPlace(Span<float> data, int blockLen)
    {
        ValidateSylvesterArgs(data.Length, blockLen);
        if (data.IsEmpty) return;

        float scale = (float)(1.0 / Math.Sqrt(blockLen));
        fixed (float* pData = data)
        {
            for (int offset = 0; offset < data.Length; offset += blockLen)
            {
                FwhtBlockScalar(pData + offset, blockLen, scale);
            }
        }
    }

    private static void ValidateSylvesterArgs(int dataLength, int blockLen)
    {
        if (blockLen < 2 || !IsPowerOfTwo(blockLen))
            throw new ArgumentOutOfRangeException(nameof(blockLen), blockLen, "Block length must be a power of 2 >= 2.");
        if ((dataLength % blockLen) != 0)
            throw new ArgumentException($"Data length ({dataLength}) must be a multiple of blockLen ({blockLen}).", nameof(dataLength));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FwhtBlockScalar(float* u, int blockLen, float scale)
    {
        for (int h = 1; h < blockLen; h <<= 1)
        {
            int step = h << 1;
            for (int i = 0; i < blockLen; i += step)
            {
                for (int j = i; j < i + h; j++)
                {
                    float a = u[j];
                    float b = u[j + h];
                    u[j] = a + b;
                    u[j + h] = a - b;
                }
            }
        }

        for (int i = 0; i < blockLen; i++)
        {
            u[i] *= scale;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FwhtSylvesterAllBlocksAvx2(float* pData, int totalLen, int blockLen, float scale)
    {
        var sign1 = Vector256.Create(0f, -0.0f, 0f, -0.0f, 0f, -0.0f, 0f, -0.0f);
        var sign2 = Vector256.Create(0f, 0f, -0.0f, -0.0f, 0f, 0f, -0.0f, -0.0f);
        var sign4 = Vector256.Create(0f, 0f, 0f, 0f, -0.0f, -0.0f, -0.0f, -0.0f);
        var vScale = Vector256.Create(scale);

        for (int offset = 0; offset < totalLen; offset += blockLen)
        {
            float* u = pData + offset;
            if (blockLen == 16)
            {
                var v0 = Vector256.Load(u);
                var v1 = Vector256.Load(u + 8);
                v0 = Avx.Add(Avx.Xor(v0, sign1), Avx.Permute(v0, 0xB1));
                v1 = Avx.Add(Avx.Xor(v1, sign1), Avx.Permute(v1, 0xB1));
                v0 = Avx.Add(Avx.Xor(v0, sign2), Avx.Permute(v0, 0x4E));
                v1 = Avx.Add(Avx.Xor(v1, sign2), Avx.Permute(v1, 0x4E));
                v0 = Avx.Add(Avx.Xor(v0, sign4), Avx2.Permute2x128(v0, v0, 0x01));
                v1 = Avx.Add(Avx.Xor(v1, sign4), Avx2.Permute2x128(v1, v1, 0x01));
                Vector256.Store(Avx.Multiply(Avx.Add(v0, v1), vScale), u);
                Vector256.Store(Avx.Multiply(Avx.Subtract(v0, v1), vScale), u + 8);
                continue;
            }

            // Fused in-register stages h = 1, 2, 4, 8, 16 across 32-float chunks
            bool scaleAt32 = blockLen == 32;
            for (int i = 0; i < blockLen; i += 32)
            {
                var v0 = Vector256.Load(u + i);
                var v1 = Vector256.Load(u + i + 8);
                var v2 = Vector256.Load(u + i + 16);
                var v3 = Vector256.Load(u + i + 24);

                v0 = Avx.Add(Avx.Xor(v0, sign1), Avx.Permute(v0, 0xB1));
                v1 = Avx.Add(Avx.Xor(v1, sign1), Avx.Permute(v1, 0xB1));
                v2 = Avx.Add(Avx.Xor(v2, sign1), Avx.Permute(v2, 0xB1));
                v3 = Avx.Add(Avx.Xor(v3, sign1), Avx.Permute(v3, 0xB1));

                v0 = Avx.Add(Avx.Xor(v0, sign2), Avx.Permute(v0, 0x4E));
                v1 = Avx.Add(Avx.Xor(v1, sign2), Avx.Permute(v1, 0x4E));
                v2 = Avx.Add(Avx.Xor(v2, sign2), Avx.Permute(v2, 0x4E));
                v3 = Avx.Add(Avx.Xor(v3, sign2), Avx.Permute(v3, 0x4E));

                v0 = Avx.Add(Avx.Xor(v0, sign4), Avx2.Permute2x128(v0, v0, 0x01));
                v1 = Avx.Add(Avx.Xor(v1, sign4), Avx2.Permute2x128(v1, v1, 0x01));
                v2 = Avx.Add(Avx.Xor(v2, sign4), Avx2.Permute2x128(v2, v2, 0x01));
                v3 = Avx.Add(Avx.Xor(v3, sign4), Avx2.Permute2x128(v3, v3, 0x01));

                // h = 8
                var a0 = Avx.Add(v0, v1);
                var a1 = Avx.Subtract(v0, v1);
                var a2 = Avx.Add(v2, v3);
                var a3 = Avx.Subtract(v2, v3);

                // h = 16
                var b0 = Avx.Add(a0, a2);
                var b1 = Avx.Add(a1, a3);
                var b2 = Avx.Subtract(a0, a2);
                var b3 = Avx.Subtract(a1, a3);

                if (scaleAt32)
                {
                    Vector256.Store(Avx.Multiply(b0, vScale), u + i);
                    Vector256.Store(Avx.Multiply(b1, vScale), u + i + 8);
                    Vector256.Store(Avx.Multiply(b2, vScale), u + i + 16);
                    Vector256.Store(Avx.Multiply(b3, vScale), u + i + 24);
                }
                else
                {
                    Vector256.Store(b0, u + i);
                    Vector256.Store(b1, u + i + 8);
                    Vector256.Store(b2, u + i + 16);
                    Vector256.Store(b3, u + i + 24);
                }
            }

            if (scaleAt32) continue;

            // Outer radix-4 stages h, 2h starting at h = 32
            int h = 32;
            while ((h << 2) <= blockLen)
            {
                int step4 = h << 2;
                bool isFinal = step4 == blockLen;
                for (int i = 0; i < blockLen; i += step4)
                {
                    for (int j = i; j < i + h; j += 8)
                    {
                        var x0 = Vector256.Load(u + j);
                        var x1 = Vector256.Load(u + j + h);
                        var x2 = Vector256.Load(u + j + (h << 1));
                        var x3 = Vector256.Load(u + j + h * 3);

                        var t0 = Avx.Add(x0, x1);
                        var t1 = Avx.Subtract(x0, x1);
                        var t2 = Avx.Add(x2, x3);
                        var t3 = Avx.Subtract(x2, x3);

                        var o0 = Avx.Add(t0, t2);
                        var o1 = Avx.Add(t1, t3);
                        var o2 = Avx.Subtract(t0, t2);
                        var o3 = Avx.Subtract(t1, t3);

                        if (isFinal)
                        {
                            Vector256.Store(Avx.Multiply(o0, vScale), u + j);
                            Vector256.Store(Avx.Multiply(o1, vScale), u + j + h);
                            Vector256.Store(Avx.Multiply(o2, vScale), u + j + (h << 1));
                            Vector256.Store(Avx.Multiply(o3, vScale), u + j + h * 3);
                        }
                        else
                        {
                            Vector256.Store(o0, u + j);
                            Vector256.Store(o1, u + j + h);
                            Vector256.Store(o2, u + j + (h << 1));
                            Vector256.Store(o3, u + j + h * 3);
                        }
                    }
                }
                h = step4;
            }

            if (h < blockLen)
            {
                for (int j = 0; j < h; j += 8)
                {
                    var a = Vector256.Load(u + j);
                    var b = Vector256.Load(u + j + h);
                    Vector256.Store(Avx.Multiply(Avx.Add(a, b), vScale), u + j);
                    Vector256.Store(Avx.Multiply(Avx.Subtract(a, b), vScale), u + j + h);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Fwht16InRegAvx512(
        Vector512<float> v,
        Vector512<uint> sign1,
        Vector512<uint> sign2,
        Vector512<uint> sign4,
        Vector512<uint> sign8,
        Vector512<int> perm4,
        Vector512<int> perm8)
    {
        v = Avx512F.Add(Avx512F.Xor(v.AsUInt32(), sign1).AsSingle(), Avx512F.Shuffle(v, v, 0xB1));
        v = Avx512F.Add(Avx512F.Xor(v.AsUInt32(), sign2).AsSingle(), Avx512F.Shuffle(v, v, 0x4E));
        v = Avx512F.Add(Avx512F.Xor(v.AsUInt32(), sign4).AsSingle(), Vector512.Shuffle(v, perm4));
        v = Avx512F.Add(Avx512F.Xor(v.AsUInt32(), sign8).AsSingle(), Vector512.Shuffle(v, perm8));
        return v;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FwhtSylvesterAllBlocksAvx512(float* pData, int totalLen, int blockLen, float scale)
    {
        var sign1 = Vector512.Create(
            0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u,
            0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u,
            0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u,
            0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u);
        var sign2 = Vector512.Create(
            0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
            0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
            0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
            0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u);
        var sign4 = Vector512.Create(
            0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
            0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
            0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
            0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u);
        var sign8 = Vector512.Create(
            0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
            0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
            0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
            0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u);

        var perm4 = Vector512.Create(4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11);
        var perm8 = Vector512.Create(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
        var vScale = Vector512.Create(scale);

        for (int offset = 0; offset < totalLen; offset += blockLen)
        {
            float* u = pData + offset;

            if (blockLen == 16)
            {
                var v = Fwht16InRegAvx512(Vector512.Load(u), sign1, sign2, sign4, sign8, perm4, perm8);
                Vector512.Store(Avx512F.Multiply(v, vScale), u);
                continue;
            }

            if (blockLen == 32)
            {
                var v0 = Fwht16InRegAvx512(Vector512.Load(u), sign1, sign2, sign4, sign8, perm4, perm8);
                var v1 = Fwht16InRegAvx512(Vector512.Load(u + 16), sign1, sign2, sign4, sign8, perm4, perm8);
                Vector512.Store(Avx512F.Multiply(Avx512F.Add(v0, v1), vScale), u);
                Vector512.Store(Avx512F.Multiply(Avx512F.Subtract(v0, v1), vScale), u + 16);
                continue;
            }

            if (blockLen == 64)
            {
                var v0 = Fwht16InRegAvx512(Vector512.Load(u), sign1, sign2, sign4, sign8, perm4, perm8);
                var v1 = Fwht16InRegAvx512(Vector512.Load(u + 16), sign1, sign2, sign4, sign8, perm4, perm8);
                var v2 = Fwht16InRegAvx512(Vector512.Load(u + 32), sign1, sign2, sign4, sign8, perm4, perm8);
                var v3 = Fwht16InRegAvx512(Vector512.Load(u + 48), sign1, sign2, sign4, sign8, perm4, perm8);

                var t0 = Avx512F.Add(v0, v1);
                var t1 = Avx512F.Subtract(v0, v1);
                var t2 = Avx512F.Add(v2, v3);
                var t3 = Avx512F.Subtract(v2, v3);

                Vector512.Store(Avx512F.Multiply(Avx512F.Add(t0, t2), vScale), u);
                Vector512.Store(Avx512F.Multiply(Avx512F.Add(t1, t3), vScale), u + 16);
                Vector512.Store(Avx512F.Multiply(Avx512F.Subtract(t0, t2), vScale), u + 32);
                Vector512.Store(Avx512F.Multiply(Avx512F.Subtract(t1, t3), vScale), u + 48);
                continue;
            }

            // blockLen >= 128: fuse 7 stages (h = 1, 2, 4, 8, 16, 32, 64) in 8 ZMM registers!
            bool scaleAt128 = blockLen == 128;
            for (int i = 0; i < blockLen; i += 128)
            {
                float* p = u + i;
                var v0 = Fwht16InRegAvx512(Vector512.Load(p), sign1, sign2, sign4, sign8, perm4, perm8);
                var v1 = Fwht16InRegAvx512(Vector512.Load(p + 16), sign1, sign2, sign4, sign8, perm4, perm8);
                var v2 = Fwht16InRegAvx512(Vector512.Load(p + 32), sign1, sign2, sign4, sign8, perm4, perm8);
                var v3 = Fwht16InRegAvx512(Vector512.Load(p + 48), sign1, sign2, sign4, sign8, perm4, perm8);
                var v4 = Fwht16InRegAvx512(Vector512.Load(p + 64), sign1, sign2, sign4, sign8, perm4, perm8);
                var v5 = Fwht16InRegAvx512(Vector512.Load(p + 80), sign1, sign2, sign4, sign8, perm4, perm8);
                var v6 = Fwht16InRegAvx512(Vector512.Load(p + 96), sign1, sign2, sign4, sign8, perm4, perm8);
                var v7 = Fwht16InRegAvx512(Vector512.Load(p + 112), sign1, sign2, sign4, sign8, perm4, perm8);

                // h = 16
                var a0 = Avx512F.Add(v0, v1); var a1 = Avx512F.Subtract(v0, v1);
                var a2 = Avx512F.Add(v2, v3); var a3 = Avx512F.Subtract(v2, v3);
                var a4 = Avx512F.Add(v4, v5); var a5 = Avx512F.Subtract(v4, v5);
                var a6 = Avx512F.Add(v6, v7); var a7 = Avx512F.Subtract(v6, v7);

                // h = 32
                var b0 = Avx512F.Add(a0, a2); var b1 = Avx512F.Add(a1, a3);
                var b2 = Avx512F.Subtract(a0, a2); var b3 = Avx512F.Subtract(a1, a3);
                var b4 = Avx512F.Add(a4, a6); var b5 = Avx512F.Add(a5, a7);
                var b6 = Avx512F.Subtract(a4, a6); var b7 = Avx512F.Subtract(a5, a7);

                // h = 64
                var c0 = Avx512F.Add(b0, b4); var c1 = Avx512F.Add(b1, b5);
                var c2 = Avx512F.Add(b2, b6); var c3 = Avx512F.Add(b3, b7);
                var c4 = Avx512F.Subtract(b0, b4); var c5 = Avx512F.Subtract(b1, b5);
                var c6 = Avx512F.Subtract(b2, b6); var c7 = Avx512F.Subtract(b3, b7);

                if (scaleAt128)
                {
                    Vector512.Store(Avx512F.Multiply(c0, vScale), p);
                    Vector512.Store(Avx512F.Multiply(c1, vScale), p + 16);
                    Vector512.Store(Avx512F.Multiply(c2, vScale), p + 32);
                    Vector512.Store(Avx512F.Multiply(c3, vScale), p + 48);
                    Vector512.Store(Avx512F.Multiply(c4, vScale), p + 64);
                    Vector512.Store(Avx512F.Multiply(c5, vScale), p + 80);
                    Vector512.Store(Avx512F.Multiply(c6, vScale), p + 96);
                    Vector512.Store(Avx512F.Multiply(c7, vScale), p + 112);
                }
                else
                {
                    Vector512.Store(c0, p);
                    Vector512.Store(c1, p + 16);
                    Vector512.Store(c2, p + 32);
                    Vector512.Store(c3, p + 48);
                    Vector512.Store(c4, p + 64);
                    Vector512.Store(c5, p + 80);
                    Vector512.Store(c6, p + 96);
                    Vector512.Store(c7, p + 112);
                }
            }

            if (scaleAt128) continue;

            // Outer radix-4 stages (h, 2h) starting at h = 128
            int h = 128;
            while ((h << 2) <= blockLen)
            {
                int step4 = h << 2;
                bool isFinal = step4 == blockLen;
                for (int i = 0; i < blockLen; i += step4)
                {
                    for (int j = i; j < i + h; j += 16)
                    {
                        var x0 = Vector512.Load(u + j);
                        var x1 = Vector512.Load(u + j + h);
                        var x2 = Vector512.Load(u + j + (h << 1));
                        var x3 = Vector512.Load(u + j + h * 3);

                        var t0 = Avx512F.Add(x0, x1);
                        var t1 = Avx512F.Subtract(x0, x1);
                        var t2 = Avx512F.Add(x2, x3);
                        var t3 = Avx512F.Subtract(x2, x3);

                        var o0 = Avx512F.Add(t0, t2);
                        var o1 = Avx512F.Add(t1, t3);
                        var o2 = Avx512F.Subtract(t0, t2);
                        var o3 = Avx512F.Subtract(t1, t3);

                        if (isFinal)
                        {
                            Vector512.Store(Avx512F.Multiply(o0, vScale), u + j);
                            Vector512.Store(Avx512F.Multiply(o1, vScale), u + j + h);
                            Vector512.Store(Avx512F.Multiply(o2, vScale), u + j + (h << 1));
                            Vector512.Store(Avx512F.Multiply(o3, vScale), u + j + h * 3);
                        }
                        else
                        {
                            Vector512.Store(o0, u + j);
                            Vector512.Store(o1, u + j + h);
                            Vector512.Store(o2, u + j + (h << 1));
                            Vector512.Store(o3, u + j + h * 3);
                        }
                    }
                }
                h = step4;
            }

            if (h < blockLen)
            {
                for (int j = 0; j < h; j += 16)
                {
                    var a = Vector512.Load(u + j);
                    var b = Vector512.Load(u + j + h);
                    Vector512.Store(Avx512F.Multiply(Avx512F.Add(a, b), vScale), u + j);
                    Vector512.Store(Avx512F.Multiply(Avx512F.Subtract(a, b), vScale), u + j + h);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Fwht4InRegAdvSimd(
        Vector128<float> v,
        Vector128<uint> sign1,
        Vector128<uint> sign2,
        Vector128<byte> rev1Perm)
    {
        v = AdvSimd.Add(AdvSimd.Xor(v.AsUInt32(), sign1).AsSingle(), AdvSimd.Arm64.VectorTableLookup(v.AsByte(), rev1Perm).AsSingle());
        var swapped = AdvSimd.ExtractVector128(v.AsByte(), v.AsByte(), 8).AsSingle();
        return AdvSimd.Add(AdvSimd.Xor(v.AsUInt32(), sign2).AsSingle(), swapped);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FwhtSylvesterAllBlocksAdvSimd(float* pData, int totalLen, int blockLen, float scale)
    {
        var sign1 = Vector128.Create(0x00000000u, 0x80000000u, 0x00000000u, 0x80000000u);
        var sign2 = Vector128.Create(0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u);
        var rev1Perm = Vector128.Create((byte)4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11);
        var vScale = Vector128.Create(scale);

        for (int offset = 0; offset < totalLen; offset += blockLen)
        {
            float* u = pData + offset;
            bool scaleAt16 = blockLen == 16;

            // Fused in-register stages h = 1, 2, 4, 8 across 16-float chunks
            for (int i = 0; i < blockLen; i += 16)
            {
                var v0 = Fwht4InRegAdvSimd(Vector128.Load(u + i), sign1, sign2, rev1Perm);
                var v1 = Fwht4InRegAdvSimd(Vector128.Load(u + i + 4), sign1, sign2, rev1Perm);
                var v2 = Fwht4InRegAdvSimd(Vector128.Load(u + i + 8), sign1, sign2, rev1Perm);
                var v3 = Fwht4InRegAdvSimd(Vector128.Load(u + i + 12), sign1, sign2, rev1Perm);

                // h = 4
                var a0 = AdvSimd.Add(v0, v1);
                var a1 = AdvSimd.Subtract(v0, v1);
                var a2 = AdvSimd.Add(v2, v3);
                var a3 = AdvSimd.Subtract(v2, v3);

                // h = 8
                var b0 = AdvSimd.Add(a0, a2);
                var b1 = AdvSimd.Add(a1, a3);
                var b2 = AdvSimd.Subtract(a0, a2);
                var b3 = AdvSimd.Subtract(a1, a3);

                if (scaleAt16)
                {
                    AdvSimd.Multiply(b0, vScale).Store(u + i);
                    AdvSimd.Multiply(b1, vScale).Store(u + i + 4);
                    AdvSimd.Multiply(b2, vScale).Store(u + i + 8);
                    AdvSimd.Multiply(b3, vScale).Store(u + i + 12);
                }
                else
                {
                    b0.Store(u + i);
                    b1.Store(u + i + 4);
                    b2.Store(u + i + 8);
                    b3.Store(u + i + 12);
                }
            }

            if (scaleAt16) continue;

            // Outer radix-4 stages (h, 2h) starting at h = 16
            int h = 16;
            while ((h << 2) <= blockLen)
            {
                int step4 = h << 2;
                bool isFinal = step4 == blockLen;
                for (int i = 0; i < blockLen; i += step4)
                {
                    for (int j = i; j < i + h; j += 4)
                    {
                        var x0 = Vector128.Load(u + j);
                        var x1 = Vector128.Load(u + j + h);
                        var x2 = Vector128.Load(u + j + (h << 1));
                        var x3 = Vector128.Load(u + j + h * 3);

                        var t0 = AdvSimd.Add(x0, x1);
                        var t1 = AdvSimd.Subtract(x0, x1);
                        var t2 = AdvSimd.Add(x2, x3);
                        var t3 = AdvSimd.Subtract(x2, x3);

                        var o0 = AdvSimd.Add(t0, t2);
                        var o1 = AdvSimd.Add(t1, t3);
                        var o2 = AdvSimd.Subtract(t0, t2);
                        var o3 = AdvSimd.Subtract(t1, t3);

                        if (isFinal)
                        {
                            AdvSimd.Multiply(o0, vScale).Store(u + j);
                            AdvSimd.Multiply(o1, vScale).Store(u + j + h);
                            AdvSimd.Multiply(o2, vScale).Store(u + j + (h << 1));
                            AdvSimd.Multiply(o3, vScale).Store(u + j + h * 3);
                        }
                        else
                        {
                            o0.Store(u + j);
                            o1.Store(u + j + h);
                            o2.Store(u + j + (h << 1));
                            o3.Store(u + j + h * 3);
                        }
                    }
                }
                h = step4;
            }

            if (h < blockLen)
            {
                for (int j = 0; j < h; j += 4)
                {
                    var a = Vector128.Load(u + j);
                    var b = Vector128.Load(u + j + h);
                    AdvSimd.Multiply(AdvSimd.Add(a, b), vScale).Store(u + j);
                    AdvSimd.Multiply(AdvSimd.Subtract(a, b), vScale).Store(u + j + h);
                }
            }
        }
    }

    // =========================================================================
    // 2. PALEY TYPE-I HADAMARD TRANSFORM (m in {12, 20, 68}, H * H^T = I)
    // =========================================================================

    /// <summary>
    /// Applies the normalized block Paley Type-I Hadamard transform <c>(1 / sqrt(m)) * P_m</c>
    /// in place for <paramref name="m"/> in {12, 20, 68}. Satisfies <c>H * H^T = I</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyPaleyInPlace(Span<float> data, int m)
    {
        ApplyPaleyCore(data, m, transpose: false);
    }

    /// <summary>
    /// Applies the inverse (transpose) normalized block Paley Type-I Hadamard transform
    /// <c>(1 / sqrt(m)) * P_m^T</c> in place for <paramref name="m"/> in {12, 20, 68}.
    /// Satisfies <c>ApplyPaleyInverseInPlace(ApplyPaleyInPlace(x, m), m) == x</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyPaleyInverseInPlace(Span<float> data, int m)
    {
        ApplyPaleyCore(data, m, transpose: true);
    }

    /// <summary>
    /// Applies a full-slice NariQ Kronecker Paley-Sylvester orthogonal transform (<c>P_m ⊗ H_run</c>)
    /// in place where <c>data.Length == m * 2^p</c> and <paramref name="m"/> is in {12, 20, 68}.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyKroneckerPaleyInPlace(Span<float> data, int m)
    {
        ApplyKroneckerPaleyCore(data, m, inverse: false);
    }

    /// <summary>
    /// Applies the exact inverse of <see cref="ApplyKroneckerPaleyInPlace"/> (<c>(P_m ⊗ H_run)^T = P_m^T ⊗ H_run</c>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyKroneckerPaleyInverseInPlace(Span<float> data, int m)
    {
        ApplyKroneckerPaleyCore(data, m, inverse: true);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ApplyPaleyCore(Span<float> data, int m, bool transpose)
    {
        (float[] mat, int stride) = GetPaleyPaddedMatrix(m, transpose);
        if ((data.Length % m) != 0)
            throw new ArgumentException($"Data length ({data.Length}) must be a multiple of Paley order m ({m}).", nameof(data));
        if (data.IsEmpty) return;

        float scale = (float)(1.0 / Math.Sqrt(m));
        float* tmp = stackalloc float[Paley68Stride];
        new Span<float>(tmp, stride).Clear();

        fixed (float* pData = data)
        fixed (float* pMat = mat)
        {
            for (int offset = 0; offset < data.Length; offset += m)
            {
                float* block = pData + offset;
                Buffer.MemoryCopy(block, tmp, stride * sizeof(float), m * sizeof(float));

                for (int r = 0; r < m; r++)
                {
                    block[r] = DotPaddedSimd(pMat + r * stride, tmp, stride) * scale;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ApplyKroneckerPaleyCore(Span<float> data, int m, bool inverse)
    {
        sbyte[] h = GetPaleySByte(m);
        if (data.Length < m || (data.Length % m) != 0)
            throw new ArgumentException($"Data length ({data.Length}) must be a positive multiple of Paley order m ({m}).", nameof(data));

        int run = data.Length / m;
        if (!IsPowerOfTwo(run))
            throw new ArgumentException($"For Kronecker Paley transform, data.Length / m ({run}) must be a power of 2.", nameof(data));

        if (run == 1)
        {
            ApplyPaleyCore(data, m, transpose: inverse);
            return;
        }

        float scaleM = (float)(1.0 / Math.Sqrt(m));
        float[]? rented = data.Length > 1024 ? ArrayPool<float>.Shared.Rent(data.Length) : null;
        try
        {
            Span<float> scratch = rented != null ? rented.AsSpan(0, data.Length) : stackalloc float[data.Length];

            if (!inverse)
            {
                ApplySylvesterInPlace(data, run);
                CrossPaleySimd(data, scratch, h, m, run, transpose: false, scaleM);
                scratch.CopyTo(data);
            }
            else
            {
                CrossPaleySimd(data, scratch, h, m, run, transpose: true, scaleM);
                ApplySylvesterInPlace(scratch, run);
                scratch.CopyTo(data);
            }
        }
        finally
        {
            if (rented != null) ArrayPool<float>.Shared.Return(rented);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void CrossPaleySimd(
        ReadOnlySpan<float> input, Span<float> output, sbyte[] h, int m, int run, bool transpose, float scale)
    {
        fixed (float* pIn = input)
        fixed (float* pOut = output)
        {
            if (Avx512F.IsSupported && run >= 16)
            {
                var vScale = Vector512.Create(scale);
                int j = 0;
                for (; j <= run - 16; j += 16)
                {
                    int a = 0;
                    for (; a <= m - 4; a += 4)
                    {
                        var acc0 = Vector512<float>.Zero;
                        var acc1 = Vector512<float>.Zero;
                        var acc2 = Vector512<float>.Zero;
                        var acc3 = Vector512<float>.Zero;

                        for (int b = 0; b < m; b++)
                        {
                            var vx = Vector512.Load(pIn + b * run + j);
                            int s0 = transpose ? h[b * m + a] : h[a * m + b];
                            int s1 = transpose ? h[b * m + (a + 1)] : h[(a + 1) * m + b];
                            int s2 = transpose ? h[b * m + (a + 2)] : h[(a + 2) * m + b];
                            int s3 = transpose ? h[b * m + (a + 3)] : h[(a + 3) * m + b];

                            acc0 = s0 > 0 ? Avx512F.Add(acc0, vx) : Avx512F.Subtract(acc0, vx);
                            acc1 = s1 > 0 ? Avx512F.Add(acc1, vx) : Avx512F.Subtract(acc1, vx);
                            acc2 = s2 > 0 ? Avx512F.Add(acc2, vx) : Avx512F.Subtract(acc2, vx);
                            acc3 = s3 > 0 ? Avx512F.Add(acc3, vx) : Avx512F.Subtract(acc3, vx);
                        }

                        Vector512.Store(Avx512F.Multiply(acc0, vScale), pOut + a * run + j);
                        Vector512.Store(Avx512F.Multiply(acc1, vScale), pOut + (a + 1) * run + j);
                        Vector512.Store(Avx512F.Multiply(acc2, vScale), pOut + (a + 2) * run + j);
                        Vector512.Store(Avx512F.Multiply(acc3, vScale), pOut + (a + 3) * run + j);
                    }

                    for (; a < m; a++)
                    {
                        var acc = Vector512<float>.Zero;
                        for (int b = 0; b < m; b++)
                        {
                            var vx = Vector512.Load(pIn + b * run + j);
                            int s = transpose ? h[b * m + a] : h[a * m + b];
                            acc = s > 0 ? Avx512F.Add(acc, vx) : Avx512F.Subtract(acc, vx);
                        }
                        Vector512.Store(Avx512F.Multiply(acc, vScale), pOut + a * run + j);
                    }
                }

                if (j < run)
                {
                    CrossPaleyScalarTail(pIn, pOut, h, m, run, j, transpose, scale);
                }
                return;
            }

            if (Avx2.IsSupported && run >= 8)
            {
                var vScale = Vector256.Create(scale);
                int j = 0;
                for (; j <= run - 8; j += 8)
                {
                    int a = 0;
                    for (; a <= m - 4; a += 4)
                    {
                        var acc0 = Vector256<float>.Zero;
                        var acc1 = Vector256<float>.Zero;
                        var acc2 = Vector256<float>.Zero;
                        var acc3 = Vector256<float>.Zero;

                        for (int b = 0; b < m; b++)
                        {
                            var vx = Vector256.Load(pIn + b * run + j);
                            int s0 = transpose ? h[b * m + a] : h[a * m + b];
                            int s1 = transpose ? h[b * m + (a + 1)] : h[(a + 1) * m + b];
                            int s2 = transpose ? h[b * m + (a + 2)] : h[(a + 2) * m + b];
                            int s3 = transpose ? h[b * m + (a + 3)] : h[(a + 3) * m + b];

                            acc0 = s0 > 0 ? Avx.Add(acc0, vx) : Avx.Subtract(acc0, vx);
                            acc1 = s1 > 0 ? Avx.Add(acc1, vx) : Avx.Subtract(acc1, vx);
                            acc2 = s2 > 0 ? Avx.Add(acc2, vx) : Avx.Subtract(acc2, vx);
                            acc3 = s3 > 0 ? Avx.Add(acc3, vx) : Avx.Subtract(acc3, vx);
                        }

                        Vector256.Store(Avx.Multiply(acc0, vScale), pOut + a * run + j);
                        Vector256.Store(Avx.Multiply(acc1, vScale), pOut + (a + 1) * run + j);
                        Vector256.Store(Avx.Multiply(acc2, vScale), pOut + (a + 2) * run + j);
                        Vector256.Store(Avx.Multiply(acc3, vScale), pOut + (a + 3) * run + j);
                    }

                    for (; a < m; a++)
                    {
                        var acc = Vector256<float>.Zero;
                        for (int b = 0; b < m; b++)
                        {
                            var vx = Vector256.Load(pIn + b * run + j);
                            int s = transpose ? h[b * m + a] : h[a * m + b];
                            acc = s > 0 ? Avx.Add(acc, vx) : Avx.Subtract(acc, vx);
                        }
                        Vector256.Store(Avx.Multiply(acc, vScale), pOut + a * run + j);
                    }
                }

                if (j < run)
                {
                    CrossPaleyScalarTail(pIn, pOut, h, m, run, j, transpose, scale);
                }
                return;
            }

            if (AdvSimd.IsSupported && run >= 4)
            {
                var vScale = Vector128.Create(scale);
                int j = 0;
                for (; j <= run - 4; j += 4)
                {
                    int a = 0;
                    for (; a <= m - 4; a += 4)
                    {
                        var acc0 = Vector128<float>.Zero;
                        var acc1 = Vector128<float>.Zero;
                        var acc2 = Vector128<float>.Zero;
                        var acc3 = Vector128<float>.Zero;

                        for (int b = 0; b < m; b++)
                        {
                            var vx = Vector128.Load(pIn + b * run + j);
                            int s0 = transpose ? h[b * m + a] : h[a * m + b];
                            int s1 = transpose ? h[b * m + (a + 1)] : h[(a + 1) * m + b];
                            int s2 = transpose ? h[b * m + (a + 2)] : h[(a + 2) * m + b];
                            int s3 = transpose ? h[b * m + (a + 3)] : h[(a + 3) * m + b];

                            acc0 = s0 > 0 ? AdvSimd.Add(acc0, vx) : AdvSimd.Subtract(acc0, vx);
                            acc1 = s1 > 0 ? AdvSimd.Add(acc1, vx) : AdvSimd.Subtract(acc1, vx);
                            acc2 = s2 > 0 ? AdvSimd.Add(acc2, vx) : AdvSimd.Subtract(acc2, vx);
                            acc3 = s3 > 0 ? AdvSimd.Add(acc3, vx) : AdvSimd.Subtract(acc3, vx);
                        }

                        AdvSimd.Multiply(acc0, vScale).Store(pOut + a * run + j);
                        AdvSimd.Multiply(acc1, vScale).Store(pOut + (a + 1) * run + j);
                        AdvSimd.Multiply(acc2, vScale).Store(pOut + (a + 2) * run + j);
                        AdvSimd.Multiply(acc3, vScale).Store(pOut + (a + 3) * run + j);
                    }

                    for (; a < m; a++)
                    {
                        var acc = Vector128<float>.Zero;
                        for (int b = 0; b < m; b++)
                        {
                            var vx = Vector128.Load(pIn + b * run + j);
                            int s = transpose ? h[b * m + a] : h[a * m + b];
                            acc = s > 0 ? AdvSimd.Add(acc, vx) : AdvSimd.Subtract(acc, vx);
                        }
                        AdvSimd.Multiply(acc, vScale).Store(pOut + a * run + j);
                    }
                }

                if (j < run)
                {
                    CrossPaleyScalarTail(pIn, pOut, h, m, run, j, transpose, scale);
                }
                return;
            }

            CrossPaleyScalarTail(pIn, pOut, h, m, run, 0, transpose, scale);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void CrossPaleyScalarTail(
        float* pIn, float* pOut, sbyte[] h, int m, int run, int startJ, bool transpose, float scale)
    {
        for (int a = 0; a < m; a++)
        {
            float* o = pOut + a * run;
            for (int j = startJ; j < run; j++)
            {
                float acc = 0f;
                for (int b = 0; b < m; b++)
                {
                    int s = transpose ? h[b * m + a] : h[a * m + b];
                    float x = pIn[b * run + j];
                    acc = s > 0 ? (acc + x) : (acc - x);
                }
                o[j] = acc * scale;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotPaddedSimd(float* a, float* b, int stride)
    {
        int i = 0;
        if (Avx512F.IsSupported)
        {
            var acc = Vector512<float>.Zero;
            for (; i < stride; i += 16)
            {
                acc = Avx512F.FusedMultiplyAdd(Vector512.Load(a + i), Vector512.Load(b + i), acc);
            }
            return Vector512.Sum(acc);
        }
        if (Avx2.IsSupported)
        {
            var acc = Vector256<float>.Zero;
            if (Fma.IsSupported)
            {
                for (; i < stride; i += 8)
                    acc = Fma.MultiplyAdd(Vector256.Load(a + i), Vector256.Load(b + i), acc);
            }
            else
            {
                for (; i < stride; i += 8)
                    acc = Avx.Add(acc, Avx.Multiply(Vector256.Load(a + i), Vector256.Load(b + i)));
            }
            return Vector256.Sum(acc);
        }
        if (AdvSimd.Arm64.IsSupported)
        {
            var acc = Vector128<float>.Zero;
            for (; i <= stride - 4; i += 4)
                acc = AdvSimd.FusedMultiplyAdd(acc, Vector128.Load(a + i), Vector128.Load(b + i));
            float res = AdvSimd.Arm64.AddPairwiseScalar(AdvSimd.Arm64.AddPairwise(acc, acc).GetLower()).ToScalar();
            for (; i < stride; i++) res += a[i] * b[i];
            return res;
        }

        float sum = 0f;
        for (; i < stride; i++) sum += a[i] * b[i];
        return sum;
    }

    // =========================================================================
    // 3. RANDOMIZED HADAMARD ROTATION (QuaRot / SpinQuant / QuIP# / NariQ)
    // =========================================================================

    /// <summary>
    /// Deterministically fills <paramref name="signs"/> with Rademacher <c>+1.0f</c> / <c>-1.0f</c>
    /// values using SplitMix64, suitable for reproducible QuaRot / SpinQuant / NariQ rotations.
    /// </summary>
    public static void GenerateRandomSigns(Span<float> signs, ulong seed)
    {
        ulong state = seed;
        int i = 0;
        while (i < signs.Length)
        {
            state += 0x9E3779B97F4A7C15UL;
            ulong z = state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            z ^= z >> 31;

            int bits = Math.Min(64, signs.Length - i);
            for (int b = 0; b < bits; b++)
            {
                signs[i++] = ((z >> b) & 1UL) == 0 ? 1.0f : -1.0f;
            }
        }
    }

    /// <summary>
    /// Applies a Randomized Hadamard Rotation in place: <c>y = H * (signs ⊙ x)</c>.
    /// <paramref name="signs"/> may match either <c>data.Length</c> (per-element signs) or
    /// <paramref name="blockLen"/> (shared block signs).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyRandomizedRotation(Span<float> data, ReadOnlySpan<float> signs, int blockLen)
    {
        ValidateSylvesterArgs(data.Length, blockLen);
        ValidateSignsLength(data.Length, signs.Length, blockLen);
        if (data.IsEmpty) return;

        MultiplySignsInPlace(data, signs, blockLen);
        ApplySylvesterInPlace(data, blockLen);
    }

    /// <summary>
    /// Applies the exact inverse Randomized Hadamard Rotation in place: <c>x = signs ⊙ (H * y)</c>.
    /// When <paramref name="signs"/> contains <c>±1.0f</c>, <c>Inverse(Forward(x)) == x</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyRandomizedRotationInverse(Span<float> data, ReadOnlySpan<float> signs, int blockLen)
    {
        ValidateSylvesterArgs(data.Length, blockLen);
        ValidateSignsLength(data.Length, signs.Length, blockLen);
        if (data.IsEmpty) return;

        ApplySylvesterInPlace(data, blockLen);
        MultiplySignsInPlace(data, signs, blockLen);
    }

    private static void ValidateSignsLength(int dataLength, int signsLength, int blockLen)
    {
        if (signsLength != dataLength && signsLength != blockLen)
            throw new ArgumentException($"Signs length ({signsLength}) must equal either data.Length ({dataLength}) or blockLen ({blockLen}).", nameof(signsLength));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MultiplySignsInPlace(Span<float> data, ReadOnlySpan<float> signs, int blockLen)
    {
        fixed (float* pData = data)
        fixed (float* pSigns = signs)
        {
            if (signs.Length == data.Length)
            {
                MultiplyVecInPlace(pData, pSigns, data.Length);
            }
            else
            {
                for (int offset = 0; offset < data.Length; offset += blockLen)
                {
                    MultiplyVecInPlace(pData + offset, pSigns, blockLen);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void MultiplyVecInPlace(float* dst, float* src, int length)
    {
        int i = 0;
        if (Avx512F.IsSupported && length >= 16)
        {
            for (; i <= length - 16; i += 16)
                Vector512.Store(Avx512F.Multiply(Vector512.Load(dst + i), Vector512.Load(src + i)), dst + i);
        }
        else if (Avx2.IsSupported && length >= 8)
        {
            for (; i <= length - 8; i += 8)
                Vector256.Store(Avx.Multiply(Vector256.Load(dst + i), Vector256.Load(src + i)), dst + i);
        }
        else if (AdvSimd.IsSupported && length >= 4)
        {
            for (; i <= length - 4; i += 4)
                AdvSimd.Multiply(Vector128.Load(dst + i), Vector128.Load(src + i)).Store(dst + i);
        }
        for (; i < length; i++)
            dst[i] *= src[i];
    }

    // =========================================================================
    // 4. PALEY MATRIX CONSTRUCTION HELPERS
    // =========================================================================

    private static int LegendreChi(int d, int q)
    {
        d = ((d % q) + q) % q;
        if (d == 0) return 0;
        for (int i = 1; i < q; i++)
        {
            if ((i * i) % q == d) return 1;
        }
        return -1;
    }

    private static sbyte[] BuildPaleySByte(int m)
    {
        var h = new sbyte[m * m];
        int q = m - 1;
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < m; j++)
            {
                int s = i == 0 ? (j > 0 ? 1 : 0) : (j == 0 ? -1 : LegendreChi(j - i, q));
                h[i * m + j] = (sbyte)(s + (i == j ? 1 : 0));
            }
        }
        return h;
    }

    private static float[] BuildPaleyFloatPadded(sbyte[] src, int m, int stride, bool transpose)
    {
        var padded = new float[m * stride];
        for (int r = 0; r < m; r++)
        {
            for (int c = 0; c < m; c++)
            {
                padded[r * stride + c] = transpose ? src[c * m + r] : src[r * m + c];
            }
        }
        return padded;
    }

    private static sbyte[] GetPaleySByte(int m) => m switch
    {
        12 => s_paleyS12,
        20 => s_paleyS20,
        68 => s_paleyS68,
        _ => throw new ArgumentOutOfRangeException(nameof(m), m, "Supported Paley Hadamard orders are 12, 20, and 68.")
    };

    private static (float[] Matrix, int Stride) GetPaleyPaddedMatrix(int m, bool transpose) => m switch
    {
        12 => (transpose ? s_paleyInv12 : s_paleyFwd12, Paley12Stride),
        20 => (transpose ? s_paleyInv20 : s_paleyFwd20, Paley20Stride),
        68 => (transpose ? s_paleyInv68 : s_paleyFwd68, Paley68Stride),
        _ => throw new ArgumentOutOfRangeException(nameof(m), m, "Supported Paley Hadamard orders are 12, 20, and 68.")
    };
}
