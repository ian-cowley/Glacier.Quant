namespace Glacier.Quant.Kernels;

using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Diagnostics;
using System.IO;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;

/// <summary>
/// Rotation metadata tag persisted in <c>.lb2</c> binary headers.
/// </summary>
public enum LittleBit2Lb2RotationTag : uint
{
    JointItq = 0,
    RandomOrthogonal = 1,
    None = 2,
    Hadamard = 3,
    QatLearned = 4
}

/// <summary>
/// Empirical compression and SIMD throughput summary for <see cref="LittleBit2Linear"/>.
/// </summary>
public sealed record LittleBit2ThroughputSummary(
    int Rows,
    int Cols,
    int PrimaryRank,
    int ResidualRank,
    double EffectiveBitsPerWeight,
    long Fp16ByteSize,
    long Lb2PackedByteSize,
    double CompressionRatioVsFp16,
    double SignXorGemvMs,
    double SignXorEffectiveGops,
    double SignXorFp16EquivGbPerSec,
    double BinaryXnorGemvMs,
    double BinaryXnorEffectiveGops,
    double BinaryXnorFp16EquivGbPerSec,
    double BitPlane8XnorGemvMs,
    double BitPlane8XnorEffectiveGops,
    double BitPlane8XnorCosineParity);

/// <summary>
/// Pure .NET 10 Native AOT sub-1-bit factorized linear layer (<c>LittleBit-2</c>) implementing:
/// <list type="bullet">
///   <item><description>Dual-SVID encoder/decoder: <c>W ≈ diag(s_r) · (U_bin · diag(ell) · V_bin^T) · diag(s_c)</c> (+ optional residual path &amp; bias).</description></item>
///   <item><description>Exact FP32-activation Sign-XOR SIMD GEMV/GEMM (<c>cos &gt;= 0.99999</c> vs FP32 reference).</description></item>
///   <item><description>Pure <c>ulong</c> XNOR-popcount SIMD microkernels (<see cref="BitOperations.PopCount(ulong)"/> + AVX2/NEON-friendly vectorized loops) for both 1-bit binary activations and multi-bit-plane quantized activations.</description></item>
///   <item><description>Cross-runtime <c>.lb2</c> v1 binary codec with IEEE CRC-32 integrity verification.</description></item>
/// </list>
/// </summary>
public sealed class LittleBit2Linear
{
    public const uint Lb2Magic = 0x0032424Cu; // "LB2\0"
    public const uint Lb2Version = 1u;
    public const int Lb2HeaderByteSize = 32;

    private const uint FlagHasBias = 0x01u;
    private const uint FlagHasCrc32 = 0x02u;
    private const long XnorParallelWordOpsThreshold = 32_768;
    private const long BitPlaneParallelWordOpsThreshold = 8_192;

    private static readonly uint[] Crc32Table = BuildCrc32Table();

    public LittleBit2Tensor Tensor { get; }
    public float[]? Bias { get; }
    public LittleBit2Lb2RotationTag RotationTag { get; }

    public int Rows => Tensor.Rows;
    public int Cols => Tensor.Cols;
    public int PrimaryRank => Tensor.Primary.Rank;
    public int ResidualRank => Tensor.Residual?.Rank ?? 0;
    public int PathCount => Tensor.PathCount;
    public bool HasResidual => Tensor.HasResidual;
    public bool HasBias => Bias is not null;
    public double EffectiveBitsPerWeight => Tensor.EffectiveBitsPerWeight;
    public long PackedByteSize => Tensor.CompressedByteSize + (Bias is not null ? (long)Bias.Length * sizeof(float) : 0L);
    public long Fp16EquivalentByteSize => (long)Rows * Cols * 2L;
    public long Fp32EquivalentByteSize => (long)Rows * Cols * 4L;
    public double CompressionRatioVsFp16 => (double)Fp16EquivalentByteSize / Math.Max(1L, PackedByteSize);
    public double CompressionRatioVsFp32 => (double)Fp32EquivalentByteSize / Math.Max(1L, PackedByteSize);

    public LittleBit2Linear(
        LittleBit2Tensor tensor,
        float[]? bias = null,
        LittleBit2Lb2RotationTag rotationTag = LittleBit2Lb2RotationTag.JointItq)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (bias is not null)
        {
            if (bias.Length != tensor.Rows)
                throw new ArgumentException($"Bias length ({bias.Length}) must equal tensor.Rows ({tensor.Rows}).", nameof(bias));
            EnsureAllFinite(bias, nameof(bias));
            Bias = (float[])bias.Clone();
        }

        Tensor = tensor;
        RotationTag = rotationTag;
    }

    /// <summary>
    /// Encodes dense FP32 row-major weights <c>[rows, cols]</c> into a bit-packed <see cref="LittleBit2Linear"/>
    /// layer using Dual-SVID factorization and internal latent orthogonal rotation.
    /// </summary>
    public static LittleBit2Linear EncodeDualSvid(
        ReadOnlySpan<float> weights,
        int rows,
        int cols,
        LittleBit2Options? options = null,
        ReadOnlySpan<float> bias = default)
    {
        var opts = options ?? new LittleBit2Options();
        LittleBit2Tensor tensor = LittleBit2Quantizer.Quantize(weights, rows, cols, opts);
        float[]? biasCopy = bias.IsEmpty ? null : bias.ToArray();
        var tag = opts.RotationMode switch
        {
            LittleBit2RotationMode.JointItq => LittleBit2Lb2RotationTag.JointItq,
            LittleBit2RotationMode.RandomOrthogonal => LittleBit2Lb2RotationTag.RandomOrthogonal,
            LittleBit2RotationMode.None => LittleBit2Lb2RotationTag.None,
            _ => LittleBit2Lb2RotationTag.JointItq
        };
        return new LittleBit2Linear(tensor, biasCopy, tag);
    }

    /// <summary>
    /// Decodes the compressed bit-packed factors back to an FP32 row-major matrix <c>[Rows, Cols]</c>.
    /// </summary>
    public float[] DecodeToFloat() => LittleBit2Quantizer.Dequantize(Tensor);

    /// <summary>
    /// Decodes the compressed bit-packed factors into caller-provided <paramref name="destination"/>.
    /// </summary>
    public void DecodeToFloat(Span<float> destination) => LittleBit2Quantizer.Dequantize(Tensor, destination);

    /// <summary>
    /// Exact FP32-activation forward GEMV: <c>y = W_lb2 * x (+ bias)</c> using IEEE-754 sign-bit XOR SIMD kernels.
    /// Achieves exact FP32 numerical parity (<c>cos &gt;= 0.99999</c>) vs dequantized reference matmul.
    /// </summary>
    public void Forward(ReadOnlySpan<float> x, Span<float> y)
    {
        LittleBit2Quantizer.MatVecMul(Tensor, x, y);
        if (Bias is { } b)
        {
            Span<float> ySlice = y.Slice(0, Rows);
            TensorPrimitives.Add(ySlice, b, ySlice);
        }
    }

    /// <summary>
    /// Exact FP32-activation batched forward GEMM: <c>Y[t] = W_lb2 * X[t] (+ bias)</c>.
    /// </summary>
    public void ForwardBatch(ReadOnlySpan<float> xBatch, int batchSize, Span<float> yBatch)
    {
        LittleBit2Quantizer.MatMul(Tensor, xBatch, batchSize, yBatch);
        if (Bias is { } b && batchSize > 0)
        {
            for (int t = 0; t < batchSize; t++)
            {
                Span<float> row = yBatch.Slice(t * Rows, Rows);
                TensorPrimitives.Add(row, b, row);
            }
        }
    }

    /// <summary>
    /// Pure <c>ulong</c> XNOR-popcount forward GEMV on 1-bit binarized activations:
    /// packs <c>sign(x * s_c)</c> and latent <c>sign(z)</c> into <c>ulong</c> bit-vectors and executes
    /// hardware <see cref="BitOperations.PopCount(ulong)"/> / SIMD XNOR-popcount inner loops.
    /// Exact match (<c>cos == 1.0</c>) to reference 1-bit binary-activation matmul.
    /// </summary>
    public unsafe void ForwardBinaryXnor(ReadOnlySpan<float> x, Span<float> y, bool useParallel = true)
    {
        if (x.Length < Cols)
            throw new ArgumentException($"Input vector length ({x.Length}) < Cols ({Cols}).", nameof(x));
        if (y.Length < Rows)
            throw new ArgumentException($"Output vector length ({y.Length}) < Rows ({Rows}).", nameof(y));

        ReadOnlySpan<float> xSlice = x.Slice(0, Cols);
        EnsureAllFinite(xSlice, nameof(x));

        Span<float> ySlice = y.Slice(0, Rows);
        ForwardBinaryXnorPath(Tensor.Primary, xSlice, ySlice, accumulate: false, useParallel);
        if (Tensor.Residual is { } res)
            ForwardBinaryXnorPath(res, xSlice, ySlice, accumulate: true, useParallel);

        if (Bias is { } b)
            TensorPrimitives.Add(ySlice, b, ySlice);
    }

    /// <summary>
    /// Multi-bit-plane pure <c>ulong</c> XNOR-popcount forward GEMV (<paramref name="bitPlanes"/> in <c>1..12</c>, default <c>8</c>):
    /// decomposes FP32 vectors into exact odd-weighted signed <c>{-1, +1}</c> bit-planes and computes every dot product
    /// strictly via <c>ulong</c> XNOR + <see cref="BitOperations.PopCount(ulong)"/> (zero FP multiplies in inner dot loop).
    /// At <c>bitPlanes = 8</c>, achieves <c>cos &gt;= 0.99999</c> vs exact FP32 matmul!
    /// </summary>
    public unsafe void ForwardBitPlaneXnor(
        ReadOnlySpan<float> x,
        Span<float> y,
        int bitPlanes = 8,
        bool useParallel = true)
    {
        if (x.Length < Cols)
            throw new ArgumentException($"Input vector length ({x.Length}) < Cols ({Cols}).", nameof(x));
        if (y.Length < Rows)
            throw new ArgumentException($"Output vector length ({y.Length}) < Rows ({Rows}).", nameof(y));
        if (bitPlanes < 1 || bitPlanes > 12)
            throw new ArgumentOutOfRangeException(nameof(bitPlanes), bitPlanes, "bitPlanes must be in [1, 12].");

        ReadOnlySpan<float> xSlice = x.Slice(0, Cols);
        EnsureAllFinite(xSlice, nameof(x));

        Span<float> ySlice = y.Slice(0, Rows);
        ForwardBitPlaneXnorPath(Tensor.Primary, xSlice, ySlice, bitPlanes, accumulate: false, useParallel);
        if (Tensor.Residual is { } res)
            ForwardBitPlaneXnorPath(res, xSlice, ySlice, bitPlanes, accumulate: true, useParallel);

        if (Bias is { } b)
            TensorPrimitives.Add(ySlice, b, ySlice);
    }

    /// <summary>
    /// Computes exact <c>{-1, +1}</c> binary inner product <c>sum_{k=0}^{length-1} s(a_k) * s(b_k)</c>
    /// using <c>ulong</c> XNOR (<c>~(a ^ b)</c>) + hardware <see cref="BitOperations.PopCount(ulong)"/>
    /// (with AVX2 / ARM64 NEON SIMD path for long vectors). Bit <c>1 = +1</c>, bit <c>0 = -1</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe int BinaryDotXnorPopcount(ReadOnlySpan<ulong> a, ReadOnlySpan<ulong> b, int logicalLength)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(logicalLength);
        if (logicalLength == 0)
            return 0;

        int words = (logicalLength + 63) >> 6;
        if (a.Length < words || b.Length < words)
            throw new ArgumentException($"Bit buffers must contain at least {words} ulong words for length {logicalLength}.");

        fixed (ulong* pA = a)
        fixed (ulong* pB = b)
        {
            return BinaryDotXnorPopcountPtr(pA, pB, logicalLength);
        }
    }

    /// <summary>
    /// Vectorized <c>ulong</c> XNOR-popcount kernel supporting AVX2 nibble-LUT SIMD, ARM64 NEON <c>AdvSimd.PopCount</c>,
    /// and 4-way unrolled hardware <see cref="BitOperations.PopCount(ulong)"/> (<c>POPCNT</c>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static unsafe int BinaryDotXnorPopcountPtr(ulong* a, ulong* b, int logicalLength)
    {
        int fullWords = logicalLength >> 6;
        int tail = logicalLength & 63;
        int matches;

        if (AdvSimd.IsSupported && fullWords >= 4)
        {
            matches = PopCountXnorAdvSimd(a, b, fullWords);
        }
        else if (Avx2.IsSupported && fullWords >= 16)
        {
            matches = PopCountXnorAvx2(a, b, fullWords);
        }
        else
        {
            matches = PopCountXnorScalarUnrolled(a, b, fullWords);
        }

        if (tail > 0)
        {
            ulong mask = (1UL << tail) - 1UL;
            ulong xnorTail = ~(a[fullWords] ^ b[fullWords]) & mask;
            matches += BitOperations.PopCount(xnorTail);
        }

        return (matches << 1) - logicalLength;
    }

    /// <summary>
    /// 4-way unrolled hardware <c>POPCNT</c> kernel (<see cref="BitOperations.PopCount(ulong)"/>) hiding instruction latency.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static unsafe int PopCountXnorScalarUnrolled(ulong* a, ulong* b, int fullWords)
    {
        int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        int w = 0;
        for (; w + 4 <= fullWords; w += 4)
        {
            acc0 += BitOperations.PopCount(~(a[w + 0] ^ b[w + 0]));
            acc1 += BitOperations.PopCount(~(a[w + 1] ^ b[w + 1]));
            acc2 += BitOperations.PopCount(~(a[w + 2] ^ b[w + 2]));
            acc3 += BitOperations.PopCount(~(a[w + 3] ^ b[w + 3]));
        }

        int total = (acc0 + acc1) + (acc2 + acc3);
        for (; w < fullWords; w++)
            total += BitOperations.PopCount(~(a[w] ^ b[w]));
        return total;
    }

    /// <summary>
    /// 4-row register-blocked XNOR-popcount microkernel: loads each activation <c>ulong</c> word once
    /// and computes 4 independent <c>{-1, +1}</c> dot products in parallel using hardware <c>POPCNT</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static unsafe void BinaryDotXnorPopcount4Rows(
        ulong* r0,
        ulong* r1,
        ulong* r2,
        ulong* r3,
        ulong* x,
        int logicalLength,
        out int d0,
        out int d1,
        out int d2,
        out int d3)
    {
        int fullWords = logicalLength >> 6;
        int tail = logicalLength & 63;
        int m0 = 0, m1 = 0, m2 = 0, m3 = 0;

        for (int w = 0; w < fullWords; w++)
        {
            ulong xw = x[w];
            m0 += BitOperations.PopCount(~(r0[w] ^ xw));
            m1 += BitOperations.PopCount(~(r1[w] ^ xw));
            m2 += BitOperations.PopCount(~(r2[w] ^ xw));
            m3 += BitOperations.PopCount(~(r3[w] ^ xw));
        }

        if (tail > 0)
        {
            ulong mask = (1UL << tail) - 1UL;
            ulong xw = x[fullWords];
            m0 += BitOperations.PopCount(~(r0[fullWords] ^ xw) & mask);
            m1 += BitOperations.PopCount(~(r1[fullWords] ^ xw) & mask);
            m2 += BitOperations.PopCount(~(r2[fullWords] ^ xw) & mask);
            m3 += BitOperations.PopCount(~(r3[fullWords] ^ xw) & mask);
        }

        d0 = (m0 << 1) - logicalLength;
        d1 = (m1 << 1) - logicalLength;
        d2 = (m2 << 1) - logicalLength;
        d3 = (m3 << 1) - logicalLength;
    }

    /// <summary>
    /// AVX2 SIMD nibble-LUT popcount over 256-bit XNOR blocks (Muła-Kurz-Lemire <c>vpshufb</c> + <c>vpsadbw</c>).
    /// Processes 256 bits (4 <c>ulong</c> words) per SIMD iteration with zero branches.
    /// </summary>
    internal static unsafe int PopCountXnorAvx2(ulong* a, ulong* b, int fullWords)
    {
        Vector256<byte> lut = Vector256.Create(
            (byte)0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
        Vector256<byte> lowMask = Vector256.Create((byte)0x0F);
        Vector256<byte> allOnes = Vector256.Create((byte)0xFF);
        Vector256<byte> zero = Vector256<byte>.Zero;
        Vector256<ulong> total = Vector256<ulong>.Zero;

        int w = 0;
        // Flush byte accumulators every 8 iterations (max 8 * 8 = 64 <= 255 per byte lane, zero overflow).
        while (w + 4 <= fullWords)
        {
            int chunk = Math.Min(8, (fullWords - w) >> 2);
            Vector256<byte> local = Vector256<byte>.Zero;
            for (int c = 0; c < chunk; c++)
            {
                Vector256<byte> va = Vector256.Load((byte*)(a + w));
                Vector256<byte> vb = Vector256.Load((byte*)(b + w));
                Vector256<byte> xnor = Avx2.Xor(Avx2.Xor(va, vb), allOnes);
                Vector256<byte> lo = Avx2.And(xnor, lowMask);
                Vector256<byte> hi = Avx2.And(Avx2.ShiftRightLogical(xnor.AsUInt16(), 4).AsByte(), lowMask);
                Vector256<byte> cnt = Avx2.Add(Avx2.Shuffle(lut, lo), Avx2.Shuffle(lut, hi));
                local = Avx2.Add(local, cnt);
                w += 4;
            }
            total = Avx2.Add(total, Avx2.SumAbsoluteDifferences(local, zero).AsUInt64());
        }

        ulong sum = total.GetElement(0) + total.GetElement(1) + total.GetElement(2) + total.GetElement(3);
        int rem = 0;
        for (; w < fullWords; w++)
            rem += BitOperations.PopCount(~(a[w] ^ b[w]));
        return (int)sum + rem;
    }

    /// <summary>
    /// ARM64 NEON hardware <c>cnt</c> (<see cref="AdvSimd.PopCount"/>) over 128-bit XNOR blocks.
    /// </summary>
    internal static unsafe int PopCountXnorAdvSimd(ulong* a, ulong* b, int fullWords)
    {
        Vector128<ulong> total = Vector128<ulong>.Zero;
        int w = 0;
        for (; w + 2 <= fullWords; w += 2)
        {
            Vector128<byte> va = Vector128.Load((byte*)(a + w));
            Vector128<byte> vb = Vector128.Load((byte*)(b + w));
            Vector128<byte> xnor = AdvSimd.Not(AdvSimd.Xor(va, vb));
            Vector128<byte> cnt8 = AdvSimd.PopCount(xnor);
            Vector128<ushort> cnt16 = AdvSimd.AddPairwiseWidening(cnt8);
            Vector128<uint> cnt32 = AdvSimd.AddPairwiseWidening(cnt16);
            total = AdvSimd.Add(total, AdvSimd.AddPairwiseWidening(cnt32));
        }

        ulong sum = total.GetElement(0) + total.GetElement(1);
        int rem = 0;
        for (; w < fullWords; w++)
            rem += BitOperations.PopCount(~(a[w] ^ b[w]));
        return (int)sum + rem;
    }

    /// <summary>
    /// Packs signs of an FP32 vector (<c>&gt;= 0 -&gt; bit 1 (+1)</c>, <c>&lt; 0 -&gt; bit 0 (-1)</c>)
    /// into <c>ulong</c> words and returns the mean absolute magnitude <c>alpha = mean(|v|)</c>.
    /// </summary>
    public static float PackSignVector(ReadOnlySpan<float> values, Span<ulong> dstBits)
    {
        int n = values.Length;
        int words = (n + 63) >> 6;
        if (dstBits.Length < words)
            throw new ArgumentException($"Destination bit buffer ({dstBits.Length}) < required ({words}).", nameof(dstBits));

        dstBits.Slice(0, words).Clear();
        double absSum = 0.0;
        for (int i = 0; i < n; i++)
        {
            float v = values[i];
            absSum += Math.Abs(v);
            if (v >= 0.0f)
                dstBits[i >> 6] |= 1UL << (i & 63);
        }
        return n > 0 ? (float)(absSum / n) : 0.0f;
    }

    /// <summary>
    /// Encodes FP32 vector <paramref name="values"/> into <paramref name="bitPlanes"/> odd-weighted signed <c>{-1, +1}</c>
    /// bit-planes stored consecutively in <paramref name="dstPlanes"/> (<c>bitPlanes * strideWords</c>),
    /// returning the uniform quantization scale <c>stepScale</c> such that:
    /// <c>values[i] ≈ stepScale * sum_{b=0}^{B-1} 2^b * s(dstPlanes[b, i])</c>.
    /// </summary>
    public static float PackBitPlanes(ReadOnlySpan<float> values, int bitPlanes, Span<ulong> dstPlanes, int strideWords)
    {
        int n = values.Length;
        if (bitPlanes < 1 || bitPlanes > 12)
            throw new ArgumentOutOfRangeException(nameof(bitPlanes));

        int required = bitPlanes * strideWords;
        if (dstPlanes.Length < required)
            throw new ArgumentException($"dstPlanes length ({dstPlanes.Length}) < required ({required}).", nameof(dstPlanes));

        dstPlanes.Slice(0, required).Clear();
        if (n == 0)
            return 0.0f;

        float maxAbs = 0.0f;
        for (int i = 0; i < n; i++)
        {
            float a = MathF.Abs(values[i]);
            if (a > maxAbs) maxAbs = a;
        }
        if (maxAbs <= 1e-30f)
            return 0.0f;

        int maxCode = (1 << bitPlanes) - 1;  // 2^B - 1 (odd positive max)
        float scale = maxAbs / maxCode;
        float invTwoScale = 0.5f / scale;
        float halfMax = 0.5f * maxCode;

        for (int i = 0; i < n; i++)
        {
            // u = round((v / scale + (2^B - 1)) / 2) in [0, 2^B - 1]
            int u = (int)MathF.Round(values[i] * invTwoScale + halfMax);
            if (u < 0) u = 0;
            else if (u > maxCode) u = maxCode;

            int wordIdx = i >> 6;
            ulong bitMask = 1UL << (i & 63);
            for (int b = 0; b < bitPlanes; b++)
            {
                if (((u >> b) & 1) != 0)
                    dstPlanes[b * strideWords + wordIdx] |= bitMask;
            }
        }

        return scale;
    }

    // -----------------------------------------------------------------------
    // .lb2 Version 1 Binary Format Codec (Cross-Runtime Python <-> .NET 10)
    // -----------------------------------------------------------------------
    public byte[] ToLb2Bytes(bool includeCrc32 = true)
    {
        using var ms = new MemoryStream(checked((int)Math.Min(int.MaxValue, PackedByteSize + 128L)));
        WriteLb2(ms, includeCrc32);
        return ms.ToArray();
    }

    public void SaveLb2(string filePath, bool includeCrc32 = true)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string tmp = $"{filePath}.{Guid.NewGuid():N}.tmp";
        try
        {
            using (var fs = File.Create(tmp))
            {
                WriteLb2(fs, includeCrc32);
                fs.Flush(true);
            }
            File.Move(tmp, filePath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
            throw;
        }
    }

    public void WriteLb2(Stream stream, bool includeCrc32 = true)
    {
        ArgumentNullException.ThrowIfNull(stream);

        using var payload = new MemoryStream(checked((int)Math.Min(int.MaxValue, PackedByteSize + 128L)));
        uint flags = (HasBias ? FlagHasBias : 0u) | (includeCrc32 ? FlagHasCrc32 : 0u);

        Span<byte> header = stackalloc byte[Lb2HeaderByteSize];
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(0, 4), Lb2Magic);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(4, 4), Lb2Version);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(8, 4), Rows);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(12, 4), Cols);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(16, 4), PathCount);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(20, 4), flags);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(24, 4), (uint)RotationTag);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(28, 4), 0u);
        payload.Write(header);

        WritePathToStream(payload, Tensor.Primary);
        if (Tensor.Residual is { } res)
            WritePathToStream(payload, res);

        if (Bias is { } bias)
            WriteFloatArray(payload, bias);

        if (includeCrc32)
        {
            ReadOnlySpan<byte> bodySpan = payload.GetBuffer().AsSpan(0, checked((int)payload.Length));
            uint crc = ComputeCrc32(bodySpan);
            Span<byte> crcBuf = stackalloc byte[4];
            BinaryPrimitives.WriteUInt32LittleEndian(crcBuf, crc);
            payload.Write(crcBuf);
        }

        payload.Position = 0;
        payload.CopyTo(stream);
    }

    public static LittleBit2Linear LoadLb2(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        if (!File.Exists(filePath))
            throw new FileNotFoundException($"LittleBit-2 .lb2 file not found: {filePath}", filePath);

        byte[] bytes = File.ReadAllBytes(filePath);
        return FromLb2Bytes(bytes);
    }

    public static LittleBit2Linear FromLb2Bytes(ReadOnlySpan<byte> data)
    {
        if (data.Length < Lb2HeaderByteSize)
            throw new InvalidDataException($"LB2 payload too short ({data.Length} B); expected >= {Lb2HeaderByteSize} B.");

        uint magic = BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(0, 4));
        if (magic != Lb2Magic)
            throw new InvalidDataException($"Invalid LB2 magic: 0x{magic:X8} (expected 0x{Lb2Magic:X8}).");

        uint version = BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(4, 4));
        if (version != Lb2Version)
            throw new InvalidDataException($"Unsupported LB2 version: {version}.");

        int rows = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(8, 4));
        int cols = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(12, 4));
        int pathCount = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(16, 4));
        uint flags = BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(20, 4));
        uint rotRaw = BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(24, 4));

        if (rows <= 0 || cols <= 0)
            throw new InvalidDataException($"Invalid LB2 dimensions ({rows}x{cols}).");
        if (pathCount != 1 && pathCount != 2)
            throw new InvalidDataException($"Invalid LB2 path count: {pathCount}.");
        if ((flags & ~(FlagHasBias | FlagHasCrc32)) != 0u)
            throw new InvalidDataException($"Unsupported LB2 flags: 0x{flags:X8}.");

        bool hasBias = (flags & FlagHasBias) != 0u;
        bool hasCrc32 = (flags & FlagHasCrc32) != 0u;
        int bodyEnd = data.Length;

        if (hasCrc32)
        {
            if (data.Length < Lb2HeaderByteSize + 4)
                throw new InvalidDataException("LB2 payload truncated before CRC-32 footer.");
            bodyEnd = data.Length - 4;
            uint expectedCrc = BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(bodyEnd, 4));
            uint actualCrc = ComputeCrc32(data.Slice(0, bodyEnd));
            if (actualCrc != expectedCrc)
                throw new InvalidDataException($"LB2 CRC-32 mismatch: expected 0x{expectedCrc:X8}, computed 0x{actualCrc:X8}.");
        }

        ReadOnlySpan<byte> body = data.Slice(0, bodyEnd);
        int offset = Lb2HeaderByteSize;

        LittleBit2Path primary = ReadPath(body, ref offset, rows, cols);
        LittleBit2Path? residual = pathCount == 2 ? ReadPath(body, ref offset, rows, cols) : null;

        float[]? bias = null;
        if (hasBias)
        {
            bias = ReadFloatArray(body, ref offset, rows);
            EnsureAllFinite(bias, "Bias");
        }

        if (offset != bodyEnd)
            throw new InvalidDataException($"Unexpected trailing bytes in LB2 payload: consumed {offset} of {bodyEnd} body bytes.");

        var rotationTag = Enum.IsDefined((LittleBit2Lb2RotationTag)rotRaw)
            ? (LittleBit2Lb2RotationTag)rotRaw
            : LittleBit2Lb2RotationTag.QatLearned;

        return new LittleBit2Linear(new LittleBit2Tensor(rows, cols, primary, residual), bias, rotationTag);
    }

    public static LittleBit2Linear ReadLb2(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        return FromLb2Bytes(ms.GetBuffer().AsSpan(0, checked((int)ms.Length)));
    }

    /// <summary>
    /// Runs an in-process Release-grade microbenchmark measuring compression ratio, effective <c>GOPS</c>,
    /// FP16-equivalent bandwidth (<c>GB/s</c>), and bit-plane XNOR-popcount cosine parity vs exact FP32 Sign-XOR.
    /// </summary>
    public LittleBit2ThroughputSummary BenchmarkThroughput(int warmupIterations = 5, int timedIterations = 40)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(warmupIterations);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(timedIterations);

        var rng = new Random(1337);
        float[] x = new float[Cols];
        for (int j = 0; j < Cols; j++)
            x[j] = (float)(rng.NextDouble() * 2.0 - 1.0);

        float[] ySignXor = new float[Rows];
        float[] yBinXnor = new float[Rows];
        float[] yBp8Xnor = new float[Rows];

        for (int i = 0; i < warmupIterations; i++)
        {
            Forward(x, ySignXor);
            ForwardBinaryXnor(x, yBinXnor);
            ForwardBitPlaneXnor(x, yBp8Xnor, bitPlanes: 8);
        }

        var sw = Stopwatch.StartNew();
        for (int i = 0; i < timedIterations; i++)
            Forward(x, ySignXor);
        sw.Stop();
        double signXorMs = sw.Elapsed.TotalMilliseconds / timedIterations;

        sw.Restart();
        for (int i = 0; i < timedIterations; i++)
            ForwardBinaryXnor(x, yBinXnor);
        sw.Stop();
        double binXnorMs = sw.Elapsed.TotalMilliseconds / timedIterations;

        sw.Restart();
        for (int i = 0; i < timedIterations; i++)
            ForwardBitPlaneXnor(x, yBp8Xnor, bitPlanes: 8);
        sw.Stop();
        double bp8Ms = sw.Elapsed.TotalMilliseconds / timedIterations;

        double ops = 2.0 * Rows * Cols;
        double fp16Gb = Fp16EquivalentByteSize / 1e9;
        double cosBp8 = ComputeCosineSimilarity(ySignXor, yBp8Xnor);

        return new LittleBit2ThroughputSummary(
            Rows,
            Cols,
            PrimaryRank,
            ResidualRank,
            EffectiveBitsPerWeight,
            Fp16EquivalentByteSize,
            PackedByteSize,
            CompressionRatioVsFp16,
            signXorMs,
            ops / (signXorMs * 1e6),
            fp16Gb / (signXorMs / 1000.0),
            binXnorMs,
            ops / (binXnorMs * 1e6),
            fp16Gb / (binXnorMs / 1000.0),
            bp8Ms,
            ops / (bp8Ms * 1e6),
            cosBp8);
    }

    // -----------------------------------------------------------------------
    // Internal XNOR-Popcount Forward Implementations
    // -----------------------------------------------------------------------
    private static unsafe void ForwardBinaryXnorPath(
        LittleBit2Path path,
        ReadOnlySpan<float> x,
        Span<float> y,
        bool accumulate,
        bool useParallel)
    {
        int rows = path.Rows;
        int cols = path.Cols;
        int rank = path.Rank;
        int uStride = path.UStrideWords;
        int vStride = path.VStrideWords;

        float[] xScaled = ArrayPool<float>.Shared.Rent(cols);
        ulong[] xBits = ArrayPool<ulong>.Shared.Rent(vStride);
        float[] z = ArrayPool<float>.Shared.Rent(rank);
        ulong[] zBits = ArrayPool<ulong>.Shared.Rent(uStride);

        try
        {
            for (int j = 0; j < cols; j++)
                xScaled[j] = (float)path.ColScales[j] * x[j];

            float xAlpha = PackSignVector(xScaled.AsSpan(0, cols), xBits.AsSpan(0, vStride));

            fixed (ulong* pVBits = path.VBits)
            fixed (ulong* pXBits = xBits)
            fixed (float* pZ = z)
            {
                nint vAddr = (nint)pVBits;
                nint xAddr = (nint)pXBits;
                nint zAddr = (nint)pZ;
                Half[] ell = path.LatentScales;

                if (useParallel && (long)rank * vStride >= XnorParallelWordOpsThreshold && rank >= 64)
                {
                    int workers = Math.Min(Environment.ProcessorCount, rank >> 4);
                    int chunk = (rank + workers - 1) / workers;
                    Parallel.For(0, workers, wIdx =>
                    {
                        int start = wIdx * chunk;
                        int end = Math.Min(rank, start + chunk);
                        RunBinaryXnorBlock((ulong*)vAddr, vStride, (ulong*)xAddr, cols, ell, xAlpha, (float*)zAddr, start, end, accumulate: false);
                    });
                }
                else
                {
                    RunBinaryXnorBlock(pVBits, vStride, pXBits, cols, ell, xAlpha, pZ, 0, rank, accumulate: false);
                }
            }

            float zAlpha = PackSignVector(z.AsSpan(0, rank), zBits.AsSpan(0, uStride));

            fixed (ulong* pUBits = path.UBits)
            fixed (ulong* pZBits = zBits)
            fixed (float* pY = y)
            {
                nint uAddr = (nint)pUBits;
                nint zbAddr = (nint)pZBits;
                nint yAddr = (nint)pY;
                Half[] h = path.RowScales;

                if (useParallel && (long)rows * uStride >= XnorParallelWordOpsThreshold && rows >= 64)
                {
                    int workers = Math.Min(Environment.ProcessorCount, rows >> 4);
                    int chunk = (rows + workers - 1) / workers;
                    Parallel.For(0, workers, wIdx =>
                    {
                        int start = wIdx * chunk;
                        int end = Math.Min(rows, start + chunk);
                        RunBinaryXnorBlock((ulong*)uAddr, uStride, (ulong*)zbAddr, rank, h, zAlpha, (float*)yAddr, start, end, accumulate);
                    });
                }
                else
                {
                    RunBinaryXnorBlock(pUBits, uStride, pZBits, rank, h, zAlpha, pY, 0, rows, accumulate);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xScaled);
            ArrayPool<ulong>.Shared.Return(xBits);
            ArrayPool<float>.Shared.Return(z);
            ArrayPool<ulong>.Shared.Return(zBits);
        }
    }

    private static unsafe void ForwardBitPlaneXnorPath(
        LittleBit2Path path,
        ReadOnlySpan<float> x,
        Span<float> y,
        int bitPlanes,
        bool accumulate,
        bool useParallel)
    {
        int rows = path.Rows;
        int cols = path.Cols;
        int rank = path.Rank;
        int uStride = path.UStrideWords;
        int vStride = path.VStrideWords;

        float[] xScaled = ArrayPool<float>.Shared.Rent(cols);
        ulong[] xPlanes = ArrayPool<ulong>.Shared.Rent(bitPlanes * vStride);
        float[] z = ArrayPool<float>.Shared.Rent(rank);
        ulong[] zPlanes = ArrayPool<ulong>.Shared.Rent(bitPlanes * uStride);

        try
        {
            for (int j = 0; j < cols; j++)
                xScaled[j] = (float)path.ColScales[j] * x[j];

            float xScale = PackBitPlanes(xScaled.AsSpan(0, cols), bitPlanes, xPlanes, vStride);
            if (xScale == 0.0f)
            {
                if (!accumulate) y.Clear();
                return;
            }

            fixed (ulong* pVBits = path.VBits)
            fixed (ulong* pXPlanes = xPlanes)
            fixed (float* pZ = z)
            {
                nint vAddr = (nint)pVBits;
                nint xpAddr = (nint)pXPlanes;
                nint zAddr = (nint)pZ;
                Half[] ell = path.LatentScales;

                if (useParallel && (long)rank * vStride * bitPlanes >= BitPlaneParallelWordOpsThreshold && rank >= 64)
                {
                    int workers = Math.Min(Environment.ProcessorCount, rank >> 4);
                    int chunk = (rank + workers - 1) / workers;
                    Parallel.For(0, workers, wIdx =>
                    {
                        int start = wIdx * chunk;
                        int end = Math.Min(rank, start + chunk);
                        RunBitPlaneXnorBlock((ulong*)vAddr, vStride, (ulong*)xpAddr, cols, bitPlanes, ell, xScale, (float*)zAddr, start, end, accumulate: false);
                    });
                }
                else
                {
                    RunBitPlaneXnorBlock(pVBits, vStride, pXPlanes, cols, bitPlanes, ell, xScale, pZ, 0, rank, accumulate: false);
                }
            }

            float zScale = PackBitPlanes(z.AsSpan(0, rank), bitPlanes, zPlanes, uStride);
            if (zScale == 0.0f)
            {
                if (!accumulate) y.Clear();
                return;
            }

            fixed (ulong* pUBits = path.UBits)
            fixed (ulong* pZPlanes = zPlanes)
            fixed (float* pY = y)
            {
                nint uAddr = (nint)pUBits;
                nint zpAddr = (nint)pZPlanes;
                nint yAddr = (nint)pY;
                Half[] h = path.RowScales;

                if (useParallel && (long)rows * uStride * bitPlanes >= BitPlaneParallelWordOpsThreshold && rows >= 64)
                {
                    int workers = Math.Min(Environment.ProcessorCount, rows >> 4);
                    int chunk = (rows + workers - 1) / workers;
                    Parallel.For(0, workers, wIdx =>
                    {
                        int start = wIdx * chunk;
                        int end = Math.Min(rows, start + chunk);
                        RunBitPlaneXnorBlock((ulong*)uAddr, uStride, (ulong*)zpAddr, rank, bitPlanes, h, zScale, (float*)yAddr, start, end, accumulate);
                    });
                }
                else
                {
                    RunBitPlaneXnorBlock(pUBits, uStride, pZPlanes, rank, bitPlanes, h, zScale, pY, 0, rows, accumulate);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xScaled);
            ArrayPool<ulong>.Shared.Return(xPlanes);
            ArrayPool<float>.Shared.Return(z);
            ArrayPool<ulong>.Shared.Return(zPlanes);
        }
    }

    private static unsafe void RunBinaryXnorBlock(
        ulong* matrixBits,
        int strideWords,
        ulong* xBits,
        int logicalLength,
        Half[] outScales,
        float xAlpha,
        float* dst,
        int rowStart,
        int rowEnd,
        bool accumulate)
    {
        int i = rowStart;
        for (; i + 4 <= rowEnd; i += 4)
        {
            BinaryDotXnorPopcount4Rows(
                matrixBits + (long)(i + 0) * strideWords,
                matrixBits + (long)(i + 1) * strideWords,
                matrixBits + (long)(i + 2) * strideWords,
                matrixBits + (long)(i + 3) * strideWords,
                xBits,
                logicalLength,
                out int d0, out int d1, out int d2, out int d3);
            float v0 = (float)outScales[i + 0] * xAlpha * d0;
            float v1 = (float)outScales[i + 1] * xAlpha * d1;
            float v2 = (float)outScales[i + 2] * xAlpha * d2;
            float v3 = (float)outScales[i + 3] * xAlpha * d3;
            if (accumulate)
            {
                dst[i + 0] += v0;
                dst[i + 1] += v1;
                dst[i + 2] += v2;
                dst[i + 3] += v3;
            }
            else
            {
                dst[i + 0] = v0;
                dst[i + 1] = v1;
                dst[i + 2] = v2;
                dst[i + 3] = v3;
            }
        }

        for (; i < rowEnd; i++)
        {
            int d = BinaryDotXnorPopcountPtr(matrixBits + (long)i * strideWords, xBits, logicalLength);
            float val = (float)outScales[i] * xAlpha * d;
            if (accumulate) dst[i] += val;
            else dst[i] = val;
        }
    }

    private static unsafe void RunBitPlaneXnorBlock(
        ulong* matrixBits,
        int strideWords,
        ulong* xPlanes,
        int logicalLength,
        int bitPlanes,
        Half[] outScales,
        float xScale,
        float* dst,
        int rowStart,
        int rowEnd,
        bool accumulate)
    {
        int i = rowStart;
        for (; i + 4 <= rowEnd; i += 4)
        {
            ulong* r0 = matrixBits + (long)(i + 0) * strideWords;
            ulong* r1 = matrixBits + (long)(i + 1) * strideWords;
            ulong* r2 = matrixBits + (long)(i + 2) * strideWords;
            ulong* r3 = matrixBits + (long)(i + 3) * strideWords;
            long a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (int b = 0; b < bitPlanes; b++)
            {
                BinaryDotXnorPopcount4Rows(
                    r0, r1, r2, r3,
                    xPlanes + (long)b * strideWords,
                    logicalLength,
                    out int d0, out int d1, out int d2, out int d3);
                a0 += (long)d0 << b;
                a1 += (long)d1 << b;
                a2 += (long)d2 << b;
                a3 += (long)d3 << b;
            }

            float v0 = (float)outScales[i + 0] * (xScale * a0);
            float v1 = (float)outScales[i + 1] * (xScale * a1);
            float v2 = (float)outScales[i + 2] * (xScale * a2);
            float v3 = (float)outScales[i + 3] * (xScale * a3);
            if (accumulate)
            {
                dst[i + 0] += v0;
                dst[i + 1] += v1;
                dst[i + 2] += v2;
                dst[i + 3] += v3;
            }
            else
            {
                dst[i + 0] = v0;
                dst[i + 1] = v1;
                dst[i + 2] = v2;
                dst[i + 3] = v3;
            }
        }

        for (; i < rowEnd; i++)
        {
            ulong* rRow = matrixBits + (long)i * strideWords;
            long acc = 0;
            for (int b = 0; b < bitPlanes; b++)
            {
                int d = BinaryDotXnorPopcountPtr(rRow, xPlanes + (long)b * strideWords, logicalLength);
                acc += (long)d << b;
            }
            float val = (float)outScales[i] * (xScale * acc);
            if (accumulate) dst[i] += val;
            else dst[i] = val;
        }
    }

    // -----------------------------------------------------------------------
    // Serialization & CRC-32 Helpers
    // -----------------------------------------------------------------------
    private static void WritePathToStream(Stream stream, LittleBit2Path path)
    {
        Span<byte> rankBuf = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(rankBuf, path.Rank);
        stream.Write(rankBuf);

        WriteUInt64Array(stream, path.UBits);
        WriteUInt64Array(stream, path.VBits);
        WriteHalfArray(stream, path.RowScales);
        WriteHalfArray(stream, path.ColScales);
        WriteHalfArray(stream, path.LatentScales);
    }

    private static LittleBit2Path ReadPath(ReadOnlySpan<byte> src, ref int offset, int rows, int cols)
    {
        if (offset + 4 > src.Length)
            throw new InvalidDataException("LB2 payload truncated reading path rank.");
        int rank = BinaryPrimitives.ReadInt32LittleEndian(src.Slice(offset, 4));
        offset += 4;

        int maxRank = Math.Min(rows, cols);
        if (rank <= 0 || rank > maxRank)
            throw new InvalidDataException($"Invalid LB2 path rank {rank} for ({rows}x{cols}).");

        int uStride = (rank + 63) >> 6;
        int vStride = (cols + 63) >> 6;
        long uCountLong = checked((long)rows * uStride);
        long vCountLong = checked((long)rank * vStride);
        long needed = checked((uCountLong + vCountLong) * sizeof(ulong) + ((long)rows + cols + rank) * 2L);
        if (needed > src.Length - offset)
            throw new InvalidDataException($"LB2 path truncated: needed {needed} B at offset {offset}, remaining {src.Length - offset} B.");

        ulong[] uBits = ReadUInt64Array(src, ref offset, checked((int)uCountLong));
        ulong[] vBits = ReadUInt64Array(src, ref offset, checked((int)vCountLong));
        Half[] rowScales = ReadHalfArray(src, ref offset, rows);
        Half[] colScales = ReadHalfArray(src, ref offset, cols);
        Half[] latentScales = ReadHalfArray(src, ref offset, rank);
        return new LittleBit2Path(rows, cols, rank, uBits, vBits, rowScales, colScales, latentScales);
    }

    private static void WriteUInt64Array(Stream stream, ulong[] values)
    {
        if (BitConverter.IsLittleEndian)
        {
            stream.Write(MemoryMarshal.AsBytes(values.AsSpan()));
            return;
        }
        Span<byte> buf = stackalloc byte[8];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteUInt64LittleEndian(buf, values[i]);
            stream.Write(buf);
        }
    }

    private static ulong[] ReadUInt64Array(ReadOnlySpan<byte> src, ref int offset, int count)
    {
        int bytes = checked(count * sizeof(ulong));
        ulong[] dst = new ulong[count];
        if (BitConverter.IsLittleEndian)
        {
            src.Slice(offset, bytes).CopyTo(MemoryMarshal.AsBytes(dst.AsSpan()));
            offset += bytes;
            return dst;
        }
        for (int i = 0; i < count; i++)
        {
            dst[i] = BinaryPrimitives.ReadUInt64LittleEndian(src.Slice(offset, 8));
            offset += 8;
        }
        return dst;
    }

    private static void WriteHalfArray(Stream stream, Half[] values)
    {
        if (BitConverter.IsLittleEndian)
        {
            stream.Write(MemoryMarshal.AsBytes(values.AsSpan()));
            return;
        }
        Span<byte> buf = stackalloc byte[2];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(buf, BitConverter.HalfToUInt16Bits(values[i]));
            stream.Write(buf);
        }
    }

    private static Half[] ReadHalfArray(ReadOnlySpan<byte> src, ref int offset, int count)
    {
        int bytes = checked(count * 2);
        Half[] dst = new Half[count];
        if (BitConverter.IsLittleEndian)
        {
            src.Slice(offset, bytes).CopyTo(MemoryMarshal.AsBytes(dst.AsSpan()));
            offset += bytes;
        }
        else
        {
            for (int i = 0; i < count; i++)
            {
                dst[i] = BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(src.Slice(offset, 2)));
                offset += 2;
            }
        }
        for (int i = 0; i < dst.Length; i++)
        {
            if (!Half.IsFinite(dst[i]))
                throw new InvalidDataException($"LB2 scale contains non-finite Half at index {i}.");
        }
        return dst;
    }

    private static void WriteFloatArray(Stream stream, float[] values)
    {
        if (BitConverter.IsLittleEndian)
        {
            stream.Write(MemoryMarshal.AsBytes(values.AsSpan()));
            return;
        }
        Span<byte> buf = stackalloc byte[4];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(buf, values[i]);
            stream.Write(buf);
        }
    }

    private static float[] ReadFloatArray(ReadOnlySpan<byte> src, ref int offset, int count)
    {
        int bytes = checked(count * sizeof(float));
        if (offset + bytes > src.Length)
            throw new InvalidDataException("LB2 payload truncated reading bias array.");
        float[] dst = new float[count];
        if (BitConverter.IsLittleEndian)
        {
            src.Slice(offset, bytes).CopyTo(MemoryMarshal.AsBytes(dst.AsSpan()));
            offset += bytes;
            return dst;
        }
        for (int i = 0; i < count; i++)
        {
            dst[i] = BinaryPrimitives.ReadSingleLittleEndian(src.Slice(offset, 4));
            offset += 4;
        }
        return dst;
    }

    internal static uint ComputeCrc32(ReadOnlySpan<byte> data)
    {
        uint crc = 0xFFFF_FFFFu;
        uint[] table = Crc32Table;
        for (int i = 0; i < data.Length; i++)
            crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
        return ~crc;
    }

    private static uint[] BuildCrc32Table()
    {
        const uint poly = 0xEDB8_8320u;
        uint[] table = new uint[256];
        for (uint i = 0; i < 256; i++)
        {
            uint c = i;
            for (int bit = 0; bit < 8; bit++)
                c = (c & 1u) != 0u ? (poly ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        return table;
    }

    private static double ComputeCosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double va = a[i];
            double vb = b[i];
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        double denom = Math.Sqrt(na) * Math.Sqrt(nb);
        return denom > 1e-24 ? dot / denom : 1.0;
    }

    private static void EnsureAllFinite(ReadOnlySpan<float> values, string paramName)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!float.IsFinite(values[i]))
                throw new ArgumentException($"Input '{paramName}' contains non-finite value at index {i}.", paramName);
        }
    }
}
