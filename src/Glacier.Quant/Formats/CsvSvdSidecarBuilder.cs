namespace Glacier.Quant.Formats;

using System;
using System.Buffers;
using System.Buffers.Binary;
using System.IO;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;
using Glacier.Quant.Kernels;

/// <summary>
/// Configuration options for <see cref="CsvSvdSidecarBuilder"/>.
/// </summary>
public sealed record CsvSvdBuildOptions
{
    /// <summary>Rank of the truncated SVD basis (<c>V_r</c>). Must be a positive multiple of 32 for Q8_0 packing.</summary>
    public int Rank { get; init; } = 64;

    /// <summary>Number of orthogonal residual k-means clusters (<c>C &lt;= 65536</c>).</summary>
    public int NumClusters { get; init; } = 2048;

    /// <summary>Total k-means iterations (mini-batch passes followed by 2 full Lloyd refinement passes).</summary>
    public int KMeansIterations { get; init; } = 12;

    /// <summary>Oversampling dimension <c>p</c> for randomized SVD range finding.</summary>
    public int SvdOversampling { get; init; } = 16;

    /// <summary>Number of subspace power iterations for randomized SVD.</summary>
    public int SvdPowerIterations { get; init; } = 2;

    /// <summary>Deterministic PRNG seed for randomized SVD and k-means initialization.</summary>
    public int Seed { get; init; } = 42;
}

/// <summary>
/// Soundness verification report produced by <see cref="CsvSvdSidecar.VerifySoundness"/>.
/// </summary>
public readonly record struct CsvSvdVerificationReport(
    int NumTests,
    int BoundViolations,
    int ExactGreedyMatches,
    double MeanEvaluatedFraction);

/// <summary>
/// In-memory representation of a Strix-compatible <c>STXCSV64</c> v1 CSV-SVD branch-and-bound
/// <c>lm_head</c> sidecar with ceiling-rounded FP16 residual norms for zero false negatives.
/// </summary>
public sealed class CsvSvdSidecar
{
    public const string BinaryMagic = "STXCSV64";
    public const uint BinaryVersion = 1;
    public const int BinaryHeaderBytes = 64;

    public int VocabSize { get; }
    public int HiddenDim { get; }
    public int Rank { get; }
    public int NumClusters { get; }
    public int WTildeRowBytes { get; }

    /// <summary>Orthonormal right singular basis <c>[Rank, HiddenDim]</c> (FP32 row-major).</summary>
    public float[] Vr { get; }

    /// <summary>Q8_0-quantized projected rows <c>W @ V_r^T</c> (<c>[VocabSize * WTildeRowBytes]</c>).</summary>
    public byte[] WTildeQ8 { get; }

    /// <summary>Per-row Q8_0 quantization L2 error bound <c>delta[VocabSize]</c> (FP32).</summary>
    public float[] Delta { get; }

    /// <summary>FP16-quantized orthogonal cluster centroids <c>mu_perp[NumClusters, HiddenDim]</c>.</summary>
    public Half[] CentroidsF16 { get; }

    /// <summary>Per-token cluster assignment <c>cid[VocabSize]</c>.</summary>
    public ushort[] ClusterIds { get; }

    /// <summary>Per-token exact residual norm upper bound <c>rho[VocabSize]</c> (FP32).</summary>
    public float[] Rho { get; }

    /// <summary>Per-token ceiling-rounded FP16 residual norm <c>rho_f16[VocabSize]</c> (never rounds downward).</summary>
    public Half[] RhoF16 { get; }

    /// <summary>Per-cluster maximum residual radius <c>R_c[NumClusters]</c> (FP32).</summary>
    public float[] ClusterRadii { get; }

    public CsvSvdSidecar(
        int vocabSize,
        int hiddenDim,
        int rank,
        int numClusters,
        int wTildeRowBytes,
        float[] vr,
        byte[] wTildeQ8,
        float[] delta,
        Half[] centroidsF16,
        ushort[] clusterIds,
        float[] rho,
        Half[] rhoF16,
        float[] clusterRadii)
    {
        VocabSize = vocabSize;
        HiddenDim = hiddenDim;
        Rank = rank;
        NumClusters = numClusters;
        WTildeRowBytes = wTildeRowBytes;
        Vr = vr;
        WTildeQ8 = wTildeQ8;
        Delta = delta;
        CentroidsF16 = centroidsF16;
        ClusterIds = clusterIds;
        Rho = rho;
        RhoF16 = rhoF16;
        ClusterRadii = clusterRadii;
    }

    /// <summary>
    /// Writes the exact <c>STXCSV64</c> v1 binary sidecar compatible with Strix <c>CsvSvdLmHead</c>
    /// and <c>tools/build_lmhead_sidecar.py</c>.
    /// </summary>
    public void WriteToFile(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024);
        WriteToStream(fs);
    }

    /// <summary>
    /// Writes the exact <c>STXCSV64</c> v1 binary sidecar to <paramref name="stream"/>.
    /// </summary>
    public void WriteToStream(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);

        Span<byte> header = stackalloc byte[BinaryHeaderBytes];
        header.Clear();
        Encoding.ASCII.GetBytes(BinaryMagic, header[..8]);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(8, 4), BinaryVersion);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(12, 4), (uint)VocabSize);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(16, 4), (uint)HiddenDim);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(20, 4), (uint)Rank);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(24, 4), (uint)NumClusters);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(28, 4), (uint)WTildeRowBytes);
        stream.Write(header);

        WriteFloatSpan(stream, Vr);
        stream.Write(WTildeQ8);
        WriteFloatSpan(stream, Delta);
        WriteHalfSpan(stream, CentroidsF16);
        WriteUInt16Span(stream, ClusterIds);
        WriteFloatSpan(stream, Rho);
        WriteFloatSpan(stream, ClusterRadii);
        stream.Flush();
    }

    /// <summary>
    /// Reads an <c>STXCSV64</c> v1 binary sidecar from disk.
    /// </summary>
    public static CsvSvdSidecar ReadFromFile(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 1024 * 1024);
        return ReadFromStream(fs);
    }

    /// <summary>
    /// Reads an <c>STXCSV64</c> v1 binary sidecar from <paramref name="stream"/>.
    /// </summary>
    public static CsvSvdSidecar ReadFromStream(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);

        Span<byte> header = stackalloc byte[BinaryHeaderBytes];
        stream.ReadExactly(header);
        if (!header[..8].SequenceEqual("STXCSV64"u8))
            throw new InvalidDataException("Invalid CSV-SVD sidecar magic; expected 'STXCSV64'.");

        uint version = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(8, 4));
        if (version != BinaryVersion)
            throw new InvalidDataException($"Unsupported CSV-SVD sidecar version {version}.");

        int vocab = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(12, 4)));
        int dim = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(16, 4)));
        int rank = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(20, 4)));
        int clusters = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(24, 4)));
        int rowBytes = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(28, 4)));

        const int MaxVocab = 2_000_000;
        const int MaxDim = 65_536;
        const int MaxClusters = 65_536;
        if (vocab <= 0 || vocab > MaxVocab)
            throw new InvalidDataException($"Corrupt CSV-SVD header: vocab ({vocab}) out of range.");
        if (dim <= 0 || dim > MaxDim)
            throw new InvalidDataException($"Corrupt CSV-SVD header: dim ({dim}) out of range.");
        if (rank <= 0 || rank > dim || (rank % BlockQ8_0.BlockSize) != 0)
            throw new InvalidDataException($"Corrupt CSV-SVD header: rank ({rank}) must be positive, <= dim ({dim}), and a multiple of {BlockQ8_0.BlockSize}.");
        if (clusters <= 0 || clusters > MaxClusters)
            throw new InvalidDataException($"Corrupt CSV-SVD header: clusters ({clusters}) out of range.");
        int expectedRowBytes = checked((rank / BlockQ8_0.BlockSize) * 34);
        if (rowBytes != expectedRowBytes)
            throw new InvalidDataException($"Corrupt CSV-SVD header: rowBytes ({rowBytes}) != expected ({expectedRowBytes}).");

        long payloadBytes = checked(
            checked((long)rank * dim * sizeof(float)) +
            checked((long)vocab * rowBytes) +
            checked((long)vocab * sizeof(float)) +
            checked((long)clusters * dim * sizeof(ushort)) +
            checked((long)vocab * sizeof(ushort)) +
            checked((long)vocab * sizeof(float)) +
            checked((long)clusters * sizeof(float)));
        if (stream.CanSeek && payloadBytes > stream.Length - stream.Position)
            throw new InvalidDataException($"Corrupt CSV-SVD sidecar: payload requires {payloadBytes} bytes but only {stream.Length - stream.Position} bytes remain.");

        float[] vr = ReadFloatArray(stream, checked(rank * dim));
        byte[] wTildeQ8 = new byte[checked(vocab * rowBytes)];
        stream.ReadExactly(wTildeQ8);
        float[] delta = ReadFloatArray(stream, vocab);
        Half[] centroids = ReadHalfArray(stream, checked(clusters * dim));
        ushort[] cid = ReadUInt16Array(stream, vocab);
        for (int i = 0; i < cid.Length; i++)
        {
            if (cid[i] >= clusters)
                throw new InvalidDataException($"Corrupt CSV-SVD sidecar: cluster id {cid[i]} >= clusters ({clusters}) at row {i}.");
        }
        float[] rho = ReadFloatArray(stream, vocab);
        float[] rc = ReadFloatArray(stream, clusters);

        Half[] rhoF16 = new Half[vocab];
        for (int i = 0; i < vocab; i++)
            rhoF16[i] = CsvSvdSidecarBuilder.FloatToHalfCeil(rho[i]);

        return new CsvSvdSidecar(vocab, dim, rank, clusters, rowBytes, vr, wTildeQ8, delta, centroids, cid, rho, rhoF16, rc);
    }

    /// <summary>
    /// Verifies mathematical soundness (zero bound violations) and exact greedy argmax parity
    /// against dense <paramref name="weightsRowMajor"/> on synthetic peaked hidden states.
    /// </summary>
    public CsvSvdVerificationReport VerifySoundness(ReadOnlySpan<float> weightsRowMajor, int numTests = 32, int seed = 123)
    {
        if (weightsRowMajor.Length != checked(VocabSize * HiddenDim))
            throw new ArgumentException("Weights buffer length does not match VocabSize * HiddenDim.", nameof(weightsRowMajor));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numTests);

        int blocksPerRow = Rank / BlockQ8_0.BlockSize;
        float[] wTildeRec = new float[checked(VocabSize * Rank)];
        for (int i = 0; i < VocabSize; i++)
        {
            ReadOnlySpan<BlockQ8_0> srcBlocks = MemoryMarshal.Cast<byte, BlockQ8_0>(
                WTildeQ8.AsSpan(i * WTildeRowBytes, WTildeRowBytes));
            SimdQuantizer.DequantizeRowQ8_0(srcBlocks[..blocksPerRow], wTildeRec.AsSpan(i * Rank, Rank));
        }

        float[] centroidsF32 = new float[CentroidsF16.Length];
        for (int i = 0; i < CentroidsF16.Length; i++)
            centroidsF32[i] = (float)CentroidsF16[i];

        float[] h = new float[HiddenDim];
        float[] hPar = new float[Rank];
        float[] hPerp = new float[HiddenDim];
        float[] cDots = new float[NumClusters];
        float[] exactLogits = new float[VocabSize];
        float[] ubs = new float[VocabSize];
        int[] order = new int[VocabSize];

        var rng = new Random(seed);
        int violations = 0;
        int exactMatches = 0;
        double sumEvalFrac = 0.0;

        for (int t = 0; t < numTests; t++)
        {
            int targetTok = rng.Next(VocabSize);
            ReadOnlySpan<float> wTarget = weightsRowMajor.Slice(targetTok * HiddenDim, HiddenDim);
            float wNorm = TensorPrimitives.Norm(wTarget) + 1e-6f;
            for (int d = 0; d < HiddenDim; d++)
            {
                double u1 = Math.Max(1e-12, rng.NextDouble());
                double u2 = rng.NextDouble();
                float noise = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2)) * 0.65f;
                h[d] = 16.0f * (wTarget[d] / wNorm) + noise;
            }

            // Exact logits and argmax
            float trueMax = float.NegativeInfinity;
            int trueTop1 = 0;
            for (int i = 0; i < VocabSize; i++)
            {
                float dot = TensorPrimitives.Dot(weightsRowMajor.Slice(i * HiddenDim, HiddenDim), h);
                exactLogits[i] = dot;
                if (dot > trueMax)
                {
                    trueMax = dot;
                    trueTop1 = i;
                }
            }

            // Project h into parallel + orthogonal components
            Array.Copy(h, hPerp, HiddenDim);
            for (int j = 0; j < Rank; j++)
            {
                ReadOnlySpan<float> vj = Vr.AsSpan(j * HiddenDim, HiddenDim);
                float pj = TensorPrimitives.Dot(vj, h);
                hPar[j] = pj;
                TensorPrimitives.MultiplyAdd(vj, -pj, hPerp, hPerp);
            }

            float normPar = TensorPrimitives.Norm(hPar);
            float normPerp = TensorPrimitives.Norm(hPerp);

            for (int c = 0; c < NumClusters; c++)
                cDots[c] = TensorPrimitives.Dot(centroidsF32.AsSpan(c * HiddenDim, HiddenDim), hPerp);

            for (int i = 0; i < VocabSize; i++)
            {
                float parDot = TensorPrimitives.Dot(wTildeRec.AsSpan(i * Rank, Rank), hPar);
                float ub = parDot + cDots[ClusterIds[i]] + Delta[i] * normPar + (float)RhoF16[i] * normPerp;
                ubs[i] = ub;
                if (ub + 1e-3f < exactLogits[i])
                    violations++;
                order[i] = i;
            }

            Array.Sort(order, (a, b) => ubs[b].CompareTo(ubs[a]));

            float bestLogit = float.NegativeInfinity;
            int bestId = -1;
            int evaluated = 0;
            int[] steps = [Math.Min(64, VocabSize), Math.Min(256, VocabSize), Math.Min(1024, VocabSize), Math.Min(4096, VocabSize), VocabSize];
            foreach (int m in steps)
            {
                if (m <= evaluated) continue;
                for (int k = evaluated; k < m; k++)
                {
                    int idx = order[k];
                    float val = exactLogits[idx];
                    if (val > bestLogit)
                    {
                        bestLogit = val;
                        bestId = idx;
                    }
                }
                evaluated = m;
                if (m == VocabSize || ubs[order[m]] <= bestLogit)
                    break;
            }

            if (bestId == trueTop1)
                exactMatches++;
            sumEvalFrac += (double)evaluated / VocabSize;
        }

        return new CsvSvdVerificationReport(numTests, violations, exactMatches, sumEvalFrac / numTests);
    }

    private static void WriteFloatSpan(Stream stream, ReadOnlySpan<float> values)
    {
        if (values.IsEmpty) return;
        if (BitConverter.IsLittleEndian)
        {
            stream.Write(MemoryMarshal.AsBytes(values));
            return;
        }
        byte[] buf = new byte[values.Length * 4];
        for (int i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(i * 4, 4), values[i]);
        stream.Write(buf);
    }

    private static void WriteHalfSpan(Stream stream, ReadOnlySpan<Half> values)
    {
        if (values.IsEmpty) return;
        if (BitConverter.IsLittleEndian)
        {
            stream.Write(MemoryMarshal.AsBytes(values));
            return;
        }
        byte[] buf = new byte[values.Length * 2];
        for (int i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteHalfLittleEndian(buf.AsSpan(i * 2, 2), values[i]);
        stream.Write(buf);
    }

    private static void WriteUInt16Span(Stream stream, ReadOnlySpan<ushort> values)
    {
        if (values.IsEmpty) return;
        if (BitConverter.IsLittleEndian)
        {
            stream.Write(MemoryMarshal.AsBytes(values));
            return;
        }
        byte[] buf = new byte[values.Length * 2];
        for (int i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(i * 2, 2), values[i]);
        stream.Write(buf);
    }

    private static float[] ReadFloatArray(Stream stream, int count)
    {
        byte[] bytes = new byte[checked(count * 4)];
        stream.ReadExactly(bytes);
        float[] arr = new float[count];
        if (BitConverter.IsLittleEndian)
        {
            MemoryMarshal.Cast<byte, float>(bytes).CopyTo(arr);
        }
        else
        {
            for (int i = 0; i < count; i++)
                arr[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(i * 4, 4));
        }
        return arr;
    }

    private static Half[] ReadHalfArray(Stream stream, int count)
    {
        byte[] bytes = new byte[checked(count * 2)];
        stream.ReadExactly(bytes);
        Half[] arr = new Half[count];
        if (BitConverter.IsLittleEndian)
        {
            MemoryMarshal.Cast<byte, Half>(bytes).CopyTo(arr);
        }
        else
        {
            for (int i = 0; i < count; i++)
                arr[i] = BinaryPrimitives.ReadHalfLittleEndian(bytes.AsSpan(i * 2, 2));
        }
        return arr;
    }

    private static ushort[] ReadUInt16Array(Stream stream, int count)
    {
        byte[] bytes = new byte[checked(count * 2)];
        stream.ReadExactly(bytes);
        ushort[] arr = new ushort[count];
        if (BitConverter.IsLittleEndian)
        {
            MemoryMarshal.Cast<byte, ushort>(bytes).CopyTo(arr);
        }
        else
        {
            for (int i = 0; i < count; i++)
                arr[i] = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(i * 2, 2));
        }
        return arr;
    }
}

/// <summary>
/// Builds mathematically exact <c>STXCSV64</c> v1 CSV-SVD branch-and-bound <c>lm_head</c> sidecars
/// (rank-<c>r</c> SVD basis + Q8_0 projected rows + orthogonal residual clusters + ceiling-rounded FP16 residual norms)
/// matching <c>Glacier.Engine/src/csv_svd_lmhead.cpp</c> and <c>tools/build_lmhead_sidecar.py</c>.
/// </summary>
public static class CsvSvdSidecarBuilder
{
    /// <summary>
    /// Converts an IEEE FP32 value to FP16 rounding toward <c>+Infinity</c> (ceiling) so upper-bound
    /// residual norms <c>rho_i</c> never round downward and preserve zero false-negative pruning.
    /// Matches <c>f32_to_f16_ceil</c> in <c>Glacier.Engine/src/csv_svd_lmhead.cpp</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Half FloatToHalfCeil(float x)
    {
        if (float.IsNaN(x)) return Half.NaN;
        Half h = (Half)x;
        if (float.IsPositiveInfinity(x) || (float)h >= x)
            return h;

        ushort bits = BitConverter.HalfToUInt16Bits(h);
        if (x >= 0.0f)
        {
            if ((bits & 0x7FFFu) < 0x7C00u)
                bits++;
            return BitConverter.UInt16BitsToHalf(bits);
        }

        // Negative values in sign-magnitude FP16: moving toward +Infinity decreases magnitude.
        if ((bits & 0x7FFFu) == 0u)
            return BitConverter.UInt16BitsToHalf((ushort)0x0001); // +smallest subnormal
        bits--;
        return BitConverter.UInt16BitsToHalf(bits);
    }

    /// <summary>
    /// Builds a complete <see cref="CsvSvdSidecar"/> from row-major <c>output.weight</c>
    /// (<c>[vocabSize, hiddenDim]</c>).
    /// </summary>
    public static CsvSvdSidecar Build(
        float[] weightsRowMajor,
        int vocabSize,
        int hiddenDim,
        CsvSvdBuildOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(weightsRowMajor);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenDim);
        if (weightsRowMajor.Length != checked(vocabSize * hiddenDim))
            throw new ArgumentException($"Weights length ({weightsRowMajor.Length}) must equal vocabSize * hiddenDim ({checked(vocabSize * hiddenDim)}).", nameof(weightsRowMajor));

        options ??= new CsvSvdBuildOptions();
        int rank = options.Rank;
        if (rank <= 0 || rank > hiddenDim || (rank % BlockQ8_0.BlockSize) != 0)
            throw new ArgumentOutOfRangeException(nameof(options), $"Rank ({rank}) must be a positive multiple of {BlockQ8_0.BlockSize} and <= hiddenDim ({hiddenDim}).");

        int nClusters = options.NumClusters;
        if (nClusters <= 0 || nClusters > 65536 || nClusters > vocabSize)
            throw new ArgumentOutOfRangeException(nameof(options), $"NumClusters ({nClusters}) must be in [1, min(65536, vocabSize={vocabSize})].");

        int kMeansIters = Math.Max(2, options.KMeansIterations);
        int oversample = Math.Max(0, Math.Min(options.SvdOversampling, hiddenDim - rank));
        int powerIters = Math.Max(0, options.SvdPowerIterations);

        // 1. Randomized Rank-r SVD for orthonormal right singular basis V_r [rank, hiddenDim]
        float[] vr = ComputeTopRightSingularVectors(weightsRowMajor, vocabSize, hiddenDim, rank, oversample, powerIters, options.Seed);

        // 2. Project W_tilde = W @ V_r^T [vocabSize, rank], quantize to GGML Q8_0, and compute exact error delta[i]
        int blocksPerRow = rank / BlockQ8_0.BlockSize;
        int wRowBytes = blocksPerRow * Unsafe.SizeOf<BlockQ8_0>();
        float[] wTilde = new float[checked(vocabSize * rank)];
        byte[] wTildeQ8 = new byte[checked(vocabSize * wRowBytes)];
        float[] delta = new float[vocabSize];

        Parallel.For(0, vocabSize, i =>
        {
            ReadOnlySpan<float> wRow = weightsRowMajor.AsSpan(i * hiddenDim, hiddenDim);
            Span<float> wtRow = wTilde.AsSpan(i * rank, rank);
            for (int r = 0; r < rank; r++)
                wtRow[r] = TensorPrimitives.Dot(wRow, vr.AsSpan(r * hiddenDim, hiddenDim));

            Span<BlockQ8_0> qDst = MemoryMarshal.Cast<byte, BlockQ8_0>(
                wTildeQ8.AsSpan(i * wRowBytes, wRowBytes));
            SimdQuantizer.QuantizeRowQ8_0(wtRow, qDst);

            Span<float> recon = stackalloc float[rank <= 256 ? rank : 0];
            float[]? rented = rank > 256 ? ArrayPool<float>.Shared.Rent(rank) : null;
            try
            {
                Span<float> reconBuf = rented != null ? rented.AsSpan(0, rank) : recon;
                SimdQuantizer.DequantizeRowQ8_0(qDst, reconBuf);
                double err2 = 0.0;
                for (int r = 0; r < rank; r++)
                {
                    double diff = wtRow[r] - reconBuf[r];
                    err2 += diff * diff;
                }
                delta[i] = (float)(Math.Sqrt(err2) * 1.0001 + 1e-6);
            }
            finally
            {
                if (rented != null) ArrayPool<float>.Shared.Return(rented);
            }
        });

        // 3. Build orthogonal residual W_perp = W - W_tilde @ V_r [vocabSize, hiddenDim]
        float[] wPerp = new float[checked(vocabSize * hiddenDim)];
        Parallel.For(0, vocabSize, i =>
        {
            ReadOnlySpan<float> wRow = weightsRowMajor.AsSpan(i * hiddenDim, hiddenDim);
            Span<float> perpRow = wPerp.AsSpan(i * hiddenDim, hiddenDim);
            wRow.CopyTo(perpRow);

            ReadOnlySpan<float> wtRow = wTilde.AsSpan(i * rank, rank);
            for (int r = 0; r < rank; r++)
            {
                float c = wtRow[r];
                if (c != 0.0f)
                    TensorPrimitives.MultiplyAdd(vr.AsSpan(r * hiddenDim, hiddenDim), -c, perpRow, perpRow);
            }
        });

        // 4. Mini-batch + Lloyd K-means on W_perp, then FP16 centroid quantization BEFORE computing rho[i]
        Half[] centroidsF16 = ClusterResidualCentroids(wPerp, vocabSize, hiddenDim, nClusters, kMeansIters, options.Seed);

        // 5. Evaluate exact residual norms against FP16-rounded centroids (plus safety margin + ceiling FP16)
        float[] centroidsEval = new float[centroidsF16.Length];
        float[] cNorm2 = new float[nClusters];
        for (int c = 0; c < nClusters; c++)
        {
            int cOff = c * hiddenDim;
            double n2 = 0.0;
            for (int d = 0; d < hiddenDim; d++)
            {
                float v = (float)centroidsF16[cOff + d];
                centroidsEval[cOff + d] = v;
                n2 += (double)v * v;
            }
            cNorm2[c] = (float)n2;
        }

        ushort[] cid = new ushort[vocabSize];
        float[] rho = new float[vocabSize];
        Half[] rhoF16 = new Half[vocabSize];
        float[] clusterRadii = new float[nClusters];

        Parallel.For(0, vocabSize, i =>
        {
            ReadOnlySpan<float> x = wPerp.AsSpan(i * hiddenDim, hiddenDim);
            int bestC = 0;
            float bestScore = float.NegativeInfinity;
            for (int c = 0; c < nClusters; c++)
            {
                float dot = TensorPrimitives.Dot(x, centroidsEval.AsSpan(c * hiddenDim, hiddenDim));
                float score = 2.0f * dot - cNorm2[c];
                if (score > bestScore)
                {
                    bestScore = score;
                    bestC = c;
                }
            }

            cid[i] = (ushort)bestC;
            ReadOnlySpan<float> mu = centroidsEval.AsSpan(bestC * hiddenDim, hiddenDim);
            double dist2 = 0.0;
            for (int d = 0; d < hiddenDim; d++)
            {
                double diff = x[d] - mu[d];
                dist2 += diff * diff;
            }

            float r = (float)(Math.Sqrt(dist2) * 1.0001 + 1e-5);
            rho[i] = r;
            rhoF16[i] = FloatToHalfCeil(r);
        });

        for (int i = 0; i < vocabSize; i++)
        {
            int c = cid[i];
            if (rho[i] > clusterRadii[c])
                clusterRadii[c] = rho[i];
        }

        return new CsvSvdSidecar(
            vocabSize,
            hiddenDim,
            rank,
            nClusters,
            wRowBytes,
            vr,
            wTildeQ8,
            delta,
            centroidsF16,
            cid,
            rho,
            rhoF16,
            clusterRadii);
    }

    /// <summary>
    /// Builds and writes an <c>STXCSV64</c> v1 sidecar directly to <paramref name="outputPath"/>.
    /// </summary>
    public static CsvSvdSidecar BuildAndWrite(
        float[] weightsRowMajor,
        int vocabSize,
        int hiddenDim,
        string outputPath,
        CsvSvdBuildOptions? options = null)
    {
        CsvSvdSidecar sidecar = Build(weightsRowMajor, vocabSize, hiddenDim, options);
        sidecar.WriteToFile(outputPath);
        return sidecar;
    }

    private static float[] ComputeTopRightSingularVectors(
        float[] w,
        int vocab,
        int dim,
        int rank,
        int oversample,
        int powerIters,
        int seed)
    {
        int rOv = Math.Min(dim, rank + oversample);
        var rng = new Random(seed);

        // Omega [dim, rOv] row-major
        double[] qd = new double[checked(dim * rOv)];
        for (int i = 0; i < qd.Length; i++)
        {
            double u1 = Math.Max(1e-12, rng.NextDouble());
            double u2 = rng.NextDouble();
            qd[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }
        LittleBit2Svd.OrthonormalizeRowMajorColumns(qd, dim, rOv);

        double[] y = new double[checked(vocab * rOv)];
        MultiplyRowMajorMatByDouble(w, vocab, dim, qd, rOv, y);

        for (int it = 0; it < powerIters; it++)
        {
            MultiplyRowMajorMatTByDouble(w, vocab, dim, y, rOv, qd);
            LittleBit2Svd.OrthonormalizeRowMajorColumns(qd, dim, rOv);
            MultiplyRowMajorMatByDouble(w, vocab, dim, qd, rOv, y);
        }

        // Gram matrix G = Y^T @ Y [rOv, rOv] (symmetric PSD)
        double[] gram = new double[checked(rOv * rOv)];
        for (int i = 0; i < vocab; i++)
        {
            int yOff = i * rOv;
            for (int a = 0; a < rOv; a++)
            {
                double ya = y[yOff + a];
                if (ya == 0.0) continue;
                int gOff = a * rOv;
                for (int b = a; b < rOv; b++)
                    gram[gOff + b] += ya * y[yOff + b];
            }
        }
        for (int a = 0; a < rOv; a++)
        {
            for (int b = 0; b < a; b++)
                gram[a * rOv + b] = gram[b * rOv + a];
        }

        JacobiSymmetricEigen(gram, rOv, out double[] eigVals, out double[] eigVecsColMajor);

        int[] order = new int[rOv];
        for (int i = 0; i < rOv; i++) order[i] = i;
        Array.Sort(order, (a, b) => eigVals[b].CompareTo(eigVals[a]));

        // V_r^T = Q_d @ eigVecs[:, top rank] -> [dim, rank], then transpose and re-orthonormalize rows
        double[] vrCols = new double[checked(dim * rank)];
        for (int r = 0; r < rank; r++)
        {
            int eigCol = order[r];
            for (int d = 0; d < dim; d++)
            {
                double sum = 0.0;
                int qOff = d * rOv;
                for (int k = 0; k < rOv; k++)
                    sum += qd[qOff + k] * eigVecsColMajor[eigCol * rOv + k];
                vrCols[d * rank + r] = sum;
            }
        }
        LittleBit2Svd.OrthonormalizeRowMajorColumns(vrCols, dim, rank);

        float[] vr = new float[checked(rank * dim)];
        for (int r = 0; r < rank; r++)
        {
            for (int d = 0; d < dim; d++)
                vr[r * dim + d] = (float)vrCols[d * rank + r];
        }
        return vr;
    }

    private static void MultiplyRowMajorMatByDouble(
        float[] a, int m, int k, double[] b, int n, double[] c)
    {
        Parallel.For(0, m, i =>
        {
            ReadOnlySpan<float> aRow = a.AsSpan(i * k, k);
            Span<double> cRow = c.AsSpan(i * n, n);
            cRow.Clear();
            for (int p = 0; p < k; p++)
            {
                double ap = aRow[p];
                if (ap == 0.0) continue;
                ReadOnlySpan<double> bRow = b.AsSpan(p * n, n);
                for (int j = 0; j < n; j++)
                    cRow[j] += ap * bRow[j];
            }
        });
    }

    private static void MultiplyRowMajorMatTByDouble(
        float[] a, int m, int k, double[] b, int n, double[] c)
    {
        Array.Clear(c, 0, checked(k * n));
        object mergeLock = new();
        Parallel.For(0, m, () => new double[checked(k * n)], (i, _, local) =>
        {
            ReadOnlySpan<float> aRow = a.AsSpan(i * k, k);
            ReadOnlySpan<double> bRow = b.AsSpan(i * n, n);
            for (int p = 0; p < k; p++)
            {
                double ap = aRow[p];
                if (ap == 0.0) continue;
                int lOff = p * n;
                for (int j = 0; j < n; j++)
                    local[lOff + j] += ap * bRow[j];
            }
            return local;
        },
        local =>
        {
            lock (mergeLock)
            {
                for (int idx = 0; idx < c.Length; idx++)
                    c[idx] += local[idx];
            }
        });
    }

    private static void JacobiSymmetricEigen(
        double[] matrixRowMajor, int n, out double[] eigenvalues, out double[] eigenvectorsColMajor)
    {
        double[] a = (double[])matrixRowMajor.Clone();
        double[] v = new double[checked(n * n)];
        for (int i = 0; i < n; i++)
            v[i * n + i] = 1.0;

        for (int sweep = 0; sweep < 64; sweep++)
        {
            double maxOff = 0.0;
            for (int p = 0; p < n - 1; p++)
            {
                for (int q = p + 1; q < n; q++)
                {
                    double apq = a[p * n + q];
                    double absApq = Math.Abs(apq);
                    if (absApq > maxOff) maxOff = absApq;
                    if (absApq <= 1e-15) continue;

                    double app = a[p * n + p];
                    double aqq = a[q * n + q];
                    double tau = (aqq - app) / (2.0 * apq);
                    double t = tau >= 0.0
                        ? 1.0 / (tau + Math.Sqrt(1.0 + tau * tau))
                        : -1.0 / (-tau + Math.Sqrt(1.0 + tau * tau));
                    double c = 1.0 / Math.Sqrt(1.0 + t * t);
                    double s = t * c;

                    a[p * n + p] = app - t * apq;
                    a[q * n + q] = aqq + t * apq;
                    a[p * n + q] = 0.0;
                    a[q * n + p] = 0.0;

                    for (int r = 0; r < n; r++)
                    {
                        if (r == p || r == q) continue;
                        double arp = a[r * n + p];
                        double arq = a[r * n + q];
                        double nrp = c * arp - s * arq;
                        double nrq = s * arp + c * arq;
                        a[r * n + p] = nrp;
                        a[p * n + r] = nrp;
                        a[r * n + q] = nrq;
                        a[q * n + r] = nrq;
                    }

                    int colP = p * n;
                    int colQ = q * n;
                    for (int r = 0; r < n; r++)
                    {
                        double vrp = v[colP + r];
                        double vrq = v[colQ + r];
                        v[colP + r] = c * vrp - s * vrq;
                        v[colQ + r] = s * vrp + c * vrq;
                    }
                }
            }

            if (maxOff <= 1e-13)
                break;
        }

        eigenvalues = new double[n];
        for (int i = 0; i < n; i++)
            eigenvalues[i] = a[i * n + i];
        eigenvectorsColMajor = v;
    }

    private static Half[] ClusterResidualCentroids(
        float[] wPerp,
        int vocab,
        int dim,
        int nClusters,
        int kMeansIters,
        int seed)
    {
        var rng = new Random(seed ^ 0x517CC1B7);
        int[] perm = new int[vocab];
        for (int i = 0; i < vocab; i++) perm[i] = i;

        // Partial Fisher-Yates for nClusters distinct seed rows
        for (int c = 0; c < nClusters; c++)
        {
            int j = rng.Next(c, vocab);
            (perm[c], perm[j]) = (perm[j], perm[c]);
        }

        float[] centroids = new float[checked(nClusters * dim)];
        for (int c = 0; c < nClusters; c++)
            Array.Copy(wPerp, perm[c] * dim, centroids, c * dim, dim);

        float[] cNorm2 = new float[nClusters];
        float[] newCentroids = new float[centroids.Length];
        int[] counts = new int[nClusters];
        int batchSize = Math.Min(vocab, 32768);
        int[] batchIdx = new int[batchSize];

        for (int it = 0; it < kMeansIters; it++)
        {
            for (int c = 0; c < nClusters; c++)
            {
                ReadOnlySpan<float> mu = centroids.AsSpan(c * dim, dim);
                cNorm2[c] = TensorPrimitives.Dot(mu, mu);
            }

            Array.Clear(newCentroids);
            Array.Clear(counts);

            bool isFullLloyd = it >= kMeansIters - 2;
            int activeCount;
            if (isFullLloyd)
            {
                activeCount = vocab;
            }
            else
            {
                activeCount = batchSize;
                for (int k = 0; k < batchSize; k++)
                {
                    int j = rng.Next(k, vocab);
                    (perm[k], perm[j]) = (perm[j], perm[k]);
                    batchIdx[k] = perm[k];
                }
            }

            int[] assignments = new int[activeCount];
            Parallel.For(0, activeCount, k =>
            {
                int rowIdx = isFullLloyd ? k : batchIdx[k];
                ReadOnlySpan<float> x = wPerp.AsSpan(rowIdx * dim, dim);
                int bestC = 0;
                float bestScore = float.NegativeInfinity;
                for (int c = 0; c < nClusters; c++)
                {
                    float dot = TensorPrimitives.Dot(x, centroids.AsSpan(c * dim, dim));
                    float score = 2.0f * dot - cNorm2[c];
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestC = c;
                    }
                }
                assignments[k] = bestC;
            });

            for (int k = 0; k < activeCount; k++)
            {
                int rowIdx = isFullLloyd ? k : batchIdx[k];
                int c = assignments[k];
                counts[c]++;
                TensorPrimitives.Add(
                    newCentroids.AsSpan(c * dim, dim),
                    wPerp.AsSpan(rowIdx * dim, dim),
                    newCentroids.AsSpan(c * dim, dim));
            }

            for (int c = 0; c < nClusters; c++)
            {
                int cnt = counts[c];
                Span<float> cDst = centroids.AsSpan(c * dim, dim);
                if (cnt > 0)
                {
                    float inv = 1.0f / cnt;
                    ReadOnlySpan<float> cNew = newCentroids.AsSpan(c * dim, dim);
                    if (isFullLloyd)
                    {
                        TensorPrimitives.Multiply(cNew, inv, cDst);
                    }
                    else
                    {
                        for (int d = 0; d < dim; d++)
                            cDst[d] = 0.25f * cDst[d] + 0.75f * (cNew[d] * inv);
                    }
                }
                else if (isFullLloyd)
                {
                    int pick = rng.Next(vocab);
                    wPerp.AsSpan(pick * dim, dim).CopyTo(cDst);
                }
            }
        }

        Half[] centroidsF16 = new Half[centroids.Length];
        for (int i = 0; i < centroids.Length; i++)
            centroidsF16[i] = (Half)centroids[i];
        return centroidsF16;
    }
}
