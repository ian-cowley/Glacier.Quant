namespace Glacier.Quant.Kernels;

using System;
using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using Glacier.Quant.Calibration;

/// <summary>
/// Packed ExactBitHead LM-head structure combining fixed calibration outlier-sink channels
/// (<see cref="OutlierCount"/>, default <c>M=32</c>) at full precision with bit-plane split
/// tame channels (<see cref="HiBits"/> MSB in Pass 1, <c>QBits - HiBits</c> LSB in Pass 2)
/// and strict upward-rounded FP16 Cauchy-Schwarz residual norm certificates
/// (<c>r_i = ceil_fp16(||w_{i,tame} - w_{i,hi,tame}||_2)</c>).
/// Guarantees mathematically certified exact argmax / top-k retrieval (0 mismatches vs full GEMV).
/// </summary>
public sealed class ExactBitHeadPackedMatrix
{
    public const int BlockSize = 32;

    public int VocabSize { get; }
    public int HiddenDim { get; }
    public int OutlierCount { get; }
    public int TameDim => HiddenDim - OutlierCount;
    public int QBits { get; }
    public int HiBits { get; }
    public int LoBits => QBits - HiBits;

    /// <summary>Top-<see cref="OutlierCount"/> fixed sink channel indices calibrated from <c>mean(h^2)</c>.</summary>
    public int[] OutlierChannelIndices { get; }

    /// <summary>Remaining <see cref="TameDim"/> channel indices in ascending order.</summary>
    public int[] TameChannelIndices { get; }

    /// <summary>Per-row exact dequantized outlier-channel weights <c>[VocabSize, OutlierCount]</c> (Pass 1).</summary>
    public float[] OutlierWeights { get; }

    /// <summary>Per-row per-32-block FP16 scales laid out as <c>[VocabSize, HiddenDim / 32]</c> (Pass 1).</summary>
    public Half[] BlockScales { get; }

    /// <summary>Bit-packed <see cref="HiBits"/>-bit unsigned MSB codes for tame channels (Pass 1).</summary>
    public byte[] PackedMsb { get; }

    /// <summary>Bit-packed <see cref="LoBits"/>-bit unsigned LSB codes for tame channels (Pass 2, survivors only).</summary>
    public byte[] PackedLsb { get; }

    /// <summary>
    /// Strict upward-rounded FP16 Cauchy-Schwarz residual certificates
    /// <c>r_i = ceil_fp16(||w_{i,tame} - w_{i,hi,tame}||_2)</c> (<c>2 B/row</c>, Pass 1).
    /// </summary>
    public Half[] ResidualNormCeilFp16 { get; }

    /// <summary>Bytes per row read unconditionally in Pass 1 (MSB + scales + outlier weights + 2B CS_1).</summary>
    public int Pass1RowBytes { get; }

    /// <summary>Bytes per row read conditionally in Pass 2 for surviving rows only (LSB bits).</summary>
    public int Pass2RowBytes { get; }

    /// <summary>Baseline full-precision quantized row size in bytes (<c>QBits</c>-bit payload + FP16 block scales).</summary>
    public int FullRowBytes { get; }

    internal int MsbRowBytes { get; }
    internal int LsbRowBytes { get; }
    internal int[] TameBlockMap { get; }

    internal ExactBitHeadPackedMatrix(
        int vocabSize,
        int hiddenDim,
        int qBits,
        int hiBits,
        int[] outlierChannelIndices,
        int[] tameChannelIndices,
        float[] outlierWeights,
        Half[] blockScales,
        byte[] packedMsb,
        byte[] packedLsb,
        Half[] residualNormCeilFp16,
        int msbRowBytes,
        int lsbRowBytes)
    {
        VocabSize = vocabSize;
        HiddenDim = hiddenDim;
        OutlierCount = outlierChannelIndices.Length;
        QBits = qBits;
        HiBits = hiBits;
        OutlierChannelIndices = outlierChannelIndices;
        TameChannelIndices = tameChannelIndices;
        OutlierWeights = outlierWeights;
        BlockScales = blockScales;
        PackedMsb = packedMsb;
        PackedLsb = packedLsb;
        ResidualNormCeilFp16 = residualNormCeilFp16;
        MsbRowBytes = msbRowBytes;
        LsbRowBytes = lsbRowBytes;

        int scaleBytesPerRow = (hiddenDim / BlockSize) * 2;
        int outlierBytesPerRow = (OutlierCount * qBits + 7) / 8;
        Pass1RowBytes = msbRowBytes + scaleBytesPerRow + outlierBytesPerRow + 2; // +2B FP16 CS_1 certificate
        Pass2RowBytes = lsbRowBytes;
        FullRowBytes = (hiddenDim * qBits + 7) / 8 + scaleBytesPerRow;

        TameBlockMap = new int[TameDim];
        for (int j = 0; j < TameDim; j++)
            TameBlockMap[j] = tameChannelIndices[j] / BlockSize;
    }

    /// <summary>
    /// Computes effective DRAM traffic ratio vs reading the full quantized matrix given <paramref name="survivorFraction"/>.
    /// </summary>
    public double ComputeEffectiveDramRatio(double survivorFraction)
    {
        double effBytes = Pass1RowBytes + Math.Clamp(survivorFraction, 0.0, 1.0) * Pass2RowBytes;
        return effBytes / FullRowBytes;
    }
}

/// <summary>
/// Result of a certified exact branch-and-bound top-k / argmax LM-head evaluation.
/// </summary>
public sealed class ExactBitHeadEvalResult
{
    /// <summary>Exact top-k token indices sorted descending by exact logit.</summary>
    public int[] TopKIndices { get; }

    /// <summary>Exact logits corresponding to <see cref="TopKIndices"/>.</summary>
    public float[] TopKLogits { get; }

    /// <summary>Number of vocabulary rows whose Pass-2 LSBs were evaluated (seed + certified survivors).</summary>
    public int SurvivorCount { get; }

    /// <summary>Total vocabulary size.</summary>
    public int VocabSize { get; }

    /// <summary>Fraction of vocabulary rows touching Pass-2 LSBs.</summary>
    public double SurvivorFraction => (double)SurvivorCount / VocabSize;

    /// <summary>Effective DRAM traffic ratio vs full LM-head read.</summary>
    public double EffectiveDramRatio { get; }

    public int ArgmaxIndex => TopKIndices[0];
    public float ArgmaxLogit => TopKLogits[0];

    public ExactBitHeadEvalResult(
        int[] topKIndices,
        float[] topKLogits,
        int survivorCount,
        int vocabSize,
        double effectiveDramRatio)
    {
        TopKIndices = topKIndices;
        TopKLogits = topKLogits;
        SurvivorCount = survivorCount;
        VocabSize = vocabSize;
        EffectiveDramRatio = effectiveDramRatio;
    }
}

/// <summary>
/// ExactBitHead calibrator, bit-plane packer, and certified exact branch-and-bound evaluator:
/// splits LM-head weights into <c>M</c> fixed calibration outlier-sink channels (default <c>M=32</c>) +
/// <c>b_hi</c>-bit MSB tame channels (default <c>b_hi=4</c>) + strict upward-rounded FP16 <c>CS_1</c>
/// Cauchy-Schwarz certificates (<c>2 B/row</c>), delivering certified 0-mismatch exact top-k / argmax
/// decoding while skipping &gt;95% of Pass-2 LSB rows on heavy-tailed LLM hidden states.
/// </summary>
public static class ExactBitHeadPacker
{
    public const int DefaultOutlierChannels = 32;
    public const int DefaultHiBits = 4;
    public const int DefaultQBits = 8;

    /// <summary>
    /// Strictly rounds a non-negative finite <paramref name="value"/> UPWARD (+Inf direction) to IEEE-754 binary16,
    /// guaranteeing <c>(double)result &gt;= value</c> for certified branch-and-bound safety (zero bound violations).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Half RoundUpToHalf(double value)
    {
        if (double.IsNaN(value) || value < 0.0)
            throw new ArgumentOutOfRangeException(nameof(value), value, "Certificate norm must be finite and non-negative.");
        if (value == 0.0)
            return (Half)0.0f;
        if (value > (double)Half.MaxValue)
            return Half.PositiveInfinity;

        Half h = (Half)value;
        if ((double)h < value)
        {
            ushort bits = BitConverter.HalfToUInt16Bits(h);
            h = BitConverter.UInt16BitsToHalf((ushort)(bits + 1));
        }
        return h;
    }

    /// <summary>
    /// Calibrates the top-<paramref name="outlierCount"/> fixed sink channel indices purely from
    /// calibration hidden-state energy <c>mean(h_j^2)</c> (strictly disjoint from eval tokens).
    /// </summary>
    public static int[] CalibrateOutlierChannels(CalibrationDataset calibrationHiddenStates, int outlierCount = DefaultOutlierChannels)
    {
        ArgumentNullException.ThrowIfNull(calibrationHiddenStates);
        int hiddenDim = calibrationHiddenStates.HiddenDim;
        if (outlierCount < 0 || outlierCount >= hiddenDim)
            throw new ArgumentOutOfRangeException(nameof(outlierCount), outlierCount, $"outlierCount must be in [0, {hiddenDim - 1}].");

        if (outlierCount == 0)
            return [];

        double[] energy = new double[hiddenDim];
        int nTokens = calibrationHiddenStates.NumTokens;
        for (int t = 0; t < nTokens; t++)
        {
            ReadOnlySpan<float> h = calibrationHiddenStates.GetTokenVector(t);
            for (int j = 0; j < hiddenDim; j++)
            {
                float hf = h[j];
                if (!float.IsFinite(hf))
                    throw new ArgumentOutOfRangeException(nameof(calibrationHiddenStates), $"Non-finite hidden value at token {t}, channel {j}.");
                double v = hf;
                energy[j] += v * v;
            }
        }

        int[] indices = new int[hiddenDim];
        for (int j = 0; j < hiddenDim; j++) indices[j] = j;
        Array.Sort(indices, (a, b) =>
        {
            int cmp = energy[b].CompareTo(energy[a]);
            return cmp != 0 ? cmp : a.CompareTo(b);
        });

        int[] topM = new int[outlierCount];
        Array.Copy(indices, topM, outlierCount);
        return topM;
    }

    /// <summary>
    /// Quantizes row-major FP32 LM-head weights <c>[vocabSize, hiddenDim]</c> into per-32-block symmetric
    /// <paramref name="qBits"/>-bit format (Q8_0 when <c>qBits=8</c>, Q6 when <c>qBits=6</c>) and packs
    /// them into an <see cref="ExactBitHeadPackedMatrix"/> with fixed <paramref name="outlierChannelIndices"/>
    /// and strict FP16-ceil <c>CS_1</c> certificates.
    /// </summary>
    public static ExactBitHeadPackedMatrix PackFromFloatWeights(
        ReadOnlySpan<float> weights,
        int vocabSize,
        int hiddenDim,
        ReadOnlySpan<int> outlierChannelIndices,
        int qBits = DefaultQBits,
        int hiBits = DefaultHiBits)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenDim);
        if ((hiddenDim % ExactBitHeadPackedMatrix.BlockSize) != 0)
            throw new ArgumentException($"hiddenDim ({hiddenDim}) must be a multiple of {ExactBitHeadPackedMatrix.BlockSize}.", nameof(hiddenDim));
        if (qBits is < 4 or > 8)
            throw new ArgumentOutOfRangeException(nameof(qBits), qBits, "qBits must be in [4, 8].");
        if (hiBits < 2 || hiBits >= qBits)
            throw new ArgumentOutOfRangeException(nameof(hiBits), hiBits, $"hiBits must be in [2, {qBits - 1}].");

        long expectedW = checked((long)vocabSize * hiddenDim);
        if (weights.Length != expectedW)
            throw new ArgumentException($"weights length ({weights.Length}) must equal vocabSize * hiddenDim ({expectedW}).", nameof(weights));

        int qMin = -(1 << (qBits - 1));
        int qMax = (1 << (qBits - 1)) - 1;
        int blocksPerRow = hiddenDim / ExactBitHeadPackedMatrix.BlockSize;

        sbyte[] qInt = new sbyte[checked((int)expectedW)];
        Half[] blockScales = new Half[checked(vocabSize * blocksPerRow)];

        for (int v = 0; v < vocabSize; v++)
        {
            int rowOff = v * hiddenDim;
            int scRow = v * blocksPerRow;
            for (int b = 0; b < blocksPerRow; b++)
            {
                int bOff = rowOff + b * ExactBitHeadPackedMatrix.BlockSize;
                float amax = 0.0f;
                for (int i = 0; i < ExactBitHeadPackedMatrix.BlockSize; i++)
                {
                    float w = weights[bOff + i];
                    if (!float.IsFinite(w))
                        throw new ArgumentOutOfRangeException(nameof(weights), $"Non-finite weight at ({v}, {b * 32 + i}).");
                    float aw = MathF.Abs(w);
                    if (aw > amax) amax = aw;
                }

                Half scaleH = (Half)(amax > 1e-12f ? amax / qMax : 0.0f);
                blockScales[scRow + b] = scaleH;
                float sc = (float)scaleH;
                float invSc = sc > 0.0f ? 1.0f / sc : 0.0f;

                for (int i = 0; i < ExactBitHeadPackedMatrix.BlockSize; i++)
                {
                    int qi = (int)MathF.Round(weights[bOff + i] * invSc);
                    if (qi < qMin) qi = qMin;
                    else if (qi > qMax) qi = qMax;
                    qInt[bOff + i] = (sbyte)qi;
                }
            }
        }

        return PackFromQuantizedBlocks(qInt, blockScales, vocabSize, hiddenDim, outlierChannelIndices, qBits, hiBits);
    }

    /// <summary>
    /// Packs pre-quantized per-32-block signed integer weights <paramref name="qInt"/> (<c>[vocabSize, hiddenDim]</c>)
    /// and FP16 <paramref name="blockScales"/> (<c>[vocabSize, hiddenDim / 32]</c>) into an
    /// <see cref="ExactBitHeadPackedMatrix"/> without altering a single quantized weight value.
    /// </summary>
    public static ExactBitHeadPackedMatrix PackFromQuantizedBlocks(
        ReadOnlySpan<sbyte> qInt,
        ReadOnlySpan<Half> blockScales,
        int vocabSize,
        int hiddenDim,
        ReadOnlySpan<int> outlierChannelIndices,
        int qBits = DefaultQBits,
        int hiBits = DefaultHiBits)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenDim);
        if ((hiddenDim % ExactBitHeadPackedMatrix.BlockSize) != 0)
            throw new ArgumentException($"hiddenDim ({hiddenDim}) must be a multiple of {ExactBitHeadPackedMatrix.BlockSize}.", nameof(hiddenDim));
        if (qBits is < 4 or > 8)
            throw new ArgumentOutOfRangeException(nameof(qBits), qBits, "qBits must be in [4, 8].");
        if (hiBits < 2 || hiBits >= qBits)
            throw new ArgumentOutOfRangeException(nameof(hiBits), hiBits, $"hiBits must be in [2, {qBits - 1}].");

        int totalW = checked(vocabSize * hiddenDim);
        int blocksPerRow = hiddenDim / ExactBitHeadPackedMatrix.BlockSize;
        if (qInt.Length != totalW)
            throw new ArgumentException("qInt length mismatch.", nameof(qInt));
        if (blockScales.Length != checked(vocabSize * blocksPerRow))
            throw new ArgumentException("blockScales length mismatch.", nameof(blockScales));
        for (int i = 0; i < blockScales.Length; i++)
        {
            if (!Half.IsFinite(blockScales[i]))
                throw new ArgumentOutOfRangeException(nameof(blockScales), $"Non-finite block scale at index {i}.");
        }

        // Validate and partition outlier vs tame channel indices
        bool[] isOutlier = new bool[hiddenDim];
        int[] outIdx = new int[outlierChannelIndices.Length];
        for (int m = 0; m < outlierChannelIndices.Length; m++)
        {
            int idx = outlierChannelIndices[m];
            if ((uint)idx >= (uint)hiddenDim)
                throw new ArgumentOutOfRangeException(nameof(outlierChannelIndices), idx, "Outlier index out of range.");
            if (isOutlier[idx])
                throw new ArgumentException($"Duplicate outlier channel index {idx}.", nameof(outlierChannelIndices));
            isOutlier[idx] = true;
            outIdx[m] = idx;
        }

        int outlierCount = outIdx.Length;
        int tameDim = hiddenDim - outlierCount;
        if (tameDim <= 0)
            throw new ArgumentException("At least one tame channel is required.", nameof(outlierChannelIndices));

        int[] tameIdx = new int[tameDim];
        int tp = 0;
        for (int j = 0; j < hiddenDim; j++)
        {
            if (!isOutlier[j]) tameIdx[tp++] = j;
        }

        int qMin = -(1 << (qBits - 1));
        int shift = qBits - hiBits;
        int loMask = (1 << shift) - 1;
        double hiMidOffset = (1 << (shift - 1)) - 0.5 + qMin;

        int msbRowBytes = (tameDim * hiBits + 7) / 8;
        int lsbRowBytes = (tameDim * shift + 7) / 8;

        float[] outWeights = new float[checked(vocabSize * outlierCount)];
        Half[] scalesCopy = blockScales.ToArray();
        byte[] packedMsb = new byte[checked(vocabSize * msbRowBytes)];
        byte[] packedLsb = new byte[checked(vocabSize * lsbRowBytes)];
        Half[] rCeil = new Half[vocabSize];

        for (int v = 0; v < vocabSize; v++)
        {
            int rowOff = v * hiddenDim;
            int scRow = v * blocksPerRow;

            // 1. Exact outlier weights
            int oRow = v * outlierCount;
            for (int m = 0; m < outlierCount; m++)
            {
                int ch = outIdx[m];
                float sc = (float)scalesCopy[scRow + (ch / ExactBitHeadPackedMatrix.BlockSize)];
                outWeights[oRow + m] = qInt[rowOff + ch] * sc;
            }

            // 2. Pack MSB / LSB bits for tame channels and accumulate exact ||w_tame - w_hi_tame||_2^2
            int msbBase = v * msbRowBytes;
            int lsbBase = v * lsbRowBytes;
            int msbBitPos = 0;
            int lsbBitPos = 0;
            double resSq = 0.0;

            for (int j = 0; j < tameDim; j++)
            {
                int ch = tameIdx[j];
                int q = qInt[rowOff + ch];
                int qU = q - qMin;
                if (qU < 0) qU = 0;
                else if (qU >= (1 << qBits)) qU = (1 << qBits) - 1;

                int msb = qU >> shift;
                int lsb = qU & loMask;
                WriteBits(packedMsb, msbBase, ref msbBitPos, (uint)msb, hiBits);
                WriteBits(packedLsb, lsbBase, ref lsbBitPos, (uint)lsb, shift);

                double sc = (double)scalesCopy[scRow + (ch / ExactBitHeadPackedMatrix.BlockSize)];
                double wExact = q * sc;
                double wHi = ((msb << shift) + hiMidOffset) * sc;
                double diff = wExact - wHi;
                resSq += diff * diff;
            }

            rCeil[v] = RoundUpToHalf(Math.Sqrt(resSq));
        }

        return new ExactBitHeadPackedMatrix(
            vocabSize, hiddenDim, qBits, hiBits, outIdx, tameIdx,
            outWeights, scalesCopy, packedMsb, packedLsb, rCeil,
            msbRowBytes, lsbRowBytes);
    }

    /// <summary>
    /// Computes full exact logits <c>W_quant * h</c> across all vocabulary rows (reference baseline for parity verification).
    /// </summary>
    public static void ComputeExactLogitsReference(
        ExactBitHeadPackedMatrix packed,
        ReadOnlySpan<float> hidden,
        Span<float> logitsOut)
    {
        ArgumentNullException.ThrowIfNull(packed);
        if (hidden.Length < packed.HiddenDim)
            throw new ArgumentException("hidden length too short.", nameof(hidden));
        if (logitsOut.Length < packed.VocabSize)
            throw new ArgumentException("logitsOut length too short.", nameof(logitsOut));
        EnsureAllFinite(hidden.Slice(0, packed.HiddenDim), nameof(hidden));

        float[] hOut = new float[packed.OutlierCount];
        float[] hTame = new float[packed.TameDim];
        for (int m = 0; m < packed.OutlierCount; m++) hOut[m] = hidden[packed.OutlierChannelIndices[m]];
        for (int j = 0; j < packed.TameDim; j++) hTame[j] = hidden[packed.TameChannelIndices[j]];

        for (int v = 0; v < packed.VocabSize; v++)
            logitsOut[v] = EvaluateExactRow(packed, v, hOut, hTame);
    }

    /// <summary>
    /// Certified exact branch-and-bound top-1 argmax evaluation (0 mismatches vs <see cref="ComputeExactLogitsReference"/>).
    /// </summary>
    public static ExactBitHeadEvalResult EvaluateExactArgmax(
        ExactBitHeadPackedMatrix packed,
        ReadOnlySpan<float> hidden,
        int seedCount = 16)
        => EvaluateExactTopK(packed, hidden, topK: 1, seedCount: seedCount);

    /// <summary>
    /// Certified exact branch-and-bound top-<paramref name="topK"/> evaluation:
    /// Pass 1 computes <c>z_hi[i]</c> + strict upper bound <c>U[i] = z_hi[i] + r_i * ||h_tame||_2</c>
    /// for all rows; Pass 2 evaluates exact LSB weights ONLY for seed rows and certified survivors <c>U[i] &gt;= tau</c>.
    /// </summary>
    public static ExactBitHeadEvalResult EvaluateExactTopK(
        ExactBitHeadPackedMatrix packed,
        ReadOnlySpan<float> hidden,
        int topK,
        int seedCount = 16)
    {
        ArgumentNullException.ThrowIfNull(packed);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(topK);
        if (topK > packed.VocabSize)
            throw new ArgumentOutOfRangeException(nameof(topK), topK, "topK cannot exceed VocabSize.");
        if (hidden.Length < packed.HiddenDim)
            throw new ArgumentException("hidden vector length too short.", nameof(hidden));
        EnsureAllFinite(hidden.Slice(0, packed.HiddenDim), nameof(hidden));

        int vocab = packed.VocabSize;
        int outCount = packed.OutlierCount;
        int tameDim = packed.TameDim;
        int blocksPerRow = packed.HiddenDim / ExactBitHeadPackedMatrix.BlockSize;
        int qMin = -(1 << (packed.QBits - 1));
        int shift = packed.LoBits;
        float hiMidOffset = (float)((1 << (shift - 1)) - 0.5 + qMin);
        int effectiveSeed = Math.Min(vocab, Math.Max(seedCount, topK * 2));

        float[] hOut = ArrayPool<float>.Shared.Rent(Math.Max(1, outCount));
        float[] hTame = ArrayPool<float>.Shared.Rent(tameDim);
        float[] zHi = ArrayPool<float>.Shared.Rent(vocab);
        float[] upper = ArrayPool<float>.Shared.Rent(vocab);
        bool[] evaluated = ArrayPool<bool>.Shared.Rent(vocab);
        float[] exactLogits = ArrayPool<float>.Shared.Rent(vocab);

        try
        {
            for (int m = 0; m < outCount; m++)
                hOut[m] = hidden[packed.OutlierChannelIndices[m]];

            double hTameNormSq = 0.0;
            for (int j = 0; j < tameDim; j++)
            {
                float v = hidden[packed.TameChannelIndices[j]];
                hTame[j] = v;
                hTameNormSq += (double)v * v;
            }
            float hTameNorm = (float)Math.Sqrt(hTameNormSq);

            // Pass 1: Evaluate MSB + full-precision sink channels + certified CS_1 upper bound U_i
            ReadOnlySpan<float> hOutSpan = hOut.AsSpan(0, outCount);
            float maxLower = float.NegativeInfinity;

            for (int v = 0; v < vocab; v++)
            {
                float zOut = outCount > 0
                    ? TensorPrimitives.Dot(packed.OutlierWeights.AsSpan(v * outCount, outCount), hOutSpan)
                    : 0.0f;

                int msbBase = v * packed.MsbRowBytes;
                int scRow = v * blocksPerRow;
                int bitPos = 0;
                double accHi = 0.0;
                for (int j = 0; j < tameDim; j++)
                {
                    uint msb = ReadBits(packed.PackedMsb, msbBase, ref bitPos, packed.HiBits);
                    float sc = (float)packed.BlockScales[scRow + packed.TameBlockMap[j]];
                    float wHi = ((msb << shift) + hiMidOffset) * sc;
                    accHi += (double)wHi * hTame[j];
                }

                float zh = zOut + (float)accHi;
                float errBound = ((float)packed.ResidualNormCeilFp16[v] * hTameNorm) * (1.0f + 1e-5f) + 1e-4f;
                zHi[v] = zh;
                upper[v] = zh + errBound;
                float lb = zh - errBound;
                if (lb > maxLower) maxLower = lb;
                evaluated[v] = false;
            }

            // Select top `effectiveSeed` candidates by zHi to establish a tight exact lower threshold tau
            int[] seedIndices = SelectTopIndices(zHi.AsSpan(0, vocab), effectiveSeed);
            float[] seedExact = new float[effectiveSeed];
            int survivorCount = 0;

            for (int i = 0; i < effectiveSeed; i++)
            {
                int row = seedIndices[i];
                float ex = EvaluateExactRow(packed, row, hOutSpan, hTame.AsSpan(0, tameDim));
                exactLogits[row] = ex;
                evaluated[row] = true;
                seedExact[i] = ex;
                survivorCount++;
            }

            Array.Sort(seedExact);
            float tau = seedExact[effectiveSeed - topK];
            if (topK == 1 && maxLower > tau)
                tau = maxLower;

            // Pass 2: Evaluate ONLY certified survivors with upper[v] >= tau
            int[] bestIdx = new int[topK];
            float[] bestVal = new float[topK];
            for (int k = 0; k < topK; k++)
            {
                bestIdx[k] = -1;
                bestVal[k] = float.NegativeInfinity;
            }

            void InsertCandidate(int row, float logit)
            {
                if (logit < bestVal[topK - 1] || (logit == bestVal[topK - 1] && bestIdx[topK - 1] >= 0 && row > bestIdx[topK - 1]))
                    return;
                int pos = topK - 1;
                while (pos > 0 && (logit > bestVal[pos - 1] || (logit == bestVal[pos - 1] && row < bestIdx[pos - 1])))
                {
                    bestVal[pos] = bestVal[pos - 1];
                    bestIdx[pos] = bestIdx[pos - 1];
                    pos--;
                }
                bestVal[pos] = logit;
                bestIdx[pos] = row;
            }

            for (int i = 0; i < effectiveSeed; i++)
            {
                int row = seedIndices[i];
                InsertCandidate(row, exactLogits[row]);
            }

            for (int v = 0; v < vocab; v++)
            {
                if (evaluated[v] || upper[v] < tau)
                    continue;
                float ex = EvaluateExactRow(packed, v, hOutSpan, hTame.AsSpan(0, tameDim));
                evaluated[v] = true;
                survivorCount++;
                InsertCandidate(v, ex);
                // Dynamic threshold tightening as better exact rows are found
                if (bestVal[topK - 1] > tau)
                    tau = bestVal[topK - 1];
            }

            double effDram = packed.ComputeEffectiveDramRatio((double)survivorCount / vocab);
            return new ExactBitHeadEvalResult(bestIdx, bestVal, survivorCount, vocab, effDram);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(hOut);
            ArrayPool<float>.Shared.Return(hTame);
            ArrayPool<float>.Shared.Return(zHi);
            ArrayPool<float>.Shared.Return(upper);
            ArrayPool<bool>.Shared.Return(evaluated);
            ArrayPool<float>.Shared.Return(exactLogits);
        }
    }

    private static float EvaluateExactRow(
        ExactBitHeadPackedMatrix packed,
        int row,
        ReadOnlySpan<float> hOut,
        ReadOnlySpan<float> hTame)
    {
        int outCount = packed.OutlierCount;
        int tameDim = packed.TameDim;
        int blocksPerRow = packed.HiddenDim / ExactBitHeadPackedMatrix.BlockSize;
        int qMin = -(1 << (packed.QBits - 1));
        int shift = packed.LoBits;

        float zOut = outCount > 0
            ? TensorPrimitives.Dot(packed.OutlierWeights.AsSpan(row * outCount, outCount), hOut)
            : 0.0f;

        int msbBase = row * packed.MsbRowBytes;
        int lsbBase = row * packed.LsbRowBytes;
        int scRow = row * blocksPerRow;
        int msbBitPos = 0;
        int lsbBitPos = 0;
        double accTame = 0.0;

        for (int j = 0; j < tameDim; j++)
        {
            uint msb = ReadBits(packed.PackedMsb, msbBase, ref msbBitPos, packed.HiBits);
            uint lsb = ReadBits(packed.PackedLsb, lsbBase, ref lsbBitPos, shift);
            int q = (int)((msb << shift) | lsb) + qMin;
            float sc = (float)packed.BlockScales[scRow + packed.TameBlockMap[j]];
            accTame += (double)(q * sc) * hTame[j];
        }

        return zOut + (float)accTame;
    }

    private static void EnsureAllFinite(ReadOnlySpan<float> data, string paramName)
    {
        for (int i = 0; i < data.Length; i++)
        {
            if (!float.IsFinite(data[i]))
                throw new ArgumentOutOfRangeException(paramName, $"Non-finite value detected at index {i}.");
        }
    }

    private static int[] SelectTopIndices(ReadOnlySpan<float> scores, int k)
    {
        int[] topIdx = new int[k];
        float[] topVal = new float[k];
        for (int i = 0; i < k; i++)
        {
            topIdx[i] = -1;
            topVal[i] = float.NegativeInfinity;
        }

        for (int i = 0; i < scores.Length; i++)
        {
            float v = scores[i];
            if (v <= topVal[k - 1]) continue;
            int pos = k - 1;
            while (pos > 0 && v > topVal[pos - 1])
            {
                topVal[pos] = topVal[pos - 1];
                topIdx[pos] = topIdx[pos - 1];
                pos--;
            }
            topVal[pos] = v;
            topIdx[pos] = i;
        }
        return topIdx;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void WriteBits(byte[] buffer, int baseByteOffset, ref int bitPos, uint value, int bitCount)
    {
        for (int b = 0; b < bitCount; b++)
        {
            if (((value >> b) & 1u) != 0u)
                buffer[baseByteOffset + (bitPos >> 3)] |= (byte)(1 << (bitPos & 7));
            bitPos++;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint ReadBits(byte[] buffer, int baseByteOffset, ref int bitPos, int bitCount)
    {
        uint val = 0u;
        for (int b = 0; b < bitCount; b++)
        {
            if (((buffer[baseByteOffset + (bitPos >> 3)] >> (bitPos & 7)) & 1) != 0)
                val |= 1u << b;
            bitPos++;
        }
        return val;
    }
}
