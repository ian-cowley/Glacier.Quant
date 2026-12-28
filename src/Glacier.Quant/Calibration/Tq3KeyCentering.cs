namespace Glacier.Quant.Calibration;

using System;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using Glacier.Quant.Kernels;

/// <summary>
/// Per-KV-head Key centering profile and attention-sink preservation metadata for 3-bit TurboQuant
/// (<c>TQ3</c>) KV cache compression.
/// On non-QK-Norm architectures (e.g., Qwen2.5, Llama), persistent per-head Key DC offsets account for
/// a large share of <c>||k||^2</c>; centering keys before <c>Pi_1</c> rotation and adding the scalar
/// query bias <c>&lt;q, mu_h&gt;</c> once per query reduces TQ3 attention-score MSE by &gt;100x at ~0 bpw,
/// while preserving zero-mean QK-Norm keys (e.g., Gemma 4, Qwen3) with zero regression.
/// </summary>
public sealed class Tq3KeyCenteringProfile
{
    public int NumKvHeads { get; }
    public int HeadDim { get; }
    public int ProtectedSinkTokens { get; }

    /// <summary>Per-KV-head Key mean vectors laid out row-major as <c>[NumKvHeads, HeadDim]</c>.</summary>
    public float[] KeyMean { get; }

    /// <summary>
    /// Empirical DC energy fraction <c>||mu_h||^2 / mean(||k_h||^2)</c> per KV head in <c>[0, 1]</c>.
    /// Values near <c>0</c> indicate QK-Norm / zero-mean keys; values &gt; <c>0.2</c> indicate strong DC bias.
    /// </summary>
    public float[] DcEnergyFraction { get; }

    public Tq3KeyCenteringProfile(
        int numKvHeads,
        int headDim,
        int protectedSinkTokens,
        float[] keyMean,
        float[] dcEnergyFraction)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numKvHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);
        ArgumentOutOfRangeException.ThrowIfNegative(protectedSinkTokens);
        ArgumentNullException.ThrowIfNull(keyMean);
        ArgumentNullException.ThrowIfNull(dcEnergyFraction);

        int expectedMean = checked(numKvHeads * headDim);
        if (keyMean.Length != expectedMean)
            throw new ArgumentException($"KeyMean length ({keyMean.Length}) must equal numKvHeads * headDim ({expectedMean}).", nameof(keyMean));
        if (dcEnergyFraction.Length != numKvHeads)
            throw new ArgumentException($"DcEnergyFraction length ({dcEnergyFraction.Length}) must equal numKvHeads ({numKvHeads}).", nameof(dcEnergyFraction));

        NumKvHeads = numKvHeads;
        HeadDim = headDim;
        ProtectedSinkTokens = protectedSinkTokens;
        KeyMean = keyMean;
        DcEnergyFraction = dcEnergyFraction;
    }

    public ReadOnlySpan<float> GetHeadMean(int kvHead)
    {
        if ((uint)kvHead >= (uint)NumKvHeads)
            throw new ArgumentOutOfRangeException(nameof(kvHead), kvHead, $"kvHead must be in [0, {NumKvHeads}).");
        return KeyMean.AsSpan(kvHead * HeadDim, HeadDim);
    }

    /// <summary>Returns <c>true</c> if <paramref name="tokenPosition"/> should be kept unquantized (FP16 sink slot).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool IsProtectedSink(int tokenPosition) => tokenPosition >= 0 && tokenPosition < ProtectedSinkTokens;
}

/// <summary>
/// Per-head Key mean centering, 4-token attention-sink preservation, and reference TQ3 scoring utilities
/// matching <c>Glacier.Engine/shaders/gemma4_tq3_pack.comp</c> and <c>gemma4_attn_flash.comp</c>.
/// </summary>
public static class Tq3KeyCentering
{
    public const int DefaultProtectedSinkTokens = 4;

    private static readonly float[] s_tq3C2 = [-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f];
    private static readonly float[] s_tq3C3 =
    [
        -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
         0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f
    ];

    /// <summary>
    /// Calibrates per-KV-head Key means strictly over non-sink tokens <c>[protectedSinkTokens .. numTokens)</c>
    /// (falling back to <c>[0 .. numTokens)</c> when <paramref name="numTokens"/> &lt;= <paramref name="protectedSinkTokens"/>).
    /// </summary>
    /// <param name="keys">Row-major keys with shape <c>[numTokens, numKvHeads, headDim]</c>.</param>
    public static Tq3KeyCenteringProfile Calibrate(
        ReadOnlySpan<float> keys,
        int numTokens,
        int numKvHeads,
        int headDim,
        int protectedSinkTokens = DefaultProtectedSinkTokens)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numTokens);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numKvHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);
        ArgumentOutOfRangeException.ThrowIfNegative(protectedSinkTokens);

        long expected = checked((long)numTokens * numKvHeads * headDim);
        if (keys.Length < expected)
            throw new ArgumentException($"Keys span length ({keys.Length}) is smaller than required ({expected}).", nameof(keys));

        for (int i = 0; i < expected; i++)
        {
            if (!float.IsFinite(keys[i]))
                throw new ArgumentOutOfRangeException(nameof(keys), $"Non-finite key value at index {i}.");
        }

        int startTok = numTokens > protectedSinkTokens ? protectedSinkTokens : 0;
        int count = numTokens - startTok;

        float[] keyMean = new float[checked(numKvHeads * headDim)];
        float[] dcFraction = new float[numKvHeads];
        double[] accum = new double[headDim];

        for (int h = 0; h < numKvHeads; h++)
        {
            Array.Clear(accum, 0, headDim);
            double totalEnergy = 0.0;

            for (int t = startTok; t < numTokens; t++)
            {
                int off = (t * numKvHeads + h) * headDim;
                for (int d = 0; d < headDim; d++)
                {
                    double v = keys[off + d];
                    accum[d] += v;
                    totalEnergy += v * v;
                }
            }

            double invCount = 1.0 / count;
            double meanEnergy = 0.0;
            int dstOff = h * headDim;
            for (int d = 0; d < headDim; d++)
            {
                double m = accum[d] * invCount;
                keyMean[dstOff + d] = (float)m;
                meanEnergy += m * m;
            }

            double avgTokenEnergy = totalEnergy * invCount;
            dcFraction[h] = avgTokenEnergy > 1e-18
                ? (float)Math.Clamp(meanEnergy / avgTokenEnergy, 0.0, 1.0)
                : 0.0f;
        }

        return new Tq3KeyCenteringProfile(numKvHeads, headDim, protectedSinkTokens, keyMean, dcFraction);
    }

    /// <summary>
    /// Centers a single Key vector <c>k</c> for TQ3 packing, or copies it verbatim when
    /// <paramref name="tokenPosition"/> is a protected attention-sink slot (<c>&lt; ProtectedSinkTokens</c>).
    /// </summary>
    public static void CenterKey(
        ReadOnlySpan<float> key,
        int kvHead,
        int tokenPosition,
        Tq3KeyCenteringProfile profile,
        Span<float> centeredKeyOut,
        out bool isProtectedSink)
    {
        ArgumentNullException.ThrowIfNull(profile);
        int headDim = profile.HeadDim;
        if (key.Length < headDim)
            throw new ArgumentException($"Key length ({key.Length}) is smaller than HeadDim ({headDim}).", nameof(key));
        if (centeredKeyOut.Length < headDim)
            throw new ArgumentException($"Output span length ({centeredKeyOut.Length}) is smaller than HeadDim ({headDim}).", nameof(centeredKeyOut));

        ReadOnlySpan<float> kSlice = key.Slice(0, headDim);
        Span<float> dst = centeredKeyOut.Slice(0, headDim);

        if (profile.IsProtectedSink(tokenPosition))
        {
            kSlice.CopyTo(dst);
            isProtectedSink = true;
            return;
        }

        ReadOnlySpan<float> mean = profile.GetHeadMean(kvHead);
        TensorPrimitives.Subtract(kSlice, mean, dst);
        isProtectedSink = false;
    }

    /// <summary>
    /// Centers an entire Key sequence <c>[numTokens, numKvHeads, headDim]</c> starting at <paramref name="baseTokenPosition"/>,
    /// leaving protected attention-sink positions uncentered (for FP16 sink storage).
    /// </summary>
    public static void CenterKeyBatch(
        ReadOnlySpan<float> keys,
        int numTokens,
        int baseTokenPosition,
        Tq3KeyCenteringProfile profile,
        Span<float> centeredKeysOut)
    {
        ArgumentNullException.ThrowIfNull(profile);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numTokens);
        int nKv = profile.NumKvHeads;
        int hd = profile.HeadDim;
        int total = checked(numTokens * nKv * hd);
        if (keys.Length < total)
            throw new ArgumentException("Keys span too short.", nameof(keys));
        if (centeredKeysOut.Length < total)
            throw new ArgumentException("Output span too short.", nameof(centeredKeysOut));

        for (int t = 0; t < numTokens; t++)
        {
            int pos = baseTokenPosition + t;
            for (int h = 0; h < nKv; h++)
            {
                int off = (t * nKv + h) * hd;
                CenterKey(keys.Slice(off, hd), h, pos, profile, centeredKeysOut.Slice(off, hd), out _);
            }
        }
    }

    /// <summary>
    /// Computes the exact scalar DC bias correction <c>&lt;query, mu_h&gt;</c> once per query token/head.
    /// Adding this scalar to every non-sink quantized attention logit restores <c>&lt;q, k_t&gt; = &lt;q, k_t - mu_h&gt; + &lt;q, mu_h&gt;</c>
    /// in <c>O(D)</c> with zero per-KV-token overhead.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ComputeQueryBiasCorrection(
        ReadOnlySpan<float> query,
        int kvHead,
        Tq3KeyCenteringProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);
        if (query.Length < profile.HeadDim)
            throw new ArgumentException($"Query length ({query.Length}) is smaller than HeadDim ({profile.HeadDim}).", nameof(query));
        return TensorPrimitives.Dot(query.Slice(0, profile.HeadDim), profile.GetHeadMean(kvHead));
    }

    /// <summary>
    /// Applies the precomputed scalar query bias correction to all non-sink raw attention logits in place.
    /// </summary>
    public static void ApplyScoreBiasCorrection(Span<float> rawScores, float queryBias, int protectedSinkTokens)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(protectedSinkTokens);
        if (queryBias == 0.0f || protectedSinkTokens >= rawScores.Length)
            return;
        Span<float> nonSink = rawScores.Slice(protectedSinkTokens);
        TensorPrimitives.Add(nonSink, queryBias, nonSink);
    }

    /// <summary>
    /// Deterministic Rademacher sign matching <c>rademacherSign(uint seed, uint idx)</c> in <c>gemma4_tq3_pack.comp</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float RademacherSign(uint seed, uint idx)
    {
        uint h = seed ^ unchecked(idx * 0x27D4EB2Fu);
        h ^= h >> 15;
        h = unchecked(h * 0x85EBCA6Bu);
        h ^= h >> 13;
        return (h & 1u) != 0u ? -1.0f : 1.0f;
    }

    /// <summary>
    /// Reference authentic Glacier TQ3 KV quantization &amp; attention-logit scoring for a single KV head
    /// (exact match to <c>gemma4_tq3_pack.comp</c> + <c>gemma4_attn_flash.comp</c>), optionally applying
    /// <paramref name="centeringProfile"/> (Key mean centering + FP16 protected attention sinks).
    /// </summary>
    public static void QuantizeAndScoreHeadReference(
        ReadOnlySpan<float> queries,
        int numQueries,
        ReadOnlySpan<float> keys,
        int numKeys,
        int headDim,
        int kvHeadIndex,
        Span<float> rawScoresOut,
        Tq3KeyCenteringProfile? centeringProfile = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numQueries);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numKeys);
        if (headDim < 16 || (headDim & (headDim - 1)) != 0)
            throw new ArgumentOutOfRangeException(nameof(headDim), headDim, "headDim must be a power of 2 >= 16.");
        if (queries.Length < checked(numQueries * headDim))
            throw new ArgumentException("queries span too short.", nameof(queries));
        if (keys.Length < checked(numKeys * headDim))
            throw new ArgumentException("keys span too short.", nameof(keys));
        if (rawScoresOut.Length < checked(numQueries * numKeys))
            throw new ArgumentException("rawScoresOut span too short.", nameof(rawScoresOut));

        uint seedK1 = 0x9E3779B9u ^ unchecked((uint)kvHeadIndex * 0x85EBCA6Bu);
        uint seedK2 = 0x517CC1B7u ^ unchecked((uint)kvHeadIndex * 0xC2B2AE35u);

        float[] s1 = new float[headDim];
        float[] s2 = new float[headDim];
        for (uint d = 0; d < (uint)headDim; d++)
        {
            s1[d] = RademacherSign(seedK1, d);
            s2[d] = RademacherSign(seedK2, d);
        }

        // Pack all Keys into TQ3 (2-bit rotated Lloyd-Max + 1-bit rotated QJL residual), keeping protected sinks in FP16
        float[] yHatAll = new float[checked(numKeys * headDim)];
        float[] qjlSignAll = new float[checked(numKeys * headDim)];
        float[] rNormAll = new float[numKeys];
        float[] sinkFp16All = new float[checked(numKeys * headDim)];
        bool[] isSink = new bool[numKeys];

        float[] tmp = new float[headDim];
        float[] res = new float[headDim];
        float invSqrtD = 1.0f / MathF.Sqrt(headDim);
        float qjlConst = MathF.Sqrt(MathF.PI / (2.0f * headDim));

        for (int t = 0; t < numKeys; t++)
        {
            ReadOnlySpan<float> kOrig = keys.Slice(t * headDim, headDim);
            if (centeringProfile is not null)
            {
                CenterKey(kOrig, kvHeadIndex, t, centeringProfile, tmp, out bool sink);
                if (sink)
                {
                    isSink[t] = true;
                    int sOff = t * headDim;
                    for (int d = 0; d < headDim; d++)
                        sinkFp16All[sOff + d] = (float)(Half)tmp[d];
                    continue;
                }
            }
            else
            {
                kOrig.CopyTo(tmp);
            }

            double ssK = 0.0;
            for (int d = 0; d < headDim; d++)
            {
                float v = tmp[d];
                ssK += (double)v * v;
                tmp[d] = v * s1[d];
            }
            float sigK = (float)(Half)(Math.Sqrt(ssK) * invSqrtD);
            float invSigK = sigK > 1e-12f ? 1.0f / sigK : 0.0f;

            HadamardTransform.ApplySylvesterInPlace(tmp, headDim);

            double ssR = 0.0;
            int outOff = t * headDim;
            for (int d = 0; d < headDim; d++)
            {
                float y = tmp[d];
                float u = y * invSigK;
                int q2 = u < 0.0f ? (u < -0.9815988f ? 0 : 1) : (u < 0.9815988f ? 2 : 3);
                float yh = sigK * s_tq3C2[q2];
                yHatAll[outOff + d] = yh;
                float r = y - yh;
                ssR += (double)r * r;
                res[d] = r * s2[d];
            }

            rNormAll[t] = (float)(Half)Math.Sqrt(ssR);
            HadamardTransform.ApplySylvesterInPlace(res, headDim);
            for (int d = 0; d < headDim; d++)
                qjlSignAll[outOff + d] = res[d] >= 0.0f ? 1.0f : -1.0f;
        }

        // Score all queries
        float[] qRot = new float[headDim];
        float[] qQjl = new float[headDim];

        for (int qi = 0; qi < numQueries; qi++)
        {
            ReadOnlySpan<float> qOrig = queries.Slice(qi * headDim, headDim);
            for (int d = 0; d < headDim; d++)
                qRot[d] = qOrig[d] * s1[d];
            HadamardTransform.ApplySylvesterInPlace(qRot, headDim);

            for (int d = 0; d < headDim; d++)
                qQjl[d] = qRot[d] * s2[d];
            HadamardTransform.ApplySylvesterInPlace(qQjl, headDim);

            float queryBias = centeringProfile is not null
                ? ComputeQueryBiasCorrection(qOrig, kvHeadIndex, centeringProfile)
                : 0.0f;

            Span<float> rowScores = rawScoresOut.Slice(qi * numKeys, numKeys);
            for (int t = 0; t < numKeys; t++)
            {
                int kOff = t * headDim;
                if (isSink[t])
                {
                    rowScores[t] = TensorPrimitives.Dot(qOrig, sinkFp16All.AsSpan(kOff, headDim));
                }
                else
                {
                    float dotMse = TensorPrimitives.Dot(qRot, yHatAll.AsSpan(kOff, headDim));
                    float dotQjl = TensorPrimitives.Dot(qQjl, qjlSignAll.AsSpan(kOff, headDim));
                    rowScores[t] = dotMse + (qjlConst * rNormAll[t]) * dotQjl + queryBias;
                }
            }
        }
    }

    /// <summary>Gets the immutable 3-bit TQ3 Value Lloyd-Max codebook (for diagnostics &amp; tests).</summary>
    public static ReadOnlySpan<float> Tq3ValueCodebook => s_tq3C3;
}
