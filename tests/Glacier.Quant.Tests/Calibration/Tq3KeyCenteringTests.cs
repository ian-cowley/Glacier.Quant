namespace Glacier.Quant.Tests.Calibration;

using System;
using System.Numerics.Tensors;
using Glacier.Quant.Calibration;
using Xunit;

public sealed class Tq3KeyCenteringTests
{
    private static float[] MakeGaussian(int count, int seed, float std = 1.0f)
    {
        var rng = new Random(seed);
        float[] data = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            double u1 = Math.Max(1e-12, rng.NextDouble());
            double u2 = rng.NextDouble();
            double r = Math.Sqrt(-2.0 * Math.Log(u1)) * std;
            double theta = 2.0 * Math.PI * u2;
            data[i] = (float)(r * Math.Cos(theta));
            if (i + 1 < count)
                data[i + 1] = (float)(r * Math.Sin(theta));
        }
        return data;
    }

    private static double ComputeScoreMse(ReadOnlySpan<float> refScores, ReadOnlySpan<float> qScores)
    {
        double ss = 0.0;
        for (int i = 0; i < refScores.Length; i++)
        {
            double d = refScores[i] - qScores[i];
            ss += d * d;
        }
        return ss / refScores.Length;
    }

    [Fact]
    public void NonQkNorm_HighDcBiasKeys_CenteringPlusSink4SlashesTq3ScoreMseOver50x()
    {
        const int NumTokens = 256;
        const int NumQueries = 32;
        const int NumKvHeads = 1;
        const int HeadDim = 128;

        // Realistic non-QK-Norm Keys (Qwen2.5-like): strong persistent DC channel bias (||mu|| >> sigma) + BOS sink spike
        float[] dcOffset = MakeGaussian(HeadDim, seed: 11, std: 12.0f);
        float[] keys = MakeGaussian(NumTokens * HeadDim, seed: 12, std: 1.0f);
        for (int t = 0; t < NumTokens; t++)
        {
            int off = t * HeadDim;
            for (int d = 0; d < HeadDim; d++)
                keys[off + d] += dcOffset[d];
        }
        // Strong BOS attention-sink outlier on positions 0..3
        for (int t = 0; t < 4; t++)
            for (int d = 0; d < HeadDim; d++)
                keys[t * HeadDim + d] *= 4.0f;

        float[] queries = MakeGaussian(NumQueries * HeadDim, seed: 13, std: 0.25f);

        // Exact FP32 reference raw attention logits
        float[] refScores = new float[NumQueries * NumTokens];
        for (int q = 0; q < NumQueries; q++)
            for (int t = 0; t < NumTokens; t++)
                refScores[q * NumTokens + t] = TensorPrimitives.Dot(
                    queries.AsSpan(q * HeadDim, HeadDim),
                    keys.AsSpan(t * HeadDim, HeadDim));

        // 1. Uncentered TQ3 (current baseline)
        float[] scoresUncentered = new float[NumQueries * NumTokens];
        Tq3KeyCentering.QuantizeAndScoreHeadReference(
            queries, NumQueries, keys, NumTokens, HeadDim, kvHeadIndex: 0, scoresUncentered, centeringProfile: null);

        // 2. Centered + 4-token Sink-Preserved TQ3
        Tq3KeyCenteringProfile profile = Tq3KeyCentering.Calibrate(keys, NumTokens, NumKvHeads, HeadDim, protectedSinkTokens: 4);
        Assert.True(profile.DcEnergyFraction[0] > 0.90f,
            $"Expected high DC energy fraction on non-QK-Norm keys, got {profile.DcEnergyFraction[0]:F3}");

        float[] scoresCentered = new float[NumQueries * NumTokens];
        Tq3KeyCentering.QuantizeAndScoreHeadReference(
            queries, NumQueries, keys, NumTokens, HeadDim, kvHeadIndex: 0, scoresCentered, centeringProfile: profile);

        double mseUncentered = ComputeScoreMse(refScores, scoresUncentered);
        double mseCentered = ComputeScoreMse(refScores, scoresCentered);
        double improvementFactor = mseUncentered / Math.Max(mseCentered, 1e-12);

        Assert.True(improvementFactor >= 50.0,
            $"Expected >= 50x ScoreMSE reduction on high-DC non-QK-Norm keys, got {improvementFactor:F1}x (uncentered={mseUncentered:F3}, centered={mseCentered:F3})");

        // Verify sink tokens 0..3 are preserved strictly within FP16 Cauchy-Schwarz precision (<= ||q|| * ||k|| * 1e-3)
        for (int q = 0; q < NumQueries; q++)
        {
            float qNorm = TensorPrimitives.Norm(queries.AsSpan(q * HeadDim, HeadDim));
            for (int s = 0; s < 4; s++)
            {
                float kNorm = TensorPrimitives.Norm(keys.AsSpan(s * HeadDim, HeadDim));
                float absErr = MathF.Abs(refScores[q * NumTokens + s] - scoresCentered[q * NumTokens + s]);
                float fp16Bound = qNorm * kNorm * 1e-3f;
                Assert.True(absErr <= fp16Bound,
                    $"Sink token {s} exceeded FP16 precision bound: absErr={absErr:F6} > bound={fp16Bound:F6}");
            }
        }
    }

    [Fact]
    public void QkNorm_ZeroMeanKeys_CenteringHasZeroRegression()
    {
        const int NumTokens = 256;
        const int NumQueries = 32;
        const int HeadDim = 128;

        // Zero-mean QK-Norm keys (Gemma 4 / Qwen3 style)
        float[] keys = MakeGaussian(NumTokens * HeadDim, seed: 21, std: 1.0f);
        float[] queries = MakeGaussian(NumQueries * HeadDim, seed: 22, std: 0.5f);

        float[] refScores = new float[NumQueries * NumTokens];
        for (int q = 0; q < NumQueries; q++)
            for (int t = 0; t < NumTokens; t++)
                refScores[q * NumTokens + t] = TensorPrimitives.Dot(
                    queries.AsSpan(q * HeadDim, HeadDim),
                    keys.AsSpan(t * HeadDim, HeadDim));

        Tq3KeyCenteringProfile profile = Tq3KeyCentering.Calibrate(keys, NumTokens, numKvHeads: 1, HeadDim, protectedSinkTokens: 4);
        Assert.True(profile.DcEnergyFraction[0] < 0.05f,
            $"Zero-mean QK-Norm keys should report low DC fraction, got {profile.DcEnergyFraction[0]:F4}");

        float[] scoresBase = new float[NumQueries * NumTokens];
        float[] scoresCentered = new float[NumQueries * NumTokens];
        Tq3KeyCentering.QuantizeAndScoreHeadReference(queries, NumQueries, keys, NumTokens, HeadDim, 0, scoresBase, null);
        Tq3KeyCentering.QuantizeAndScoreHeadReference(queries, NumQueries, keys, NumTokens, HeadDim, 0, scoresCentered, profile);

        double mseBase = ComputeScoreMse(refScores, scoresBase);
        double mseCentered = ComputeScoreMse(refScores, scoresCentered);

        // Centered+Sink4 must not regress on zero-mean keys (within 5% random QJL noise, typically slightly better)
        Assert.True(mseCentered <= mseBase * 1.05,
            $"Zero-mean QK-Norm keys regressed under centering: base={mseBase:F4}, centered={mseCentered:F4}");
    }

    [Fact]
    public void CenterKey_And_ScoreBiasCorrection_PreserveProtectedSinksExactly()
    {
        const int HeadDim = 64;
        float[] keys = new float[8 * HeadDim];
        for (int t = 0; t < 8; t++)
            for (int d = 0; d < HeadDim; d++)
                keys[t * HeadDim + d] = t < 4 ? 100.0f : 10.0f + d * 0.1f;

        var profile = Tq3KeyCentering.Calibrate(keys, numTokens: 8, numKvHeads: 1, headDim: HeadDim, protectedSinkTokens: 4);
        float[] dst = new float[HeadDim];

        Tq3KeyCentering.CenterKey(keys.AsSpan(0, HeadDim), 0, tokenPosition: 2, profile, dst, out bool isSink);
        Assert.True(isSink);
        Assert.Equal(100.0f, dst[0]);

        Tq3KeyCentering.CenterKey(keys.AsSpan(5 * HeadDim, HeadDim), 0, tokenPosition: 5, profile, dst, out bool isSinkNon);
        Assert.False(isSinkNon);
        Assert.True(MathF.Abs(dst[0]) < 1e-5f);

        float[] rawScores = [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f];
        Tq3KeyCentering.ApplyScoreBiasCorrection(rawScores, queryBias: 10.0f, protectedSinkTokens: 4);
        Assert.Equal(1.0f, rawScores[0]);
        Assert.Equal(4.0f, rawScores[3]);
        Assert.Equal(15.0f, rawScores[4]);
        Assert.Equal(18.0f, rawScores[7]);
    }
}
