namespace Glacier.Quant.Tests.Kernels;

using System;
using System.Collections.Generic;
using Glacier.Quant.Calibration;
using Glacier.Quant.Kernels;
using Xunit;

public sealed class ExactBitHeadPackerTests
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

    /// <summary>
    /// Generates realistic heavy-tailed pre-LM-head hidden states with persistent fixed outlier-sink channels
    /// (mirroring Qwen3-8B / Gemma 4 kurtosis > 100 where top-32 channels hold >80% of ||h||_2^2).
    /// </summary>
    private static float[] MakeHeavyTailedHiddenStates(int numTokens, int hiddenDim, int[] trueSinkChannels, int seed)
    {
        float[] h = MakeGaussian(numTokens * hiddenDim, seed, std: 1.0f);
        var rng = new Random(seed + 99);
        for (int t = 0; t < numTokens; t++)
        {
            int off = t * hiddenDim;
            for (int m = 0; m < trueSinkChannels.Length; m++)
            {
                int ch = trueSinkChannels[m];
                float amp = m < 4 ? 35.0f : 12.0f;
                float sign = rng.NextDouble() < 0.85 ? 1.0f : -1.0f;
                h[off + ch] = sign * amp * (0.8f + 0.4f * (float)rng.NextDouble());
            }
        }
        return h;
    }

    [Fact]
    public void RoundUpToHalf_StrictlyUpperBoundsAllNonNegativeDoubles()
    {
        var rng = new Random(77);
        double[] edgeCases = [0.0, 1e-10, 6.103515625e-5, 0.000123456789, 0.333333333333, 1.0005, 17.12345, 65503.9, 65504.0];
        foreach (double v in edgeCases)
        {
            Half h = ExactBitHeadPacker.RoundUpToHalf(v);
            Assert.True((double)h >= v, $"RoundUpToHalf({v}) = {(double)h} violated upper bound!");
        }

        for (int i = 0; i < 5000; i++)
        {
            double v = Math.Pow(10.0, rng.NextDouble() * 8.0 - 5.0);
            Half h = ExactBitHeadPacker.RoundUpToHalf(v);
            Assert.True((double)h >= v, $"Violation at i={i}: v={v}, h={(double)h}");
        }
    }

    [Theory]
    [InlineData(8, 4)] // Q8_0 + b_hi=4 (Qwen3-8B winning config)
    [InlineData(6, 4)] // Q6   + b_hi=4 (Gemma4-26B winning config)
    public void ExactBitHead_M32_CertifiedZeroMismatches_AndHighPruning(int qBits, int hiBits)
    {
        const int VocabSize = 2048;
        const int HiddenDim = 256;
        const int CalTokens = 64;
        const int EvalTokens = 24;
        const int OutlierM = 32;

        // 32 fixed persistent sink channels scattered across hiddenDim
        int[] trueSinks = new int[OutlierM];
        for (int m = 0; m < OutlierM; m++)
            trueSinks[m] = (m * 7 + 5) % HiddenDim;

        float[] hAll = MakeHeavyTailedHiddenStates(CalTokens + EvalTokens, HiddenDim, trueSinks, seed: 505 + qBits);
        var calDs = new CalibrationDataset(CalTokens, HiddenDim, hAll[..(CalTokens * HiddenDim)]);

        // Calibrate fixed outlier channels STRICTLY from calibration tokens (zero eval leakage!)
        int[] calibratedSinks = ExactBitHeadPacker.CalibrateOutlierChannels(calDs, OutlierM);
        Assert.Equal(OutlierM, calibratedSinks.Length);
        var trueSet = new HashSet<int>(trueSinks);
        int recovered = 0;
        foreach (int ch in calibratedSinks)
            if (trueSet.Contains(ch)) recovered++;
        Assert.Equal(OutlierM, recovered);

        // Create LM-head weights with realistic sharp winning tokens per eval query
        float[] weights = MakeGaussian(VocabSize * HiddenDim, seed: 606 + qBits, std: 0.04f);
        for (int t = 0; t < EvalTokens; t++)
        {
            int targetRow = (t * 73 + 11) % VocabSize;
            ReadOnlySpan<float> ht = hAll.AsSpan((CalTokens + t) * HiddenDim, HiddenDim);
            // Align targetRow moderately with ht so there's a realistic semantic logit margin (~4-8)
            for (int c = 0; c < HiddenDim; c++)
                weights[targetRow * HiddenDim + c] += ht[c] * 0.0045f;
        }

        ExactBitHeadPackedMatrix packed = ExactBitHeadPacker.PackFromFloatWeights(
            weights, VocabSize, HiddenDim, calibratedSinks, qBits: qBits, hiBits: hiBits);

        float[] refLogits = new float[VocabSize];
        double totalSurvFrac = 0.0;
        double totalDramRatio = 0.0;

        for (int t = 0; t < EvalTokens; t++)
        {
            ReadOnlySpan<float> ht = hAll.AsSpan((CalTokens + t) * HiddenDim, HiddenDim);
            ExactBitHeadPacker.ComputeExactLogitsReference(packed, ht, refLogits);

            // Reference top-1 and top-10
            int[] refOrder = new int[VocabSize];
            for (int v = 0; v < VocabSize; v++) refOrder[v] = v;
            Array.Sort(refOrder, (a, b) =>
            {
                int cmp = refLogits[b].CompareTo(refLogits[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });

            // 1. Certified exact argmax
            ExactBitHeadEvalResult res1 = ExactBitHeadPacker.EvaluateExactArgmax(packed, ht, seedCount: 16);
            Assert.Equal(refOrder[0], res1.ArgmaxIndex);
            Assert.True(MathF.Abs(refLogits[refOrder[0]] - res1.ArgmaxLogit) < 1e-4f);
            totalSurvFrac += res1.SurvivorFraction;
            totalDramRatio += res1.EffectiveDramRatio;

            // 2. Certified exact top-10
            ExactBitHeadEvalResult res10 = ExactBitHeadPacker.EvaluateExactTopK(packed, ht, topK: 10, seedCount: 24);
            for (int k = 0; k < 10; k++)
            {
                Assert.Equal(refOrder[k], res10.TopKIndices[k]);
                Assert.True(MathF.Abs(refLogits[refOrder[k]] - res10.TopKLogits[k]) < 1e-4f);
            }
        }

        double meanSurv = totalSurvFrac / EvalTokens;
        double meanDram = totalDramRatio / EvalTokens;

        // With M=32 outlier split + b_hi=4, survivors must be tiny (<15%) and DRAM ratio strictly < 1.0!
        Assert.True(meanSurv < 0.15, $"Expected <15% survivors for Q{qBits}/b_hi={hiBits} M=32, got {meanSurv * 100:F2}%");
        Assert.True(meanDram < 0.85, $"Expected <0.85x DRAM ratio for Q{qBits}/b_hi={hiBits} M=32, got {meanDram:F3}x");
    }

    [Fact]
    public void ExactBitHead_M0_StillCertifiedExactWithoutOutlierSplit()
    {
        const int VocabSize = 512;
        const int HiddenDim = 128;
        float[] weights = MakeGaussian(VocabSize * HiddenDim, seed: 707, std: 0.05f);
        float[] hidden = MakeGaussian(HiddenDim, seed: 708, std: 1.0f);

        ExactBitHeadPackedMatrix packed = ExactBitHeadPacker.PackFromFloatWeights(
            weights, VocabSize, HiddenDim, outlierChannelIndices: ReadOnlySpan<int>.Empty, qBits: 8, hiBits: 4);

        float[] refLogits = new float[VocabSize];
        ExactBitHeadPacker.ComputeExactLogitsReference(packed, hidden, refLogits);

        int refArgmax = 0;
        for (int v = 1; v < VocabSize; v++)
            if (refLogits[v] > refLogits[refArgmax]) refArgmax = v;

        ExactBitHeadEvalResult res = ExactBitHeadPacker.EvaluateExactArgmax(packed, hidden);
        Assert.Equal(refArgmax, res.ArgmaxIndex);
    }

    [Fact]
    public void ExactBitHead_RejectsNonFiniteHiddenStatesAndScales()
    {
        const int VocabSize = 64;
        const int HiddenDim = 64;
        float[] weights = MakeGaussian(VocabSize * HiddenDim, seed: 808, std: 0.05f);
        float[] calData = MakeGaussian(8 * HiddenDim, seed: 809, std: 1.0f);
        calData[17] = float.NaN;
        var badCal = new CalibrationDataset(8, HiddenDim, calData);

        Assert.Throws<ArgumentOutOfRangeException>(() => ExactBitHeadPacker.CalibrateOutlierChannels(badCal, 8));

        ExactBitHeadPackedMatrix packed = ExactBitHeadPacker.PackFromFloatWeights(
            weights, VocabSize, HiddenDim, outlierChannelIndices: [0, 1, 2, 3], qBits: 8, hiBits: 4);

        float[] nanHidden = MakeGaussian(HiddenDim, seed: 810, std: 1.0f);
        nanHidden[12] = float.NaN;
        float[] infHidden = MakeGaussian(HiddenDim, seed: 811, std: 1.0f);
        infHidden[3] = float.PositiveInfinity;
        float[] logits = new float[VocabSize];

        Assert.Throws<ArgumentOutOfRangeException>(() => ExactBitHeadPacker.EvaluateExactTopK(packed, nanHidden, topK: 5));
        Assert.Throws<ArgumentOutOfRangeException>(() => ExactBitHeadPacker.EvaluateExactArgmax(packed, infHidden));
        Assert.Throws<ArgumentOutOfRangeException>(() => ExactBitHeadPacker.ComputeExactLogitsReference(packed, nanHidden, logits));
    }
}
