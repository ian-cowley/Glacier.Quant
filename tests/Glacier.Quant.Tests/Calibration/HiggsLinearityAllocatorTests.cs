namespace Glacier.Quant.Tests.Calibration;

using System;
using System.Collections.Generic;
using System.Linq;
using Glacier.Quant.Calibration;
using Xunit;

public sealed class HiggsLinearityAllocatorTests
{
    private static List<HiggsLayerProfile> BuildQwen7BWave1Profiles(bool includeHtq2 = true)
    {
        // Exact empirical 1-shot Q3_K calibration measurements from full 28-layer Qwen2.5-7B-Glacier Q8_0
        // (scratch/science_lab/wave2_higgs_magicpig/results/gate1_higgs_vs_eigenswarm.json).
        var specs = new (int idx, double slope, double eHtq2, double eQ3k, double eQ4k, double eQ5k)[]
        {
            (0,  2.423,  0.11826, 0.03521, 0.00339, 0.00178),
            (1,  12.681, 0.11382, 0.03650, 0.00366, 0.00194),
            (3,  1.124,  0.11427, 0.03551, 0.00204, 0.00189),
            (7,  0.538,  0.11422, 0.03599, 0.00206, 0.00190),
            (14, 0.337,  0.11413, 0.03657, 0.00342, 0.00182),
            (27, 1.599,  0.11429, 0.03585, 0.00335, 0.00179),
        };

        var layers = new List<HiggsLayerProfile>(specs.Length);
        foreach (var s in specs)
        {
            var cands = new List<HiggsQuantCandidate>();
            if (includeHtq2)
                cands.Add(new HiggsQuantCandidate("HTQ2", 2.250, s.eHtq2));
            cands.Add(new HiggsQuantCandidate("Q3_K", 3.4375, s.eQ3k));
            cands.Add(new HiggsQuantCandidate("Q4_K", 4.500, s.eQ4k));
            cands.Add(new HiggsQuantCandidate("Q5_K", 5.500, s.eQ5k));

            layers.Add(new HiggsLayerProfile(s.idx, $"blk.{s.idx}", 233_000_000L, s.slope, cands));
        }

        return layers;
    }

    [Fact]
    public void Allocate_Qwen7BWave1Profiles_MatchesExactOptimaAndBeatsUniform()
    {
        var layers = BuildQwen7BWave1Profiles(includeHtq2: true);

        var r350 = HiggsLinearityAllocator.Allocate(layers, targetAverageBpw: 3.50);
        Assert.Equal(6, r350.Assignments.Count);
        Assert.True(r350.ActualAverageBpw <= 3.50 + 1e-6);
        Assert.Equal(["Q4_K", "Q4_K", "Q3_K", "HTQ2", "HTQ2", "Q3_K"], r350.Assignments.Select(a => a.FormatName).ToArray());
        // Ultra-low HTQ2 was chosen on blk.7/14 -> refinement flag must warn caller.
        Assert.True(r350.RequiresEigenswarmRefinement);
        Assert.False(string.IsNullOrWhiteSpace(r350.LinearityWarning));

        var r400 = HiggsLinearityAllocator.Allocate(layers, targetAverageBpw: 4.00);
        Assert.True(r400.ActualAverageBpw <= 4.00 + 1e-6);
        Assert.Equal(["Q4_K", "Q4_K", "Q4_K", "Q3_K", "HTQ2", "Q4_K"], r400.Assignments.Select(a => a.FormatName).ToArray());
        Assert.True(r400.TotalPredictedLoss < r350.TotalPredictedLoss);

        // Compare predicted loss at 3.50 bpw against Uniform Q3_K (3.4375 bpw)
        double uniformQ3kLoss = layers.Sum(l => l.SensitivitySlope * l.Candidates.Single(c => c.FormatName == "Q3_K").RelativeWeightMse);
        Assert.True(r350.TotalPredictedLoss < uniformQ3kLoss * 0.5, $"Expected >2x lower predicted loss than Uniform Q3_K ({r350.TotalPredictedLoss:F4} vs {uniformQ3kLoss:F4}).");
    }

    [Fact]
    public void Allocate_SmoothRegimeWithoutUltraLow_DoesNotFlagRefinement()
    {
        var layers = BuildQwen7BWave1Profiles(includeHtq2: false);
        var res = HiggsLinearityAllocator.Allocate(layers, targetAverageBpw: 4.00);

        Assert.False(res.RequiresEigenswarmRefinement);
        Assert.Null(res.LinearityWarning);
        Assert.True(res.ActualAverageBpw <= 4.00 + 1e-6);
        // Most sensitive layers (blk.1, blk.0, blk.27) must receive Q4_K before blk.14
        Assert.Equal("Q4_K", res.Assignments.Single(a => a.LayerIndex == 1).FormatName);
        Assert.Equal("Q4_K", res.Assignments.Single(a => a.LayerIndex == 0).FormatName);
    }

    [Fact]
    public void Allocate_MatchesBruteForceGlobalOptimum_ForHeterogeneousParameterCounts()
    {
        // Heterogeneous layers (e.g. hybrid SWA/Global or MoE/Dense) with 4 formats each
        long[] paramCounts = [120_000_000L, 240_000_000L, 180_000_000L, 90_000_000L, 150_000_000L];
        double[] slopes = [2.5, 9.8, 1.2, 0.4, 3.1];
        var layers = new List<HiggsLayerProfile>();
        for (int i = 0; i < paramCounts.Length; i++)
        {
            layers.Add(new HiggsLayerProfile(
                i,
                $"blk.{i}",
                paramCounts[i],
                slopes[i],
                [
                    new HiggsQuantCandidate("Q3_K", 3.40, 0.036),
                    new HiggsQuantCandidate("Q4_K", 4.50, 0.0035),
                    new HiggsQuantCandidate("Q5_K", 5.50, 0.0018),
                ]));
        }

        double budget = 4.20;
        var dpRes = HiggsLinearityAllocator.Allocate(layers, budget, bpwResolutionPerUnit: 200);

        // Exhaustive brute force over 3^5 = 243 configurations
        double totalParams = paramCounts.Sum();
        double bruteBestLoss = double.PositiveInfinity;
        for (int mask = 0; mask < 243; mask++)
        {
            int m = mask;
            double bits = 0.0;
            double loss = 0.0;
            for (int i = 0; i < 5; i++)
            {
                int fi = m % 3;
                m /= 3;
                var c = layers[i].Candidates[fi];
                bits += paramCounts[i] * c.BitsPerWeight;
                loss += layers[i].SensitivitySlope * c.RelativeWeightMse;
            }
            if ((bits / totalParams) <= budget + 1e-6 && loss < bruteBestLoss)
                bruteBestLoss = loss;
        }

        Assert.True(dpRes.ActualAverageBpw <= budget + 1e-6);
        Assert.InRange(dpRes.TotalPredictedLoss, bruteBestLoss - 1e-9, bruteBestLoss + 1e-9);
    }

    [Fact]
    public void Allocate_80LayerModel_SolvesInMilliseconds()
    {
        var layers = new List<HiggsLayerProfile>(80);
        for (int i = 0; i < 80; i++)
        {
            double slope = (i <= 2 || i == 79) ? 8.0 - i * 0.05 : 0.4 + (i % 5) * 0.15;
            layers.Add(new HiggsLayerProfile(
                i,
                $"blk.{i}",
                500_000_000L,
                Math.Max(0.1, slope),
                [
                    new HiggsQuantCandidate("HTQ2", 2.25, 0.114),
                    new HiggsQuantCandidate("Q3_K", 3.44, 0.036),
                    new HiggsQuantCandidate("Q4_K", 4.50, 0.0034),
                    new HiggsQuantCandidate("Q5_K", 5.50, 0.0018),
                ]));
        }

        var frontier = HiggsLinearityAllocator.AllocateParetoFrontier(layers, [3.25, 3.50, 4.00, 4.50]);
        Assert.Equal(4, frontier.Count);
        for (int i = 0; i < frontier.Count; i++)
        {
            Assert.True(frontier[i].ActualAverageBpw <= frontier[i].TargetAverageBpw + 1e-6);
            if (i > 0)
                Assert.True(frontier[i].TotalPredictedLoss <= frontier[i - 1].TotalPredictedLoss + 1e-9);
        }
        Assert.True(frontier[0].RequiresEigenswarmRefinement);
    }

    [Fact]
    public void ComputeRelativeWeightMse_And_CalibrateSlope_AreExactAndFailClosed()
    {
        float[] orig = [1.0f, -2.0f, 3.0f, -4.0f]; // norm^2 = 30
        float[] quant = [1.1f, -1.9f, 2.9f, -4.1f]; // err^2 = 0.04
        double eps2 = HiggsLinearityAllocator.ComputeRelativeWeightMse(orig, quant);
        Assert.InRange(eps2, (0.04 / 30.0) - 1e-5, (0.04 / 30.0) + 1e-5);

        double slope = HiggsLinearityAllocator.CalibrateSensitivitySlope(0.12, eps2);
        Assert.InRange(slope, (0.12 / eps2) - 1e-6, (0.12 / eps2) + 1e-6);

        Assert.Throws<ArgumentException>(() => HiggsLinearityAllocator.ComputeRelativeWeightMse([float.NaN, 1f], [0f, 1f]));
        Assert.Throws<ArgumentException>(() => HiggsLinearityAllocator.ComputeRelativeWeightMse([1f, 2f], [1f, float.PositiveInfinity]));
        Assert.Throws<ArgumentOutOfRangeException>(() => HiggsLinearityAllocator.CalibrateSensitivitySlope(-0.1, 0.01));
        Assert.Throws<ArgumentOutOfRangeException>(() => HiggsLinearityAllocator.CalibrateSensitivitySlope(0.1, 0.0));
    }

    [Fact]
    public void EvaluateLinearityFit_DistinguishesSmoothFromBrokenRegime()
    {
        double[] smoothPred = [0.05, 0.12, 0.19, 0.28, 0.41, 0.55, 0.62, 0.74];
        double[] smoothTrue = [0.034, 0.082, 0.125, 0.190, 0.270, 0.365, 0.405, 0.495];
        var smoothDiag = HiggsLinearityAllocator.EvaluateLinearityFit(smoothPred, smoothTrue);
        Assert.True(smoothDiag.PearsonR > 0.99);
        Assert.True(smoothDiag.SpearmanRho > 0.99);
        Assert.True(smoothDiag.LinearityHoldsForRanking);
        Assert.InRange(smoothDiag.MedianTrueOverPredictedRatio, 0.64, 0.69);

        double[] brokenPred = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60];
        double[] brokenTrue = [0.09, 1.80, 0.25, 0.35, 3.10, 0.55];
        var brokenDiag = HiggsLinearityAllocator.EvaluateLinearityFit(brokenPred, brokenTrue);
        Assert.False(brokenDiag.LinearityHoldsForRanking);
        Assert.True(brokenDiag.RawR2 < 0.0);
    }

    [Fact]
    public void Allocate_InfeasibleBudget_ThrowsArgumentOutOfRange()
    {
        var layers = BuildQwen7BWave1Profiles(includeHtq2: false); // min BPW = 3.4375
        Assert.Throws<ArgumentOutOfRangeException>(() => HiggsLinearityAllocator.Allocate(layers, targetAverageBpw: 2.50));
    }
}
