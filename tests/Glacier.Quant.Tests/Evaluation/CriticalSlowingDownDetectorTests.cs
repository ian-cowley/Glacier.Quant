namespace Glacier.Quant.Tests.Evaluation;

using System;
using Glacier.Quant.Evaluation;
using Xunit;

public sealed class CriticalSlowingDownDetectorTests
{
    private static double[] GenerateGaussianNoise(int count, ulong seed)
    {
        double NextUniform(ref ulong s)
        {
            s += 0x9E3779B97F4A7C15UL;
            ulong z = s;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            z ^= z >> 31;
            return ((z >> 11) + 0.5) * (1.0 / (1UL << 53));
        }

        double[] noise = new double[count];
        for (int i = 0; i < count; i += 2)
        {
            double u1 = NextUniform(ref seed);
            double u2 = NextUniform(ref seed);
            double r = Math.Sqrt(-2.0 * Math.Log(u1));
            double theta = 2.0 * Math.PI * u2;
            noise[i] = r * Math.Cos(theta);
            if (i + 1 < count)
                noise[i + 1] = r * Math.Sin(theta);
        }
        return noise;
    }

    [Fact]
    public void ComputeKendallTauAgainstOrder_ExactValuesAndTieHandling()
    {
        KendallTauResult inc = CriticalSlowingDownDetector.ComputeKendallTauAgainstOrder([1.0, 2.0, 3.0, 4.0, 5.0]);
        Assert.Equal(1.0, inc.Tau, 12);
        Assert.True(inc.ZScore > 2.0);
        Assert.True(inc.TwoSidedPValue < 0.05);

        KendallTauResult dec = CriticalSlowingDownDetector.ComputeKendallTauAgainstOrder([5.0, 4.0, 3.0, 2.0, 1.0]);
        Assert.Equal(-1.0, dec.Tau, 12);
        Assert.True(dec.ZScore < -2.0);

        KendallTauResult flat = CriticalSlowingDownDetector.ComputeKendallTauAgainstOrder([3.0, 3.0, 3.0, 3.0]);
        Assert.Equal(0.0, flat.Tau, 12);
        Assert.Equal(1.0, flat.TwoSidedPValue, 12);

        // Verify exact tie-adjusted tau-b against O(n^2) brute force
        double[] tied = [1.0, 2.0, 2.0, 1.5, 3.0, 3.0, 3.0, 4.0, 2.0];
        long conc = 0;
        long disc = 0;
        long tiesY = 0;
        for (int i = 0; i < tied.Length; i++)
        {
            for (int j = i + 1; j < tied.Length; j++)
            {
                if (tied[j] > tied[i]) conc++;
                else if (tied[j] < tied[i]) disc++;
                else tiesY++;
            }
        }
        long n0 = (long)tied.Length * (tied.Length - 1) / 2;
        double expectedTauB = (conc - disc) / Math.Sqrt((double)n0 * (n0 - tiesY));

        KendallTauResult actual = CriticalSlowingDownDetector.ComputeKendallTauAgainstOrder(tied);
        Assert.Equal(expectedTauB, actual.Tau, 12);
    }

    [Fact]
    public void Analyze_Ar1ApproachingCriticalBifurcation_TriggersEarlyWarningBeforeCollapse()
    {
        const int length = 360;
        const int collapseIndex = 320;
        double[] eps = GenerateGaussianNoise(length, seed: 20261225UL);
        double[] x = new double[length];

        for (int t = 1; t < length; t++)
        {
            // Critical slowing down: phi ramps linearly from 0.15 toward unit-root bifurcation 0.96
            double progress = Math.Min(1.0, (double)t / collapseIndex);
            double phi = 0.15 + 0.81 * progress;
            double sigma = 0.25 + 0.65 * progress * progress;
            x[t] = phi * x[t - 1] + sigma * eps[t];
        }

        var opts = new CriticalSlowingDownOptions
        {
            WindowSize = 40,
            BaselineWindows = 24,
            WarningThreshold = 0.65,
            ConsecutiveWindowsForAlert = 3,
            MinKendallTauForTrend = 0.35
        };

        CriticalSlowingDownResult result = CriticalSlowingDownDetector.Analyze(x, opts);

        Assert.True(result.EarlyWarningTriggered, $"Expected early warning; peak={result.PeakCompositeScore:F3}, ar1Tau={result.Ar1KendallTau:F3}, varTau={result.VarianceKendallTau:F3}");
        Assert.NotNull(result.FirstWarningEndIndex);
        Assert.True(result.FirstWarningEndIndex!.Value < collapseIndex, $"Expected alert before collapse ({collapseIndex}), got {result.FirstWarningEndIndex}");
        Assert.True(result.Ar1KendallTau > 0.4);
        Assert.True(result.Ar1KendallPValue < 1e-4);
        Assert.True(result.VarianceKendallTau > 0.5);
        Assert.True(result.VarianceKendallPValue < 1e-4);
        Assert.True(result.MaxAr1 > 0.75);
        Assert.True(result.MaxSusceptibilityRatio > 5.0);
    }

    [Fact]
    public void Analyze_StationaryLowAutocorrelationControl_DoesNotTriggerEarlyWarning()
    {
        const int length = 360;
        double[] eps = GenerateGaussianNoise(length, seed: 987654321UL);
        double[] x = new double[length];

        for (int t = 1; t < length; t++)
            x[t] = 0.15 * x[t - 1] + 0.25 * eps[t];

        var opts = new CriticalSlowingDownOptions
        {
            WindowSize = 40,
            BaselineWindows = 24,
            WarningThreshold = 0.65,
            ConsecutiveWindowsForAlert = 3,
            MinKendallTauForTrend = 0.35
        };

        CriticalSlowingDownResult result = CriticalSlowingDownDetector.Analyze(x, opts);

        Assert.False(result.EarlyWarningTriggered);
        Assert.Null(result.FirstWarningEndIndex);
        Assert.True(result.Ar1KendallTau < 0.35);
    }

    [Fact]
    public void Analyze_ProgressiveQuantizationNoiseSweep_DetectsCollapseTransition()
    {
        // Simulates a layer-by-layer or bit-width KL divergence progression transitioning from stable (<0.02)
        // into correlated amplifying quantization distortion prior to catastrophic collapse.
        const int vocabSize = 8;
        const int hiddenDim = 16;
        const int steps = 80;
        float[] refW = new float[vocabSize * hiddenDim];
        float[] act = new float[hiddenDim];
        double[] noise = GenerateGaussianNoise(steps * refW.Length, seed: 1337UL);
        for (int i = 0; i < refW.Length; i++)
            refW[i] = MathF.Sin(i * 0.21f);
        for (int i = 0; i < act.Length; i++)
            act[i] = MathF.Cos(i * 0.33f);

        double[] klSeries = new double[steps];
        float[] perturbedW = new float[refW.Length];
        for (int s = 0; s < steps; s++)
        {
            double frac = (double)s / (steps - 1);
            // Smooth exponential onset mimics bit-width collapse (Q8 -> Q4 -> Q3 -> Q2 -> Q1)
            double amp = 0.01 + 1.8 * Math.Pow(frac, 4.0);
            for (int i = 0; i < refW.Length; i++)
                perturbedW[i] = (float)(refW[i] + amp * noise[s * refW.Length + i]);

            klSeries[s] = QuantQualityChecker.EvaluateWeights(
                refW,
                perturbedW,
                act,
                numTokens: 1,
                vocabSize,
                hiddenDim).MeanKlDivergence;
        }

        var opts = new CriticalSlowingDownOptions
        {
            WindowSize = 12,
            BaselineWindows = 8,
            WarningThreshold = 0.65,
            ConsecutiveWindowsForAlert = 3,
            MinKendallTauForTrend = 0.35
        };

        CriticalSlowingDownResult result = CriticalSlowingDownDetector.Analyze(klSeries, opts);
        Assert.True(result.EarlyWarningTriggered);
        Assert.True(result.VarianceKendallTau > 0.7);
        Assert.True(result.MaxSusceptibilityRatio > 10.0);
    }

    [Fact]
    public void Analyze_InvalidInputs_Throw()
    {
        Assert.Throws<ArgumentException>(() => CriticalSlowingDownDetector.Analyze([1.0, 2.0, 3.0]));
        Assert.Throws<ArgumentException>(() => CriticalSlowingDownDetector.Analyze([1.0, double.NaN, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], new CriticalSlowingDownOptions { WindowSize = 6 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => CriticalSlowingDownDetector.Analyze(new double[20], new CriticalSlowingDownOptions { WindowSize = 4 }));
    }
}
