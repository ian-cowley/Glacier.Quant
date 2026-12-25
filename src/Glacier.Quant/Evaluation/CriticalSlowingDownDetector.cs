namespace Glacier.Quant.Evaluation;

using System;
using System.Buffers;

/// <summary>
/// Options controlling rolling critical slowing down (CSD) early-warning detection.
/// </summary>
public sealed record CriticalSlowingDownOptions
{
    /// <summary>Rolling window length (number of samples per window, at least 6).</summary>
    public int WindowSize { get; init; } = 32;

    /// <summary>Number of initial rolling windows used to establish the baseline mean and variance.</summary>
    public int BaselineWindows { get; init; } = 16;

    /// <summary>Composite tipping-point score threshold in [0, 1] for issuing an early warning.</summary>
    public double WarningThreshold { get; init; } = 0.65;

    /// <summary>Consecutive rolling windows above <see cref="WarningThreshold"/> required to latch a warning.</summary>
    public int ConsecutiveWindowsForAlert { get; init; } = 3;

    /// <summary>Minimum required Kendall tau on rolling indicators to classify a rising critical trend.</summary>
    public double MinKendallTauForTrend { get; init; } = 0.35;

    internal void Validate(int seriesLength)
    {
        if (WindowSize < 6)
            throw new ArgumentOutOfRangeException(nameof(WindowSize), WindowSize, "WindowSize must be at least 6.");
        if (seriesLength < WindowSize + 2)
            throw new ArgumentException($"Series length ({seriesLength}) must be at least WindowSize + 2 ({WindowSize + 2}).", nameof(seriesLength));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(BaselineWindows);
        if (!double.IsFinite(WarningThreshold) || WarningThreshold <= 0.0 || WarningThreshold > 1.0)
            throw new ArgumentOutOfRangeException(nameof(WarningThreshold), WarningThreshold, "WarningThreshold must be in (0, 1].");
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(ConsecutiveWindowsForAlert);
        if (!double.IsFinite(MinKendallTauForTrend) || MinKendallTauForTrend < 0.0 || MinKendallTauForTrend > 1.0)
            throw new ArgumentOutOfRangeException(nameof(MinKendallTauForTrend), MinKendallTauForTrend, "MinKendallTauForTrend must be in [0, 1].");
    }
}

/// <summary>
/// Per-window critical slowing down diagnostic sample.
/// </summary>
public readonly record struct CriticalSlowingDownPoint(
    int EndIndex,
    double Ar1Autocorrelation,
    double Variance,
    double SusceptibilityRatio,
    double CompositeScore);

/// <summary>
/// Summary report from <see cref="CriticalSlowingDownDetector"/> containing rolling AR(1),
/// variance / susceptibility scaling, exact Kendall tau rank trends, and tipping-point alert state.
/// </summary>
public sealed record CriticalSlowingDownResult
{
    public CriticalSlowingDownPoint[] Points { get; init; } = [];
    public double BaselineAr1 { get; init; }
    public double BaselineVariance { get; init; }
    public double Ar1KendallTau { get; init; }
    public double Ar1KendallPValue { get; init; }
    public double VarianceKendallTau { get; init; }
    public double VarianceKendallPValue { get; init; }
    public double PeakCompositeScore { get; init; }
    public int PeakEndIndex { get; init; }
    public bool EarlyWarningTriggered { get; init; }
    public int? FirstWarningEndIndex { get; init; }
    public double MaxAr1 { get; init; }
    public double MaxSusceptibilityRatio { get; init; }
}

/// <summary>
/// Exact result of a monotonic Kendall tau-b rank correlation test against sample order.
/// </summary>
public readonly record struct KendallTauResult(double Tau, double ZScore, double TwoSidedPValue);

/// <summary>
/// Label-free phase-transition and Critical Slowing Down (CSD) early-warning detector inspired by
/// <c>PROJECT BOLTZMANN</c>. Tracks rolling AR(1) lag-1 autocorrelation, rolling variance
/// (fluctuation-dissipation susceptibility proxy), exact tie-adjusted Kendall tau trend tests,
/// and a bounded composite tipping-point score across any ordered diagnostic series — such as
/// layer-by-layer quantization KL/MSE progression, bit-width compression sweeps, or iterative
/// calibration residuals approaching instability.
/// </summary>
public static class CriticalSlowingDownDetector
{
    private const double VarianceFloor = 1e-24;

    /// <summary>
    /// Computes rolling AR(1), variance, susceptibility ratio, Kendall tau trends, and composite
    /// early-warning tipping-point scores over <paramref name="series"/>.
    /// </summary>
    public static CriticalSlowingDownResult Analyze(
        ReadOnlySpan<double> series,
        CriticalSlowingDownOptions? options = null)
    {
        var opts = options ?? new CriticalSlowingDownOptions();
        opts.Validate(series.Length);

        for (int i = 0; i < series.Length; i++)
        {
            if (!double.IsFinite(series[i]))
                throw new ArgumentException($"Series contains non-finite value ({series[i]}) at index {i}.", nameof(series));
        }

        int w = opts.WindowSize;
        int numWindows = series.Length - w + 1;
        double[] ar1Series = new double[numWindows];
        double[] varSeries = new double[numWindows];

        for (int i = 0; i < numWindows; i++)
        {
            ReadOnlySpan<double> win = series.Slice(i, w);
            ar1Series[i] = ComputeAr1Slope(win);
            varSeries[i] = ComputeSampleVariance(win);
        }

        int baseCount = Math.Min(opts.BaselineWindows, Math.Max(1, numWindows / 3));
        double baseAr1Mean = ComputeMean(ar1Series.AsSpan(0, baseCount));
        double baseAr1Std = Math.Max(ComputeSampleStd(ar1Series.AsSpan(0, baseCount), baseAr1Mean), 0.08);
        double baseVarMean = Math.Max(ComputeMedian(varSeries.AsSpan(0, baseCount)), VarianceFloor);

        CriticalSlowingDownPoint[] points = new CriticalSlowingDownPoint[numWindows];
        double maxAr1 = double.NegativeInfinity;
        double maxSusc = 0.0;
        double peakScore = double.NegativeInfinity;
        int peakEndIndex = w - 1;
        int consecutive = 0;
        int? firstWarningEnd = null;

        for (int i = 0; i < numWindows; i++)
        {
            double ar1 = ar1Series[i];
            double variance = varSeries[i];
            double suscRatio = variance / baseVarMean;

            // Combine AR(1) critical slowing down, variance/susceptibility growth, and local upward drift.
            double zAr1 = (ar1 - baseAr1Mean) / baseAr1Std;
            double ar1Term = Sigmoid((zAr1 - 1.5) * 0.85);
            double varTerm = Sigmoid((Math.Log(Math.Max(suscRatio, 1e-6)) - 0.75) * 1.4);

            // Also award high absolute AR(1) approaching the unit-root bifurcation phi -> 1
            double unitRootTerm = Sigmoid((ar1 - 0.75) * 10.0);
            double combinedAr1 = Math.Max(ar1Term, unitRootTerm);

            // Local upward trend across the trailing slice of rolling indicators
            int trendLookback = Math.Min(i + 1, Math.Max(8, w / 2));
            double localTau = i >= 3
                ? ComputeKendallTauAgainstOrder(ar1Series.AsSpan(i + 1 - trendLookback, trendLookback)).Tau
                : 0.0;
            double trendTerm = Math.Clamp((localTau + 0.1) / 0.8, 0.0, 1.0);

            double composite = Math.Clamp(0.45 * combinedAr1 + 0.40 * varTerm + 0.15 * trendTerm, 0.0, 1.0);
            int endIdx = i + w - 1;

            points[i] = new CriticalSlowingDownPoint(endIdx, ar1, variance, suscRatio, composite);

            if (ar1 > maxAr1) maxAr1 = ar1;
            if (suscRatio > maxSusc) maxSusc = suscRatio;
            if (composite > peakScore)
            {
                peakScore = composite;
                peakEndIndex = endIdx;
            }

            if (composite >= opts.WarningThreshold)
            {
                consecutive++;
                if (firstWarningEnd is null && consecutive >= opts.ConsecutiveWindowsForAlert)
                    firstWarningEnd = endIdx;
            }
            else
            {
                consecutive = 0;
            }
        }

        KendallTauResult ar1Trend = ComputeKendallTauAgainstOrder(ar1Series);
        KendallTauResult varTrend = ComputeKendallTauAgainstOrder(varSeries);

        bool triggered = firstWarningEnd.HasValue
            && (ar1Trend.Tau >= opts.MinKendallTauForTrend || varTrend.Tau >= opts.MinKendallTauForTrend);

        return new CriticalSlowingDownResult
        {
            Points = points,
            BaselineAr1 = baseAr1Mean,
            BaselineVariance = baseVarMean,
            Ar1KendallTau = ar1Trend.Tau,
            Ar1KendallPValue = ar1Trend.TwoSidedPValue,
            VarianceKendallTau = varTrend.Tau,
            VarianceKendallPValue = varTrend.TwoSidedPValue,
            PeakCompositeScore = peakScore,
            PeakEndIndex = peakEndIndex,
            EarlyWarningTriggered = triggered,
            FirstWarningEndIndex = triggered ? firstWarningEnd : null,
            MaxAr1 = maxAr1,
            MaxSusceptibilityRatio = maxSusc
        };
    }

    /// <summary>
    /// Computes the exact tie-adjusted Kendall tau-b correlation between <paramref name="values"/>
    /// and strictly increasing index order <c>0, 1, ..., n-1</c> in <c>O(n log n)</c> time.
    /// </summary>
    public static KendallTauResult ComputeKendallTauAgainstOrder(ReadOnlySpan<double> values)
    {
        int n = values.Length;
        if (n < 2)
            return new KendallTauResult(0.0, 0.0, 1.0);

        for (int i = 0; i < n; i++)
        {
            if (!double.IsFinite(values[i]))
                throw new ArgumentException($"Input contains non-finite value ({values[i]}) at index {i}.", nameof(values));
        }

        double[] work = ArrayPool<double>.Shared.Rent(n);
        double[] scratch = ArrayPool<double>.Shared.Rent(n);
        try
        {
            values.CopyTo(work);
            long inversions = CountInversionsAndSort(work, scratch, 0, n);

            // Count exact ties in sorted array for tau-b denominator and tie-adjusted variance.
            long tiePairs = 0;
            double varTieCorrection = 0.0;
            int idx = 0;
            while (idx < n)
            {
                int end = idx + 1;
                while (end < n && work[end] == work[idx])
                    end++;
                long t = end - idx;
                if (t > 1)
                {
                    tiePairs += t * (t - 1) / 2;
                    varTieCorrection += (double)t * (t - 1) * (2 * t + 5);
                }
                idx = end;
            }

            long n0 = (long)n * (n - 1) / 2;
            long nonTiePairs = n0 - tiePairs;
            if (nonTiePairs <= 0)
                return new KendallTauResult(0.0, 0.0, 1.0);

            // For strictly increasing x, every non-tie pair (i < j) is either discordant (inversion) or concordant.
            long s = nonTiePairs - 2 * inversions;
            double denom = Math.Sqrt((double)n0 * nonTiePairs);
            double tau = Math.Clamp(s / denom, -1.0, 1.0);

            if (n < 3)
                return new KendallTauResult(tau, 0.0, 1.0);

            double varS = ((double)n * (n - 1) * (2 * n + 5) - varTieCorrection) / 18.0;
            if (varS <= 0.0)
                return new KendallTauResult(tau, 0.0, 1.0);

            double z = s / Math.Sqrt(varS);
            double p = QuantStatMath.NormalTwoSidedPValue(z);
            return new KendallTauResult(tau, z, p);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(work);
            ArrayPool<double>.Shared.Return(scratch);
        }
    }

    /// <summary>
    /// Computes the OLS lag-1 AR(1) autocorrelation coefficient <c>phi_1</c> over <paramref name="window"/>.
    /// </summary>
    public static double ComputeAr1Slope(ReadOnlySpan<double> window)
    {
        int n = window.Length;
        if (n < 3)
            return 0.0;

        int pairs = n - 1;
        double meanX = 0.0;
        double meanY = 0.0;
        for (int i = 0; i < pairs; i++)
        {
            meanX += window[i];
            meanY += window[i + 1];
        }
        meanX /= pairs;
        meanY /= pairs;

        double num = 0.0;
        double den = 0.0;
        for (int i = 0; i < pairs; i++)
        {
            double dx = window[i] - meanX;
            double dy = window[i + 1] - meanY;
            num += dx * dy;
            den += dx * dx;
        }

        if (den <= VarianceFloor)
            return 0.0;

        return num / den;
    }

    /// <summary>
    /// Computes the unbiased sample variance (Bessel's correction, <c>n - 1</c>).
    /// </summary>
    public static double ComputeSampleVariance(ReadOnlySpan<double> window)
    {
        int n = window.Length;
        if (n < 2)
            return 0.0;

        double mean = ComputeMean(window);
        double sumSq = 0.0;
        for (int i = 0; i < n; i++)
        {
            double d = window[i] - mean;
            sumSq += d * d;
        }

        return sumSq / (n - 1);
    }

    private static long CountInversionsAndSort(double[] arr, double[] scratch, int lo, int hi)
    {
        int len = hi - lo;
        if (len <= 1)
            return 0;

        int mid = lo + (len >> 1);
        long inv = CountInversionsAndSort(arr, scratch, lo, mid)
                 + CountInversionsAndSort(arr, scratch, mid, hi);

        int i = lo;
        int j = mid;
        int k = lo;
        while (i < mid && j < hi)
        {
            if (arr[i] <= arr[j])
            {
                scratch[k++] = arr[i++];
            }
            else
            {
                // Strict arr[i] > arr[j]: all remaining elements [i..mid-1] form discordant pairs with arr[j].
                scratch[k++] = arr[j++];
                inv += mid - i;
            }
        }

        while (i < mid) scratch[k++] = arr[i++];
        while (j < hi) scratch[k++] = arr[j++];
        Array.Copy(scratch, lo, arr, lo, len);
        return inv;
    }

    private static double ComputeMean(ReadOnlySpan<double> values)
    {
        double sum = 0.0;
        for (int i = 0; i < values.Length; i++)
            sum += values[i];
        return sum / values.Length;
    }

    private static double ComputeSampleStd(ReadOnlySpan<double> values, double mean)
    {
        if (values.Length < 2)
            return 0.0;
        double sumSq = 0.0;
        for (int i = 0; i < values.Length; i++)
        {
            double d = values[i] - mean;
            sumSq += d * d;
        }
        return Math.Sqrt(sumSq / (values.Length - 1));
    }

    private static double ComputeMedian(ReadOnlySpan<double> values)
    {
        if (values.Length == 1)
            return values[0];

        double[] copy = ArrayPool<double>.Shared.Rent(values.Length);
        try
        {
            values.CopyTo(copy);
            Span<double> span = copy.AsSpan(0, values.Length);
            span.Sort();
            int mid = span.Length >> 1;
            return (span.Length & 1) == 1
                ? span[mid]
                : 0.5 * (span[mid - 1] + span[mid]);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(copy);
        }
    }

    private static double Sigmoid(double x)
    {
        if (x >= 35.0) return 1.0;
        if (x <= -35.0) return 0.0;
        return 1.0 / (1.0 + Math.Exp(-x));
    }
}
