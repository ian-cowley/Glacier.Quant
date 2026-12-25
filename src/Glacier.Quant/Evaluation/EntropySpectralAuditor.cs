namespace Glacier.Quant.Evaluation;

using System;
using System.Buffers;
using System.Collections.Generic;

/// <summary>
/// Options controlling <see cref="EntropySpectralAuditor"/> pass/fail thresholds.
/// </summary>
public sealed record EntropyAuditOptions
{
    /// <summary>Maximum autocorrelation lag to inspect (inclusive).</summary>
    public int MaxLag { get; init; } = 16;

    /// <summary>Minimum allowed p-value for monobit, chi-square, runs, and KS tests.</summary>
    public double MinPValue { get; init; } = 0.001;

    /// <summary>Maximum allowed absolute autocorrelation across lags 1..MaxLag.</summary>
    public double MaxAbsAutocorrelation { get; init; } = 0.05;

    /// <summary>Minimum Shannon entropy ratio H1 / log2(alphabetSize) for entropy audits.</summary>
    public double MinNormalizedEntropy { get; init; } = 0.99;

    /// <summary>Maximum allowed fraction of exact zero residuals on the Marsaglia (9, -6, 1) modular check.</summary>
    public double MaxMarsagliaZeroFraction { get; init; } = 0.001;

    /// <summary>Maximum allowed fraction of empty bins in the Marsaglia hyperplane projection histogram.</summary>
    public double MaxMarsagliaEmptyBinFraction { get; init; } = 0.35;

    internal void Validate()
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaxLag);
        if (!double.IsFinite(MinPValue) || MinPValue <= 0.0 || MinPValue >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(MinPValue), MinPValue, "MinPValue must be finite and in (0, 1).");
        if (!double.IsFinite(MaxAbsAutocorrelation) || MaxAbsAutocorrelation <= 0.0 || MaxAbsAutocorrelation > 1.0)
            throw new ArgumentOutOfRangeException(nameof(MaxAbsAutocorrelation), MaxAbsAutocorrelation, "MaxAbsAutocorrelation must be finite and in (0, 1].");
        if (!double.IsFinite(MinNormalizedEntropy) || MinNormalizedEntropy < 0.0 || MinNormalizedEntropy > 1.0)
            throw new ArgumentOutOfRangeException(nameof(MinNormalizedEntropy), MinNormalizedEntropy, "MinNormalizedEntropy must be finite and in [0, 1].");
        if (!double.IsFinite(MaxMarsagliaZeroFraction) || MaxMarsagliaZeroFraction < 0.0 || MaxMarsagliaZeroFraction > 1.0)
            throw new ArgumentOutOfRangeException(nameof(MaxMarsagliaZeroFraction), MaxMarsagliaZeroFraction, "MaxMarsagliaZeroFraction must be finite and in [0, 1].");
        if (!double.IsFinite(MaxMarsagliaEmptyBinFraction) || MaxMarsagliaEmptyBinFraction < 0.0 || MaxMarsagliaEmptyBinFraction > 1.0)
            throw new ArgumentOutOfRangeException(nameof(MaxMarsagliaEmptyBinFraction), MaxMarsagliaEmptyBinFraction, "MaxMarsagliaEmptyBinFraction must be finite and in [0, 1].");
    }
}

/// <summary>
/// Summary report from auditing quantized bytes or discrete symbol streams for entropy health,
/// uniformity, serial correlation, and code collapse.
/// </summary>
public sealed record EntropyAuditResult
{
    public double ShannonEntropyBits { get; init; }
    public double MinEntropyBits { get; init; }
    public double MaxEntropyBits { get; init; }
    public double NormalizedEntropy { get; init; }
    public int ActiveSymbols { get; init; }
    public int AlphabetSize { get; init; }
    public int DeadSymbols { get; init; }
    public int SampleCount { get; init; }
    public double OnesFraction { get; init; }
    public double MonobitPValue { get; init; }
    public double ChiSquareStatistic { get; init; }
    public double ChiSquarePValue { get; init; }
    public double RunsPValue { get; init; }
    public double[] AutocorrelationLags { get; init; } = [];
    public double MaxAbsAutocorrelation { get; init; }
    public bool Passed { get; init; }
    public string? FailureReason { get; init; }
}

/// <summary>
/// Summary report from auditing a 32-bit PRNG stream with the Marsaglia (9, -6, 1) hyperplane
/// spectral test alongside byte/bit uniformity and serial autocorrelation checks.
/// </summary>
public sealed record PrngSpectralAuditResult
{
    public int WordCount { get; init; }
    public int TripletsEvaluated { get; init; }
    public double MarsagliaModZeroFraction { get; init; }
    public double MarsagliaKsStatistic { get; init; }
    public double MarsagliaKsPValue { get; init; }
    public double MarsagliaEmptyBinFraction { get; init; }
    public int EmptyBinCount { get; init; }
    public int TotalProjectionBins { get; init; }
    public double ShannonEntropyBits { get; init; }
    public double MinEntropyBits { get; init; }
    public double MonobitPValue { get; init; }
    public double ChiSquarePValue { get; init; }
    public double RunsPValue { get; init; }
    public double MaxAbsAutocorrelation { get; init; }
    public bool Passed { get; init; }
    public string? FailureReason { get; init; }
}

/// <summary>
/// Summary report from auditing a floating-point weight or activation tensor for information
/// density, dead-weight collapse, and heavy-tailed outlier kurtosis prior to quantization.
/// </summary>
public sealed record WeightEntropyAuditResult
{
    public int ElementCount { get; init; }
    public int NumBins { get; init; }
    public int ActiveBins { get; init; }
    public double ShannonEntropyBits { get; init; }
    public double MinEntropyBits { get; init; }
    public double NormalizedEntropy { get; init; }
    public double DeadZeroFraction { get; init; }
    public double Mean { get; init; }
    public double Variance { get; init; }
    public double ExcessKurtosis { get; init; }
    public double MaxAbsValue { get; init; }
    public bool IsDegenerate { get; init; }
}

/// <summary>
/// Information-theoretic and spectral entropy auditor inspired by <c>PROJECT SHANNON</c>.
/// Evaluates Shannon entropy (<c>H1</c>), min-entropy (<c>H_inf</c>), NIST-style monobit/chi-square/runs
/// tests, lag autocorrelation spectra, weight-tensor collapse diagnostics, and the Marsaglia
/// <c>(9, -6, 1)</c> modular hyperplane spectral test for validating random streams used in
/// SpinQuant Cayley rotations, synthetic calibration tensors, and stochastic rounding.
/// </summary>
public static class EntropySpectralAuditor
{
    private const double InvTwoPow31 = 1.0 / 2147483648.0; // 1 / 2^31
    private const int ProjectionBins = 180;
    private const double ProjMin = -6.0;
    private const double ProjMax = 10.0;

    /// <summary>
    /// Audits a raw byte stream (such as packed quantized codes or serialized PRNG bytes)
    /// for Shannon entropy, min-entropy, bit balance, byte chi-square uniformity, runs, and lag autocorrelation.
    /// </summary>
    public static EntropyAuditResult AuditBytes(ReadOnlySpan<byte> data, EntropyAuditOptions? options = null)
    {
        var opts = options ?? new EntropyAuditOptions();
        opts.Validate();

        if (data.Length < 16)
            throw new ArgumentException("Byte stream must contain at least 16 bytes for entropy auditing.", nameof(data));

        int[] counts = new int[256];
        long ones = 0;
        long totalBits = (long)data.Length * 8;
        long transitions = 0;
        int prevBit = -1;

        for (int i = 0; i < data.Length; i++)
        {
            byte b = data[i];
            counts[b]++;

            // MSB-first bit stream matching np.unpackbits order in PROJECT SHANNON
            for (int shift = 7; shift >= 0; shift--)
            {
                int bit = (b >> shift) & 1;
                ones += bit;
                if (prevBit >= 0 && bit != prevBit)
                    transitions++;
                prevBit = bit;
            }
        }

        ComputeEntropy(counts, data.Length, out double h1, out double hInf, out int activeSymbols);
        double maxH = 8.0;
        double normH = h1 / maxH;

        double onesFrac = (double)ones / totalBits;
        double sObs = Math.Abs(2.0 * ones - totalBits) / Math.Sqrt(totalBits);
        double monobitP = QuantStatMath.Erfc(sObs / Math.Sqrt(2.0));

        double chi2Stat = 0.0;
        double expected = data.Length / 256.0;
        for (int i = 0; i < 256; i++)
        {
            double diff = counts[i] - expected;
            chi2Stat += (diff * diff) / expected;
        }
        double chi2P = QuantStatMath.ChiSquarePValue(chi2Stat, 255);

        double runsP = ComputeRunsPValue(totalBits, onesFrac, transitions + 1);

        int lagCount = Math.Min(opts.MaxLag, data.Length - 1);
        double[] ac = ComputeAutocorrelation(data, lagCount);
        double maxAbsAc = 0.0;
        for (int i = 0; i < ac.Length; i++)
        {
            double a = Math.Abs(ac[i]);
            if (a > maxAbsAc) maxAbsAc = a;
        }

        List<string>? failures = null;
        if (normH < opts.MinNormalizedEntropy)
        {
            failures ??= new List<string>();
            failures.Add($"Normalized Shannon entropy {normH:F4} is below threshold {opts.MinNormalizedEntropy:F4}.");
        }
        if (monobitP < opts.MinPValue)
        {
            failures ??= new List<string>();
            failures.Add($"Monobit p-value {monobitP:G4} is below threshold {opts.MinPValue:G4}.");
        }
        if (chi2P < opts.MinPValue)
        {
            failures ??= new List<string>();
            failures.Add($"Chi-square p-value {chi2P:G4} is below threshold {opts.MinPValue:G4}.");
        }
        if (runsP < opts.MinPValue)
        {
            failures ??= new List<string>();
            failures.Add($"Runs test p-value {runsP:G4} is below threshold {opts.MinPValue:G4}.");
        }
        if (maxAbsAc > opts.MaxAbsAutocorrelation)
        {
            failures ??= new List<string>();
            failures.Add($"Max |autocorrelation| {maxAbsAc:F4} exceeded threshold {opts.MaxAbsAutocorrelation:F4}.");
        }

        bool passed = failures is null;
        return new EntropyAuditResult
        {
            ShannonEntropyBits = h1,
            MinEntropyBits = hInf,
            MaxEntropyBits = maxH,
            NormalizedEntropy = normH,
            ActiveSymbols = activeSymbols,
            AlphabetSize = 256,
            DeadSymbols = 256 - activeSymbols,
            SampleCount = data.Length,
            OnesFraction = onesFrac,
            MonobitPValue = monobitP,
            ChiSquareStatistic = chi2Stat,
            ChiSquarePValue = chi2P,
            RunsPValue = runsP,
            AutocorrelationLags = ac,
            MaxAbsAutocorrelation = maxAbsAc,
            Passed = passed,
            FailureReason = passed ? null : string.Join(" ", failures!)
        };
    }

    /// <summary>
    /// Audits discrete quantized integer codes in <c>[0, alphabetSize)</c> (e.g., 4-bit <c>Q4_K</c> nibbles
    /// with <c>alphabetSize = 16</c> or 2-bit codes with <c>alphabetSize = 4</c>) for code collapse,
    /// effective entropy efficiency, and serial correlation.
    /// </summary>
    public static EntropyAuditResult AuditQuantizedCodes(
        ReadOnlySpan<int> codes,
        int alphabetSize,
        int maxLag = 8,
        double minNormalizedEntropy = 0.70)
    {
        if (alphabetSize < 2)
            throw new ArgumentOutOfRangeException(nameof(alphabetSize), alphabetSize, "Alphabet size must be at least 2.");
        if (codes.Length < 4)
            throw new ArgumentException("Codes span must contain at least 4 elements.", nameof(codes));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxLag);
        if (!double.IsFinite(minNormalizedEntropy) || minNormalizedEntropy < 0.0 || minNormalizedEntropy > 1.0)
            throw new ArgumentOutOfRangeException(nameof(minNormalizedEntropy), minNormalizedEntropy, "Threshold must be in [0, 1].");

        int[] counts = new int[alphabetSize];
        for (int i = 0; i < codes.Length; i++)
        {
            int c = codes[i];
            if ((uint)c >= (uint)alphabetSize)
                throw new ArgumentOutOfRangeException(nameof(codes), c, $"Code at index {i} is outside [0, {alphabetSize}).");
            counts[c]++;
        }

        ComputeEntropy(counts, codes.Length, out double h1, out double hInf, out int activeSymbols);
        double maxH = Math.Log2(alphabetSize);
        double normH = h1 / maxH;

        double chi2Stat = 0.0;
        double expected = (double)codes.Length / alphabetSize;
        for (int i = 0; i < alphabetSize; i++)
        {
            double diff = counts[i] - expected;
            chi2Stat += (diff * diff) / expected;
        }
        double chi2P = QuantStatMath.ChiSquarePValue(chi2Stat, alphabetSize - 1);

        int lagCount = Math.Min(maxLag, codes.Length - 1);
        double[] ac = ComputeAutocorrelation(codes, lagCount);
        double maxAbsAc = 0.0;
        for (int i = 0; i < ac.Length; i++)
        {
            double a = Math.Abs(ac[i]);
            if (a > maxAbsAc) maxAbsAc = a;
        }

        bool passed = normH >= minNormalizedEntropy && activeSymbols > 1;
        string? reason = passed
            ? null
            : $"Quantized code utilization collapsed: active={activeSymbols}/{alphabetSize}, normalized H1={normH:F4} (min {minNormalizedEntropy:F4}).";

        return new EntropyAuditResult
        {
            ShannonEntropyBits = h1,
            MinEntropyBits = hInf,
            MaxEntropyBits = maxH,
            NormalizedEntropy = normH,
            ActiveSymbols = activeSymbols,
            AlphabetSize = alphabetSize,
            DeadSymbols = alphabetSize - activeSymbols,
            SampleCount = codes.Length,
            OnesFraction = 0.5,
            MonobitPValue = double.NaN,
            ChiSquareStatistic = chi2Stat,
            ChiSquarePValue = chi2P,
            RunsPValue = double.NaN,
            AutocorrelationLags = ac,
            MaxAbsAutocorrelation = maxAbsAc,
            Passed = passed,
            FailureReason = reason
        };
    }

    /// <summary>
    /// Audits a floating-point weight or activation tensor for information density, dead-zero collapse,
    /// and excess kurtosis (heavy-tailed outliers that motivate Hadamard/SpinQuant rotation before PTQ).
    /// </summary>
    public static WeightEntropyAuditResult AuditTensorDistribution(ReadOnlySpan<float> values, int numBins = 256)
    {
        if (values.IsEmpty)
            throw new ArgumentException("Values span cannot be empty.", nameof(values));
        if (numBins < 2 || numBins > 4096)
            throw new ArgumentOutOfRangeException(nameof(numBins), numBins, "Number of bins must be in [2, 4096].");

        double minVal = double.PositiveInfinity;
        double maxVal = double.NegativeInfinity;
        double maxAbs = 0.0;
        double sum = 0.0;
        long zeros = 0;

        for (int i = 0; i < values.Length; i++)
        {
            float fv = values[i];
            if (!float.IsFinite(fv))
                throw new ArgumentException($"Input contains non-finite value ({fv}) at index {i}.", nameof(values));

            double v = fv;
            if (v == 0.0) zeros++;
            if (v < minVal) minVal = v;
            if (v > maxVal) maxVal = v;
            double abs = Math.Abs(v);
            if (abs > maxAbs) maxAbs = abs;
            sum += v;
        }

        double mean = sum / values.Length;
        double m2 = 0.0;
        double m4 = 0.0;
        for (int i = 0; i < values.Length; i++)
        {
            double d = values[i] - mean;
            double d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
        }

        double variance = m2 / values.Length;
        double excessKurtosis = variance > 1e-24 ? (m4 / values.Length) / (variance * variance) - 3.0 : 0.0;
        double deadZeroFrac = (double)zeros / values.Length;
        double range = maxVal - minVal;

        if (range <= 1e-24)
        {
            return new WeightEntropyAuditResult
            {
                ElementCount = values.Length,
                NumBins = numBins,
                ActiveBins = 1,
                ShannonEntropyBits = 0.0,
                MinEntropyBits = 0.0,
                NormalizedEntropy = 0.0,
                DeadZeroFraction = deadZeroFrac,
                Mean = mean,
                Variance = variance,
                ExcessKurtosis = 0.0,
                MaxAbsValue = maxAbs,
                IsDegenerate = true
            };
        }

        int[] counts = ArrayPool<int>.Shared.Rent(numBins);
        try
        {
            counts.AsSpan(0, numBins).Clear();
            double invRange = (numBins - 1) / range;
            for (int i = 0; i < values.Length; i++)
            {
                int bin = (int)((values[i] - minVal) * invRange);
                if (bin < 0) bin = 0;
                else if (bin >= numBins) bin = numBins - 1;
                counts[bin]++;
            }

            ComputeEntropy(counts.AsSpan(0, numBins), values.Length, out double h1, out double hInf, out int activeBins);
            double normH = h1 / Math.Log2(numBins);
            bool degenerate = activeBins <= 1 || deadZeroFrac > 0.99 || normH < 0.05;

            return new WeightEntropyAuditResult
            {
                ElementCount = values.Length,
                NumBins = numBins,
                ActiveBins = activeBins,
                ShannonEntropyBits = h1,
                MinEntropyBits = hInf,
                NormalizedEntropy = normH,
                DeadZeroFraction = deadZeroFrac,
                Mean = mean,
                Variance = variance,
                ExcessKurtosis = excessKurtosis,
                MaxAbsValue = maxAbs,
                IsDegenerate = degenerate
            };
        }
        finally
        {
            ArrayPool<int>.Shared.Return(counts);
        }
    }

    /// <summary>
    /// Audits a sequence of 32-bit unsigned PRNG words using the exact Marsaglia <c>(9, -6, 1)</c>
    /// modular hyperplane spectral test (<c>(9*w0 - 6*w1 + w2) mod 2^31</c>), plane-projection
    /// occupancy histogram, Kolmogorov-Smirnov uniformity test, and byte-level entropy/correlation checks.
    /// Catches defective LCGs such as IBM RANDU (<c>x_{n+1} = 65539 * x_n mod 2^31</c>).
    /// </summary>
    public static PrngSpectralAuditResult AuditPrngStream(
        ReadOnlySpan<uint> words,
        EntropyAuditOptions? options = null,
        int maxTriplets = 15_000)
    {
        var opts = options ?? new EntropyAuditOptions();
        opts.Validate();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxTriplets);

        if (words.Length < 96)
            throw new ArgumentException("PRNG stream must contain at least 96 32-bit words for spectral auditing.", nameof(words));

        int nTri = Math.Min(maxTriplets, words.Length / 3);
        double[] modResiduals = ArrayPool<double>.Shared.Rent(nTri);
        int[] projHist = new int[ProjectionBins];
        byte[] rawBytes = ArrayPool<byte>.Shared.Rent(words.Length * 4);

        try
        {
            long exactZeros = 0;
            double binScale = ProjectionBins / (ProjMax - ProjMin);

            for (int t = 0; t < nTri; t++)
            {
                long w0 = words[t * 3] & 0x7FFFFFFFU;
                long w1 = words[t * 3 + 1] & 0x7FFFFFFFU;
                long w2 = words[t * 3 + 2] & 0x7FFFFFFFU;

                // Two's-complement mask yields the exact residue in [0, 2^31 - 1] even when negative.
                long rem = (9L * w0 - 6L * w1 + w2) & 0x7FFFFFFFL;
                if (rem == 0)
                    exactZeros++;

                modResiduals[t] = rem * InvTwoPow31;

                double proj = 9.0 * (w0 * InvTwoPow31) - 6.0 * (w1 * InvTwoPow31) + (w2 * InvTwoPow31);
                if (proj >= ProjMin && proj < ProjMax)
                {
                    int bin = (int)((proj - ProjMin) * binScale);
                    if ((uint)bin < ProjectionBins)
                        projHist[bin]++;
                }
                else if (proj == ProjMax)
                {
                    projHist[ProjectionBins - 1]++;
                }
            }

            // Kolmogorov-Smirnov 1-sample test against Uniform(0, 1)
            Span<double> resSpan = modResiduals.AsSpan(0, nTri);
            resSpan.Sort();
            double dStat = 0.0;
            double invN = 1.0 / nTri;
            for (int i = 0; i < nTri; i++)
            {
                double u = resSpan[i];
                double dPlus = (i + 1) * invN - u;
                double dMinus = u - i * invN;
                if (dPlus > dStat) dStat = dPlus;
                if (dMinus > dStat) dStat = dMinus;
            }
            double ksP = QuantStatMath.KolmogorovPValue(dStat, nTri);

            int emptyBins = 0;
            for (int i = 0; i < ProjectionBins; i++)
            {
                if (projHist[i] == 0)
                    emptyBins++;
            }
            double emptyBinFrac = (double)emptyBins / ProjectionBins;
            double zeroFrac = (double)exactZeros / nTri;

            // Byte-level entropy & serial checks (little-endian layout)
            for (int i = 0; i < words.Length; i++)
            {
                uint w = words[i];
                int off = i * 4;
                rawBytes[off] = (byte)w;
                rawBytes[off + 1] = (byte)(w >> 8);
                rawBytes[off + 2] = (byte)(w >> 16);
                rawBytes[off + 3] = (byte)(w >> 24);
            }

            EntropyAuditResult byteAudit = AuditBytes(rawBytes.AsSpan(0, words.Length * 4), opts);

            // Note: classic 31-bit generators (including valid 31-bit LCGs or masked streams) always have MSB=0;
            // spectral pass uses Marsaglia checks + Shannon/runs/autocorrelation on the byte stream.
            List<string>? failures = null;
            if (zeroFrac > opts.MaxMarsagliaZeroFraction)
            {
                failures ??= new List<string>();
                failures.Add($"Marsaglia (9,-6,1) exact zero fraction {zeroFrac:P4} exceeded {opts.MaxMarsagliaZeroFraction:P4} (hyperplane collapse).");
            }
            if (ksP < opts.MinPValue)
            {
                failures ??= new List<string>();
                failures.Add($"Marsaglia (9,-6,1) KS p-value {ksP:G4} is below threshold {opts.MinPValue:G4}.");
            }
            if (nTri >= 1_000 && emptyBinFrac > opts.MaxMarsagliaEmptyBinFraction)
            {
                failures ??= new List<string>();
                failures.Add($"Marsaglia projection empty-bin fraction {emptyBinFrac:P2} exceeded {opts.MaxMarsagliaEmptyBinFraction:P2}.");
            }
            if (!byteAudit.Passed && byteAudit.FailureReason is not null)
            {
                failures ??= new List<string>();
                failures.Add(byteAudit.FailureReason);
            }

            bool passed = failures is null;
            return new PrngSpectralAuditResult
            {
                WordCount = words.Length,
                TripletsEvaluated = nTri,
                MarsagliaModZeroFraction = zeroFrac,
                MarsagliaKsStatistic = dStat,
                MarsagliaKsPValue = ksP,
                MarsagliaEmptyBinFraction = emptyBinFrac,
                EmptyBinCount = emptyBins,
                TotalProjectionBins = ProjectionBins,
                ShannonEntropyBits = byteAudit.ShannonEntropyBits,
                MinEntropyBits = byteAudit.MinEntropyBits,
                MonobitPValue = byteAudit.MonobitPValue,
                ChiSquarePValue = byteAudit.ChiSquarePValue,
                RunsPValue = byteAudit.RunsPValue,
                MaxAbsAutocorrelation = byteAudit.MaxAbsAutocorrelation,
                Passed = passed,
                FailureReason = passed ? null : string.Join(" ", failures!)
            };
        }
        finally
        {
            ArrayPool<double>.Shared.Return(modResiduals);
            ArrayPool<byte>.Shared.Return(rawBytes);
        }
    }

    private static void ComputeEntropy(ReadOnlySpan<int> counts, int total, out double h1, out double hInf, out int activeSymbols)
    {
        double entropy = 0.0;
        int maxCount = 0;
        int active = 0;
        double invTotal = 1.0 / total;

        for (int i = 0; i < counts.Length; i++)
        {
            int c = counts[i];
            if (c <= 0)
                continue;

            active++;
            if (c > maxCount)
                maxCount = c;

            double p = c * invTotal;
            entropy -= p * Math.Log2(p);
        }

        h1 = Math.Max(0.0, entropy);
        hInf = maxCount > 0 ? Math.Max(0.0, -Math.Log2(maxCount * invTotal)) : 0.0;
        activeSymbols = active;
    }

    private static double ComputeRunsPValue(long totalBits, double pi, long vObs)
    {
        if (Math.Abs(pi - 0.5) >= 2.0 / Math.Sqrt(totalBits))
            return 0.0;

        double denom = 2.0 * Math.Sqrt(2.0 * totalBits) * pi * (1.0 - pi);
        if (denom <= 0.0)
            return 0.0;

        double expectedRuns = 2.0 * totalBits * pi * (1.0 - pi);
        return Math.Clamp(QuantStatMath.Erfc(Math.Abs(vObs - expectedRuns) / denom), 0.0, 1.0);
    }

    private static double[] ComputeAutocorrelation(ReadOnlySpan<byte> data, int maxLag)
    {
        int n = data.Length;
        double mean = 0.0;
        for (int i = 0; i < n; i++)
            mean += data[i];
        mean /= n;

        double var = 0.0;
        for (int i = 0; i < n; i++)
        {
            double d = data[i] - mean;
            var += d * d;
        }

        double[] result = new double[maxLag];
        if (var <= 0.0)
        {
            Array.Fill(result, 1.0);
            return result;
        }

        for (int lag = 1; lag <= maxLag; lag++)
        {
            double cov = 0.0;
            int limit = n - lag;
            for (int i = 0; i < limit; i++)
                cov += (data[i] - mean) * (data[i + lag] - mean);
            result[lag - 1] = cov / var;
        }

        return result;
    }

    private static double[] ComputeAutocorrelation(ReadOnlySpan<int> data, int maxLag)
    {
        int n = data.Length;
        double mean = 0.0;
        for (int i = 0; i < n; i++)
            mean += data[i];
        mean /= n;

        double var = 0.0;
        for (int i = 0; i < n; i++)
        {
            double d = data[i] - mean;
            var += d * d;
        }

        double[] result = new double[maxLag];
        if (var <= 0.0)
        {
            Array.Fill(result, 1.0);
            return result;
        }

        for (int lag = 1; lag <= maxLag; lag++)
        {
            double cov = 0.0;
            int limit = n - lag;
            for (int i = 0; i < limit; i++)
                cov += (data[i] - mean) * (data[i + lag] - mean);
            result[lag - 1] = cov / var;
        }

        return result;
    }
}
