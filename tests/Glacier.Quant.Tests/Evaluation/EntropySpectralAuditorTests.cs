namespace Glacier.Quant.Tests.Evaluation;

using System;
using System.Security.Cryptography;
using Glacier.Quant.Evaluation;
using Glacier.Quant.Kernels;
using Xunit;

public sealed class EntropySpectralAuditorTests
{
    private static uint[] GenerateRandu(int count, uint seed = 1u)
    {
        uint[] words = new uint[count];
        ulong state = seed | 1u;
        for (int i = 0; i < count; i++)
        {
            state = (state * 65539UL) & 0x7FFFFFFFUL;
            words[i] = (uint)state;
        }
        return words;
    }

    private static uint[] GenerateSplitMix64Words(int count, ulong seed)
    {
        uint[] words = new uint[count];
        ulong state = seed;
        for (int i = 0; i < count; i++)
        {
            state += 0x9E3779B97F4A7C15UL;
            ulong z = state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            z ^= z >> 31;
            words[i] = (uint)(z >> 32);
        }
        return words;
    }

    private static uint[] GenerateXoshiro256StarStarWords(int count, ulong seed)
    {
        ulong NextSeed(ref ulong s)
        {
            s += 0x9E3779B97F4A7C15UL;
            ulong z = s;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }

        static ulong RotL(ulong x, int k) => (x << k) | (x >> (64 - k));

        ulong s0 = NextSeed(ref seed);
        ulong s1 = NextSeed(ref seed);
        ulong s2 = NextSeed(ref seed);
        ulong s3 = NextSeed(ref seed);

        uint[] words = new uint[count];
        for (int i = 0; i < count; i++)
        {
            ulong result = RotL(s1 * 5UL, 7) * 9UL;
            ulong t = s1 << 17;
            s2 ^= s0;
            s3 ^= s1;
            s1 ^= s2;
            s0 ^= s3;
            s2 ^= t;
            s3 = RotL(s3, 45);
            words[i] = (uint)(result >> 32);
        }
        return words;
    }

    [Fact]
    public void QuantStatMath_SpecialFunctions_MatchReferenceValues()
    {
        Assert.Equal(1.0, QuantStatMath.Erfc(0.0), 12);
        Assert.Equal(0.15729920705028513, QuantStatMath.Erfc(1.0), 10);
        Assert.Equal(0.004677734981047266, QuantStatMath.Erfc(2.0), 10);
        Assert.Equal(1.8427007929497148, QuantStatMath.Erfc(-1.0), 10);

        // Chi-square(df=2) survival is exact exp(-x/2)
        Assert.Equal(Math.Exp(-2.0), QuantStatMath.ChiSquarePValue(4.0, 2), 12);
        // Chi-square(df=255) at expected value 255 has p ~ 0.488
        double p255 = QuantStatMath.ChiSquarePValue(255.0, 255);
        Assert.InRange(p255, 0.45, 0.53);

        // KS(d=0.01, n=10000): lambda ~ 1.0012 -> p ~ 0.269
        double ksP = QuantStatMath.KolmogorovPValue(0.01, 10_000);
        Assert.InRange(ksP, 0.25, 0.29);
        Assert.Equal(0.0, QuantStatMath.KolmogorovPValue(0.5, 10_000));
    }

    [Fact]
    public void AuditPrngStream_IbmRandu_FailsMarsagliaHyperplaneTest()
    {
        uint[] randu = GenerateRandu(15_000, seed: 65539u);

        PrngSpectralAuditResult result = EntropySpectralAuditor.AuditPrngStream(randu);

        Assert.False(result.Passed);
        Assert.Equal(1.0, result.MarsagliaModZeroFraction, 12);
        Assert.Equal(1.0, result.MarsagliaKsStatistic, 12);
        Assert.Equal(0.0, result.MarsagliaKsPValue, 12);
        Assert.True(result.MarsagliaEmptyBinFraction > 0.85, $"Expected >85% empty bins for RANDU, got {result.MarsagliaEmptyBinFraction:P2}");
        Assert.NotNull(result.FailureReason);
        Assert.Contains("Marsaglia", result.FailureReason);
    }

    [Fact]
    public void AuditPrngStream_SplitMix64AndXoshiro256StarStar_PassAllChecks()
    {
        uint[] splitMix = GenerateSplitMix64Words(16_384, seed: 0x51A0_0001_2026_1225UL);
        uint[] xoshiro = GenerateXoshiro256StarStarWords(16_384, seed: 0x9E37_79B9_7F4A_7C15UL);

        var opts = new EntropyAuditOptions { MaxAbsAutocorrelation = 0.03 };

        PrngSpectralAuditResult smResult = EntropySpectralAuditor.AuditPrngStream(splitMix, opts);
        PrngSpectralAuditResult xoResult = EntropySpectralAuditor.AuditPrngStream(xoshiro, opts);

        Assert.True(smResult.Passed, smResult.FailureReason);
        Assert.Equal(0.0, smResult.MarsagliaModZeroFraction, 12);
        Assert.True(smResult.MarsagliaKsPValue >= 0.001);
        Assert.True(smResult.MarsagliaEmptyBinFraction < 0.25);
        Assert.True(smResult.ShannonEntropyBits > 7.98);
        Assert.True(smResult.MaxAbsAutocorrelation < 0.03);

        Assert.True(xoResult.Passed, xoResult.FailureReason);
        Assert.Equal(0.0, xoResult.MarsagliaModZeroFraction, 12);
        Assert.True(xoResult.MarsagliaKsPValue >= 0.001);
        Assert.True(xoResult.MarsagliaEmptyBinFraction < 0.25);
        Assert.True(xoResult.ShannonEntropyBits > 7.98);
        Assert.True(xoResult.MaxAbsAutocorrelation < 0.03);
    }

    [Fact]
    public void AuditPrngStream_OsCsprng_PassesAllChecks()
    {
        byte[] buffer = new byte[16_384 * 4];
        RandomNumberGenerator.Fill(buffer);
        uint[] words = new uint[16_384];
        Buffer.BlockCopy(buffer, 0, words, 0, buffer.Length);

        PrngSpectralAuditResult result = EntropySpectralAuditor.AuditPrngStream(words);

        Assert.True(result.Passed, result.FailureReason);
        Assert.Equal(0.0, result.MarsagliaModZeroFraction, 12);
        Assert.True(result.ShannonEntropyBits > 7.98);
        Assert.True(result.MinEntropyBits > 7.5);
    }

    [Fact]
    public void AuditBytes_DegenerateAndPeriodicStreams_FailEntropyAndCorrelation()
    {
        byte[] zeros = new byte[1024];
        EntropyAuditResult zeroRes = EntropySpectralAuditor.AuditBytes(zeros);
        Assert.False(zeroRes.Passed);
        Assert.Equal(0.0, zeroRes.ShannonEntropyBits, 12);
        Assert.Equal(0.0, zeroRes.MinEntropyBits, 12);
        Assert.Equal(1, zeroRes.ActiveSymbols);
        Assert.Equal(255, zeroRes.DeadSymbols);

        byte[] alternating = new byte[1024];
        for (int i = 0; i < alternating.Length; i++)
            alternating[i] = (i & 1) == 0 ? (byte)0xAA : (byte)0x55;
        EntropyAuditResult altRes = EntropySpectralAuditor.AuditBytes(alternating);
        Assert.False(altRes.Passed);
        Assert.Equal(1.0, altRes.ShannonEntropyBits, 12);
        // Finite-sample lag-1 autocorrelation of alternating +/-1 sequence of length N is -(N-1)/N.
        Assert.Equal(-1023.0 / 1024.0, altRes.AutocorrelationLags[0], 12);
        Assert.Equal(1022.0 / 1024.0, altRes.AutocorrelationLags[1], 12);
        Assert.Equal(1023.0 / 1024.0, altRes.MaxAbsAutocorrelation, 12);
    }

    [Fact]
    public void AuditQuantizedCodes_Detects4BitCodeCollapse()
    {
        // Healthy 4-bit uniform distribution (all 16 codes used)
        int[] uniform = new int[4096];
        for (int i = 0; i < uniform.Length; i++)
            uniform[i] = i & 15;

        EntropyAuditResult healthy = EntropySpectralAuditor.AuditQuantizedCodes(uniform, alphabetSize: 16);
        Assert.True(healthy.Passed, healthy.FailureReason);
        Assert.Equal(16, healthy.ActiveSymbols);
        Assert.Equal(4.0, healthy.ShannonEntropyBits, 6);
        Assert.Equal(1.0, healthy.NormalizedEntropy, 6);

        // Collapsed 4-bit tensor using only 2 codes
        int[] collapsed = new int[4096];
        for (int i = 0; i < collapsed.Length; i++)
            collapsed[i] = (i % 10 == 0) ? 8 : 7;

        EntropyAuditResult bad = EntropySpectralAuditor.AuditQuantizedCodes(collapsed, alphabetSize: 16);
        Assert.False(bad.Passed);
        Assert.Equal(2, bad.ActiveSymbols);
        Assert.Equal(14, bad.DeadSymbols);
        Assert.True(bad.NormalizedEntropy < 0.2);
    }

    [Fact]
    public void AuditTensorDistribution_DetectsDeadAndOutlierHeavyTensors()
    {
        // Constant tensor is degenerate
        float[] constant = new float[256];
        Array.Fill(constant, 1.5f);
        WeightEntropyAuditResult constAudit = EntropySpectralAuditor.AuditTensorDistribution(constant);
        Assert.True(constAudit.IsDegenerate);
        Assert.Equal(0.0, constAudit.ShannonEntropyBits, 12);

        // Heavy-tailed tensor before vs after Hadamard rotation
        float[] spiky = new float[256];
        uint[] prng = GenerateSplitMix64Words(256, 42UL);
        for (int i = 0; i < spiky.Length; i++)
            spiky[i] = ((prng[i] & 0xFFFF) / 32768.0f - 1.0f) * 0.25f;
        spiky[17] = 25.0f;

        WeightEntropyAuditResult before = EntropySpectralAuditor.AuditTensorDistribution(spiky);
        Assert.False(before.IsDegenerate);
        Assert.True(before.ExcessKurtosis > 50.0, $"Expected extreme kurtosis on outlier tensor, got {before.ExcessKurtosis}");

        HadamardTransform.ApplySylvesterInPlace(spiky, blockLen: 256);
        WeightEntropyAuditResult after = EntropySpectralAuditor.AuditTensorDistribution(spiky);
        Assert.True(after.ExcessKurtosis < 2.0, $"Expected Hadamard to crush kurtosis, got {after.ExcessKurtosis}");
        Assert.True(after.NormalizedEntropy > before.NormalizedEntropy);
    }

    [Fact]
    public void AuditMethods_InvalidInputs_Throw()
    {
        Assert.Throws<ArgumentException>(() => EntropySpectralAuditor.AuditBytes(new byte[8]));
        Assert.Throws<ArgumentException>(() => EntropySpectralAuditor.AuditPrngStream(new uint[32]));
        Assert.Throws<ArgumentOutOfRangeException>(() => EntropySpectralAuditor.AuditQuantizedCodes([0, 1, 2, 16], alphabetSize: 16));
        Assert.Throws<ArgumentException>(() => EntropySpectralAuditor.AuditTensorDistribution([1.0f, float.NaN, 2.0f]));
    }
}
