namespace Glacier.Quant.Evaluation;

using System;

/// <summary>
/// High-precision, Native AOT-safe special functions for statistical hypothesis testing
/// (no external dependencies or reflection).
/// </summary>
internal static class QuantStatMath
{
    private const double Sqrt2 = 1.4142135623730950488;
    private const double LogSqrt2Pi = 0.91893853320467274178;

    private static readonly double[] LanczosCoeffs =
    [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7
    ];

    /// <summary>
    /// Computes the natural logarithm of the Gamma function ln(Gamma(x)) for x &gt; 0
    /// using the Lanczos approximation (g = 7, n = 9).
    /// </summary>
    public static double LogGamma(double x)
    {
        if (x < 0.5)
        {
            return Math.Log(Math.PI / Math.Sin(Math.PI * x)) - LogGamma(1.0 - x);
        }

        x -= 1.0;
        double a = LanczosCoeffs[0];
        double t = x + 7.5;
        for (int i = 1; i < LanczosCoeffs.Length; i++)
        {
            a += LanczosCoeffs[i] / (x + i);
        }

        return LogSqrt2Pi + (x + 0.5) * Math.Log(t) - t + Math.Log(a);
    }

    /// <summary>
    /// Computes the upper regularized incomplete gamma function Q(a, x) = Gamma(a, x) / Gamma(a)
    /// for a &gt; 0 and x &gt;= 0.
    /// </summary>
    public static double RegularizedGammaQ(double a, double x)
    {
        if (double.IsNaN(a) || double.IsNaN(x) || a <= 0.0 || x < 0.0)
            return double.NaN;
        if (x == 0.0)
            return 1.0;
        if (double.IsPositiveInfinity(x))
            return 0.0;

        if (x < a + 1.0)
        {
            // Series representation for lower regularized gamma P(a, x); Q = 1 - P
            double gln = LogGamma(a);
            double ap = a;
            double sum = 1.0 / a;
            double del = sum;
            for (int n = 0; n < 400; n++)
            {
                ap += 1.0;
                del *= x / ap;
                sum += del;
                if (Math.Abs(del) <= Math.Abs(sum) * 1e-15)
                    break;
            }

            double p = sum * Math.Exp(-x + a * Math.Log(x) - gln);
            return Math.Clamp(1.0 - p, 0.0, 1.0);
        }

        // Lentz continued fraction for Q(a, x)
        {
            const double tiny = 1e-300;
            double gln = LogGamma(a);
            double b = x + 1.0 - a;
            double c = 1.0 / tiny;
            double d = b == 0.0 ? 1.0 / tiny : 1.0 / b;
            double h = d;

            for (int i = 1; i <= 400; i++)
            {
                double an = -i * (i - a);
                b += 2.0;
                d = an * d + b;
                if (Math.Abs(d) < tiny) d = tiny;
                c = b + an / c;
                if (Math.Abs(c) < tiny) c = tiny;
                d = 1.0 / d;
                double del = d * c;
                h *= del;
                if (Math.Abs(del - 1.0) <= 1e-15)
                    break;
            }

            double q = Math.Exp(-x + a * Math.Log(x) - gln) * h;
            return Math.Clamp(q, 0.0, 1.0);
        }
    }

    /// <summary>
    /// Computes the complementary error function erfc(x) using exact regularized gamma relation
    /// Q(1/2, x^2) = erfc(|x|).
    /// </summary>
    public static double Erfc(double x)
    {
        if (double.IsNaN(x))
            return double.NaN;
        if (double.IsPositiveInfinity(x))
            return 0.0;
        if (double.IsNegativeInfinity(x))
            return 2.0;
        if (x == 0.0)
            return 1.0;

        double q = RegularizedGammaQ(0.5, x * x);
        return x >= 0.0 ? q : 2.0 - q;
    }

    /// <summary>
    /// Computes the upper-tail chi-square survival p-value P(X &gt;= stat) for df &gt; 0.
    /// </summary>
    public static double ChiSquarePValue(double stat, int degreesOfFreedom)
    {
        if (degreesOfFreedom <= 0 || double.IsNaN(stat) || stat < 0.0)
            return double.NaN;
        if (stat == 0.0)
            return 1.0;
        return RegularizedGammaQ(degreesOfFreedom * 0.5, stat * 0.5);
    }

    /// <summary>
    /// Two-sided normal p-value P(|Z| &gt;= |z|).
    /// </summary>
    public static double NormalTwoSidedPValue(double z)
    {
        if (double.IsNaN(z))
            return double.NaN;
        return Math.Clamp(Erfc(Math.Abs(z) / Sqrt2), 0.0, 1.0);
    }

    /// <summary>
    /// Computes the one-sample Kolmogorov-Smirnov p-value using Stephens' finite-sample
    /// effective lambda adjustment: lambda = (sqrt(n) + 0.12 + 0.11 / sqrt(n)) * D.
    /// </summary>
    public static double KolmogorovPValue(double dStatistic, int n)
    {
        if (n <= 0 || double.IsNaN(dStatistic) || dStatistic < 0.0)
            return double.NaN;
        if (dStatistic == 0.0)
            return 1.0;
        if (dStatistic >= 1.0)
            return 0.0;

        double sqrtN = Math.Sqrt(n);
        double lambda = (sqrtN + 0.12 + 0.11 / sqrtN) * dStatistic;
        double neg2Lam2 = -2.0 * lambda * lambda;

        // Avoid underflow to NaN and terminate early once terms drop below machine epsilon.
        if (neg2Lam2 < -745.0)
            return 0.0;

        double sum = 0.0;
        for (int j = 1; j <= 100; j++)
        {
            double term = Math.Exp(neg2Lam2 * j * j);
            if ((j & 1) == 1)
                sum += term;
            else
                sum -= term;

            if (term < 1e-16)
                break;
        }

        return Math.Clamp(2.0 * sum, 0.0, 1.0);
    }
}
