namespace Glacier.Quant.Tests.Formats;

using System;
using System.IO;
using System.Numerics.Tensors;
using Glacier.Quant.Formats;
using Xunit;
using Xunit.Abstractions;

public class CsvSvdSidecarBuilderTests
{
    private readonly ITestOutputHelper _output;

    public CsvSvdSidecarBuilderTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void FloatToHalfCeil_NeverRoundsDownward()
    {
        float[] testValues =
        [
            0.0f,
            1e-7f,
            1e-5f,
            0.000123456f,
            0.1234567f,
            1.0001f,
            3.1415927f,
            17.987654f,
            65503.0f,
            65504.0f,
            65505.0f,
            -0.000123456f,
            -3.1415927f
        ];

        foreach (float x in testValues)
        {
            Half h = CsvSvdSidecarBuilder.FloatToHalfCeil(x);
            float roundTrip = (float)h;
            Assert.True(roundTrip >= x, $"FloatToHalfCeil({x}) produced {roundTrip} < {x}!");
        }

        Assert.True(Half.IsNaN(CsvSvdSidecarBuilder.FloatToHalfCeil(float.NaN)));
        Assert.Equal(Half.PositiveInfinity, CsvSvdSidecarBuilder.FloatToHalfCeil(float.PositiveInfinity));
    }

    [Fact]
    public void BuildWriteReadAndVerifySoundness_ZeroBoundViolationsAndExactGreedyParity()
    {
        const int vocab = 512;
        const int dim = 128;
        const int rank = 32;
        const int clusters = 32;

        var rng = new Random(2026);
        // Construct low-rank + residual vocabulary matrix mimicking real lm_head structure
        float[] basis = new float[rank * dim];
        for (int i = 0; i < basis.Length; i++)
            basis[i] = (float)(rng.NextDouble() * 0.4 - 0.2);

        float[] weights = new float[vocab * dim];
        for (int v = 0; v < vocab; v++)
        {
            int c = v % clusters;
            for (int r = 0; r < rank; r++)
            {
                float coeff = (float)(rng.NextDouble() * 2.0 - 1.0);
                for (int d = 0; d < dim; d++)
                    weights[v * dim + d] += coeff * basis[r * dim + d];
            }
            // Add cluster-structured residual
            for (int d = 0; d < dim; d++)
            {
                float clusterBias = ((c * 17 + d) % 13 - 6) * 0.04f;
                float noise = (float)(rng.NextDouble() * 0.06 - 0.03);
                weights[v * dim + d] += clusterBias + noise;
            }
        }

        var options = new CsvSvdBuildOptions
        {
            Rank = rank,
            NumClusters = clusters,
            KMeansIterations = 10,
            SvdOversampling = 16,
            SvdPowerIterations = 2,
            Seed = 42
        };

        string path = Path.Combine(Path.GetTempPath(), $"stx_csv_{Guid.NewGuid():N}.bin");
        try
        {
            CsvSvdSidecar built = CsvSvdSidecarBuilder.BuildAndWrite(weights, vocab, dim, path, options);
            CsvSvdSidecar loaded = CsvSvdSidecar.ReadFromFile(path);

            Assert.Equal(vocab, loaded.VocabSize);
            Assert.Equal(dim, loaded.HiddenDim);
            Assert.Equal(rank, loaded.Rank);
            Assert.Equal(clusters, loaded.NumClusters);
            Assert.Equal(34, loaded.WTildeRowBytes); // 1 Q8_0 block for rank=32

            // Verify orthonormality of V_r rows: ||V_r V_r^T - I||_max < 1e-4
            for (int a = 0; a < rank; a++)
            {
                for (int b = 0; b < rank; b++)
                {
                    float dot = TensorPrimitives.Dot(
                        loaded.Vr.AsSpan(a * dim, dim),
                        loaded.Vr.AsSpan(b * dim, dim));
                    float target = a == b ? 1.0f : 0.0f;
                    Assert.True(MathF.Abs(dot - target) < 1e-4f, $"V_r orthogonality error at ({a},{b}): {dot}");
                }
            }

            // Verify ceiling FP16 rho never rounds below FP32 rho
            for (int i = 0; i < vocab; i++)
            {
                Assert.True((float)loaded.RhoF16[i] >= loaded.Rho[i], $"RhoF16[{i}]={(float)loaded.RhoF16[i]} < Rho={loaded.Rho[i]}");
                Assert.True(loaded.Rho[i] <= loaded.ClusterRadii[loaded.ClusterIds[i]]);
            }

            // Verify 0 bound violations & 100% exact greedy argmax parity!
            CsvSvdVerificationReport report = loaded.VerifySoundness(weights, numTests: 32, seed: 999);
            _output.WriteLine(
                $"CSV-SVD verify ({vocab}x{dim}, r={rank}, C={clusters}): " +
                $"violations={report.BoundViolations}, exact={report.ExactGreedyMatches}/{report.NumTests}, " +
                $"meanEvaluated={report.MeanEvaluatedFraction:P2}");

            Assert.Equal(0, report.BoundViolations);
            Assert.Equal(report.NumTests, report.ExactGreedyMatches);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }
}
