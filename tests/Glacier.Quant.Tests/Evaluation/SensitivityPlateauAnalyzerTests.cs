namespace Glacier.Quant.Tests.Evaluation;

using System;
using Glacier.Quant.Calibration;
using Glacier.Quant.Evaluation;
using Xunit;

public sealed class SensitivityPlateauAnalyzerTests
{
    [Fact]
    public void ComputeFtleField2D_HyperbolicSaddle_RecoversExactLyapunovExponent()
    {
        const int rows = 12;
        const int cols = 12;
        const double dx = 0.2;
        const double dy = 0.25;
        const double mu = 0.73;
        const double horizon = 2.0;

        double[] outX = new double[rows * cols];
        double[] outY = new double[rows * cols];
        double ex = Math.Exp(mu * horizon);
        double ey = Math.Exp(-mu * horizon);

        for (int r = 0; r < rows; r++)
        {
            double y = r * dy;
            for (int c = 0; c < cols; c++)
            {
                double x = c * dx;
                outX[r * cols + c] = ex * x;
                outY[r * cols + c] = ey * y;
            }
        }

        double[] ftle = SensitivityPlateauAnalyzer.ComputeFtleField2D(outX, outY, rows, cols, dx, dy, horizon);

        for (int i = 0; i < ftle.Length; i++)
        {
            Assert.Equal(mu, ftle[i], 10);
        }
    }

    [Fact]
    public void ComputeFtleField2D_RigidRotation_YieldsZeroFtle()
    {
        const int rows = 10;
        const int cols = 10;
        const double dx = 0.5;
        const double dy = 0.5;
        const double theta = 1.1;
        double cos = Math.Cos(theta);
        double sin = Math.Sin(theta);

        double[] outX = new double[rows * cols];
        double[] outY = new double[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            double y = r * dy;
            for (int c = 0; c < cols; c++)
            {
                double x = c * dx;
                outX[r * cols + c] = cos * x - sin * y;
                outY[r * cols + c] = sin * x + cos * y;
            }
        }

        double[] ftle = SensitivityPlateauAnalyzer.ComputeFtleField2D(outX, outY, rows, cols, dx, dy, integrationHorizon: 3.0);

        for (int i = 0; i < ftle.Length; i++)
        {
            Assert.Equal(0.0, ftle[i], 10);
        }
    }

    [Fact]
    public void ComputeFtleField2D_UniformScaling_RecoversLogScaleOverT()
    {
        const int rows = 8;
        const int cols = 8;
        const double scale = 4.0;
        const double horizon = 2.0;
        double expected = Math.Log(scale) / horizon;

        double[] outX = new double[rows * cols];
        double[] outY = new double[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                outX[r * cols + c] = scale * c;
                outY[r * cols + c] = scale * r;
            }
        }

        double[] ftle = SensitivityPlateauAnalyzer.ComputeFtleField2D(outX, outY, rows, cols, dx: 1.0, dy: 1.0, horizon);

        for (int i = 0; i < ftle.Length; i++)
            Assert.Equal(expected, ftle[i], 10);
    }

    [Fact]
    public void AnalyzeCurve1D_RejectsBrittleSpikeAndSelectsWidePlateau()
    {
        // Sweep of 21 hyperparameter values: razor-thin spike at index 3 (loss=0.01 surrounded by 10.0)
        // vs wide flat stable basin at indices 12..16 (loss=0.05..0.06).
        double[] paramsArr = new double[21];
        double[] loss = new double[21];
        for (int i = 0; i < paramsArr.Length; i++)
        {
            paramsArr[i] = i * 0.05;
            loss[i] = 10.0;
        }
        loss[3] = 0.01; // Brittle overfit spike
        loss[11] = 0.12;
        loss[12] = 0.06;
        loss[13] = 0.05;
        loss[14] = 0.05;
        loss[15] = 0.05;
        loss[16] = 0.06;
        loss[17] = 0.12;

        CurvePlateauResult result = SensitivityPlateauAnalyzer.AnalyzeCurve1D(paramsArr, loss);

        Assert.Equal(3, result.RawMinimumIndex);
        Assert.True(result.RejectedBrittleMinimum);
        Assert.InRange(result.RecommendedIndex, 13, 15);
        Assert.True(result.IsStablePlateau[result.RecommendedIndex]);
        Assert.False(result.IsStablePlateau[3]);
        Assert.True(result.LocalFtleSensitivity[3] > result.LocalFtleSensitivity[14]);
    }

    [Fact]
    public void AnalyzeSurface2D_RejectsIsolatedSpikeAndSelectsBasinInterior()
    {
        const int rows = 11;
        const int cols = 11;
        double[] grid = new double[rows * cols];
        Array.Fill(grid, 8.0);

        // Isolated brittle spike at (2, 2)
        grid[2 * cols + 2] = 0.005;

        // Wide stable plateau around (7, 7)
        for (int r = 5; r <= 9; r++)
        {
            for (int c = 5; c <= 9; c++)
            {
                double dist = Math.Max(Math.Abs(r - 7), Math.Abs(c - 7));
                grid[r * cols + c] = dist <= 1 ? 0.04 : 0.08;
            }
        }

        SurfacePlateauResult result = SensitivityPlateauAnalyzer.AnalyzeSurface2D(grid, rows, cols);

        Assert.Equal(2, result.RawMinimumRow);
        Assert.Equal(2, result.RawMinimumCol);
        Assert.True(result.RejectedBrittleMinimum);
        Assert.InRange(result.RecommendedRow, 6, 8);
        Assert.InRange(result.RecommendedCol, 6, 8);
        Assert.True(result.IsStablePlateau[result.RecommendedRow * cols + result.RecommendedCol]);
        Assert.False(result.IsStablePlateau[2 * cols + 2]);
    }

    [Fact]
    public void AnalyzeCurve1D_WithAwqAlphaSweep_ProducesWellFormedRecommendation()
    {
        const int rows = 8;
        const int cols = 32;
        const int tokens = 16;
        float[] weights = new float[rows * cols];
        float[] acts = new float[tokens * cols];
        for (int i = 0; i < weights.Length; i++)
            weights[i] = MathF.Sin(i * 0.37f);
        for (int t = 0; t < tokens; t++)
        {
            for (int c = 0; c < cols; c++)
                acts[t * cols + c] = MathF.Cos(t * 0.5f + c * 0.19f) * (c < 4 ? 10.0f : 1.0f);
        }

        var dataset = new CalibrationDataset(tokens, cols, acts);
        int[] steps = [0, 2, 4, 6, 8, 10, 12];
        double[] alphas = new double[steps.Length];
        double[] mses = new double[steps.Length];
        for (int i = 0; i < steps.Length; i++)
        {
            alphas[i] = steps[i] / 12.0;
            mses[i] = AwqCalibrator.Calibrate(weights, rows, cols, dataset, gridSteps: steps[i], targetBits: 4).CalibratedMse;
        }

        CurvePlateauResult result = SensitivityPlateauAnalyzer.AnalyzeCurve1D(alphas, mses);
        Assert.InRange(result.RecommendedIndex, 0, steps.Length - 1);
        Assert.True(double.IsFinite(result.RecommendedLoss));
        Assert.True(result.RecommendedLoss <= mses[0] + 1e-12);
    }

    [Fact]
    public void AnalyzeMethods_InvalidInputs_Throw()
    {
        Assert.Throws<ArgumentException>(() => SensitivityPlateauAnalyzer.AnalyzeCurve1D([0.0, 0.0, 1.0], [1.0, 2.0, 3.0]));
        Assert.Throws<ArgumentException>(() => SensitivityPlateauAnalyzer.AnalyzeCurve1D([0.0, 1.0, 2.0], [1.0, double.NaN, 3.0]));
        Assert.Throws<ArgumentOutOfRangeException>(() => SensitivityPlateauAnalyzer.AnalyzeSurface2D(new double[4], 2, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => SensitivityPlateauAnalyzer.ComputeFtleField2D(new double[4], new double[4], 2, 2, 1.0, 1.0, 0.0));
    }
}
