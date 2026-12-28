namespace Glacier.Quant.Tests.Calibration;

using System;
using System.Numerics.Tensors;
using Glacier.Quant.Calibration;
using Glacier.Quant.Kernels;
using Xunit;

public sealed class EoRaCalibratorTests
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
    /// Generates realistic transformer activations with power-law covariance spectrum (dominant principal
    /// eigenspace + isotropic tail, mirroring real Qwen2.5/Gemma4 hidden states).
    /// </summary>
    private static float[] MakeStructuredActivations(int numTokens, int hiddenDim, int seed)
    {
        var rng = new Random(seed);
        const int LatentDim = 12;
        float[] basis = MakeGaussian(LatentDim * hiddenDim, seed + 1, std: 1.0f / MathF.Sqrt(hiddenDim));
        float[] latScales = new float[LatentDim];
        for (int k = 0; k < LatentDim; k++)
            latScales[k] = 6.0f / MathF.Pow(k + 1.0f, 0.75f);

        float[] x = MakeGaussian(numTokens * hiddenDim, seed + 2, std: 0.25f);
        float[] z = MakeGaussian(numTokens * LatentDim, seed + 3, std: 1.0f);

        for (int t = 0; t < numTokens; t++)
        {
            int xOff = t * hiddenDim;
            int zOff = t * LatentDim;
            for (int k = 0; k < LatentDim; k++)
            {
                float coeff = z[zOff + k] * latScales[k];
                int bOff = k * hiddenDim;
                for (int c = 0; c < hiddenDim; c++)
                    x[xOff + c] += coeff * basis[bOff + c];
            }
        }
        return x;
    }

    private static (byte[] q2Soa, Half[] scales) PackHtq2(float[] weights, int rows, int cols)
    {
        float[] wRot = (float[])weights.Clone();
        for (int r = 0; r < rows; r++)
            HadamardTransform.ApplySylvesterInPlace(wRot.AsSpan(r * cols, cols), Htq2Htq3SimdKernels.BlockSize);

        int bpr = cols / 64;
        byte[] codes = new byte[rows * cols];
        Half[] scales = new Half[rows * bpr];

        for (int r = 0; r < rows; r++)
        {
            for (int b = 0; b < bpr; b++)
            {
                int off = r * cols + b * 64;
                double ss = 0.0;
                for (int i = 0; i < 64; i++) ss += (double)wRot[off + i] * wRot[off + i];
                Half scH = (Half)Math.Sqrt(ss / 64.0);
                scales[r * bpr + b] = scH;
                float sc = (float)scH;
                float invSc = sc > 1e-12f ? 1.0f / sc : 0.0f;
                for (int i = 0; i < 64; i++)
                {
                    float u = wRot[off + i] * invSc;
                    codes[off + i] = u < 0.0f
                        ? (u < -Htq2Htq3SimdKernels.Htq2Threshold ? (byte)0 : (byte)1)
                        : (u < Htq2Htq3SimdKernels.Htq2Threshold ? (byte)2 : (byte)3);
                }
            }
        }

        byte[] q2Soa = new byte[Htq2Htq3SimdKernels.GetHtq2Q2Bytes(rows, cols)];
        Half[] scOut = new Half[Htq2Htq3SimdKernels.GetScaleCount(rows, cols)];
        Htq2Htq3SimdKernels.PackHtq2SoaMatrix(codes, scales, rows, cols, q2Soa, scOut);
        return (q2Soa, scOut);
    }

    private static double MeasureHeldOutMse(
        float[] origW, float[] quantW, EoRaAdapter? adapter, int rows, int cols, CalibrationDataset evalSet)
    {
        float[] xBuf = new float[cols];
        float[] yOrig = new float[rows];
        float[] yHat = new float[rows];
        double errSq = 0.0;

        for (int t = 0; t < evalSet.NumTokens; t++)
        {
            ReadOnlySpan<float> x = evalSet.GetTokenVector(t);
            for (int r = 0; r < rows; r++)
            {
                yOrig[r] = TensorPrimitives.Dot(origW.AsSpan(r * cols, cols), x);
                yHat[r] = TensorPrimitives.Dot(quantW.AsSpan(r * cols, cols), x);
            }
            adapter?.ApplyResidualAdd(x, yHat);
            for (int r = 0; r < rows; r++)
            {
                double d = yOrig[r] - yHat[r];
                errSq += d * d;
            }
        }
        return errSq / ((double)evalSet.NumTokens * rows);
    }

    [Fact]
    public void EoRa_Htq2_ReducesOutputMseOver40PercentOnHeldOutTokens_SmallExactJacobi()
    {
        const int Rows = 64;
        const int Cols = 128; // exercises exact symmetric cyclic Jacobi path (<= 128)
        float[] w = MakeGaussian(Rows * Cols, seed: 101, std: 0.05f);
        float[] xAll = MakeStructuredActivations(192, Cols, seed: 202);
        var cal = new CalibrationDataset(128, Cols, xAll[..(128 * Cols)]);
        var eval = new CalibrationDataset(64, Cols, xAll[(128 * Cols)..]);

        var (q2Soa, scales) = PackHtq2(w, Rows, Cols);

        // Calibrate EoRA directly on Glacier HTQ2 at ranks 8 and 16
        EoRaAdapter eora8 = EoRaCalibrator.CalibrateForHtq2(w, q2Soa, scales, Rows, Cols, cal, rank: 8);
        EoRaAdapter eora16 = EoRaCalibrator.CalibrateForHtq2(w, q2Soa, scales, Rows, Cols, cal, rank: 16);

        Assert.True(eora8.OutputMseReductionPercent >= 40.0,
            $"Expected >= 40% calibration OutMSE reduction at r=8, got {eora8.OutputMseReductionPercent:F2}%");
        Assert.True(eora16.OutputMseReductionPercent > eora8.OutputMseReductionPercent,
            "Higher EoRA rank must strictly improve output MSE reduction.");

        // Verify held-out generalization (zero leakage!)
        float[] wQuant = new float[Rows * Cols];
        float[] delta8 = new float[Rows * Cols];
        eora8.ReconstructDeltaWeights(delta8);
        // Reconstruct HTQ2 dequant for reference held-out measurement
        ReadOnlySpan<float> cb = Htq2Htq3SimdKernels.Htq2Codebook;
        int bpr = Cols / 64;
        for (int r = 0; r < Rows; r++)
        {
            for (int b = 0; b < bpr; b++)
            {
                float sc = (float)scales[r * bpr + b];
                int qBase = (r * bpr + b) * 16;
                for (int j = 0; j < 16; j++)
                {
                    byte pk = q2Soa[qBase + j];
                    int off = r * Cols + b * 64 + j * 4;
                    wQuant[off + 0] = cb[pk & 3] * sc;
                    wQuant[off + 1] = cb[(pk >> 2) & 3] * sc;
                    wQuant[off + 2] = cb[(pk >> 4) & 3] * sc;
                    wQuant[off + 3] = cb[(pk >> 6) & 3] * sc;
                }
            }
            HadamardTransform.ApplySylvesterInPlace(wQuant.AsSpan(r * Cols, Cols), 64);
        }

        double baseEvalMse = MeasureHeldOutMse(w, wQuant, null, Rows, Cols, eval);
        double compEvalMse = MeasureHeldOutMse(w, wQuant, eora8, Rows, Cols, eval);
        double heldOutRed = (1.0 - compEvalMse / baseEvalMse) * 100.0;
        Assert.True(heldOutRed >= 40.0, $"Expected >= 40% HELD-OUT OutMSE reduction at r=8, got {heldOutRed:F2}%");

        // Verify ApplyResidualAdd matches dense ReconstructDeltaWeights
        float[] yDirect = new float[Rows];
        float[] yDense = new float[Rows];
        ReadOnlySpan<float> x0 = eval.GetTokenVector(0);
        eora8.ApplyResidualAdd(x0, yDirect);
        for (int r = 0; r < Rows; r++)
            yDense[r] = TensorPrimitives.Dot(delta8.AsSpan(r * Cols, Cols), x0);
        for (int r = 0; r < Rows; r++)
            Assert.True(MathF.Abs(yDirect[r] - yDense[r]) < 1e-4f);

        // Verify exact byte / BPW accounting
        Assert.Equal(2L * 8 * (Rows + Cols), eora8.StorageBytes);
        Assert.Equal(16.0 * 8 * (Rows + Cols) / ((double)Rows * Cols), eora8.ExtraBitsPerWeight, precision: 10);
    }

    [Fact]
    public void EoRa_LittleBit2_ReducesOutputMseOver40Percent_LargeSubspaceEigenPath()
    {
        const int Rows = 96;
        const int Cols = 256; // exercises matrix-free randomized subspace iteration (> 128)
        float[] w = MakeGaussian(Rows * Cols, seed: 303, std: 0.04f);
        float[] xAll = MakeStructuredActivations(192, Cols, seed: 404);
        var cal = new CalibrationDataset(128, Cols, xAll[..(128 * Cols)]);
        var eval = new CalibrationDataset(64, Cols, xAll[(128 * Cols)..]);

        var lbOpts = new LittleBit2Options
        {
            BitsPerWeight = 0.85,
            UseResidualCompensation = true,
            AdmmIterations = 0,
            UseParallel = false,
        };
        LittleBit2Tensor lb = LittleBit2Quantizer.Quantize(w, Rows, Cols, lbOpts);
        float[] lbDequant = LittleBit2Quantizer.Dequantize(lb);

        EoRaAdapter eora16 = EoRaCalibrator.CalibrateForLittleBit2(w, lb, cal, rank: 16);

        Assert.True(eora16.OutputMseReductionPercent >= 40.0,
            $"Expected >= 40% calibration OutMSE reduction on LittleBit-2, got {eora16.OutputMseReductionPercent:F2}%");

        double baseEvalMse = MeasureHeldOutMse(w, lbDequant, null, Rows, Cols, eval);
        double compEvalMse = MeasureHeldOutMse(w, lbDequant, eora16, Rows, Cols, eval);
        double heldOutRed = (1.0 - compEvalMse / baseEvalMse) * 100.0;
        Assert.True(heldOutRed >= 40.0, $"Expected >= 40% HELD-OUT OutMSE reduction on LittleBit-2, got {heldOutRed:F2}%");

        // Verify descending eigenvalues
        for (int k = 1; k < eora16.TopEigenvalues.Length; k++)
            Assert.True(eora16.TopEigenvalues[k - 1] >= eora16.TopEigenvalues[k] - 1e-9);
    }

    [Fact]
    public void EoRa_RejectsNonFiniteAndInvalidRank()
    {
        float[] w = new float[32 * 64];
        float[] wq = new float[32 * 64];
        float[] x = new float[16 * 64];
        var ds = new CalibrationDataset(16, 64, x);

        Assert.Throws<ArgumentOutOfRangeException>(() => EoRaCalibrator.Calibrate(w, wq, 32, 64, ds, rank: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => EoRaCalibrator.Calibrate(w, wq, 32, 64, ds, rank: 33));

        w[5] = float.NaN;
        Assert.Throws<ArgumentOutOfRangeException>(() => EoRaCalibrator.Calibrate(w, wq, 32, 64, ds, rank: 4));
    }
}
