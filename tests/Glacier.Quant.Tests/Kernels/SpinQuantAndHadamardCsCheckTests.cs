namespace Glacier.Quant.Tests.Kernels;

using System;
using CsCheck;
using Glacier.Quant.Kernels;
using Xunit;

/// <summary>
/// Deterministic CsCheck property-based verification for <see cref="HadamardTransform"/>
/// and <see cref="SpinQuantRotationMatrix"/> (Cayley SO(b) parameterization, offline fusion, and outlier optimization).
/// </summary>
public sealed class SpinQuantAndHadamardCsCheckTests
{
    private static readonly int[] SylvesterBlockLens = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
    private static readonly int[] PaleyOrders = [12, 20, 68];

    [Fact]
    public void CsCheck_HadamardSylvester_SimdScalarBitExact_Involution_And_Parseval()
    {
        var blockGen = Gen.OneOf(SylvesterBlockLens);
        var valGen = Gen.OneOf(Gen.Float[-8f, 8f], Gen.OneOf(-0.0f, +0.0f, 0.5f, -0.5f, 1.0f, -1.0f));

        blockGen.SelectMany(blk =>
            Gen.Int[1, 3].SelectMany(mult =>
                Gen.Select(Gen.Const(blk), valGen.Array[blk * mult])))
            .Sample(t =>
            {
                var (blk, src) = t;
                var simd = (float[])src.Clone();
                var scalar = (float[])src.Clone();

                HadamardTransform.ApplySylvesterInPlace(simd, blk);
                HadamardTransform.ApplySylvesterScalarInPlace(scalar, blk);

                // Bit-exact SIMD == scalar parity.
                for (int i = 0; i < src.Length; i++)
                {
                    if (BitConverter.SingleToInt32Bits(simd[i]) != BitConverter.SingleToInt32Bits(scalar[i]))
                        return false;
                }

                // Parseval energy conservation.
                double normBefore = 0.0, normAfter = 0.0;
                for (int i = 0; i < src.Length; i++)
                {
                    normBefore += (double)src[i] * src[i];
                    normAfter += (double)simd[i] * simd[i];
                }
                double normTol = Math.Max(1e-4, normBefore * 1e-4);
                if (Math.Abs(normBefore - normAfter) > normTol)
                    return false;

                // Self-inverse involution: H(H(x)) == x.
                HadamardTransform.ApplySylvesterInPlace(simd, blk);
                for (int i = 0; i < src.Length; i++)
                {
                    float tol = Math.Max(1e-4f, MathF.Abs(src[i]) * 1e-4f);
                    if (MathF.Abs(simd[i] - src[i]) > tol)
                        return false;
                }
                return true;
            }, iter: 100, seed: "000000000071");
    }

    [Fact]
    public void CsCheck_HadamardPaley_ForwardInverse_And_Parseval()
    {
        var orderGen = Gen.OneOf(PaleyOrders);
        var valGen = Gen.Float[-4f, 4f];

        orderGen.SelectMany(m => Gen.Select(Gen.Const(m), valGen.Array[m * 2]))
            .Sample(t =>
            {
                var (m, src) = t;
                var work = (float[])src.Clone();
                HadamardTransform.ApplyPaleyInPlace(work, m);

                double normIn = 0.0, normOut = 0.0;
                for (int i = 0; i < src.Length; i++)
                {
                    normIn += (double)src[i] * src[i];
                    normOut += (double)work[i] * work[i];
                }
                if (Math.Abs(normIn - normOut) > Math.Max(1e-4, normIn * 1e-4))
                    return false;

                HadamardTransform.ApplyPaleyInverseInPlace(work, m);
                for (int i = 0; i < src.Length; i++)
                {
                    if (MathF.Abs(work[i] - src[i]) > Math.Max(1e-4f, MathF.Abs(src[i]) * 1e-4f))
                        return false;
                }
                return true;
            }, iter: 100, seed: "000000000072");
    }

    [Fact]
    public void CsCheck_HadamardRandomizedRotation_ExactInverse()
    {
        var blkGen = Gen.OneOf(16, 32, 64, 128);
        blkGen.SelectMany(blk =>
            Gen.Select(Gen.Const(blk), Gen.Bool, Gen.ULong, Gen.Float[-5f, 5f].Array[blk * 2]))
            .Sample(t =>
            {
                var (blk, sharedSigns, seed, src) = t;
                var signs = new float[sharedSigns ? blk : src.Length];
                HadamardTransform.GenerateRandomSigns(signs, seed);

                var work = (float[])src.Clone();
                HadamardTransform.ApplyRandomizedRotation(work, signs, blk);
                HadamardTransform.ApplyRandomizedRotationInverse(work, signs, blk);

                for (int i = 0; i < src.Length; i++)
                {
                    if (MathF.Abs(work[i] - src[i]) > Math.Max(1e-4f, MathF.Abs(src[i]) * 1e-4f))
                        return false;
                }
                return true;
            }, iter: 100, seed: "000000000073");
    }

    [Fact]
    public void CsCheck_SpinQuant_CayleyOrthogonality_SimdParity_And_Inverse()
    {
        var blkGen = Gen.OneOf(2, 4, 8, 16, 32);
        blkGen.SelectMany(blk =>
            Gen.Select(
                Gen.Const(blk),
                Gen.Int[1, 3],
                Gen.ULong,
                Gen.Int[1, 5],
                Gen.Float[-8f, 8f].Array[blk * 2]))
            .Sample(t =>
            {
                var (blk, numBlocks, seed, rows, sampleRow) = t;
                int dim = blk * numBlocks;
                var rot = SpinQuantRotationMatrix.FromRandomCayley(dim, blk, seed, SpinQuantRotationSlot.R1Residual, scale: 1.5);
                if (rot.ComputeOrthogonalityError() > 1e-5)
                    return false;

                var input = new float[rows * dim];
                for (int i = 0; i < input.Length; i++) input[i] = sampleRow[i % sampleRow.Length];

                var ySimd = new float[input.Length];
                var yScalar = new float[input.Length];
                var roundTrip = new float[input.Length];

                rot.ApplyRight(input, ySimd, rows);
                rot.ApplyRightScalar(input, yScalar, rows);
                for (int i = 0; i < input.Length; i++)
                {
                    if (MathF.Abs(ySimd[i] - yScalar[i]) > Math.Max(1e-5f, MathF.Abs(yScalar[i]) * 1e-5f))
                        return false;
                }

                rot.ApplyRightTranspose(ySimd, roundTrip, rows);
                for (int i = 0; i < input.Length; i++)
                {
                    if (MathF.Abs(roundTrip[i] - input[i]) > Math.Max(1e-4f, MathF.Abs(input[i]) * 1e-4f))
                        return false;
                }

                // Left inverse: R * (R^T * W) == W.
                var w = (float[])input.Clone();
                var wT = new float[w.Length];
                var wBack = new float[w.Length];
                rot.ApplyLeftTranspose(w, wT, rows);
                rot.ApplyLeft(wT, wBack, rows);
                for (int i = 0; i < w.Length; i++)
                {
                    if (MathF.Abs(wBack[i] - w[i]) > Math.Max(1e-4f, MathF.Abs(w[i]) * 1e-4f))
                        return false;
                }
                return true;
            }, iter: 100, seed: "000000000074");
    }

    [Fact]
    public void SpinQuant_FuseLayerPair_PreservesProductExactly()
    {
        const int dim = 32;
        const int blockSize = 16;
        const int outRowsIn = 7;
        const int outColsOut = 5;
        var rng = new Random(2026);

        var wIn = new float[outRowsIn * dim];
        var wOut = new float[dim * outColsOut];
        for (int i = 0; i < wIn.Length; i++) wIn[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < wOut.Length; i++) wOut[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var wInFused = new float[wIn.Length];
        var wOutFused = new float[wOut.Length];

        var r2 = SpinQuantRotationMatrix.FromRandomCayley(dim, blockSize, 0xCAFE_BABEUL, SpinQuantRotationSlot.R2HeadValueOut);
        r2.FuseLayerPair(wIn, wInFused, wOut, wOutFused, outRowsIn, outColsOut);

        // Verify (W_in * R2) * (R2^T * W_out) == W_in * W_out.
        for (int r = 0; r < outRowsIn; r++)
        {
            for (int c = 0; c < outColsOut; c++)
            {
                double orig = 0.0, fused = 0.0;
                for (int k = 0; k < dim; k++)
                {
                    orig += (double)wIn[r * dim + k] * wOut[k * outColsOut + c];
                    fused += (double)wInFused[r * dim + k] * wOutFused[k * outColsOut + c];
                }
                Assert.True(Math.Abs(orig - fused) < 1e-4, $"Fusion mismatch at ({r},{c}): {orig} vs {fused}");
            }
        }
    }

    [Fact]
    public void SpinQuant_CayleyStep_PreservesManifoldAcross25Steps()
    {
        const int d = 16;
        var rCur = new double[d * d];
        var rNext = new double[d * d];
        var grad = new double[d * d];
        var rng = new Random(77);

        for (int i = 0; i < d; i++) rCur[i * d + i] = 1.0;
        for (int step = 0; step < 25; step++)
        {
            for (int i = 0; i < grad.Length; i++) grad[i] = rng.NextDouble() * 2.0 - 1.0;
            SpinQuantRotationMatrix.CayleyStep(rCur, grad, d, learningRate: 0.15, rNext);
            Array.Copy(rNext, rCur, d * d);

            double sumSq = 0.0;
            for (int i = 0; i < d; i++)
            {
                for (int j = 0; j < d; j++)
                {
                    double dot = 0.0;
                    for (int k = 0; k < d; k++) dot += rCur[k * d + i] * rCur[k * d + j];
                    double diff = dot - (i == j ? 1.0 : 0.0);
                    sumSq += diff * diff;
                }
            }
            Assert.True(Math.Sqrt(sumSq) < 1e-12, $"Manifold drift at step {step}: {Math.Sqrt(sumSq):E3}");
        }
    }

    [Fact]
    public void SpinQuant_OptimizeBlockRotation_ReducesOutlier4BitQuantError()
    {
        const int numRows = 64;
        const int blockSize = 32;
        var rng = new Random(99);
        var calib = new float[numRows * blockSize];

        // Heavy-tailed channel outlier matrix (channels 0 and 1 carry massive spikes).
        for (int r = 0; r < numRows; r++)
        {
            for (int c = 0; c < blockSize; c++)
            {
                double u1 = 1.0 - rng.NextDouble();
                double u2 = 1.0 - rng.NextDouble();
                float g = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2));
                calib[r * blockSize + c] = c is 0 or 1 ? g * 20.0f : g * 0.5f;
            }
        }

        double identityMse = ComputeSym4BitMse(calib, numRows, blockSize);
        var opt = SpinQuantRotationMatrix.OptimizeBlockRotation(
            calib, numRows, blockSize, bits: 4, iterations: 25, learningRate: 0.3, kurtosisWeight: 0.08, initSeed: 0x51A0_0001UL, slot: SpinQuantRotationSlot.R4MlpDown);

        Assert.True(opt.ComputeOrthogonalityError() < 1e-5);
        var rotated = new float[calib.Length];
        opt.ApplyRight(calib, rotated, numRows);
        double rotatedMse = ComputeSym4BitMse(rotated, numRows, blockSize);

        Assert.True(rotatedMse < identityMse, $"Expected SpinQuant rotation to reduce 4-bit MSE: identity={identityMse:F4}, rotated={rotatedMse:F4}");
    }

    [Fact]
    public void SpinQuant_ValidatesArgumentsAndRejectsNonFiniteAndOverlap()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => SpinQuantRotationMatrix.CreateIdentity(0, 8));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpinQuantRotationMatrix.CreateIdentity(8, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpinQuantRotationMatrix.CreateIdentity(513, 513));
        Assert.Throws<ArgumentException>(() => SpinQuantRotationMatrix.CreateIdentity(10, 4));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpinQuantRotationMatrix.CreateIdentity(8, 4, (SpinQuantRotationSlot)99));
        Assert.Throws<ArgumentException>(() => SpinQuantRotationMatrix.FromSkewSymmetric(8, 4, new double[3]));
        Assert.Throws<ArgumentException>(() => SpinQuantRotationMatrix.FromSkewSymmetric(4, 4, [double.NaN, 0, 0, 0, 0, 0]));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpinQuantRotationMatrix.FromRandomCayley(8, 4, 1UL, scale: -1.0));

        var rot = SpinQuantRotationMatrix.CreateIdentity(8, 4);
        var buf = new float[16];
        Assert.Throws<ArgumentException>(() => rot.ApplyRight(buf, buf, 2));
        Assert.Throws<ArgumentException>(() => rot.ApplyRightTranspose(buf, buf, 2));
        Assert.Throws<ArgumentException>(() => rot.ApplyLeft(buf, buf, 2));
        Assert.Throws<ArgumentException>(() => rot.ApplyRight(buf.AsSpan(0, 7), new float[8], 1));

        var badCalib = new float[8];
        badCalib[3] = float.NaN;
        Assert.Throws<ArgumentException>(() => SpinQuantRotationMatrix.OptimizeBlockRotation(badCalib, 2, 4));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpinQuantRotationMatrix.OptimizeBlockRotation(new float[8], 2, 4, bits: 1));

        // CayleyMap direct overlap, non-finite, and extreme-finite skew checks.
        double[] skew4 = new double[16];
        skew4[1] = 0.5; skew4[4] = -0.5;
        skew4[6] = -1.2; skew4[9] = 1.2;
        double[] cayleyOut = new double[16];
        Assert.Throws<ArgumentException>(() => SpinQuantRotationMatrix.CayleyMap(skew4, 4, skew4));
        SpinQuantRotationMatrix.CayleyMap(skew4, 4, cayleyOut);
        double errSq = 0.0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
            {
                double dot = 0.0;
                for (int k = 0; k < 4; k++) dot += cayleyOut[k * 4 + i] * cayleyOut[k * 4 + j];
                double d = dot - (i == j ? 1.0 : 0.0);
                errSq += d * d;
            }
        Assert.True(Math.Sqrt(errSq) < 1e-13);

        double[] extremeSkew = new double[4];
        extremeSkew[1] = 1e308; extremeSkew[2] = -1e308;
        double[] extremeOut = new double[4];
        SpinQuantRotationMatrix.CayleyMap(extremeSkew, 2, extremeOut);
        Assert.All(extremeOut, v => Assert.True(double.IsFinite(v)));

        double[] nanSkew = [0, double.NaN, 0, 0];
        Assert.Throws<ArgumentException>(() => SpinQuantRotationMatrix.CayleyMap(nanSkew, 2, extremeOut));

        // FuseLayerPair cross-overlap rejection.
        var wOverlap = new float[64];
        Assert.Throws<ArgumentException>(() => rot.FuseLayerPair(wOverlap.AsSpan(0, 16), wOverlap.AsSpan(16, 16), wOverlap.AsSpan(16, 16), wOverlap.AsSpan(32, 16), 2, 2));

        // OptimizeBlockRotation edge cases: all-zero, bits=2/8, iterations=0, initSeed=0, kurtosisWeight=0.
        var zeroOpt = SpinQuantRotationMatrix.OptimizeBlockRotation(new float[16], 4, 4, bits: 4, iterations: 5);
        Assert.True(zeroOpt.ComputeOrthogonalityError() < 1e-5);
        var b2 = SpinQuantRotationMatrix.OptimizeBlockRotation(new float[16] { 1, 2, -1, 0, 3, -2, 1, 1, 0, 0, 4, -1, -3, 1, 2, 0 }, 4, 4, bits: 2, iterations: 0, initSeed: 0);
        Assert.True(b2.ComputeOrthogonalityError() < 1e-5);
        var b8 = SpinQuantRotationMatrix.OptimizeBlockRotation(new float[16] { 1, 2, -1, 0, 3, -2, 1, 1, 0, 0, 4, -1, -3, 1, 2, 0 }, 4, 4, bits: 8, iterations: 3, kurtosisWeight: 0.0);
        Assert.True(b8.ComputeOrthogonalityError() < 1e-5);
    }

    private static double ComputeSym4BitMse(ReadOnlySpan<float> data, int rows, int cols)
    {
        double sumSq = 0.0;
        for (int r = 0; r < rows; r++)
        {
            ReadOnlySpan<float> row = data.Slice(r * cols, cols);
            float amax = 0f;
            for (int c = 0; c < cols; c++) amax = MathF.Max(amax, MathF.Abs(row[c]));
            if (amax == 0f) continue;
            float scale = amax / 7f;
            float inv = 7f / amax;
            for (int c = 0; c < cols; c++)
            {
                float q = Math.Clamp(MathF.Round(row[c] * inv, MidpointRounding.ToEven), -7f, 7f) * scale;
                double d = q - row[c];
                sumSq += d * d;
            }
        }
        return sumSq / (rows * cols);
    }
}
