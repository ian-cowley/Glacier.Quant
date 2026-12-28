namespace Glacier.Quant.Calibration;

using System;
using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.Quant.Kernels;

/// <summary>
/// Closed-form FP16 low-rank compensation adapter produced by <see cref="EoRaCalibrator"/>
/// (EoRA-Eig, arXiv:2410.21271): approximates <c>W - W_hat</c> via orthogonal projection
/// onto the top-<see cref="Rank"/> eigenvectors of empirical input activation covariance
/// <c>C = (1 / T) * X^T * X</c>, requiring zero backpropagation.
/// </summary>
public sealed class EoRaAdapter
{
    public int Rows { get; }
    public int Cols { get; }
    public int Rank { get; }

    /// <summary>Row-major FP16 left factor <c>B = (W - W_hat) * Q_r</c> with shape <c>[Rows, Rank]</c>.</summary>
    public Half[] FactorB { get; }

    /// <summary>Row-major FP16 right factor <c>A = Q_r^T</c> with shape <c>[Rank, Cols]</c>.</summary>
    public Half[] FactorA { get; }

    /// <summary>Top-<see cref="Rank"/> eigenvalues of <c>(1 / T) * X^T * X</c> in descending order.</summary>
    public double[] TopEigenvalues { get; }

    /// <summary>Baseline output MSE <c>mean(||(W - W_hat) x||^2)</c> on the calibration dataset.</summary>
    public double BaselineOutputMse { get; }

    /// <summary>Compensated output MSE <c>mean(||(W - (W_hat + B A)) x||^2)</c> on the calibration dataset.</summary>
    public double CompensatedOutputMse { get; }

    /// <summary>Percentage output MSE reduction achieved by adding <c>B * A</c> on calibration tokens.</summary>
    public double OutputMseReductionPercent => BaselineOutputMse > 1e-18
        ? Math.Max(0.0, (1.0 - (CompensatedOutputMse / BaselineOutputMse)) * 100.0)
        : 0.0;

    /// <summary>Exact runtime storage overhead in bytes for FP16 <c>B</c> and <c>A</c>.</summary>
    public long StorageBytes => 2L * Rank * ((long)Rows + Cols);

    /// <summary>Exact runtime storage overhead in bits per original weight (<c>16 * r * (M + K) / (M * K)</c>).</summary>
    public double ExtraBitsPerWeight => 16.0 * Rank * ((double)Rows + Cols) / ((double)Rows * Cols);

    public EoRaAdapter(
        int rows,
        int cols,
        int rank,
        Half[] factorB,
        Half[] factorA,
        double[] topEigenvalues,
        double baselineOutputMse,
        double compensatedOutputMse)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rank);
        ArgumentNullException.ThrowIfNull(factorB);
        ArgumentNullException.ThrowIfNull(factorA);
        ArgumentNullException.ThrowIfNull(topEigenvalues);

        if (rank > Math.Min(rows, cols))
            throw new ArgumentOutOfRangeException(nameof(rank), rank, "Rank cannot exceed min(rows, cols).");
        if (factorB.Length != checked(rows * rank))
            throw new ArgumentException($"FactorB length ({factorB.Length}) must equal rows * rank ({rows * rank}).", nameof(factorB));
        if (factorA.Length != checked(rank * cols))
            throw new ArgumentException($"FactorA length ({factorA.Length}) must equal rank * cols ({rank * cols}).", nameof(factorA));
        if (topEigenvalues.Length != rank)
            throw new ArgumentException($"TopEigenvalues length ({topEigenvalues.Length}) must equal rank ({rank}).", nameof(topEigenvalues));

        Rows = rows;
        Cols = cols;
        Rank = rank;
        FactorB = factorB;
        FactorA = factorA;
        TopEigenvalues = topEigenvalues;
        BaselineOutputMse = baselineOutputMse;
        CompensatedOutputMse = compensatedOutputMse;
    }

    /// <summary>
    /// Computes <c>y += B * (A * x)</c> in <c>O(r * (M + K))</c> time without materializing the dense residual matrix.
    /// </summary>
    public void ApplyResidualAdd(ReadOnlySpan<float> x, Span<float> y)
    {
        if (x.Length < Cols)
            throw new ArgumentException($"Input vector length ({x.Length}) is smaller than Cols ({Cols}).", nameof(x));
        if (y.Length < Rows)
            throw new ArgumentException($"Output vector length ({y.Length}) is smaller than Rows ({Rows}).", nameof(y));

        float[]? rentedLatent = Rank > 256 ? ArrayPool<float>.Shared.Rent(Rank) : null;
        float[]? rentedRow = Cols > 512 ? ArrayPool<float>.Shared.Rent(Cols) : null;
        try
        {
            Span<float> z = rentedLatent is not null ? rentedLatent.AsSpan(0, Rank) : stackalloc float[Rank];
            Span<float> aRow = rentedRow is not null ? rentedRow.AsSpan(0, Cols) : stackalloc float[Cols];
            ReadOnlySpan<float> xSlice = x.Slice(0, Cols);

            for (int k = 0; k < Rank; k++)
            {
                int aOff = k * Cols;
                for (int c = 0; c < Cols; c++)
                    aRow[c] = (float)FactorA[aOff + c];
                z[k] = TensorPrimitives.Dot(aRow, xSlice);
            }

            for (int r = 0; r < Rows; r++)
            {
                int bOff = r * Rank;
                float acc = 0.0f;
                for (int k = 0; k < Rank; k++)
                    acc += (float)FactorB[bOff + k] * z[k];
                y[r] += acc;
            }
        }
        finally
        {
            if (rentedLatent is not null) ArrayPool<float>.Shared.Return(rentedLatent);
            if (rentedRow is not null) ArrayPool<float>.Shared.Return(rentedRow);
        }
    }

    /// <summary>
    /// Materializes the dense low-rank compensation matrix <c>deltaW = B * A</c> (row-major <c>[Rows, Cols]</c>).
    /// </summary>
    public void ReconstructDeltaWeights(Span<float> deltaWOut)
    {
        int total = checked(Rows * Cols);
        if (deltaWOut.Length < total)
            throw new ArgumentException($"Destination span length ({deltaWOut.Length}) is smaller than required ({total}).", nameof(deltaWOut));

        float[] aFloat = ArrayPool<float>.Shared.Rent(checked(Rank * Cols));
        try
        {
            for (int i = 0; i < Rank * Cols; i++)
                aFloat[i] = (float)FactorA[i];

            Span<float> dst = deltaWOut.Slice(0, total);
            dst.Clear();

            for (int r = 0; r < Rows; r++)
            {
                int bOff = r * Rank;
                Span<float> outRow = dst.Slice(r * Cols, Cols);
                for (int k = 0; k < Rank; k++)
                {
                    float bVal = (float)FactorB[bOff + k];
                    if (bVal == 0.0f) continue;
                    TensorPrimitives.MultiplyAdd(aFloat.AsSpan(k * Cols, Cols), bVal, outRow, outRow);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(aFloat);
        }
    }
}

/// <summary>
/// Training-free closed-form EoRA-Eig calibrator (arXiv:2410.21271):
/// computes top-<c>r</c> eigenvectors <c>Q_r</c> of the empirical activation covariance
/// <c>C = (1 / T) * X^T * X + lambda * I</c> and projects the quantization error
/// <c>DeltaW = W - W_hat</c> orthogonally onto <c>span(Q_r)</c>:
/// <c>B = FP16(DeltaW * Q_r)</c>, <c>A = FP16(Q_r^T)</c>.
/// Pure orthogonal eigenspace projection avoids small-eigenvalue inversion overfitting on
/// heavy-tailed activations (e.g., SwiGLU <c>ffn_down</c> outlier layers) and works directly
/// on top of <see cref="Htq2Htq3SimdKernels"/> (2.25 bpw) and <see cref="LittleBit2Quantizer"/> (&lt;1 bpw).
/// </summary>
public static class EoRaCalibrator
{
    private const int ExactJacobiDimThreshold = 128;
    private const int MaxJacobiSweeps = 32;

    /// <summary>
    /// Computes closed-form EoRA-Eig low-rank FP16 compensation factors for <c>originalWeights - quantizedWeights</c>.
    /// </summary>
    public static EoRaAdapter Calibrate(
        ReadOnlySpan<float> originalWeights,
        ReadOnlySpan<float> quantizedWeights,
        int rows,
        int cols,
        CalibrationDataset dataset,
        int rank,
        float damping = 1e-5f,
        bool useParallel = true,
        int seed = 42)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rank);
        ArgumentNullException.ThrowIfNull(dataset);

        int maxRank = Math.Min(rows, cols);
        if (rank > maxRank)
            throw new ArgumentOutOfRangeException(nameof(rank), rank, $"Rank ({rank}) must be <= min(rows, cols) ({maxRank}).");
        if (dataset.HiddenDim != cols)
            throw new ArgumentException($"Dataset hidden dim ({dataset.HiddenDim}) does not match cols ({cols}).", nameof(dataset));
        if (!float.IsFinite(damping) || damping < 0.0f)
            throw new ArgumentOutOfRangeException(nameof(damping), damping, "Damping must be finite and non-negative.");

        int totalWeights = checked(rows * cols);
        if (originalWeights.Length != totalWeights)
            throw new ArgumentException($"Original weights length ({originalWeights.Length}) must equal rows * cols ({totalWeights}).", nameof(originalWeights));
        if (quantizedWeights.Length != totalWeights)
            throw new ArgumentException($"Quantized weights length ({quantizedWeights.Length}) must equal rows * cols ({totalWeights}).", nameof(quantizedWeights));

        EnsureAllFinite(originalWeights, nameof(originalWeights));
        EnsureAllFinite(quantizedWeights, nameof(quantizedWeights));
        EnsureAllFinite(dataset.Activations.AsSpan(0, checked(dataset.NumTokens * cols)), nameof(dataset));

        // 1. Compute top-r eigenvectors Q_r [cols x rank] (column-major) of C = (1/T) X^T X + lambda * I
        ComputeTopCovarianceEigenvectors(
            dataset, rank, damping, seed,
            out double[] qColMajor, out double[] topEigenvalues);

        // 2. Project quantization residual DeltaW = W - W_hat onto Q_r:
        //    B[rows, rank] = DeltaW * Q_r,  A[rank, cols] = Q_r^T (both rounded to FP16)
        Half[] factorB = new Half[checked(rows * rank)];
        Half[] factorA = new Half[checked(rank * cols)];

        for (int k = 0; k < rank; k++)
        {
            int qCol = k * cols;
            int aRow = k * cols;
            for (int c = 0; c < cols; c++)
                factorA[aRow + c] = (Half)qColMajor[qCol + c];
        }

        // Compute B = (W - W_hat) * Q_r in FP64 then round to FP16
        float[] origCopy = originalWeights.ToArray();
        float[] quantCopy = quantizedWeights.ToArray();

        void ComputeRowRange(int r)
        {
            int wOff = r * cols;
            int bOff = r * rank;
            for (int k = 0; k < rank; k++)
            {
                int qCol = k * cols;
                double acc = 0.0;
                for (int c = 0; c < cols; c++)
                {
                    double dw = (double)origCopy[wOff + c] - (double)quantCopy[wOff + c];
                    acc += dw * qColMajor[qCol + c];
                }
                factorB[bOff + k] = (Half)acc;
            }
        }

        if (useParallel && rows >= 32)
            Parallel.For(0, rows, ComputeRowRange);
        else
            for (int r = 0; r < rows; r++) ComputeRowRange(r);

        // 3. Measure exact baseline and compensated output MSE on calibration activations
        EvaluateCalibrationOutputMse(
            origCopy, quantCopy, factorB, factorA, rows, cols, rank, dataset,
            out double baselineMse, out double compensatedMse);

        return new EoRaAdapter(
            rows, cols, rank, factorB, factorA, topEigenvalues, baselineMse, compensatedMse);
    }

    /// <summary>
    /// Calibrates an <see cref="EoRaAdapter"/> directly on top of a <see cref="LittleBit2Tensor"/> (&lt;1 bpw).
    /// </summary>
    public static EoRaAdapter CalibrateForLittleBit2(
        ReadOnlySpan<float> originalWeights,
        LittleBit2Tensor quantizedTensor,
        CalibrationDataset dataset,
        int rank,
        float damping = 1e-5f,
        bool useParallel = true,
        int seed = 42)
    {
        ArgumentNullException.ThrowIfNull(quantizedTensor);
        float[] dequant = LittleBit2Quantizer.Dequantize(quantizedTensor);
        return Calibrate(
            originalWeights, dequant, quantizedTensor.Rows, quantizedTensor.Cols,
            dataset, rank, damping, useParallel, seed);
    }

    /// <summary>
    /// Calibrates an <see cref="EoRaAdapter"/> directly on top of a Glacier HTQ2 (2.25 bpw, WHT-64) packed matrix.
    /// Dequantizes <paramref name="q2Soa"/> + <paramref name="scales"/> back through inverse WHT-64 before computing
    /// <c>DeltaW = W - W_hat</c>.
    /// </summary>
    public static EoRaAdapter CalibrateForHtq2(
        ReadOnlySpan<float> originalWeights,
        ReadOnlySpan<byte> q2Soa,
        ReadOnlySpan<Half> scales,
        int rows,
        int cols,
        CalibrationDataset dataset,
        int rank,
        float damping = 1e-5f,
        bool useParallel = true,
        int seed = 42)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        if ((cols & 63) != 0)
            throw new ArgumentException($"Cols ({cols}) must be a multiple of 64 for HTQ2.", nameof(cols));

        int expectedQ2 = Htq2Htq3SimdKernels.GetHtq2Q2Bytes(rows, cols);
        int expectedSc = Htq2Htq3SimdKernels.GetScaleCount(rows, cols);
        if (q2Soa.Length < expectedQ2)
            throw new ArgumentException($"q2Soa length ({q2Soa.Length}) is smaller than required ({expectedQ2}).", nameof(q2Soa));
        if (scales.Length < expectedSc)
            throw new ArgumentException($"scales length ({scales.Length}) is smaller than required ({expectedSc}).", nameof(scales));

        float[] dequant = new float[checked(rows * cols)];
        ReadOnlySpan<float> cb = Htq2Htq3SimdKernels.Htq2Codebook;
        int blocksPerRow = cols >> 6;

        for (int r = 0; r < rows; r++)
        {
            int scBase = r * blocksPerRow;
            int rowOff = r * cols;
            for (int b = 0; b < blocksPerRow; b++)
            {
                float sc = (float)scales[scBase + b];
                int qBase = (scBase + b) * 16;
                int dstBase = rowOff + (b << 6);
                for (int j = 0; j < 16; j++)
                {
                    byte pk = q2Soa[qBase + j];
                    int off = dstBase + (j << 2);
                    dequant[off + 0] = cb[pk & 3] * sc;
                    dequant[off + 1] = cb[(pk >> 2) & 3] * sc;
                    dequant[off + 2] = cb[(pk >> 4) & 3] * sc;
                    dequant[off + 3] = cb[(pk >> 6) & 3] * sc;
                }
            }
            // Inverse orthonormal Sylvester WHT-64 (H_64 is self-inverse!)
            HadamardTransform.ApplySylvesterInPlace(dequant.AsSpan(rowOff, cols), Htq2Htq3SimdKernels.BlockSize);
        }

        return Calibrate(originalWeights, dequant, rows, cols, dataset, rank, damping, useParallel, seed);
    }

    /// <summary>
    /// Computes the top-<paramref name="rank"/> eigenvectors (column-major <c>[cols, rank]</c>) and
    /// eigenvalues of <c>C = (1 / T) * X^T * X + lambda * I</c>.
    /// Uses exact symmetric cyclic Jacobi for <c>cols &lt;= 128</c> and block power-iteration subspace
    /// projection + exact Jacobi Rayleigh-Ritz for <c>cols &gt; 128</c>.
    /// </summary>
    internal static void ComputeTopCovarianceEigenvectors(
        CalibrationDataset dataset,
        int rank,
        float damping,
        int seed,
        out double[] qColMajor,
        out double[] topEigenvalues)
    {
        int nTokens = dataset.NumTokens;
        int cols = dataset.HiddenDim;
        double invT = 1.0 / nTokens;

        // Compute diagonal mean for scale-invariant damping lambda = damping * mean(diag(C))
        double diagSum = 0.0;
        for (int t = 0; t < nTokens; t++)
        {
            ReadOnlySpan<float> x = dataset.GetTokenVector(t);
            for (int c = 0; c < cols; c++)
            {
                double v = x[c];
                diagSum += v * v;
            }
        }
        double diagMean = (diagSum * invT) / cols;
        double lambda = damping * Math.Max(diagMean, 1e-12);

        if (cols <= ExactJacobiDimThreshold)
        {
            // Build full symmetric K x K covariance C = (1/T) X^T X + lambda * I and solve via exact cyclic Jacobi
            double[] cov = new double[checked(cols * cols)];
            double[] xBuf = new double[cols];
            for (int t = 0; t < nTokens; t++)
            {
                ReadOnlySpan<float> x = dataset.GetTokenVector(t);
                for (int c = 0; c < cols; c++) xBuf[c] = x[c];
                for (int r = 0; r < cols; r++)
                {
                    double xr = xBuf[r] * invT;
                    if (xr == 0.0) continue;
                    int rOff = r * cols;
                    for (int c = r; c < cols; c++)
                        cov[rOff + c] += xr * xBuf[c];
                }
            }
            for (int r = 0; r < cols; r++)
            {
                cov[r * cols + r] += lambda;
                for (int c = r + 1; c < cols; c++)
                    cov[c * cols + r] = cov[r * cols + c];
            }

            SymmetricJacobiEigen(cov, cols, out double[] vals, out double[] vecsColMajor);
            ExtractTopK(vals, vecsColMajor, cols, cols, rank, out topEigenvalues, out qColMajor);
            return;
        }

        // Large K > 128: Matrix-free randomized block subspace iteration directly on X (O(T * K * l) per iter!)
        // C * Z = (1/T) * X^T * (X * Z) + lambda * Z — never materializes K x K!
        int oversample = Math.Min(cols - rank, Math.Max(16, rank));
        int l = Math.Min(cols, rank + oversample);

        double[] zCol = new double[checked(cols * l)];
        FillDeterministicGaussian(zCol, seed);
        LittleBit2Svd.OrthonormalizeColumns(zCol, cols, l);

        double[] xz = new double[checked(nTokens * l)];
        double[] czCol = new double[checked(cols * l)];

        const int PowerIterations = 4;
        for (int iter = 0; iter < PowerIterations; iter++)
        {
            ApplyCovarianceToBasis(dataset, zCol, cols, l, invT, lambda, xz, czCol);
            Buffer.BlockCopy(czCol, 0, zCol, 0, zCol.Length * sizeof(double));
            LittleBit2Svd.OrthonormalizeColumns(zCol, cols, l);
        }

        // Rayleigh-Ritz projection: T_sym = Z^T * (C * Z)  [l x l]
        ApplyCovarianceToBasis(dataset, zCol, cols, l, invT, lambda, xz, czCol);
        double[] tSym = new double[checked(l * l)];
        for (int i = 0; i < l; i++)
        {
            int zI = i * cols;
            for (int j = i; j < l; j++)
            {
                int czJ = j * cols;
                double dot = 0.0;
                for (int c = 0; c < cols; c++)
                    dot += zCol[zI + c] * czCol[czJ + c];
                tSym[i * l + j] = dot;
                tSym[j * l + i] = dot;
            }
        }

        SymmetricJacobiEigen(tSym, l, out double[] smallVals, out double[] smallVecsCol);

        // Sort top-rank indices descending
        int[] order = new int[l];
        for (int i = 0; i < l; i++) order[i] = i;
        Array.Sort(order, (a, b) => smallVals[b].CompareTo(smallVals[a]));

        topEigenvalues = new double[rank];
        qColMajor = new double[checked(cols * rank)];
        for (int k = 0; k < rank; k++)
        {
            int srcIdx = order[k];
            topEigenvalues[k] = Math.Max(0.0, smallVals[srcIdx]);
            int dstCol = k * cols;
            int wCol = srcIdx * l;
            for (int j = 0; j < l; j++)
            {
                double wjk = smallVecsCol[wCol + j];
                if (wjk == 0.0) continue;
                int zColOff = j * cols;
                for (int c = 0; c < cols; c++)
                    qColMajor[dstCol + c] += zCol[zColOff + c] * wjk;
            }
        }

        // Final MGS polish guarantees Q_r^T Q_r = I_r to machine precision
        LittleBit2Svd.OrthonormalizeColumns(qColMajor, cols, rank);
    }

    private static void ApplyCovarianceToBasis(
        CalibrationDataset dataset,
        double[] zColMajor,
        int cols,
        int l,
        double invT,
        double lambda,
        double[] xzBuf,
        double[] outColMajor)
    {
        int nTokens = dataset.NumTokens;
        Array.Clear(outColMajor, 0, cols * l);

        // xz[t, j] = dot(X[t, :], Z[:, j])
        for (int t = 0; t < nTokens; t++)
        {
            ReadOnlySpan<float> x = dataset.GetTokenVector(t);
            int xzOff = t * l;
            for (int j = 0; j < l; j++)
            {
                int zCol = j * cols;
                double acc = 0.0;
                for (int c = 0; c < cols; c++)
                    acc += x[c] * zColMajor[zCol + c];
                xzBuf[xzOff + j] = acc * invT;
            }
        }

        // out[:, j] = X^T * xz[:, j] + lambda * Z[:, j]
        for (int j = 0; j < l; j++)
        {
            int outCol = j * cols;
            int zCol = j * cols;
            for (int t = 0; t < nTokens; t++)
            {
                double coeff = xzBuf[t * l + j];
                if (coeff == 0.0) continue;
                ReadOnlySpan<float> x = dataset.GetTokenVector(t);
                for (int c = 0; c < cols; c++)
                    outColMajor[outCol + c] += coeff * x[c];
            }
            if (lambda > 0.0)
            {
                for (int c = 0; c < cols; c++)
                    outColMajor[outCol + c] += lambda * zColMajor[zCol + c];
            }
        }
    }

    /// <summary>
    /// Exact cyclic Jacobi eigensolver for an <paramref name="n"/> x <paramref name="n"/> real symmetric matrix.
    /// Returns eigenvalues and column-major orthonormal eigenvectors.
    /// </summary>
    internal static void SymmetricJacobiEigen(
        double[] symRowMajor,
        int n,
        out double[] eigenvalues,
        out double[] eigenvectorsColMajor)
    {
        double[] a = (double[])symRowMajor.Clone();
        double[] v = new double[checked(n * n)]; // column-major: v[col * n + row]
        for (int i = 0; i < n; i++)
            v[i * n + i] = 1.0;

        for (int sweep = 0; sweep < MaxJacobiSweeps; sweep++)
        {
            double offNormSq = 0.0;
            for (int p = 0; p < n; p++)
            {
                int pRow = p * n;
                for (int q = p + 1; q < n; q++)
                {
                    double apq = a[pRow + q];
                    offNormSq += apq * apq;
                }
            }
            if (offNormSq <= 1e-28)
                break;

            double threshold = sweep < 3 ? 0.2 * Math.Sqrt(offNormSq) / (n * n) : 0.0;

            for (int p = 0; p < n - 1; p++)
            {
                for (int q = p + 1; q < n; q++)
                {
                    double apq = a[p * n + q];
                    if (Math.Abs(apq) <= threshold || Math.Abs(apq) <= 1e-16)
                        continue;

                    double app = a[p * n + p];
                    double aqq = a[q * n + q];
                    double tau = (aqq - app) / (2.0 * apq);
                    double t = tau >= 0.0
                        ? 1.0 / (tau + Math.Sqrt(1.0 + tau * tau))
                        : -1.0 / (-tau + Math.Sqrt(1.0 + tau * tau));
                    double c = 1.0 / Math.Sqrt(1.0 + t * t);
                    double s = t * c;

                    a[p * n + p] = app - t * apq;
                    a[q * n + q] = aqq + t * apq;
                    a[p * n + q] = 0.0;
                    a[q * n + p] = 0.0;

                    for (int k = 0; k < n; k++)
                    {
                        if (k == p || k == q) continue;
                        double akp = a[k * n + p];
                        double akq = a[k * n + q];
                        double newP = c * akp - s * akq;
                        double newQ = s * akp + c * akq;
                        a[k * n + p] = newP;
                        a[p * n + k] = newP;
                        a[k * n + q] = newQ;
                        a[q * n + k] = newQ;
                    }

                    int vpOff = p * n;
                    int vqOff = q * n;
                    for (int k = 0; k < n; k++)
                    {
                        double vp = v[vpOff + k];
                        double vq = v[vqOff + k];
                        v[vpOff + k] = c * vp - s * vq;
                        v[vqOff + k] = s * vp + c * vq;
                    }
                }
            }
        }

        eigenvalues = new double[n];
        for (int i = 0; i < n; i++)
            eigenvalues[i] = a[i * n + i];
        eigenvectorsColMajor = v;
    }

    private static void ExtractTopK(
        double[] allVals,
        double[] allVecsColMajor,
        int dim,
        int nVecs,
        int rank,
        out double[] topVals,
        out double[] topVecsColMajor)
    {
        int[] order = new int[nVecs];
        for (int i = 0; i < nVecs; i++) order[i] = i;
        Array.Sort(order, (a, b) => allVals[b].CompareTo(allVals[a]));

        topVals = new double[rank];
        topVecsColMajor = new double[checked(dim * rank)];
        for (int k = 0; k < rank; k++)
        {
            int src = order[k];
            topVals[k] = Math.Max(0.0, allVals[src]);
            Buffer.BlockCopy(allVecsColMajor, src * dim * sizeof(double), topVecsColMajor, k * dim * sizeof(double), dim * sizeof(double));
        }
    }

    private static void EvaluateCalibrationOutputMse(
        float[] origW,
        float[] quantW,
        Half[] factorB,
        Half[] factorA,
        int rows,
        int cols,
        int rank,
        CalibrationDataset dataset,
        out double baselineMse,
        out double compensatedMse)
    {
        int nTokens = dataset.NumTokens;
        double[] z = new double[rank];
        double baseErrSq = 0.0;
        double compErrSq = 0.0;

        for (int t = 0; t < nTokens; t++)
        {
            ReadOnlySpan<float> x = dataset.GetTokenVector(t);
            for (int k = 0; k < rank; k++)
            {
                int aOff = k * cols;
                double acc = 0.0;
                for (int c = 0; c < cols; c++)
                    acc += (double)factorA[aOff + c] * x[c];
                z[k] = acc;
            }

            for (int r = 0; r < rows; r++)
            {
                int wOff = r * cols;
                double yDiff = 0.0;
                for (int c = 0; c < cols; c++)
                    yDiff += ((double)origW[wOff + c] - (double)quantW[wOff + c]) * x[c];

                int bOff = r * rank;
                double yCorr = 0.0;
                for (int k = 0; k < rank; k++)
                    yCorr += (double)factorB[bOff + k] * z[k];

                baseErrSq += yDiff * yDiff;
                double rem = yDiff - yCorr;
                compErrSq += rem * rem;
            }
        }

        double denom = (double)nTokens * rows;
        baselineMse = baseErrSq / denom;
        compensatedMse = compErrSq / denom;
    }

    private static void FillDeterministicGaussian(double[] dst, int seed)
    {
        ulong state = unchecked((ulong)(uint)seed) + 0x9E3779B97F4A7C15UL;
        int i = 0;
        while (i < dst.Length)
        {
            double u1 = Math.Max(1e-12, NextUnit(ref state));
            double u2 = NextUnit(ref state);
            double r = Math.Sqrt(-2.0 * Math.Log(u1));
            double theta = 2.0 * Math.PI * u2;
            dst[i++] = r * Math.Cos(theta);
            if (i < dst.Length)
                dst[i++] = r * Math.Sin(theta);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double NextUnit(ref ulong state)
    {
        state = unchecked(state + 0x9E3779B97F4A7C15UL);
        ulong z = state;
        z = unchecked((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL);
        z = unchecked((z ^ (z >> 27)) * 0x94D049BB133111EBUL);
        z ^= z >> 31;
        return (z >> 11) * (1.0 / (1UL << 53));
    }

    private static void EnsureAllFinite(ReadOnlySpan<float> data, string paramName)
    {
        for (int i = 0; i < data.Length; i++)
        {
            if (!float.IsFinite(data[i]))
                throw new ArgumentOutOfRangeException(paramName, $"Non-finite value detected at index {i}.");
        }
    }
}
