namespace Glacier.Quant.Kernels;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

/// <summary>
/// SpinQuant learned orthogonal rotation slot (<c>arXiv:2405.16406</c>).
/// </summary>
public enum SpinQuantRotationSlot
{
    /// <summary>Residual stream rotation <c>R1</c> (fused offline into embeddings, attention Q/K/V/O, and MLP projections).</summary>
    R1Residual = 1,

    /// <summary>Per-head value/output rotation <c>R2</c> (fused offline into <c>W_V</c> and <c>W_O</c>).</summary>
    R2HeadValueOut = 2,

    /// <summary>MLP down-projection input rotation <c>R4</c> (online rotated with <c>W_down</c> fused offline).</summary>
    R4MlpDown = 4,
}

/// <summary>
/// Block-diagonal orthogonal rotation matrix parameterized via the FP64 Cayley map
/// <c>R = (I - A)^{-1} (I + A) in SO(b)</c> for SpinQuant (<c>R1 / R2 / R4</c>) outlier suppression.
/// Provides SIMD-accelerated right/left multiplication, offline layer-pair fusion, and Cayley retraction optimization.
/// </summary>
public sealed class SpinQuantRotationMatrix
{
    /// <summary>Maximum supported block size for a single dense orthogonal block.</summary>
    public const int MaxBlockSize = 512;

    private readonly float[] _blocks;
    private readonly float[] _blocksT;

    /// <summary>Total hidden dimension covered by this block-diagonal rotation.</summary>
    public int Dimension { get; }

    /// <summary>Dimension of each dense orthogonal diagonal block.</summary>
    public int BlockSize { get; }

    /// <summary>Number of diagonal blocks (<c>Dimension / BlockSize</c>).</summary>
    public int BlockCount { get; }

    /// <summary>Target SpinQuant rotation slot (<c>R1</c>, <c>R2</c>, or <c>R4</c>).</summary>
    public SpinQuantRotationSlot Slot { get; }

    private SpinQuantRotationMatrix(int dimension, int blockSize, SpinQuantRotationSlot slot, float[] blocks, float[] blocksT)
    {
        Dimension = dimension;
        BlockSize = blockSize;
        BlockCount = dimension / blockSize;
        Slot = slot;
        _blocks = blocks;
        _blocksT = blocksT;
    }

    /// <summary>Number of upper-triangular skew-symmetric parameters per diagonal block.</summary>
    public static int ParametersPerBlock(int blockSize)
    {
        ValidateBlockSize(blockSize);
        return checked(blockSize * (blockSize - 1) / 2);
    }

    /// <summary>Returns a read-only view of the row-major packed block matrices (<c>[BlockCount, BlockSize, BlockSize]</c>).</summary>
    public ReadOnlySpan<float> Blocks => _blocks;

    /// <summary>Creates a block-diagonal identity rotation matrix.</summary>
    public static SpinQuantRotationMatrix CreateIdentity(int dimension, int blockSize, SpinQuantRotationSlot slot = SpinQuantRotationSlot.R1Residual)
    {
        ValidateDimensions(dimension, blockSize);
        ValidateSlot(slot);

        int blockCount = dimension / blockSize;
        int stride = checked(blockSize * blockSize);
        var blocks = new float[checked(blockCount * stride)];
        var blocksT = new float[blocks.Length];
        for (int b = 0; b < blockCount; b++)
        {
            int baseOff = b * stride;
            for (int i = 0; i < blockSize; i++)
            {
                blocks[baseOff + i * blockSize + i] = 1.0f;
                blocksT[baseOff + i * blockSize + i] = 1.0f;
            }
        }
        return new SpinQuantRotationMatrix(dimension, blockSize, slot, blocks, blocksT);
    }

    /// <summary>
    /// Constructs an exact block-diagonal <c>SO(b)</c> rotation matrix from strictly upper-triangular
    /// skew-symmetric parameters via the FP64 Cayley transform <c>(I - A) R = (I + A)</c>.
    /// </summary>
    public static SpinQuantRotationMatrix FromSkewSymmetric(
        int dimension,
        int blockSize,
        ReadOnlySpan<double> upperTriangularParams,
        SpinQuantRotationSlot slot = SpinQuantRotationSlot.R1Residual)
    {
        ValidateDimensions(dimension, blockSize);
        ValidateSlot(slot);

        int blockCount = dimension / blockSize;
        int paramsPerBlock = ParametersPerBlock(blockSize);
        int expectedParams = checked(blockCount * paramsPerBlock);
        if (upperTriangularParams.Length != expectedParams)
            throw new ArgumentException($"Expected {expectedParams} skew-symmetric parameters, got {upperTriangularParams.Length}.", nameof(upperTriangularParams));

        for (int i = 0; i < upperTriangularParams.Length; i++)
        {
            if (!double.IsFinite(upperTriangularParams[i]))
                throw new ArgumentException($"Skew-symmetric parameter at index {i} is not finite.", nameof(upperTriangularParams));
        }

        int matLen = checked(blockSize * blockSize);
        var blocks = new float[checked(blockCount * matLen)];
        var blocksT = new float[blocks.Length];

        double[] lhs = ArrayPool<double>.Shared.Rent(matLen);
        double[] rhs = ArrayPool<double>.Shared.Rent(matLen);
        try
        {
            for (int b = 0; b < blockCount; b++)
            {
                CayleyFromUpperTriangular(
                    upperTriangularParams.Slice(b * paramsPerBlock, paramsPerBlock),
                    blockSize,
                    lhs.AsSpan(0, matLen),
                    rhs.AsSpan(0, matLen));
                StoreBlockPair(rhs.AsSpan(0, matLen), blockSize, blocks.AsSpan(b * matLen, matLen), blocksT.AsSpan(b * matLen, matLen));
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(lhs);
            ArrayPool<double>.Shared.Return(rhs);
        }

        return new SpinQuantRotationMatrix(dimension, blockSize, slot, blocks, blocksT);
    }

    /// <summary>
    /// Creates a deterministic random orthogonal block-diagonal rotation via SplitMix64 skew-symmetric
    /// parameters mapped through the FP64 Cayley transform.
    /// </summary>
    public static SpinQuantRotationMatrix FromRandomCayley(
        int dimension,
        int blockSize,
        ulong seed,
        SpinQuantRotationSlot slot = SpinQuantRotationSlot.R1Residual,
        double scale = 1.0)
    {
        ValidateDimensions(dimension, blockSize);
        ValidateSlot(slot);
        if (!double.IsFinite(scale) || scale < 0.0)
            throw new ArgumentOutOfRangeException(nameof(scale), scale, "Scale must be finite and non-negative.");

        int blockCount = dimension / blockSize;
        int paramsPerBlock = ParametersPerBlock(blockSize);
        var skew = new double[checked(blockCount * paramsPerBlock)];
        ulong state = seed;
        double normFactor = blockSize > 1 ? scale / Math.Sqrt(blockSize) : 0.0;

        for (int i = 0; i < skew.Length; i++)
        {
            state += 0x9E3779B97F4A7C15UL;
            ulong z = state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            z ^= z >> 31;
            // Uniform in [-1, 1) scaled by 1/sqrt(blockSize) for well-conditioned Haar-like spread.
            double u = ((z >> 11) * (1.0 / (1UL << 53))) * 2.0 - 1.0;
            skew[i] = u * normFactor;
        }

        return FromSkewSymmetric(dimension, blockSize, skew, slot);
    }

    /// <summary>
    /// Computes the exact FP64 Cayley map <c>R = (I - A)^{-1} (I + A)</c> for a skew-symmetric matrix <paramref name="skew"/>.
    /// </summary>
    public static void CayleyMap(ReadOnlySpan<double> skew, int dim, Span<double> result)
    {
        ValidateBlockSize(dim);
        int matLen = checked(dim * dim);
        if (skew.Length < matLen)
            throw new ArgumentException($"Skew matrix must contain at least {matLen} elements.", nameof(skew));
        if (result.Length < matLen)
            throw new ArgumentException($"Result matrix must contain at least {matLen} elements.", nameof(result));
        if (skew.Slice(0, matLen).Overlaps(result.Slice(0, matLen)))
            throw new ArgumentException("Result matrix must not overlap skew matrix.", nameof(result));

        double[] lhs = ArrayPool<double>.Shared.Rent(matLen);
        try
        {
            for (int r = 0; r < dim; r++)
            {
                for (int c = 0; c < dim; c++)
                {
                    double a = 0.5 * skew[r * dim + c] - 0.5 * skew[c * dim + r]; // enforce exact skew-symmetry without overflow
                    if (!double.IsFinite(a))
                        throw new ArgumentException("Skew matrix contains non-finite entries.", nameof(skew));
                    double id = r == c ? 1.0 : 0.0;
                    lhs[r * dim + c] = id - a;
                    result[r * dim + c] = id + a;
                }
            }
            SolveLinearSystemInPlace(lhs.AsSpan(0, matLen), result.Slice(0, matLen), dim);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(lhs);
        }
    }

    /// <summary>
    /// Performs one Stiefel/SO(d) Cayley retraction step:
    /// <c>W = G R^T - R G^T</c> (skew-symmetric),
    /// <c>R_next = (I + (lr/2) W)^{-1} (I - (lr/2) W) R</c>.
    /// </summary>
    public static void CayleyStep(
        ReadOnlySpan<double> rCurrent,
        ReadOnlySpan<double> euclideanGrad,
        int dim,
        double learningRate,
        Span<double> rNext)
    {
        ValidateBlockSize(dim);
        if (!double.IsFinite(learningRate) || learningRate < 0.0)
            throw new ArgumentOutOfRangeException(nameof(learningRate), learningRate, "Learning rate must be finite and non-negative.");

        int matLen = checked(dim * dim);
        if (rCurrent.Length < matLen)
            throw new ArgumentException($"rCurrent must contain at least {matLen} elements.", nameof(rCurrent));
        if (euclideanGrad.Length < matLen)
            throw new ArgumentException($"euclideanGrad must contain at least {matLen} elements.", nameof(euclideanGrad));
        if (rNext.Length < matLen)
            throw new ArgumentException($"rNext must contain at least {matLen} elements.", nameof(rNext));
        if (rCurrent.Overlaps(rNext))
            throw new ArgumentException("rNext must not overlap rCurrent.", nameof(rNext));

        double[] lhs = ArrayPool<double>.Shared.Rent(matLen);
        double[] q = ArrayPool<double>.Shared.Rent(matLen);
        try
        {
            double halfLr = 0.5 * learningRate;
            for (int i = 0; i < dim; i++)
            {
                lhs[i * dim + i] = 1.0;
                q[i * dim + i] = 1.0;
                for (int j = i + 1; j < dim; j++)
                {
                    // W_ij = (G R^T - R G^T)_ij = sum_k (G_ik R_jk - R_ik G_jk)
                    double wij = 0.0;
                    for (int k = 0; k < dim; k++)
                    {
                        wij += euclideanGrad[i * dim + k] * rCurrent[j * dim + k]
                             - rCurrent[i * dim + k] * euclideanGrad[j * dim + k];
                    }
                    if (!double.IsFinite(wij))
                        throw new ArgumentException("Riemannian gradient contains non-finite entries.", nameof(euclideanGrad));

                    double step = halfLr * wij;
                    lhs[i * dim + j] = step;
                    lhs[j * dim + i] = -step;
                    q[i * dim + j] = -step;
                    q[j * dim + i] = step;
                }
            }

            SolveLinearSystemInPlace(lhs.AsSpan(0, matLen), q.AsSpan(0, matLen), dim);

            // R_next = Q * R_current
            for (int i = 0; i < dim; i++)
            {
                for (int j = 0; j < dim; j++)
                {
                    double sum = 0.0;
                    for (int k = 0; k < dim; k++)
                    {
                        sum += q[i * dim + k] * rCurrent[k * dim + j];
                    }
                    rNext[i * dim + j] = sum;
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(lhs);
            ArrayPool<double>.Shared.Return(q);
        }
    }

    /// <summary>
    /// Optimizes a single <c>blockSize x blockSize</c> orthogonal SpinQuant rotation on <paramref name="calibrationRows"/>
    /// (<c>[numRows, blockSize]</c>) via Cayley retraction on <c>SO(blockSize)</c> minimizing symmetric <paramref name="bits"/>-bit
    /// quantization MSE plus a normalized kurtosis penalty. Always returns the best-loss iterate (guaranteed <c>&lt;= initialLoss</c>).
    /// </summary>
    public static SpinQuantRotationMatrix OptimizeBlockRotation(
        ReadOnlySpan<float> calibrationRows,
        int numRows,
        int blockSize,
        int bits = 4,
        int iterations = 25,
        double learningRate = 0.25,
        double kurtosisWeight = 0.05,
        ulong initSeed = 0x51A0_0001UL,
        SpinQuantRotationSlot slot = SpinQuantRotationSlot.R1Residual)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numRows);
        if (blockSize < 2 || blockSize > MaxBlockSize)
            throw new ArgumentOutOfRangeException(nameof(blockSize), blockSize, $"Block size must be in [2, {MaxBlockSize}].");
        if (bits < 2 || bits > 8)
            throw new ArgumentOutOfRangeException(nameof(bits), bits, "Bit width must be in [2, 8].");
        ArgumentOutOfRangeException.ThrowIfNegative(iterations);
        if (!double.IsFinite(learningRate) || learningRate <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(learningRate), learningRate, "Learning rate must be finite and positive.");
        if (!double.IsFinite(kurtosisWeight) || kurtosisWeight < 0.0)
            throw new ArgumentOutOfRangeException(nameof(kurtosisWeight), kurtosisWeight, "Kurtosis weight must be finite and non-negative.");
        ValidateSlot(slot);

        int totalElems = checked(numRows * blockSize);
        if (calibrationRows.Length < totalElems)
            throw new ArgumentException($"Calibration buffer must hold at least {totalElems} elements.", nameof(calibrationRows));

        for (int i = 0; i < totalElems; i++)
        {
            if (!float.IsFinite(calibrationRows[i]))
                throw new ArgumentException($"Calibration value at index {i} is not finite.", nameof(calibrationRows));
        }

        int matLen = checked(blockSize * blockSize);
        int qMax = (1 << (bits - 1)) - 1;

        var rCur = new double[matLen];
        var rNext = new double[matLen];
        var rBest = new double[matLen];
        var grad = new double[matLen];
        var yRow = new double[blockSize];
        var dY = new double[blockSize];

        if (initSeed == 0)
        {
            for (int i = 0; i < blockSize; i++) rCur[i * blockSize + i] = 1.0;
        }
        else
        {
            var init = FromRandomCayley(blockSize, blockSize, initSeed, slot);
            for (int i = 0; i < matLen; i++) rCur[i] = init._blocks[i];
        }

        double bestLoss = EvaluateLossAndGradient(calibrationRows, numRows, blockSize, qMax, kurtosisWeight, rCur, yRow, dY, grad);
        Array.Copy(rCur, rBest, matLen);
        double curLr = learningRate;

        for (int iter = 0; iter < iterations; iter++)
        {
            // Cap Frobenius norm of Euclidean gradient to prevent unstable Cayley steps on extreme activations.
            double gNormSq = 0.0;
            for (int i = 0; i < matLen; i++) gNormSq += grad[i] * grad[i];
            double gNorm = Math.Sqrt(gNormSq);
            if (!double.IsFinite(gNorm) || gNorm <= 1e-18)
                break;

            if (gNorm > 4.0)
            {
                double inv = 4.0 / gNorm;
                for (int i = 0; i < matLen; i++) grad[i] *= inv;
            }

            CayleyStep(rCur, grad, blockSize, curLr, rNext);
            double nextLoss = EvaluateLossAndGradient(calibrationRows, numRows, blockSize, qMax, kurtosisWeight, rNext, yRow, dY, grad);
            if (double.IsFinite(nextLoss) && nextLoss < bestLoss)
            {
                bestLoss = nextLoss;
                Array.Copy(rNext, rBest, matLen);
                Array.Copy(rNext, rCur, matLen);
                curLr = Math.Min(curLr * 1.1, learningRate * 2.0);
            }
            else
            {
                // Backtrack from best known iterate with halved step size.
                Array.Copy(rBest, rCur, matLen);
                curLr *= 0.5;
                if (curLr < 1e-6)
                    break;
                EvaluateLossAndGradient(calibrationRows, numRows, blockSize, qMax, kurtosisWeight, rCur, yRow, dY, grad);
            }
        }

        var blocks = new float[matLen];
        var blocksT = new float[matLen];
        StoreBlockPair(rBest, blockSize, blocks, blocksT);
        return new SpinQuantRotationMatrix(blockSize, blockSize, slot, blocks, blocksT);
    }

    /// <summary>
    /// Computes the maximum Frobenius orthogonality error <c>max_b ||R_b^T R_b - I||_F</c> in double precision.
    /// </summary>
    public double ComputeOrthogonalityError()
    {
        int b = BlockSize;
        int stride = b * b;
        double maxErr = 0.0;
        for (int blk = 0; blk < BlockCount; blk++)
        {
            int off = blk * stride;
            double sumSq = 0.0;
            for (int i = 0; i < b; i++)
            {
                for (int j = 0; j < b; j++)
                {
                    double dot = 0.0;
                    for (int k = 0; k < b; k++)
                    {
                        dot += (double)_blocks[off + k * b + i] * _blocks[off + k * b + j];
                    }
                    double diff = dot - (i == j ? 1.0 : 0.0);
                    sumSq += diff * diff;
                }
            }
            double err = Math.Sqrt(sumSq);
            if (err > maxErr) maxErr = err;
        }
        return maxErr;
    }

    /// <summary>Applies <c>output = input * R</c> across <paramref name="rows"/> row vectors of length <see cref="Dimension"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ApplyRight(ReadOnlySpan<float> input, Span<float> output, int rows)
        => ApplyRightCore(input, output, rows, _blocksT);

    /// <summary>Scalar reference for <see cref="ApplyRight"/> (used for SIMD-vs-scalar parity tests).</summary>
    internal void ApplyRightScalar(ReadOnlySpan<float> input, Span<float> output, int rows)
        => ApplyRightScalarCore(input, output, rows, _blocksT);

    /// <summary>Applies the exact inverse <c>output = input * R^T</c> across <paramref name="rows"/> row vectors.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ApplyRightTranspose(ReadOnlySpan<float> input, Span<float> output, int rows)
        => ApplyRightCore(input, output, rows, _blocks);

    /// <summary>Scalar reference for <see cref="ApplyRightTranspose"/> (used for SIMD-vs-scalar parity tests).</summary>
    internal void ApplyRightTransposeScalar(ReadOnlySpan<float> input, Span<float> output, int rows)
        => ApplyRightScalarCore(input, output, rows, _blocks);

    /// <summary>Applies <c>output = R * input</c> to a matrix of shape <c>[Dimension, cols]</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ApplyLeft(ReadOnlySpan<float> input, Span<float> output, int cols)
        => ApplyLeftCore(input, output, cols, _blocks);

    /// <summary>Applies <c>output = R^T * input</c> to a matrix of shape <c>[Dimension, cols]</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ApplyLeftTranspose(ReadOnlySpan<float> input, Span<float> output, int cols)
        => ApplyLeftCore(input, output, cols, _blocksT);

    /// <summary>
    /// Fuses an adjacent weight pair offline:
    /// <c>wInFused = wIn * R</c> (<c>[outRowsIn, Dimension]</c>) and
    /// <c>wOutFused = R^T * wOut</c> (<c>[Dimension, outColsOut]</c>).
    /// Preserves <c>wInFused * wOutFused == wIn * wOut</c> (for <c>R2</c>: <c>(W_O R2)(R2^T W_V) == W_O W_V</c>).
    /// </summary>
    public void FuseLayerPair(
        ReadOnlySpan<float> wIn,
        Span<float> wInFused,
        ReadOnlySpan<float> wOut,
        Span<float> wOutFused,
        int outRowsIn,
        int outColsOut)
    {
        if (outRowsIn > 0 && outColsOut > 0)
        {
            int inLen = checked(outRowsIn * Dimension);
            int outLen = checked(Dimension * outColsOut);
            if (wInFused.Length >= inLen && wOut.Length >= outLen && wInFused.Slice(0, inLen).Overlaps(wOut.Slice(0, outLen)))
                throw new ArgumentException("wInFused must not overlap wOut.", nameof(wInFused));
        }
        ApplyRight(wIn, wInFused, outRowsIn);
        ApplyLeftTranspose(wOut, wOutFused, outColsOut);
    }

    private void ApplyRightCore(ReadOnlySpan<float> input, Span<float> output, int rows, float[] matT)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        int len = checked(rows * Dimension);
        if (input.Length < len) throw new ArgumentException($"Input must contain at least {len} elements.", nameof(input));
        if (output.Length < len) throw new ArgumentException($"Output must contain at least {len} elements.", nameof(output));
        if (input.Overlaps(output)) throw new ArgumentException("Input and output spans must not overlap.", nameof(output));
        if (rows == 0) return;

        int b = BlockSize;
        int stride = b * b;
        int dim = Dimension;

        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * dim;
            for (int blk = 0; blk < BlockCount; blk++)
            {
                int colOff = rowOff + blk * b;
                ReadOnlySpan<float> xBlk = input.Slice(colOff, b);
                int mBase = blk * stride;
                for (int j = 0; j < b; j++)
                {
                    // Row j of matT is column j of mat, giving contiguous SIMD dot product.
                    output[colOff + j] = DotSimd(xBlk, matT.AsSpan(mBase + j * b, b));
                }
            }
        }
    }

    private void ApplyRightScalarCore(ReadOnlySpan<float> input, Span<float> output, int rows, float[] matT)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        int len = checked(rows * Dimension);
        if (input.Length < len) throw new ArgumentException($"Input must contain at least {len} elements.", nameof(input));
        if (output.Length < len) throw new ArgumentException($"Output must contain at least {len} elements.", nameof(output));
        if (input.Overlaps(output)) throw new ArgumentException("Input and output spans must not overlap.", nameof(output));
        if (rows == 0) return;

        int b = BlockSize;
        int stride = b * b;
        int dim = Dimension;

        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * dim;
            for (int blk = 0; blk < BlockCount; blk++)
            {
                int colOff = rowOff + blk * b;
                int mBase = blk * stride;
                for (int j = 0; j < b; j++)
                {
                    double acc = 0.0;
                    int tOff = mBase + j * b;
                    for (int k = 0; k < b; k++)
                    {
                        acc += (double)input[colOff + k] * matT[tOff + k];
                    }
                    output[colOff + j] = (float)acc;
                }
            }
        }
    }

    private void ApplyLeftCore(ReadOnlySpan<float> input, Span<float> output, int cols, float[] mat)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(cols);
        int len = checked(Dimension * cols);
        if (input.Length < len) throw new ArgumentException($"Input must contain at least {len} elements.", nameof(input));
        if (output.Length < len) throw new ArgumentException($"Output must contain at least {len} elements.", nameof(output));
        if (input.Overlaps(output)) throw new ArgumentException("Input and output spans must not overlap.", nameof(output));
        if (cols == 0) return;

        int b = BlockSize;
        int stride = b * b;
        output.Slice(0, len).Clear();

        for (int blk = 0; blk < BlockCount; blk++)
        {
            int rowBase = blk * b;
            int mBase = blk * stride;
            for (int i = 0; i < b; i++)
            {
                Span<float> dstRow = output.Slice((rowBase + i) * cols, cols);
                int mRow = mBase + i * b;
                for (int k = 0; k < b; k++)
                {
                    float w = mat[mRow + k];
                    if (w == 0f) continue;
                    AxpySimd(input.Slice((rowBase + k) * cols, cols), w, dstRow);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotSimd(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int i = 0;
        int n = a.Length;
        double total = 0.0;
        ref float rA = ref MemoryMarshal.GetReference(a);
        ref float rB = ref MemoryMarshal.GetReference(b);

        if (Vector512.IsHardwareAccelerated && n >= Vector512<float>.Count)
        {
            Vector512<double> accLo = Vector512<double>.Zero;
            Vector512<double> accHi = Vector512<double>.Zero;
            int limit = n - Vector512<float>.Count;
            for (; i <= limit; i += Vector512<float>.Count)
            {
                var (aLo, aHi) = Vector512.Widen(Vector512.LoadUnsafe(ref rA, (nuint)i));
                var (bLo, bHi) = Vector512.Widen(Vector512.LoadUnsafe(ref rB, (nuint)i));
                accLo += aLo * bLo;
                accHi += aHi * bHi;
            }
            total += Vector512.Sum(accLo + accHi);
        }
        else if (Vector256.IsHardwareAccelerated && n >= Vector256<float>.Count)
        {
            Vector256<double> accLo = Vector256<double>.Zero;
            Vector256<double> accHi = Vector256<double>.Zero;
            int limit = n - Vector256<float>.Count;
            for (; i <= limit; i += Vector256<float>.Count)
            {
                var (aLo, aHi) = Vector256.Widen(Vector256.LoadUnsafe(ref rA, (nuint)i));
                var (bLo, bHi) = Vector256.Widen(Vector256.LoadUnsafe(ref rB, (nuint)i));
                accLo += aLo * bLo;
                accHi += aHi * bHi;
            }
            total += Vector256.Sum(accLo + accHi);
        }
        else if (Vector128.IsHardwareAccelerated && n >= Vector128<float>.Count)
        {
            Vector128<double> accLo = Vector128<double>.Zero;
            Vector128<double> accHi = Vector128<double>.Zero;
            int limit = n - Vector128<float>.Count;
            for (; i <= limit; i += Vector128<float>.Count)
            {
                var (aLo, aHi) = Vector128.Widen(Vector128.LoadUnsafe(ref rA, (nuint)i));
                var (bLo, bHi) = Vector128.Widen(Vector128.LoadUnsafe(ref rB, (nuint)i));
                accLo += aLo * bLo;
                accHi += aHi * bHi;
            }
            total += Vector128.Sum(accLo + accHi);
        }

        for (; i < n; i++)
        {
            total += (double)a[i] * b[i];
        }
        return (float)total;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AxpySimd(ReadOnlySpan<float> x, float scale, Span<float> dst)
    {
        int i = 0;
        int n = x.Length;
        ref float rX = ref MemoryMarshal.GetReference(x);
        ref float rD = ref MemoryMarshal.GetReference(dst);

        if (Vector512.IsHardwareAccelerated && n >= Vector512<float>.Count)
        {
            var vs = Vector512.Create(scale);
            int limit = n - Vector512<float>.Count;
            for (; i <= limit; i += Vector512<float>.Count)
            {
                (Vector512.LoadUnsafe(ref rD, (nuint)i) + Vector512.LoadUnsafe(ref rX, (nuint)i) * vs).StoreUnsafe(ref rD, (nuint)i);
            }
        }
        else if (Vector256.IsHardwareAccelerated && n >= Vector256<float>.Count)
        {
            var vs = Vector256.Create(scale);
            int limit = n - Vector256<float>.Count;
            for (; i <= limit; i += Vector256<float>.Count)
            {
                (Vector256.LoadUnsafe(ref rD, (nuint)i) + Vector256.LoadUnsafe(ref rX, (nuint)i) * vs).StoreUnsafe(ref rD, (nuint)i);
            }
        }
        else if (Vector128.IsHardwareAccelerated && n >= Vector128<float>.Count)
        {
            var vs = Vector128.Create(scale);
            int limit = n - Vector128<float>.Count;
            for (; i <= limit; i += Vector128<float>.Count)
            {
                (Vector128.LoadUnsafe(ref rD, (nuint)i) + Vector128.LoadUnsafe(ref rX, (nuint)i) * vs).StoreUnsafe(ref rD, (nuint)i);
            }
        }

        for (; i < n; i++)
        {
            dst[i] += x[i] * scale;
        }
    }

    private static double EvaluateLossAndGradient(
        ReadOnlySpan<float> x,
        int numRows,
        int blockSize,
        int qMax,
        double kurtosisWeight,
        ReadOnlySpan<double> rMat,
        Span<double> yRow,
        Span<double> dY,
        Span<double> grad)
    {
        grad.Clear();
        double totalMse = 0.0;
        double totalKurt = 0.0;
        double invCount = 1.0 / ((double)numRows * blockSize);

        // Compute global RMS energy scale to make the kurtosis penalty scale-invariant.
        double energySq = 0.0;
        int totalElems = numRows * blockSize;
        for (int i = 0; i < totalElems; i++) energySq += (double)x[i] * x[i];
        double rmsSq = energySq * invCount;
        if (rmsSq <= 1e-24)
        {
            return 0.0;
        }
        double invRms4 = 1.0 / (rmsSq * rmsSq);
        double invRms2 = 1.0 / rmsSq;

        for (int row = 0; row < numRows; row++)
        {
            ReadOnlySpan<float> xr = x.Slice(row * blockSize, blockSize);
            double amax = 0.0;
            int maxIdx = 0;
            for (int j = 0; j < blockSize; j++)
            {
                double sum = 0.0;
                for (int k = 0; k < blockSize; k++)
                {
                    sum += (double)xr[k] * rMat[k * blockSize + j];
                }
                yRow[j] = sum;
                double a = Math.Abs(sum);
                if (a > amax)
                {
                    amax = a;
                    maxIdx = j;
                }
            }

            if (amax <= 0.0) continue;
            double scale = amax / qMax;
            double invScale = 1.0 / scale;
            double dMseDs = 0.0;
            for (int j = 0; j < blockSize; j++)
            {
                double y = yRow[j];
                double q = Math.Clamp(Math.Round(y * invScale, MidpointRounding.ToEven), -qMax, qMax);
                double diff = (q * scale) - y;
                totalMse += diff * diff;
                dMseDs += 2.0 * diff * q;

                double y2 = y * y;
                totalKurt += y2 * y2;
                // Normalized kurtosis gradient d/dy (lambda * y^4 / rms^4) + mild MSE residual term
                dY[j] = invCount * (kurtosisWeight * 4.0 * y2 * y * invRms4 - 2.0 * diff * invRms2 * 0.25);
            }

            double signMax = yRow[maxIdx] >= 0.0 ? 1.0 : -1.0;
            dY[maxIdx] += invCount * (dMseDs * invRms2) * (signMax / qMax);

            // Accumulate G += x_row^T * dY
            for (int k = 0; k < blockSize; k++)
            {
                double xk = xr[k];
                int gOff = k * blockSize;
                for (int j = 0; j < blockSize; j++)
                {
                    grad[gOff + j] += xk * dY[j];
                }
            }
        }

        return (totalMse * invCount) * invRms2 + kurtosisWeight * (totalKurt * invCount) * invRms4;
    }

    private static void CayleyFromUpperTriangular(ReadOnlySpan<double> upper, int dim, Span<double> lhs, Span<double> rhs)
    {
        int p = 0;
        for (int r = 0; r < dim; r++)
        {
            lhs[r * dim + r] = 1.0;
            rhs[r * dim + r] = 1.0;
            for (int c = r + 1; c < dim; c++)
            {
                double a = upper[p++];
                lhs[r * dim + c] = -a;
                lhs[c * dim + r] = a;
                rhs[r * dim + c] = a;
                rhs[c * dim + r] = -a;
            }
        }
        SolveLinearSystemInPlace(lhs, rhs, dim);
    }

    private static void StoreBlockPair(ReadOnlySpan<double> block, int dim, Span<float> dst, Span<float> dstT)
    {
        for (int r = 0; r < dim; r++)
        {
            for (int c = 0; c < dim; c++)
            {
                float v = (float)block[r * dim + c];
                dst[r * dim + c] = v;
                dstT[c * dim + r] = v;
            }
        }
    }

    /// <summary>
    /// Solves <c>A X = B</c> in place (<c>B</c> overwritten with <c>X</c>) using Gauss-Jordan elimination
    /// with partial pivoting in FP64. For <c>A = I - S</c> (skew-symmetric <c>S</c>), <c>det(A) &gt;= 1</c>.
    /// </summary>
    private static void SolveLinearSystemInPlace(Span<double> a, Span<double> b, int n)
    {
        for (int col = 0; col < n; col++)
        {
            int pivot = col;
            double maxAbs = Math.Abs(a[col * n + col]);
            for (int r = col + 1; r < n; r++)
            {
                double cand = Math.Abs(a[r * n + col]);
                if (cand > maxAbs)
                {
                    maxAbs = cand;
                    pivot = r;
                }
            }

            if (maxAbs < 1e-14 || !double.IsFinite(maxAbs))
                throw new InvalidOperationException($"Cayley linear system is singular or ill-conditioned (pivot={maxAbs}).");

            if (pivot != col)
            {
                int rowA = col * n;
                int rowP = pivot * n;
                for (int k = 0; k < n; k++)
                {
                    (a[rowA + k], a[rowP + k]) = (a[rowP + k], a[rowA + k]);
                    (b[rowA + k], b[rowP + k]) = (b[rowP + k], b[rowA + k]);
                }
            }

            int pOff = col * n;
            double invDiag = 1.0 / a[pOff + col];
            for (int k = col; k < n; k++) a[pOff + k] *= invDiag;
            for (int k = 0; k < n; k++) b[pOff + k] *= invDiag;

            for (int r = 0; r < n; r++)
            {
                if (r == col) continue;
                int rOff = r * n;
                double factor = a[rOff + col];
                if (factor == 0.0) continue;
                a[rOff + col] = 0.0;
                for (int k = col + 1; k < n; k++) a[rOff + k] -= factor * a[pOff + k];
                for (int k = 0; k < n; k++) b[rOff + k] -= factor * b[pOff + k];
            }
        }
    }

    private static void ValidateBlockSize(int blockSize)
    {
        if (blockSize <= 0 || blockSize > MaxBlockSize)
            throw new ArgumentOutOfRangeException(nameof(blockSize), blockSize, $"Block size must be in [1, {MaxBlockSize}].");
    }

    private static void ValidateDimensions(int dimension, int blockSize)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimension);
        ValidateBlockSize(blockSize);
        if (dimension % blockSize != 0)
            throw new ArgumentException($"Dimension ({dimension}) must be a multiple of blockSize ({blockSize}).", nameof(dimension));
    }

    private static void ValidateSlot(SpinQuantRotationSlot slot)
    {
        if (!Enum.IsDefined(slot))
            throw new ArgumentOutOfRangeException(nameof(slot), slot, "Unknown SpinQuant rotation slot.");
    }
}
