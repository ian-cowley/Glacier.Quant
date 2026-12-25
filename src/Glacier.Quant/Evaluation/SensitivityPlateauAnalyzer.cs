namespace Glacier.Quant.Evaluation;

using System;

/// <summary>
/// Options controlling plateau-stability scoring in <see cref="SensitivityPlateauAnalyzer"/>.
/// </summary>
public sealed record PlateauAnalysisOptions
{
    /// <summary>Half-width of the local neighborhood window (in grid steps) used to measure stability.</summary>
    public int NeighborhoodRadius { get; init; } = 1;

    /// <summary>Weight placed on normalized local sensitivity (gradient / divergence) relative to raw loss.</summary>
    public double SensitivityWeight { get; init; } = 0.60;

    /// <summary>Weight placed on normalized worst-case neighborhood loss relative to raw loss.</summary>
    public double WorstCaseWeight { get; init; } = 0.40;

    /// <summary>Normalized sensitivity quantile/threshold below which points qualify as stable plateau candidates.</summary>
    public double StableSensitivityThreshold { get; init; } = 0.35;

    internal void Validate()
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(NeighborhoodRadius);
        if (!double.IsFinite(SensitivityWeight) || SensitivityWeight < 0.0)
            throw new ArgumentOutOfRangeException(nameof(SensitivityWeight), SensitivityWeight, "SensitivityWeight must be finite and non-negative.");
        if (!double.IsFinite(WorstCaseWeight) || WorstCaseWeight < 0.0)
            throw new ArgumentOutOfRangeException(nameof(WorstCaseWeight), WorstCaseWeight, "WorstCaseWeight must be finite and non-negative.");
        if (!double.IsFinite(StableSensitivityThreshold) || StableSensitivityThreshold < 0.0 || StableSensitivityThreshold > 1.0)
            throw new ArgumentOutOfRangeException(nameof(StableSensitivityThreshold), StableSensitivityThreshold, "StableSensitivityThreshold must be in [0, 1].");
    }
}

/// <summary>
/// Result of analyzing a 1D hyperparameter loss curve (e.g., AWQ alpha, imatrix scale, or clipping sweep).
/// </summary>
public sealed record CurvePlateauResult
{
    public int RawMinimumIndex { get; init; }
    public double RawMinimumParam { get; init; }
    public double RawMinimumLoss { get; init; }
    public int RecommendedIndex { get; init; }
    public double RecommendedParam { get; init; }
    public double RecommendedLoss { get; init; }
    public bool RejectedBrittleMinimum { get; init; }
    public double[] LocalGradientAbs { get; init; } = [];
    public double[] LocalFtleSensitivity { get; init; } = [];
    public double[] NeighborhoodWorstLoss { get; init; } = [];
    public double[] StabilityAdjustedScore { get; init; } = [];
    public bool[] IsStablePlateau { get; init; } = [];
}

/// <summary>
/// Result of analyzing a 2D hyperparameter loss surface (e.g., GPTQ damping x group size or clipping grid).
/// </summary>
public sealed record SurfacePlateauResult
{
    public int Rows { get; init; }
    public int Cols { get; init; }
    public int RawMinimumRow { get; init; }
    public int RawMinimumCol { get; init; }
    public double RawMinimumLoss { get; init; }
    public int RecommendedRow { get; init; }
    public int RecommendedCol { get; init; }
    public double RecommendedLoss { get; init; }
    public bool RejectedBrittleMinimum { get; init; }
    public double[] GradientMagnitude { get; init; } = [];
    public double[] LocalFtleSensitivity { get; init; } = [];
    public double[] NeighborhoodWorstLoss { get; init; } = [];
    public double[] StabilityAdjustedScore { get; init; } = [];
    public bool[] IsStablePlateau { get; init; } = [];
}

/// <summary>
/// Finite-Time Lyapunov Exponent (FTLE) sensitivity and stability-plateau analyzer inspired by
/// <c>PROJECT POINCARÉ</c>. Separates wide stable hyperparameter basins (KAM-like islands) from
/// brittle overfit spikes and chaotic cliffs using exact Cauchy-Green tensor eigenvalues
/// (<c>sigma = (1 / (2*|T|)) * ln(lambda_max(J^T J))</c>) and neighborhood-robust scoring.
/// </summary>
public static class SensitivityPlateauAnalyzer
{
    private const double MinEigenvalueFloor = 1e-30;

    /// <summary>
    /// Computes the exact 2D Finite-Time Lyapunov Exponent (FTLE) field over a mapped coordinate grid
    /// <c>(mappedX[r, c], mappedY[r, c])</c> using the largest eigenvalue of the symmetric 2x2
    /// right Cauchy-Green deformation tensor <c>C = J^T J</c>.
    /// </summary>
    /// <param name="mappedX">Row-major final X coordinates (<c>rows * cols</c>).</param>
    /// <param name="mappedY">Row-major final Y coordinates (<c>rows * cols</c>).</param>
    /// <param name="rows">Grid row count (axis Y, at least 2).</param>
    /// <param name="cols">Grid column count (axis X, at least 2).</param>
    /// <param name="dx">Positive grid spacing along columns (X).</param>
    /// <param name="dy">Positive grid spacing along rows (Y).</param>
    /// <param name="integrationHorizon">Non-zero integration horizon <c>T</c>.</param>
    public static double[] ComputeFtleField2D(
        ReadOnlySpan<double> mappedX,
        ReadOnlySpan<double> mappedY,
        int rows,
        int cols,
        double dx,
        double dy,
        double integrationHorizon)
    {
        if (rows < 2)
            throw new ArgumentOutOfRangeException(nameof(rows), rows, "Grid must have at least 2 rows.");
        if (cols < 2)
            throw new ArgumentOutOfRangeException(nameof(cols), cols, "Grid must have at least 2 columns.");
        if (!double.IsFinite(dx) || dx <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(dx), dx, "dx must be finite and positive.");
        if (!double.IsFinite(dy) || dy <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(dy), dy, "dy must be finite and positive.");
        if (!double.IsFinite(integrationHorizon) || integrationHorizon == 0.0)
            throw new ArgumentOutOfRangeException(nameof(integrationHorizon), integrationHorizon, "Integration horizon must be finite and non-zero.");

        int total = checked(rows * cols);
        if (mappedX.Length != total)
            throw new ArgumentException($"mappedX length ({mappedX.Length}) must equal rows * cols ({total}).", nameof(mappedX));
        if (mappedY.Length != total)
            throw new ArgumentException($"mappedY length ({mappedY.Length}) must equal rows * cols ({total}).", nameof(mappedY));

        EnsureAllFinite(mappedX, nameof(mappedX));
        EnsureAllFinite(mappedY, nameof(mappedY));

        double[] ftle = new double[total];
        double inv2AbsT = 0.5 / Math.Abs(integrationHorizon);

        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                double dxx;
                double dyx;
                if (c == 0)
                {
                    dxx = (mappedX[r * cols + 1] - mappedX[r * cols]) / dx;
                    dyx = (mappedY[r * cols + 1] - mappedY[r * cols]) / dx;
                }
                else if (c == cols - 1)
                {
                    dxx = (mappedX[r * cols + c] - mappedX[r * cols + c - 1]) / dx;
                    dyx = (mappedY[r * cols + c] - mappedY[r * cols + c - 1]) / dx;
                }
                else
                {
                    dxx = (mappedX[r * cols + c + 1] - mappedX[r * cols + c - 1]) / (2.0 * dx);
                    dyx = (mappedY[r * cols + c + 1] - mappedY[r * cols + c - 1]) / (2.0 * dx);
                }

                double dxy;
                double dyy;
                if (r == 0)
                {
                    dxy = (mappedX[cols + c] - mappedX[c]) / dy;
                    dyy = (mappedY[cols + c] - mappedY[c]) / dy;
                }
                else if (r == rows - 1)
                {
                    dxy = (mappedX[r * cols + c] - mappedX[(r - 1) * cols + c]) / dy;
                    dyy = (mappedY[r * cols + c] - mappedY[(r - 1) * cols + c]) / dy;
                }
                else
                {
                    dxy = (mappedX[(r + 1) * cols + c] - mappedX[(r - 1) * cols + c]) / (2.0 * dy);
                    dyy = (mappedY[(r + 1) * cols + c] - mappedY[(r - 1) * cols + c]) / (2.0 * dy);
                }

                // Right Cauchy-Green tensor C = J^T * J = [[a, b], [b, d]]
                double a = dxx * dxx + dyx * dyx;
                double b = dxx * dxy + dyx * dyy;
                double d = dxy * dxy + dyy * dyy;

                double halfTrace = 0.5 * (a + d);
                double halfDiff = 0.5 * (a - d);
                double lambdaMax = halfTrace + Math.Sqrt(halfDiff * halfDiff + b * b);

                ftle[r * cols + c] = inv2AbsT * Math.Log(Math.Max(lambdaMax, MinEigenvalueFloor));
            }
        }

        return ftle;
    }

    /// <summary>
    /// Analyzes a 1D hyperparameter loss curve (lower loss is better), computes local sensitivity
    /// and neighborhood worst-case loss, and recommends the center of a wide stable plateau rather
    /// than a brittle local spike.
    /// </summary>
    public static CurvePlateauResult AnalyzeCurve1D(
        ReadOnlySpan<double> paramValues,
        ReadOnlySpan<double> lossValues,
        PlateauAnalysisOptions? options = null)
    {
        var opts = options ?? new PlateauAnalysisOptions();
        opts.Validate();

        if (paramValues.Length < 3)
            throw new ArgumentException("At least 3 parameter points are required for sensitivity analysis.", nameof(paramValues));
        if (lossValues.Length != paramValues.Length)
            throw new ArgumentException($"lossValues length ({lossValues.Length}) must match paramValues length ({paramValues.Length}).", nameof(lossValues));

        EnsureAllFinite(paramValues, nameof(paramValues));
        EnsureAllFinite(lossValues, nameof(lossValues));

        int n = paramValues.Length;
        for (int i = 1; i < n; i++)
        {
            if (paramValues[i] <= paramValues[i - 1])
                throw new ArgumentException("paramValues must be strictly increasing.", nameof(paramValues));
        }

        double[] gradAbs = new double[n];
        double[] ftle = new double[n];
        double[] worstLoss = new double[n];
        double[] score = new double[n];
        bool[] stable = new bool[n];

        double minLoss = double.PositiveInfinity;
        double maxLoss = double.NegativeInfinity;
        int rawMinIdx = 0;

        for (int i = 0; i < n; i++)
        {
            double l = lossValues[i];
            if (l < minLoss)
            {
                minLoss = l;
                rawMinIdx = i;
            }
            if (l > maxLoss)
                maxLoss = l;

            double g;
            if (i == 0)
                g = (lossValues[1] - lossValues[0]) / (paramValues[1] - paramValues[0]);
            else if (i == n - 1)
                g = (lossValues[n - 1] - lossValues[n - 2]) / (paramValues[n - 1] - paramValues[n - 2]);
            else
                g = (lossValues[i + 1] - lossValues[i - 1]) / (paramValues[i + 1] - paramValues[i - 1]);

            gradAbs[i] = Math.Abs(g);
        }

        double maxGrad = 0.0;
        for (int i = 0; i < n; i++)
        {
            int lo = Math.Max(0, i - opts.NeighborhoodRadius);
            int hi = Math.Min(n - 1, i + opts.NeighborhoodRadius);
            double wMax = double.NegativeInfinity;
            double gMax = 0.0;
            for (int j = lo; j <= hi; j++)
            {
                if (lossValues[j] > wMax) wMax = lossValues[j];
                if (gradAbs[j] > gMax) gMax = gradAbs[j];
            }
            worstLoss[i] = wMax;
            double span = Math.Max(paramValues[hi] - paramValues[lo], 1e-12);
            double localRange = wMax - lossValues[i];
            double effSens = Math.Max(gMax, localRange / span);
            ftle[i] = Math.Log(1.0 + effSens);
            if (ftle[i] > maxGrad) maxGrad = ftle[i];
        }

        double lossSpan = maxLoss - minLoss;
        double minFtle = double.PositiveInfinity;
        for (int i = 0; i < n; i++)
        {
            if (ftle[i] < minFtle)
                minFtle = ftle[i];
        }
        double ftleSpan = maxGrad - minFtle;

        int recIdx = rawMinIdx;
        double bestScore = double.PositiveInfinity;
        for (int i = 0; i < n; i++)
        {
            double normLoss = lossSpan > 1e-15 ? (lossValues[i] - minLoss) / lossSpan : 0.0;
            double normWorst = lossSpan > 1e-15 ? (worstLoss[i] - minLoss) / lossSpan : 0.0;
            double normSens = ftleSpan > 1e-15 ? (ftle[i] - minFtle) / ftleSpan : 0.0;

            double s = normLoss + opts.WorstCaseWeight * normWorst + opts.SensitivityWeight * normSens;
            score[i] = s;
            stable[i] = normSens <= opts.StableSensitivityThreshold;

            if (s < bestScore)
            {
                bestScore = s;
                recIdx = i;
            }
        }

        return new CurvePlateauResult
        {
            RawMinimumIndex = rawMinIdx,
            RawMinimumParam = paramValues[rawMinIdx],
            RawMinimumLoss = minLoss,
            RecommendedIndex = recIdx,
            RecommendedParam = paramValues[recIdx],
            RecommendedLoss = lossValues[recIdx],
            RejectedBrittleMinimum = recIdx != rawMinIdx,
            LocalGradientAbs = gradAbs,
            LocalFtleSensitivity = ftle,
            NeighborhoodWorstLoss = worstLoss,
            StabilityAdjustedScore = score,
            IsStablePlateau = stable
        };
    }

    /// <summary>
    /// Analyzes a 2D hyperparameter loss surface (row-major <c>rows * cols</c>, lower loss is better)
    /// to reject razor-thin brittle spikes and select the interior of a wide stable plateau.
    /// </summary>
    public static SurfacePlateauResult AnalyzeSurface2D(
        ReadOnlySpan<double> lossGrid,
        int rows,
        int cols,
        double dx = 1.0,
        double dy = 1.0,
        PlateauAnalysisOptions? options = null)
    {
        var opts = options ?? new PlateauAnalysisOptions();
        opts.Validate();

        if (rows < 3)
            throw new ArgumentOutOfRangeException(nameof(rows), rows, "Grid must have at least 3 rows.");
        if (cols < 3)
            throw new ArgumentOutOfRangeException(nameof(cols), cols, "Grid must have at least 3 columns.");
        if (!double.IsFinite(dx) || dx <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(dx), dx, "dx must be finite and positive.");
        if (!double.IsFinite(dy) || dy <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(dy), dy, "dy must be finite and positive.");

        int total = checked(rows * cols);
        if (lossGrid.Length != total)
            throw new ArgumentException($"lossGrid length ({lossGrid.Length}) must equal rows * cols ({total}).", nameof(lossGrid));

        EnsureAllFinite(lossGrid, nameof(lossGrid));

        double[] gradMag = new double[total];
        double[] ftle = new double[total];
        double[] worstLoss = new double[total];
        double[] score = new double[total];
        bool[] stable = new bool[total];

        double minLoss = double.PositiveInfinity;
        double maxLoss = double.NegativeInfinity;
        int rawMinR = 0;
        int rawMinC = 0;

        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                int idx = r * cols + c;
                double l = lossGrid[idx];
                if (l < minLoss)
                {
                    minLoss = l;
                    rawMinR = r;
                    rawMinC = c;
                }
                if (l > maxLoss)
                    maxLoss = l;

                double dfdx;
                if (c == 0)
                    dfdx = (lossGrid[r * cols + 1] - lossGrid[idx]) / dx;
                else if (c == cols - 1)
                    dfdx = (lossGrid[idx] - lossGrid[r * cols + c - 1]) / dx;
                else
                    dfdx = (lossGrid[r * cols + c + 1] - lossGrid[r * cols + c - 1]) / (2.0 * dx);

                double dfdy;
                if (r == 0)
                    dfdy = (lossGrid[cols + c] - lossGrid[idx]) / dy;
                else if (r == rows - 1)
                    dfdy = (lossGrid[idx] - lossGrid[(r - 1) * cols + c]) / dy;
                else
                    dfdy = (lossGrid[(r + 1) * cols + c] - lossGrid[(r - 1) * cols + c]) / (2.0 * dy);

                gradMag[idx] = Math.Sqrt(dfdx * dfdx + dfdy * dfdy);
            }
        }

        double minFtle = double.PositiveInfinity;
        double maxFtle = double.NegativeInfinity;
        int rad = opts.NeighborhoodRadius;
        double stepScale = Math.Sqrt(dx * dx + dy * dy);

        for (int r = 0; r < rows; r++)
        {
            int rLo = Math.Max(0, r - rad);
            int rHi = Math.Min(rows - 1, r + rad);
            for (int c = 0; c < cols; c++)
            {
                int cLo = Math.Max(0, c - rad);
                int cHi = Math.Min(cols - 1, c + rad);
                int idx = r * cols + c;

                double wMax = double.NegativeInfinity;
                double gMax = 0.0;
                for (int nr = rLo; nr <= rHi; nr++)
                {
                    int nBase = nr * cols;
                    for (int nc = cLo; nc <= cHi; nc++)
                    {
                        double nl = lossGrid[nBase + nc];
                        double ng = gradMag[nBase + nc];
                        if (nl > wMax) wMax = nl;
                        if (ng > gMax) gMax = ng;
                    }
                }

                worstLoss[idx] = wMax;
                double localSpread = Math.Max(0.0, wMax - lossGrid[idx]) / Math.Max(stepScale, 1e-12);
                double localSens = Math.Max(gMax, localSpread);
                double f = Math.Log(1.0 + localSens);
                ftle[idx] = f;
                if (f < minFtle) minFtle = f;
                if (f > maxFtle) maxFtle = f;
            }
        }

        double lossSpan = maxLoss - minLoss;
        double ftleSpan = maxFtle - minFtle;

        int recR = rawMinR;
        int recC = rawMinC;
        double bestScore = double.PositiveInfinity;

        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                int idx = r * cols + c;
                double normLoss = lossSpan > 1e-15 ? (lossGrid[idx] - minLoss) / lossSpan : 0.0;
                double normWorst = lossSpan > 1e-15 ? (worstLoss[idx] - minLoss) / lossSpan : 0.0;
                double normSens = ftleSpan > 1e-15 ? (ftle[idx] - minFtle) / ftleSpan : 0.0;

                double s = normLoss + opts.WorstCaseWeight * normWorst + opts.SensitivityWeight * normSens;
                score[idx] = s;
                stable[idx] = normSens <= opts.StableSensitivityThreshold;

                if (s < bestScore)
                {
                    bestScore = s;
                    recR = r;
                    recC = c;
                }
            }
        }

        return new SurfacePlateauResult
        {
            Rows = rows,
            Cols = cols,
            RawMinimumRow = rawMinR,
            RawMinimumCol = rawMinC,
            RawMinimumLoss = minLoss,
            RecommendedRow = recR,
            RecommendedCol = recC,
            RecommendedLoss = lossGrid[recR * cols + recC],
            RejectedBrittleMinimum = recR != rawMinR || recC != rawMinC,
            GradientMagnitude = gradMag,
            LocalFtleSensitivity = ftle,
            NeighborhoodWorstLoss = worstLoss,
            StabilityAdjustedScore = score,
            IsStablePlateau = stable
        };
    }

    private static void EnsureAllFinite(ReadOnlySpan<double> values, string paramName)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!double.IsFinite(values[i]))
                throw new ArgumentException($"Input contains non-finite value ({values[i]}) at index {i}.", paramName);
        }
    }
}
