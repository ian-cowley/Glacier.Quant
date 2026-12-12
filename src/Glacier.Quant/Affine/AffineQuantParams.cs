// <copyright file="AffineQuantParams.cs" company="Glacier Software">
// Copyright (c) 2026 Glacier Software. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;

namespace Glacier.Quant.Affine;

/// <summary>
/// Edge integer storage type for affine quantization.
/// </summary>
public enum AffineQuantDataType : byte
{
    Int8 = 0,
    UInt8 = 1
}

/// <summary>
/// Symmetry mode for affine quantization.
/// </summary>
public enum AffineQuantScheme : byte
{
    Asymmetric = 0,
    Symmetric = 1
}

/// <summary>
/// Range calibration method for affine quantization.
/// </summary>
public enum AffineCalibrationMethod : byte
{
    MinMax = 0,
    Percentile = 1
}

/// <summary>
/// Immutable per-tensor or per-channel affine quantization parameters (<c>real = (quant - zeroPoint) * scale</c>).
/// </summary>
public sealed class AffineQuantParams
{
    public AffineQuantDataType DataType { get; }
    public AffineQuantScheme Scheme { get; }
    public bool IsPerChannel { get; }
    public int ChannelAxis { get; }
    public int QuantMin { get; }
    public int QuantMax { get; }
    public float[] Scales { get; }
    public int[] ZeroPoints { get; }

    public int ChannelCount => Scales.Length;
    public float Scale => Scales[0];
    public int ZeroPoint => ZeroPoints[0];

    public AffineQuantParams(
        AffineQuantDataType dataType,
        AffineQuantScheme scheme,
        float scale,
        int zeroPoint)
        : this(dataType, scheme, isPerChannel: false, channelAxis: 0, [scale], [zeroPoint])
    {
    }

    public AffineQuantParams(
        AffineQuantDataType dataType,
        AffineQuantScheme scheme,
        int channelAxis,
        float[] scales,
        int[] zeroPoints)
        : this(dataType, scheme, isPerChannel: true, channelAxis, scales, zeroPoints)
    {
    }

    private AffineQuantParams(
        AffineQuantDataType dataType,
        AffineQuantScheme scheme,
        bool isPerChannel,
        int channelAxis,
        float[] scales,
        int[] zeroPoints)
    {
        ArgumentNullException.ThrowIfNull(scales);
        ArgumentNullException.ThrowIfNull(zeroPoints);
        if (scales.Length == 0)
            throw new ArgumentException("Scales array cannot be empty.", nameof(scales));
        if (scales.Length != zeroPoints.Length)
            throw new ArgumentException("Scales and ZeroPoints must have identical length.", nameof(zeroPoints));
        if (channelAxis < 0)
            throw new ArgumentOutOfRangeException(nameof(channelAxis), "ChannelAxis must be non-negative.");

        (int qmin, int qmax) = GetQuantBounds(dataType, scheme);
        for (int i = 0; i < scales.Length; i++)
        {
            if (!float.IsFinite(scales[i]) || scales[i] <= 0.0f)
                throw new ArgumentOutOfRangeException(nameof(scales), $"Scale at index {i} must be finite and positive (was {scales[i]}).");
            if (zeroPoints[i] < qmin || zeroPoints[i] > qmax)
                throw new ArgumentOutOfRangeException(nameof(zeroPoints), $"ZeroPoint {zeroPoints[i]} at index {i} outside [{qmin}, {qmax}].");
        }

        DataType = dataType;
        Scheme = scheme;
        IsPerChannel = isPerChannel;
        ChannelAxis = channelAxis;
        QuantMin = qmin;
        QuantMax = qmax;
        Scales = [.. scales];
        ZeroPoints = [.. zeroPoints];
    }

    public static (int QuantMin, int QuantMax) GetQuantBounds(AffineQuantDataType dataType, AffineQuantScheme scheme)
    {
        return (dataType, scheme) switch
        {
            (AffineQuantDataType.Int8, AffineQuantScheme.Symmetric) => (-127, 127),
            (AffineQuantDataType.Int8, AffineQuantScheme.Asymmetric) => (-128, 127),
            (AffineQuantDataType.UInt8, _) => (0, 255),
            _ => throw new ArgumentOutOfRangeException(nameof(dataType))
        };
    }

    public static AffineQuantParams FromMinMax(
        float minVal,
        float maxVal,
        AffineQuantDataType dataType = AffineQuantDataType.Int8,
        AffineQuantScheme scheme = AffineQuantScheme.Asymmetric)
    {
        ComputeScaleAndZeroPoint(minVal, maxVal, dataType, scheme, out float scale, out int zp);
        return new AffineQuantParams(dataType, scheme, scale, zp);
    }

    public static AffineQuantParams FromMinMaxPerChannel(
        ReadOnlySpan<float> mins,
        ReadOnlySpan<float> maxs,
        int channelAxis = 0,
        AffineQuantDataType dataType = AffineQuantDataType.Int8,
        AffineQuantScheme scheme = AffineQuantScheme.Symmetric)
    {
        if (mins.Length != maxs.Length)
            throw new ArgumentException("mins and maxs spans must have identical length.");
        if (mins.Length == 0)
            throw new ArgumentException("Channel count must be positive.", nameof(mins));

        float[] scales = new float[mins.Length];
        int[] zeroPoints = new int[mins.Length];
        for (int c = 0; c < mins.Length; c++)
        {
            ComputeScaleAndZeroPoint(mins[c], maxs[c], dataType, scheme, out scales[c], out zeroPoints[c]);
        }
        return new AffineQuantParams(dataType, scheme, channelAxis, scales, zeroPoints);
    }

    internal static void ComputeScaleAndZeroPoint(
        float minVal,
        float maxVal,
        AffineQuantDataType dataType,
        AffineQuantScheme scheme,
        out float scale,
        out int zeroPoint)
    {
        if (!float.IsFinite(minVal)) minVal = 0.0f;
        if (!float.IsFinite(maxVal)) maxVal = 0.0f;
        if (minVal > maxVal) (minVal, maxVal) = (maxVal, minVal);

        (int qmin, int qmax) = GetQuantBounds(dataType, scheme);

        if (scheme == AffineQuantScheme.Symmetric)
        {
            float amax = MathF.Max(MathF.Abs(minVal), MathF.Abs(maxVal));
            scale = amax > 1e-12f ? amax / 127.0f : 1.0f;
            zeroPoint = dataType == AffineQuantDataType.Int8 ? 0 : 128;
            return;
        }

        // Extend range to include 0.0f so zero is exactly representable in asymmetric affine mapping.
        float rmin = MathF.Min(minVal, 0.0f);
        float rmax = MathF.Max(maxVal, 0.0f);
        float range = rmax - rmin;
        if (range <= 1e-12f)
        {
            scale = 1.0f;
            zeroPoint = 0;
            return;
        }

        scale = range / (qmax - qmin);
        double initialZp = qmin - (double)rmin / scale;
        zeroPoint = (int)Math.Clamp(Math.Round(initialZp, MidpointRounding.AwayFromZero), qmin, qmax);
    }
}
