// <copyright file="AffineQuantizer.cs" company="Glacier Software">
// Copyright (c) 2026 Glacier Software. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Glacier.Quant.Affine;

/// <summary>
/// Edge INT8 / UINT8 affine quantizer supporting MinMax and Percentile calibration,
/// per-tensor and per-channel quantization, and SIMD-accelerated Quantize / Dequantize kernels.
/// </summary>
public static unsafe class AffineQuantizer
{
    public static AffineQuantParams CalibratePerTensor(
        ReadOnlySpan<float> data,
        AffineQuantDataType dataType = AffineQuantDataType.Int8,
        AffineQuantScheme scheme = AffineQuantScheme.Asymmetric,
        AffineCalibrationMethod method = AffineCalibrationMethod.MinMax,
        float percentile = 99.9f)
    {
        if (data.IsEmpty)
            return AffineQuantParams.FromMinMax(0.0f, 0.0f, dataType, scheme);

        ComputeRange(data, method, percentile, out float minVal, out float maxVal);
        return AffineQuantParams.FromMinMax(minVal, maxVal, dataType, scheme);
    }

    public static AffineQuantParams CalibratePerChannel(
        ReadOnlySpan<float> data,
        ReadOnlySpan<int> shape,
        int channelAxis = 0,
        AffineQuantDataType dataType = AffineQuantDataType.Int8,
        AffineQuantScheme scheme = AffineQuantScheme.Symmetric,
        AffineCalibrationMethod method = AffineCalibrationMethod.MinMax,
        float percentile = 99.9f)
    {
        ValidateShapeAndAxis(data.Length, shape, channelAxis, out int outerSize, out int channels, out int innerSize);

        float[] mins = new float[channels];
        float[] maxs = new float[channels];

        if (method == AffineCalibrationMethod.MinMax)
        {
            Array.Fill(mins, float.PositiveInfinity);
            Array.Fill(maxs, float.NegativeInfinity);

            for (int o = 0; o < outerSize; o++)
            {
                int outerBase = o * channels * innerSize;
                for (int c = 0; c < channels; c++)
                {
                    ReadOnlySpan<float> slice = data.Slice(outerBase + c * innerSize, innerSize);
                    FindMinMaxSimd(slice, out float smin, out float smax);
                    if (smin < mins[c]) mins[c] = smin;
                    if (smax > maxs[c]) maxs[c] = smax;
                }
            }

            for (int c = 0; c < channels; c++)
            {
                if (!float.IsFinite(mins[c]) || !float.IsFinite(maxs[c]))
                {
                    mins[c] = 0.0f;
                    maxs[c] = 0.0f;
                }
            }
        }
        else
        {
            ValidatePercentile(percentile);
            int channelLen = outerSize * innerSize;
            float[] scratch = ArrayPool<float>.Shared.Rent(channelLen);
            try
            {
                for (int c = 0; c < channels; c++)
                {
                    int writeIdx = 0;
                    for (int o = 0; o < outerSize; o++)
                    {
                        int baseIdx = (o * channels + c) * innerSize;
                        for (int i = 0; i < innerSize; i++)
                        {
                            float v = data[baseIdx + i];
                            if (float.IsFinite(v))
                                scratch[writeIdx++] = v;
                        }
                    }

                    ComputePercentileRange(scratch.AsSpan(0, writeIdx), percentile, out mins[c], out maxs[c]);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(scratch);
            }
        }

        return AffineQuantParams.FromMinMaxPerChannel(mins, maxs, channelAxis, dataType, scheme);
    }

    // =========================================================================
    // Per-Tensor SIMD Quantize / Dequantize
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizePerTensor(ReadOnlySpan<float> src, Span<sbyte> dst, AffineQuantParams qparams)
    {
        ArgumentNullException.ThrowIfNull(qparams);
        if (qparams.DataType != AffineQuantDataType.Int8)
            throw new ArgumentException("QuantParams DataType must be Int8 for sbyte output.", nameof(qparams));
        if (dst.Length < src.Length)
            throw new ArgumentException($"Destination length ({dst.Length}) is smaller than source length ({src.Length}).", nameof(dst));
        if (src.IsEmpty) return;

        float invScale = 1.0f / qparams.Scale;
        int zp = qparams.ZeroPoint;
        int qmin = qparams.QuantMin;
        int qmax = qparams.QuantMax;

        int i = 0;
        fixed (float* pSrc = src)
        fixed (sbyte* pDst = dst)
        {
            if (Avx2.IsSupported && src.Length >= 8)
            {
                var vInvScale = Vector256.Create(invScale);
                var vZp = Vector256.Create(zp);
                var vMin = Vector256.Create(qmin);
                var vMax = Vector256.Create(qmax);
                var vMinF = Vector256.Create((float)(qmin - zp));
                var vMaxF = Vector256.Create((float)(qmax - zp));
                var vPosInf = Vector256.Create(float.PositiveInfinity);

                for (; i <= src.Length - 8; i += 8)
                {
                    var vf = Vector256.Load(pSrc + i);
                    var isFinite = Vector256.BitwiseAnd(
                        Vector256.Equals(vf, vf),
                        Vector256.LessThan(Vector256.Abs(vf), vPosInf));
                    vf = Vector256.ConditionalSelect(isFinite, vf, Vector256<float>.Zero);
                    var vScaled = Avx.RoundToNearestInteger(Vector256.Multiply(vf, vInvScale));
                    vScaled = Vector256.Min(Vector256.Max(vScaled, vMinF), vMaxF);
                    var vInt = Vector256.Add(Avx.ConvertToVector256Int32(vScaled), vZp);
                    vInt = Vector256.Min(Vector256.Max(vInt, vMin), vMax);

                    var packed16 = Sse2.PackSignedSaturate(vInt.GetLower(), vInt.GetUpper());
                    var packed8 = Sse2.PackSignedSaturate(packed16, packed16);
                    long val64 = packed8.AsInt64().GetElement(0);
                    *(long*)(pDst + i) = val64;
                }
            }
            else if (AdvSimd.IsSupported && src.Length >= 8)
            {
                var vInvScale = Vector128.Create(invScale);
                var vZp = Vector128.Create(zp);
                var vMin = Vector128.Create(qmin);
                var vMax = Vector128.Create(qmax);
                var vMinF = Vector128.Create((float)(qmin - zp));
                var vMaxF = Vector128.Create((float)(qmax - zp));
                var vPosInf = Vector128.Create(float.PositiveInfinity);

                for (; i <= src.Length - 8; i += 8)
                {
                    var vf0 = Vector128.Load(pSrc + i);
                    var fin0 = AdvSimd.And(AdvSimd.CompareEqual(vf0, vf0), AdvSimd.CompareLessThan(AdvSimd.Abs(vf0), vPosInf));
                    vf0 = AdvSimd.BitwiseSelect(fin0, vf0, Vector128<float>.Zero);
                    var vs0 = AdvSimd.Min(AdvSimd.Max(AdvSimd.RoundToNearest(AdvSimd.Multiply(vf0, vInvScale)), vMinF), vMaxF);
                    var vi0 = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ConvertToInt32RoundToZero(vs0), vZp), vMin), vMax);

                    var vf1 = Vector128.Load(pSrc + i + 4);
                    var fin1 = AdvSimd.And(AdvSimd.CompareEqual(vf1, vf1), AdvSimd.CompareLessThan(AdvSimd.Abs(vf1), vPosInf));
                    vf1 = AdvSimd.BitwiseSelect(fin1, vf1, Vector128<float>.Zero);
                    var vs1 = AdvSimd.Min(AdvSimd.Max(AdvSimd.RoundToNearest(AdvSimd.Multiply(vf1, vInvScale)), vMinF), vMaxF);
                    var vi1 = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ConvertToInt32RoundToZero(vs1), vZp), vMin), vMax);

                    var packed16 = AdvSimd.ExtractNarrowingSaturateUpper(AdvSimd.ExtractNarrowingSaturateLower(vi0), vi1);
                    var packed8 = AdvSimd.ExtractNarrowingSaturateLower(packed16);
                    packed8.Store(pDst + i);
                }
            }

            for (; i < src.Length; i++)
            {
                float v = float.IsFinite(pSrc[i]) ? pSrc[i] : 0.0f;
                float scaled = Math.Clamp(MathF.Round(v * invScale, MidpointRounding.ToEven), (float)(qmin - zp), (float)(qmax - zp));
                int q = (int)scaled + zp;
                pDst[i] = (sbyte)Math.Clamp(q, qmin, qmax);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizePerTensor(ReadOnlySpan<float> src, Span<byte> dst, AffineQuantParams qparams)
    {
        ArgumentNullException.ThrowIfNull(qparams);
        if (qparams.DataType != AffineQuantDataType.UInt8)
            throw new ArgumentException("QuantParams DataType must be UInt8 for byte output.", nameof(qparams));
        if (dst.Length < src.Length)
            throw new ArgumentException($"Destination length ({dst.Length}) is smaller than source length ({src.Length}).", nameof(dst));
        if (src.IsEmpty) return;

        float invScale = 1.0f / qparams.Scale;
        int zp = qparams.ZeroPoint;
        int qmin = qparams.QuantMin;
        int qmax = qparams.QuantMax;

        int i = 0;
        fixed (float* pSrc = src)
        fixed (byte* pDst = dst)
        {
            if (Avx2.IsSupported && src.Length >= 8)
            {
                var vInvScale = Vector256.Create(invScale);
                var vZp = Vector256.Create(zp);
                var vMin = Vector256.Create(qmin);
                var vMax = Vector256.Create(qmax);
                var vMinF = Vector256.Create((float)(qmin - zp));
                var vMaxF = Vector256.Create((float)(qmax - zp));
                var vPosInf = Vector256.Create(float.PositiveInfinity);

                for (; i <= src.Length - 8; i += 8)
                {
                    var vf = Vector256.Load(pSrc + i);
                    var isFinite = Vector256.BitwiseAnd(
                        Vector256.Equals(vf, vf),
                        Vector256.LessThan(Vector256.Abs(vf), vPosInf));
                    vf = Vector256.ConditionalSelect(isFinite, vf, Vector256<float>.Zero);
                    var vScaled = Avx.RoundToNearestInteger(Vector256.Multiply(vf, vInvScale));
                    vScaled = Vector256.Min(Vector256.Max(vScaled, vMinF), vMaxF);
                    var vInt = Vector256.Add(Avx.ConvertToVector256Int32(vScaled), vZp);
                    vInt = Vector256.Min(Vector256.Max(vInt, vMin), vMax);

                    var packed16 = Sse2.PackSignedSaturate(vInt.GetLower(), vInt.GetUpper());
                    var packed8 = Sse2.PackUnsignedSaturate(packed16, packed16);
                    ulong val64 = packed8.AsUInt64().GetElement(0);
                    *(ulong*)(pDst + i) = val64;
                }
            }
            else if (AdvSimd.IsSupported && src.Length >= 8)
            {
                var vInvScale = Vector128.Create(invScale);
                var vZp = Vector128.Create(zp);
                var vMin = Vector128.Create(qmin);
                var vMax = Vector128.Create(qmax);
                var vMinF = Vector128.Create((float)(qmin - zp));
                var vMaxF = Vector128.Create((float)(qmax - zp));
                var vPosInf = Vector128.Create(float.PositiveInfinity);

                for (; i <= src.Length - 8; i += 8)
                {
                    var vf0 = Vector128.Load(pSrc + i);
                    var fin0 = AdvSimd.And(AdvSimd.CompareEqual(vf0, vf0), AdvSimd.CompareLessThan(AdvSimd.Abs(vf0), vPosInf));
                    vf0 = AdvSimd.BitwiseSelect(fin0, vf0, Vector128<float>.Zero);
                    var vs0 = AdvSimd.Min(AdvSimd.Max(AdvSimd.RoundToNearest(AdvSimd.Multiply(vf0, vInvScale)), vMinF), vMaxF);
                    var vi0 = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ConvertToInt32RoundToZero(vs0), vZp), vMin), vMax);

                    var vf1 = Vector128.Load(pSrc + i + 4);
                    var fin1 = AdvSimd.And(AdvSimd.CompareEqual(vf1, vf1), AdvSimd.CompareLessThan(AdvSimd.Abs(vf1), vPosInf));
                    vf1 = AdvSimd.BitwiseSelect(fin1, vf1, Vector128<float>.Zero);
                    var vs1 = AdvSimd.Min(AdvSimd.Max(AdvSimd.RoundToNearest(AdvSimd.Multiply(vf1, vInvScale)), vMinF), vMaxF);
                    var vi1 = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ConvertToInt32RoundToZero(vs1), vZp), vMin), vMax);

                    var packed16 = AdvSimd.ExtractNarrowingSaturateUpper(AdvSimd.ExtractNarrowingSaturateLower(vi0), vi1);
                    var packed8 = AdvSimd.ExtractNarrowingSaturateUnsignedLower(packed16);
                    packed8.Store(pDst + i);
                }
            }

            for (; i < src.Length; i++)
            {
                float v = float.IsFinite(pSrc[i]) ? pSrc[i] : 0.0f;
                float scaled = Math.Clamp(MathF.Round(v * invScale, MidpointRounding.ToEven), (float)(qmin - zp), (float)(qmax - zp));
                int q = (int)scaled + zp;
                pDst[i] = (byte)Math.Clamp(q, qmin, qmax);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void DequantizePerTensor(ReadOnlySpan<sbyte> src, Span<float> dst, AffineQuantParams qparams)
    {
        ArgumentNullException.ThrowIfNull(qparams);
        if (qparams.DataType != AffineQuantDataType.Int8)
            throw new ArgumentException("QuantParams DataType must be Int8 for sbyte input.", nameof(qparams));
        if (dst.Length < src.Length)
            throw new ArgumentException($"Destination length ({dst.Length}) is smaller than source length ({src.Length}).", nameof(dst));
        if (src.IsEmpty) return;

        float scale = qparams.Scale;
        int zp = qparams.ZeroPoint;

        int i = 0;
        fixed (sbyte* pSrc = src)
        fixed (float* pDst = dst)
        {
            if (Avx2.IsSupported && src.Length >= 8)
            {
                var vScale = Vector256.Create(scale);
                var vZp = Vector256.Create(zp);

                for (; i <= src.Length - 8; i += 8)
                {
                    var v8 = Vector128.Create(
                        *(long*)(pSrc + i),
                        0L).AsSByte();
                    var vInt = Avx2.ConvertToVector256Int32(v8);
                    var vDiff = Vector256.Subtract(vInt, vZp);
                    var vf = Avx.ConvertToVector256Single(vDiff);
                    Vector256.Multiply(vf, vScale).Store(pDst + i);
                }
            }
            else if (AdvSimd.IsSupported && src.Length >= 8)
            {
                var vScale = Vector128.Create(scale);
                var vZp = Vector128.Create(zp);

                for (; i <= src.Length - 8; i += 8)
                {
                    var v8 = Vector64.Load(pSrc + i);
                    var v16 = AdvSimd.SignExtendWideningLower(v8);
                    var vInt0 = AdvSimd.SignExtendWideningLower(v16.GetLower());
                    var vInt1 = AdvSimd.SignExtendWideningUpper(v16);
                    var vf0 = AdvSimd.ConvertToSingle(AdvSimd.Subtract(vInt0, vZp));
                    var vf1 = AdvSimd.ConvertToSingle(AdvSimd.Subtract(vInt1, vZp));
                    AdvSimd.Multiply(vf0, vScale).Store(pDst + i);
                    AdvSimd.Multiply(vf1, vScale).Store(pDst + i + 4);
                }
            }

            for (; i < src.Length; i++)
            {
                pDst[i] = (pSrc[i] - zp) * scale;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void DequantizePerTensor(ReadOnlySpan<byte> src, Span<float> dst, AffineQuantParams qparams)
    {
        ArgumentNullException.ThrowIfNull(qparams);
        if (qparams.DataType != AffineQuantDataType.UInt8)
            throw new ArgumentException("QuantParams DataType must be UInt8 for byte input.", nameof(qparams));
        if (dst.Length < src.Length)
            throw new ArgumentException($"Destination length ({dst.Length}) is smaller than source length ({src.Length}).", nameof(dst));
        if (src.IsEmpty) return;

        float scale = qparams.Scale;
        int zp = qparams.ZeroPoint;

        int i = 0;
        fixed (byte* pSrc = src)
        fixed (float* pDst = dst)
        {
            if (Avx2.IsSupported && src.Length >= 8)
            {
                var vScale = Vector256.Create(scale);
                var vZp = Vector256.Create(zp);

                for (; i <= src.Length - 8; i += 8)
                {
                    var v8 = Vector128.Create(
                        *(ulong*)(pSrc + i),
                        0UL).AsByte();
                    var vInt = Avx2.ConvertToVector256Int32(v8);
                    var vDiff = Vector256.Subtract(vInt, vZp);
                    var vf = Avx.ConvertToVector256Single(vDiff);
                    Vector256.Multiply(vf, vScale).Store(pDst + i);
                }
            }
            else if (AdvSimd.IsSupported && src.Length >= 8)
            {
                var vScale = Vector128.Create(scale);
                var vZp = Vector128.Create(zp);

                for (; i <= src.Length - 8; i += 8)
                {
                    var v8 = Vector64.Load(pSrc + i);
                    var v16 = AdvSimd.ZeroExtendWideningLower(v8);
                    var vInt0 = AdvSimd.ZeroExtendWideningLower(v16.GetLower()).AsInt32();
                    var vInt1 = AdvSimd.ZeroExtendWideningUpper(v16).AsInt32();
                    var vf0 = AdvSimd.ConvertToSingle(AdvSimd.Subtract(vInt0, vZp));
                    var vf1 = AdvSimd.ConvertToSingle(AdvSimd.Subtract(vInt1, vZp));
                    AdvSimd.Multiply(vf0, vScale).Store(pDst + i);
                    AdvSimd.Multiply(vf1, vScale).Store(pDst + i + 4);
                }
            }

            for (; i < src.Length; i++)
            {
                pDst[i] = (pSrc[i] - zp) * scale;
            }
        }
    }

    // =========================================================================
    // Per-Channel Quantize / Dequantize
    // =========================================================================

    public static void QuantizePerChannel(
        ReadOnlySpan<float> src,
        ReadOnlySpan<int> shape,
        Span<sbyte> dst,
        AffineQuantParams qparams)
    {
        ArgumentNullException.ThrowIfNull(qparams);
        if (qparams.DataType != AffineQuantDataType.Int8)
            throw new ArgumentException("QuantParams DataType must be Int8 for sbyte output.", nameof(qparams));
        if (dst.Length < src.Length)
            throw new ArgumentException($"Destination length ({dst.Length}) is smaller than source length ({src.Length}).", nameof(dst));

        ValidateShapeAndAxis(src.Length, shape, qparams.ChannelAxis, out int outerSize, out int channels, out int innerSize);
        if (qparams.ChannelCount != channels)
            throw new ArgumentException($"QuantParams channel count ({qparams.ChannelCount}) does not match shape axis dimension ({channels}).", nameof(qparams));

        int qmin = qparams.QuantMin;
        int qmax = qparams.QuantMax;

        for (int o = 0; o < outerSize; o++)
        {
            int outerBase = o * channels * innerSize;
            for (int c = 0; c < channels; c++)
            {
                float invScale = 1.0f / qparams.Scales[c];
                int zp = qparams.ZeroPoints[c];
                int chBase = outerBase + c * innerSize;

                if (innerSize >= 8 && Avx2.IsSupported)
                {
                    QuantizeSliceAvx2(src.Slice(chBase, innerSize), dst.Slice(chBase, innerSize), invScale, zp, qmin, qmax);
                }
                else if (innerSize >= 8 && AdvSimd.IsSupported)
                {
                    QuantizeSliceAdvSimd(src.Slice(chBase, innerSize), dst.Slice(chBase, innerSize), invScale, zp, qmin, qmax);
                }
                else
                {
                    for (int i = 0; i < innerSize; i++)
                    {
                        float v = float.IsFinite(src[chBase + i]) ? src[chBase + i] : 0.0f;
                        int q = (int)MathF.Round(v * invScale, MidpointRounding.ToEven) + zp;
                        dst[chBase + i] = (sbyte)Math.Clamp(q, qmin, qmax);
                    }
                }
            }
        }
    }

    public static void QuantizePerChannel(
        ReadOnlySpan<float> src,
        ReadOnlySpan<int> shape,
        Span<byte> dst,
        AffineQuantParams qparams)
    {
        ArgumentNullException.ThrowIfNull(qparams);
        if (qparams.DataType != AffineQuantDataType.UInt8)
            throw new ArgumentException("QuantParams DataType must be UInt8 for byte output.", nameof(qparams));
        if (dst.Length < src.Length)
            throw new ArgumentException($"Destination length ({dst.Length}) is smaller than source length ({src.Length}).", nameof(dst));

        ValidateShapeAndAxis(src.Length, shape, qparams.ChannelAxis, out int outerSize, out int channels, out int innerSize);
        if (qparams.ChannelCount != channels)
            throw new ArgumentException($"QuantParams channel count ({qparams.ChannelCount}) does not match shape axis dimension ({channels}).", nameof(qparams));

        int qmin = qparams.QuantMin;
        int qmax = qparams.QuantMax;

        for (int o = 0; o < outerSize; o++)
        {
            int outerBase = o * channels * innerSize;
            for (int c = 0; c < channels; c++)
            {
                float invScale = 1.0f / qparams.Scales[c];
                int zp = qparams.ZeroPoints[c];
                int chBase = outerBase + c * innerSize;

                if (innerSize >= 8 && Avx2.IsSupported)
                {
                    QuantizeSliceAvx2UInt8(src.Slice(chBase, innerSize), dst.Slice(chBase, innerSize), invScale, zp, qmin, qmax);
                }
                else if (innerSize >= 8 && AdvSimd.IsSupported)
                {
                    QuantizeSliceAdvSimdUInt8(src.Slice(chBase, innerSize), dst.Slice(chBase, innerSize), invScale, zp, qmin, qmax);
                }
                else
                {
                    for (int i = 0; i < innerSize; i++)
                    {
                        float v = float.IsFinite(src[chBase + i]) ? src[chBase + i] : 0.0f;
                        int q = (int)MathF.Round(v * invScale, MidpointRounding.ToEven) + zp;
                        dst[chBase + i] = (byte)Math.Clamp(q, qmin, qmax);
                    }
                }
            }
        }
    }

    public static void DequantizePerChannel(
        ReadOnlySpan<sbyte> src,
        ReadOnlySpan<int> shape,
        Span<float> dst,
        AffineQuantParams qparams)
    {
        ArgumentNullException.ThrowIfNull(qparams);
        if (qparams.DataType != AffineQuantDataType.Int8)
            throw new ArgumentException("QuantParams DataType must be Int8 for sbyte input.", nameof(qparams));
        if (dst.Length < src.Length)
            throw new ArgumentException($"Destination length ({dst.Length}) is smaller than source length ({src.Length}).", nameof(dst));

        ValidateShapeAndAxis(src.Length, shape, qparams.ChannelAxis, out int outerSize, out int channels, out int innerSize);
        if (qparams.ChannelCount != channels)
            throw new ArgumentException($"QuantParams channel count ({qparams.ChannelCount}) does not match shape axis dimension ({channels}).", nameof(qparams));

        for (int o = 0; o < outerSize; o++)
        {
            int outerBase = o * channels * innerSize;
            for (int c = 0; c < channels; c++)
            {
                float scale = qparams.Scales[c];
                int zp = qparams.ZeroPoints[c];
                int chBase = outerBase + c * innerSize;
                for (int i = 0; i < innerSize; i++)
                {
                    dst[chBase + i] = (src[chBase + i] - zp) * scale;
                }
            }
        }
    }

    public static void DequantizePerChannel(
        ReadOnlySpan<byte> src,
        ReadOnlySpan<int> shape,
        Span<float> dst,
        AffineQuantParams qparams)
    {
        ArgumentNullException.ThrowIfNull(qparams);
        if (qparams.DataType != AffineQuantDataType.UInt8)
            throw new ArgumentException("QuantParams DataType must be UInt8 for byte input.", nameof(qparams));
        if (dst.Length < src.Length)
            throw new ArgumentException($"Destination length ({dst.Length}) is smaller than source length ({src.Length}).", nameof(dst));

        ValidateShapeAndAxis(src.Length, shape, qparams.ChannelAxis, out int outerSize, out int channels, out int innerSize);
        if (qparams.ChannelCount != channels)
            throw new ArgumentException($"QuantParams channel count ({qparams.ChannelCount}) does not match shape axis dimension ({channels}).", nameof(qparams));

        for (int o = 0; o < outerSize; o++)
        {
            int outerBase = o * channels * innerSize;
            for (int c = 0; c < channels; c++)
            {
                float scale = qparams.Scales[c];
                int zp = qparams.ZeroPoints[c];
                int chBase = outerBase + c * innerSize;
                for (int i = 0; i < innerSize; i++)
                {
                    dst[chBase + i] = (src[chBase + i] - zp) * scale;
                }
            }
        }
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    private static void QuantizeSliceAvx2(ReadOnlySpan<float> src, Span<sbyte> dst, float invScale, int zp, int qmin, int qmax)
    {
        int i = 0;
        fixed (float* pSrc = src)
        fixed (sbyte* pDst = dst)
        {
            var vInvScale = Vector256.Create(invScale);
            var vZp = Vector256.Create(zp);
            var vMin = Vector256.Create(qmin);
            var vMax = Vector256.Create(qmax);
            var vMinF = Vector256.Create((float)(qmin - zp));
            var vMaxF = Vector256.Create((float)(qmax - zp));
            var vPosInf = Vector256.Create(float.PositiveInfinity);

            for (; i <= src.Length - 8; i += 8)
            {
                var vf = Vector256.Load(pSrc + i);
                var isFinite = Vector256.BitwiseAnd(
                    Vector256.Equals(vf, vf),
                    Vector256.LessThan(Vector256.Abs(vf), vPosInf));
                vf = Vector256.ConditionalSelect(isFinite, vf, Vector256<float>.Zero);
                var vScaled = Avx.RoundToNearestInteger(Vector256.Multiply(vf, vInvScale));
                vScaled = Vector256.Min(Vector256.Max(vScaled, vMinF), vMaxF);
                var vInt = Vector256.Add(Avx.ConvertToVector256Int32(vScaled), vZp);
                vInt = Vector256.Min(Vector256.Max(vInt, vMin), vMax);

                var packed16 = Sse2.PackSignedSaturate(vInt.GetLower(), vInt.GetUpper());
                var packed8 = Sse2.PackSignedSaturate(packed16, packed16);
                *(long*)(pDst + i) = packed8.AsInt64().GetElement(0);
            }

            for (; i < src.Length; i++)
            {
                float v = float.IsFinite(pSrc[i]) ? pSrc[i] : 0.0f;
                float scaled = Math.Clamp(MathF.Round(v * invScale, MidpointRounding.ToEven), (float)(qmin - zp), (float)(qmax - zp));
                int q = (int)scaled + zp;
                pDst[i] = (sbyte)Math.Clamp(q, qmin, qmax);
            }
        }
    }

    private static void QuantizeSliceAvx2UInt8(ReadOnlySpan<float> src, Span<byte> dst, float invScale, int zp, int qmin, int qmax)
    {
        int i = 0;
        fixed (float* pSrc = src)
        fixed (byte* pDst = dst)
        {
            var vInvScale = Vector256.Create(invScale);
            var vZp = Vector256.Create(zp);
            var vMin = Vector256.Create(qmin);
            var vMax = Vector256.Create(qmax);
            var vMinF = Vector256.Create((float)(qmin - zp));
            var vMaxF = Vector256.Create((float)(qmax - zp));
            var vPosInf = Vector256.Create(float.PositiveInfinity);

            for (; i <= src.Length - 8; i += 8)
            {
                var vf = Vector256.Load(pSrc + i);
                var isFinite = Vector256.BitwiseAnd(
                    Vector256.Equals(vf, vf),
                    Vector256.LessThan(Vector256.Abs(vf), vPosInf));
                vf = Vector256.ConditionalSelect(isFinite, vf, Vector256<float>.Zero);
                var vScaled = Avx.RoundToNearestInteger(Vector256.Multiply(vf, vInvScale));
                vScaled = Vector256.Min(Vector256.Max(vScaled, vMinF), vMaxF);
                var vInt = Vector256.Add(Avx.ConvertToVector256Int32(vScaled), vZp);
                vInt = Vector256.Min(Vector256.Max(vInt, vMin), vMax);

                var packed16 = Sse2.PackSignedSaturate(vInt.GetLower(), vInt.GetUpper());
                var packed8 = Sse2.PackUnsignedSaturate(packed16, packed16);
                *(ulong*)(pDst + i) = packed8.AsUInt64().GetElement(0);
            }

            for (; i < src.Length; i++)
            {
                float v = float.IsFinite(pSrc[i]) ? pSrc[i] : 0.0f;
                float scaled = Math.Clamp(MathF.Round(v * invScale, MidpointRounding.ToEven), (float)(qmin - zp), (float)(qmax - zp));
                int q = (int)scaled + zp;
                pDst[i] = (byte)Math.Clamp(q, qmin, qmax);
            }
        }
    }

    private static void QuantizeSliceAdvSimd(ReadOnlySpan<float> src, Span<sbyte> dst, float invScale, int zp, int qmin, int qmax)
    {
        int i = 0;
        fixed (float* pSrc = src)
        fixed (sbyte* pDst = dst)
        {
            var vInvScale = Vector128.Create(invScale);
            var vZp = Vector128.Create(zp);
            var vMin = Vector128.Create(qmin);
            var vMax = Vector128.Create(qmax);
            var vMinF = Vector128.Create((float)(qmin - zp));
            var vMaxF = Vector128.Create((float)(qmax - zp));
            var vPosInf = Vector128.Create(float.PositiveInfinity);

            for (; i <= src.Length - 8; i += 8)
            {
                var vf0 = Vector128.Load(pSrc + i);
                var fin0 = AdvSimd.And(AdvSimd.CompareEqual(vf0, vf0), AdvSimd.CompareLessThan(AdvSimd.Abs(vf0), vPosInf));
                vf0 = AdvSimd.BitwiseSelect(fin0, vf0, Vector128<float>.Zero);
                var vs0 = AdvSimd.Min(AdvSimd.Max(AdvSimd.RoundToNearest(AdvSimd.Multiply(vf0, vInvScale)), vMinF), vMaxF);
                var vi0 = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ConvertToInt32RoundToZero(vs0), vZp), vMin), vMax);

                var vf1 = Vector128.Load(pSrc + i + 4);
                var fin1 = AdvSimd.And(AdvSimd.CompareEqual(vf1, vf1), AdvSimd.CompareLessThan(AdvSimd.Abs(vf1), vPosInf));
                vf1 = AdvSimd.BitwiseSelect(fin1, vf1, Vector128<float>.Zero);
                var vs1 = AdvSimd.Min(AdvSimd.Max(AdvSimd.RoundToNearest(AdvSimd.Multiply(vf1, vInvScale)), vMinF), vMaxF);
                var vi1 = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ConvertToInt32RoundToZero(vs1), vZp), vMin), vMax);

                var packed16 = AdvSimd.ExtractNarrowingSaturateUpper(AdvSimd.ExtractNarrowingSaturateLower(vi0), vi1);
                AdvSimd.ExtractNarrowingSaturateLower(packed16).Store(pDst + i);
            }

            for (; i < src.Length; i++)
            {
                float v = float.IsFinite(pSrc[i]) ? pSrc[i] : 0.0f;
                float scaled = Math.Clamp(MathF.Round(v * invScale, MidpointRounding.ToEven), (float)(qmin - zp), (float)(qmax - zp));
                int q = (int)scaled + zp;
                pDst[i] = (sbyte)Math.Clamp(q, qmin, qmax);
            }
        }
    }

    private static void QuantizeSliceAdvSimdUInt8(ReadOnlySpan<float> src, Span<byte> dst, float invScale, int zp, int qmin, int qmax)
    {
        int i = 0;
        fixed (float* pSrc = src)
        fixed (byte* pDst = dst)
        {
            var vInvScale = Vector128.Create(invScale);
            var vZp = Vector128.Create(zp);
            var vMin = Vector128.Create(qmin);
            var vMax = Vector128.Create(qmax);
            var vMinF = Vector128.Create((float)(qmin - zp));
            var vMaxF = Vector128.Create((float)(qmax - zp));
            var vPosInf = Vector128.Create(float.PositiveInfinity);

            for (; i <= src.Length - 8; i += 8)
            {
                var vf0 = Vector128.Load(pSrc + i);
                var fin0 = AdvSimd.And(AdvSimd.CompareEqual(vf0, vf0), AdvSimd.CompareLessThan(AdvSimd.Abs(vf0), vPosInf));
                vf0 = AdvSimd.BitwiseSelect(fin0, vf0, Vector128<float>.Zero);
                var vs0 = AdvSimd.Min(AdvSimd.Max(AdvSimd.RoundToNearest(AdvSimd.Multiply(vf0, vInvScale)), vMinF), vMaxF);
                var vi0 = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ConvertToInt32RoundToZero(vs0), vZp), vMin), vMax);

                var vf1 = Vector128.Load(pSrc + i + 4);
                var fin1 = AdvSimd.And(AdvSimd.CompareEqual(vf1, vf1), AdvSimd.CompareLessThan(AdvSimd.Abs(vf1), vPosInf));
                vf1 = AdvSimd.BitwiseSelect(fin1, vf1, Vector128<float>.Zero);
                var vs1 = AdvSimd.Min(AdvSimd.Max(AdvSimd.RoundToNearest(AdvSimd.Multiply(vf1, vInvScale)), vMinF), vMaxF);
                var vi1 = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ConvertToInt32RoundToZero(vs1), vZp), vMin), vMax);

                var packed16 = AdvSimd.ExtractNarrowingSaturateUpper(AdvSimd.ExtractNarrowingSaturateLower(vi0), vi1);
                AdvSimd.ExtractNarrowingSaturateUnsignedLower(packed16).Store(pDst + i);
            }

            for (; i < src.Length; i++)
            {
                float v = float.IsFinite(pSrc[i]) ? pSrc[i] : 0.0f;
                float scaled = Math.Clamp(MathF.Round(v * invScale, MidpointRounding.ToEven), (float)(qmin - zp), (float)(qmax - zp));
                int q = (int)scaled + zp;
                pDst[i] = (byte)Math.Clamp(q, qmin, qmax);
            }
        }
    }

    private static void ComputeRange(
        ReadOnlySpan<float> data,
        AffineCalibrationMethod method,
        float percentile,
        out float minVal,
        out float maxVal)
    {
        if (method == AffineCalibrationMethod.MinMax || percentile >= 100.0f)
        {
            FindMinMaxSimd(data, out minVal, out maxVal);
            if (!float.IsFinite(minVal) || !float.IsFinite(maxVal))
            {
                minVal = 0.0f;
                maxVal = 0.0f;
            }
            return;
        }

        ValidatePercentile(percentile);
        float[] scratch = ArrayPool<float>.Shared.Rent(data.Length);
        try
        {
            int count = 0;
            for (int i = 0; i < data.Length; i++)
            {
                float v = data[i];
                if (float.IsFinite(v))
                    scratch[count++] = v;
            }

            ComputePercentileRange(scratch.AsSpan(0, count), percentile, out minVal, out maxVal);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(scratch);
        }
    }

    private static void ComputePercentileRange(Span<float> finiteValues, float percentile, out float minVal, out float maxVal)
    {
        if (finiteValues.IsEmpty)
        {
            minVal = 0.0f;
            maxVal = 0.0f;
            return;
        }

        finiteValues.Sort();
        if (percentile >= 100.0f)
        {
            minVal = finiteValues[0];
            maxVal = finiteValues[^1];
            return;
        }

        double tailFraction = (100.0 - percentile) * 0.005; // half of (100 - p)% on each tail
        int lowIdx = Math.Clamp((int)Math.Floor(tailFraction * (finiteValues.Length - 1)), 0, finiteValues.Length - 1);
        int highIdx = Math.Clamp((int)Math.Ceiling((1.0 - tailFraction) * (finiteValues.Length - 1)), lowIdx, finiteValues.Length - 1);
        minVal = finiteValues[lowIdx];
        maxVal = finiteValues[highIdx];
    }

    private static void FindMinMaxSimd(ReadOnlySpan<float> data, out float minVal, out float maxVal)
    {
        float min = float.PositiveInfinity;
        float max = float.NegativeInfinity;

        int i = 0;
        if (Vector256.IsHardwareAccelerated && data.Length >= 8)
        {
            var vMin = Vector256.Create(float.PositiveInfinity);
            var vMax = Vector256.Create(float.NegativeInfinity);
            fixed (float* p = data)
            {
                for (; i <= data.Length - 8; i += 8)
                {
                    var v = Vector256.Load(p + i);
                    var finiteMask = Vector256.Equals(v, v) &
                                     Vector256.LessThan(Vector256.Abs(v), Vector256.Create(float.PositiveInfinity));
                    var safeMin = Vector256.ConditionalSelect(finiteMask, v, Vector256.Create(float.PositiveInfinity));
                    var safeMax = Vector256.ConditionalSelect(finiteMask, v, Vector256.Create(float.NegativeInfinity));
                    vMin = Vector256.Min(vMin, safeMin);
                    vMax = Vector256.Max(vMax, safeMax);
                }
            }

            for (int lane = 0; lane < 8; lane++)
            {
                float lo = vMin.GetElement(lane);
                float hi = vMax.GetElement(lane);
                if (lo < min) min = lo;
                if (hi > max) max = hi;
            }
        }
        else if (AdvSimd.Arm64.IsSupported && data.Length >= 4)
        {
            var vPosInf = Vector128.Create(float.PositiveInfinity);
            var vNegInf = Vector128.Create(float.NegativeInfinity);
            var vMin = vPosInf;
            var vMax = vNegInf;
            fixed (float* p = data)
            {
                for (; i <= data.Length - 4; i += 4)
                {
                    var v = Vector128.Load(p + i);
                    var finiteMask = AdvSimd.And(
                        AdvSimd.CompareEqual(v, v),
                        AdvSimd.CompareLessThan(AdvSimd.Abs(v), vPosInf));
                    vMin = AdvSimd.Min(vMin, AdvSimd.BitwiseSelect(finiteMask, v, vPosInf));
                    vMax = AdvSimd.Max(vMax, AdvSimd.BitwiseSelect(finiteMask, v, vNegInf));
                }
            }

            min = AdvSimd.Arm64.MinAcross(vMin).ToScalar();
            max = AdvSimd.Arm64.MaxAcross(vMax).ToScalar();
        }

        for (; i < data.Length; i++)
        {
            float v = data[i];
            if (!float.IsFinite(v)) continue;
            if (v < min) min = v;
            if (v > max) max = v;
        }

        minVal = min;
        maxVal = max;
    }

    private static void ValidatePercentile(float percentile)
    {
        if (!float.IsFinite(percentile) || percentile <= 0.0f || percentile > 100.0f)
            throw new ArgumentOutOfRangeException(nameof(percentile), "Percentile must be in (0, 100].");
    }

    private static void ValidateShapeAndAxis(
        int dataLength,
        ReadOnlySpan<int> shape,
        int channelAxis,
        out int outerSize,
        out int channels,
        out int innerSize)
    {
        if (shape.IsEmpty)
            throw new ArgumentException("Shape cannot be empty.", nameof(shape));
        if ((uint)channelAxis >= (uint)shape.Length)
            throw new ArgumentOutOfRangeException(nameof(channelAxis), $"ChannelAxis {channelAxis} out of range for rank {shape.Length}.");

        long total = 1;
        outerSize = 1;
        channels = shape[channelAxis];
        innerSize = 1;

        for (int d = 0; d < shape.Length; d++)
        {
            if (shape[d] <= 0)
                throw new ArgumentOutOfRangeException(nameof(shape), $"Shape dimension at index {d} must be positive.");
            total = checked(total * shape[d]);
            if (d < channelAxis) outerSize = checked(outerSize * shape[d]);
            else if (d > channelAxis) innerSize = checked(innerSize * shape[d]);
        }

        if (total != dataLength)
            throw new ArgumentException($"Tensor data length ({dataLength}) does not match shape product ({total}).", nameof(dataLength));
    }
}
