namespace Glacier.Quant.Calibration;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Glacier.Quant.Formats;

/// <summary>
/// Rotary Position Embedding (RoPE) pairing layout within the rotated dimensions of each attention head.
/// </summary>
public enum TriAttentionRopeLayout
{
    /// <summary>
    /// NeoX / Qwen / Llama split-half pairing: <c>(d, d + ropeDim / 2)</c>.
    /// </summary>
    SplitHalf = 0,

    /// <summary>
    /// Interleaved complex pairing: <c>(2 * d, 2 * d + 1)</c>.
    /// </summary>
    Interleaved = 1
}

/// <summary>
/// Calibrated per-layer, per-KV-head pre-RoPE query centers and Mean Resultant Lengths
/// (<c>R_f</c>) for TriAttention (arXiv:2604.04921) KV cache eviction.
/// </summary>
public sealed class TriAttentionCalibrationResult
{
    /// <summary>Magic bytes for the compact TriAttention binary sidecar (<c>"GLTRIA01"</c>).</summary>
    public const string BinaryMagic = "GLTRIA01";

    /// <summary>Current binary sidecar format version.</summary>
    public const uint BinaryVersion = 1;

    /// <summary>Fixed binary header size in bytes.</summary>
    public const int BinaryHeaderBytes = 64;

    public int NumLayers { get; }
    public int NumKvHeads { get; }
    public int NumQHeads { get; }
    public int HeadDim { get; }
    public int RopeDim { get; }
    public int FreqCount => RopeDim / 2;

    /// <summary>
    /// Pre-RoPE query center vectors laid out row-major as <c>[NumLayers, NumKvHeads, RopeDim]</c>.
    /// </summary>
    public float[] QCenter { get; }

    /// <summary>
    /// Frequency-wise Mean Resultant Length <c>R_f in [0, 1]</c> laid out row-major as
    /// <c>[NumLayers, NumKvHeads, FreqCount]</c>.
    /// </summary>
    public float[] MeanResultantLength { get; }

    public TriAttentionCalibrationResult(
        int numLayers,
        int numKvHeads,
        int numQHeads,
        int headDim,
        int ropeDim,
        float[] qCenter,
        float[] meanResultantLength)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numLayers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numKvHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numQHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);
        ArgumentOutOfRangeException.ThrowIfNegative(ropeDim);

        if (numQHeads % numKvHeads != 0)
            throw new ArgumentException($"NumQHeads ({numQHeads}) must be divisible by NumKvHeads ({numKvHeads}).", nameof(numQHeads));
        if (ropeDim > headDim || (ropeDim & 1) != 0)
            throw new ArgumentException($"RopeDim ({ropeDim}) must be an even integer in [0, HeadDim ({headDim})].", nameof(ropeDim));

        ArgumentNullException.ThrowIfNull(qCenter);
        ArgumentNullException.ThrowIfNull(meanResultantLength);

        int freqCount = ropeDim / 2;
        long expectedQ = checked((long)numLayers * numKvHeads * ropeDim);
        long expectedR = checked((long)numLayers * numKvHeads * freqCount);

        if (qCenter.Length != expectedQ)
            throw new ArgumentException($"QCenter length ({qCenter.Length}) must equal {expectedQ}.", nameof(qCenter));
        if (meanResultantLength.Length != expectedR)
            throw new ArgumentException($"MeanResultantLength length ({meanResultantLength.Length}) must equal {expectedR}.", nameof(meanResultantLength));

        NumLayers = numLayers;
        NumKvHeads = numKvHeads;
        NumQHeads = numQHeads;
        HeadDim = headDim;
        RopeDim = ropeDim;
        QCenter = qCenter;
        MeanResultantLength = meanResultantLength;
    }

    public ReadOnlySpan<float> GetQCenter(int layer, int kvHead)
    {
        ValidateLayerHead(layer, kvHead);
        int offset = (layer * NumKvHeads + kvHead) * RopeDim;
        return QCenter.AsSpan(offset, RopeDim);
    }

    public ReadOnlySpan<float> GetMeanResultantLength(int layer, int kvHead)
    {
        ValidateLayerHead(layer, kvHead);
        int offset = (layer * NumKvHeads + kvHead) * FreqCount;
        return MeanResultantLength.AsSpan(offset, FreqCount);
    }

    private void ValidateLayerHead(int layer, int kvHead)
    {
        if ((uint)layer >= (uint)NumLayers)
            throw new ArgumentOutOfRangeException(nameof(layer));
        if ((uint)kvHead >= (uint)NumKvHeads)
            throw new ArgumentOutOfRangeException(nameof(kvHead));
    }

    /// <summary>
    /// Writes the compact <c>GLTRIA01</c> binary sidecar to disk (64-byte header + FP32 payloads).
    /// </summary>
    public void WriteSidecar(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None, 65536);
        WriteSidecar(fs);
    }

    /// <summary>
    /// Writes the compact <c>GLTRIA01</c> binary sidecar to <paramref name="stream"/>.
    /// </summary>
    public void WriteSidecar(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);

        Span<byte> header = stackalloc byte[BinaryHeaderBytes];
        header.Clear();
        Encoding.ASCII.GetBytes(BinaryMagic, header[..8]);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(8, 4), BinaryVersion);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(12, 4), (uint)NumLayers);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(16, 4), (uint)NumKvHeads);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(20, 4), (uint)NumQHeads);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(24, 4), (uint)HeadDim);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(28, 4), (uint)RopeDim);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(32, 4), (uint)FreqCount);
        stream.Write(header);

        WriteFloatSpanLittleEndian(stream, QCenter);
        WriteFloatSpanLittleEndian(stream, MeanResultantLength);
        stream.Flush();
    }

    /// <summary>
    /// Reads a <c>GLTRIA01</c> binary sidecar from disk.
    /// </summary>
    public static TriAttentionCalibrationResult ReadSidecar(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 65536);
        return ReadSidecar(fs);
    }

    /// <summary>
    /// Reads a <c>GLTRIA01</c> binary sidecar from <paramref name="stream"/>.
    /// </summary>
    public static TriAttentionCalibrationResult ReadSidecar(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);

        Span<byte> header = stackalloc byte[BinaryHeaderBytes];
        stream.ReadExactly(header);

        if (!header[..8].SequenceEqual("GLTRIA01"u8))
            throw new InvalidDataException("Invalid TriAttention sidecar magic; expected 'GLTRIA01'.");

        uint version = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(8, 4));
        if (version != BinaryVersion)
            throw new InvalidDataException($"Unsupported TriAttention sidecar version {version}.");

        int numLayers = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(12, 4)));
        int numKvHeads = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(16, 4)));
        int numQHeads = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(20, 4)));
        int headDim = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(24, 4)));
        int ropeDim = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(28, 4)));
        int freqCount = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(32, 4)));

        const int MaxLayers = 1024;
        const int MaxHeads = 1024;
        const int MaxHeadDim = 16_384;
        if (numLayers <= 0 || numLayers > MaxLayers)
            throw new InvalidDataException($"Corrupt TriAttention header: num_layers ({numLayers}) out of range.");
        if (numKvHeads <= 0 || numKvHeads > MaxHeads)
            throw new InvalidDataException($"Corrupt TriAttention header: num_kv_heads ({numKvHeads}) out of range.");
        if (numQHeads <= 0 || numQHeads > MaxHeads || numQHeads < numKvHeads || numQHeads % numKvHeads != 0)
            throw new InvalidDataException($"Corrupt TriAttention header: num_q_heads ({numQHeads}) incompatible with num_kv_heads ({numKvHeads}).");
        if (headDim <= 0 || headDim > MaxHeadDim)
            throw new InvalidDataException($"Corrupt TriAttention header: head_dim ({headDim}) out of range.");
        if (ropeDim <= 0 || ropeDim > headDim || (ropeDim & 1) != 0)
            throw new InvalidDataException($"Corrupt TriAttention header: rope_dim ({ropeDim}) must be positive, even, and <= head_dim ({headDim}).");
        if (freqCount != ropeDim / 2)
            throw new InvalidDataException($"Corrupt TriAttention header: freq_count ({freqCount}) != rope_dim / 2 ({ropeDim / 2}).");

        long qLenLong = checked((long)numLayers * numKvHeads * ropeDim);
        long rLenLong = checked((long)numLayers * numKvHeads * freqCount);
        long payloadBytes = checked((qLenLong + rLenLong) * sizeof(float));
        if (stream.CanSeek && payloadBytes > stream.Length - stream.Position)
            throw new InvalidDataException($"Corrupt TriAttention sidecar: payload requires {payloadBytes} bytes but only {stream.Length - stream.Position} bytes remain.");

        int qLen = checked((int)qLenLong);
        int rLen = checked((int)rLenLong);

        float[] qCenter = ReadFloatArrayLittleEndian(stream, qLen);
        float[] rFreq = ReadFloatArrayLittleEndian(stream, rLen);
        for (int i = 0; i < qCenter.Length; i++)
        {
            if (!float.IsFinite(qCenter[i]))
                throw new InvalidDataException($"Corrupt TriAttention sidecar: non-finite QCenter value at index {i}.");
        }
        for (int i = 0; i < rFreq.Length; i++)
        {
            if (!float.IsFinite(rFreq[i]) || rFreq[i] < 0f || rFreq[i] > 1f)
                throw new InvalidDataException($"Corrupt TriAttention sidecar: invalid MeanResultantLength {rFreq[i]} at index {i}; expected [0, 1].");
        }

        return new TriAttentionCalibrationResult(numLayers, numKvHeads, numQHeads, headDim, ropeDim, qCenter, rFreq);
    }

    /// <summary>
    /// Builds GGUF v3 metadata key-value entries (<c>triattention.*</c>) compatible with <see cref="GgufWriter"/>.
    /// </summary>
    public Dictionary<string, object> ToGgufMetadata()
    {
        return new Dictionary<string, object>(StringComparer.Ordinal)
        {
            ["triattention.version"] = BinaryVersion,
            ["triattention.num_layers"] = (uint)NumLayers,
            ["triattention.num_kv_heads"] = (uint)NumKvHeads,
            ["triattention.num_q_heads"] = (uint)NumQHeads,
            ["triattention.head_dim"] = (uint)HeadDim,
            ["triattention.rope_dim"] = (uint)RopeDim,
            ["triattention.q_center"] = (float[])QCenter.Clone(),
            ["triattention.r_freq"] = (float[])MeanResultantLength.Clone()
        };
    }

    /// <summary>
    /// Exports a metadata-only GGUF v3 file containing the <c>triattention.*</c> KV entries.
    /// </summary>
    public void ExportGgufMetadataFile(string filePath, IReadOnlyDictionary<string, object>? extraMetadata = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        Dictionary<string, object> metadata = ToGgufMetadata();
        if (extraMetadata != null)
        {
            foreach (var (k, v) in extraMetadata)
                metadata[k] = v;
        }

        GgufWriter.WriteToFile(filePath, metadata, Array.Empty<(QuantTensorMetadata, byte[])>());
    }

    /// <summary>
    /// Serializes the TriAttention calibration result to NativeAOT-compatible JSON.
    /// </summary>
    public string ToJson(bool indented = false)
    {
        using var ms = new MemoryStream();
        using (var writer = new Utf8JsonWriter(ms, new JsonWriterOptions { Indented = indented }))
        {
            writer.WriteStartObject();
            writer.WriteNumber("version", BinaryVersion);
            writer.WriteNumber("num_layers", NumLayers);
            writer.WriteNumber("num_kv_heads", NumKvHeads);
            writer.WriteNumber("num_q_heads", NumQHeads);
            writer.WriteNumber("head_dim", HeadDim);
            writer.WriteNumber("rope_dim", RopeDim);
            writer.WriteNumber("freq_count", FreqCount);

            writer.WriteStartArray("q_center");
            for (int i = 0; i < QCenter.Length; i++)
                writer.WriteNumberValue(QCenter[i]);
            writer.WriteEndArray();

            writer.WriteStartArray("r_freq");
            for (int i = 0; i < MeanResultantLength.Length; i++)
                writer.WriteNumberValue(MeanResultantLength[i]);
            writer.WriteEndArray();

            writer.WriteEndObject();
        }
        return Encoding.UTF8.GetString(ms.GetBuffer(), 0, (int)ms.Length);
    }

    /// <summary>
    /// Writes the JSON sidecar to disk.
    /// </summary>
    public void WriteJson(string filePath, bool indented = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        File.WriteAllText(filePath, ToJson(indented), Encoding.UTF8);
    }

    /// <summary>
    /// Parses a TriAttention calibration JSON sidecar (NativeAOT-compatible).
    /// </summary>
    public static TriAttentionCalibrationResult FromJson(string json)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(json);
        using var doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;

        uint version = root.GetProperty("version").GetUInt32();
        if (version != BinaryVersion)
            throw new InvalidDataException($"Unsupported TriAttention JSON version {version}.");

        int numLayers = root.GetProperty("num_layers").GetInt32();
        int numKvHeads = root.GetProperty("num_kv_heads").GetInt32();
        int numQHeads = root.GetProperty("num_q_heads").GetInt32();
        int headDim = root.GetProperty("head_dim").GetInt32();
        int ropeDim = root.GetProperty("rope_dim").GetInt32();

        float[] qCenter = ReadJsonFloatArray(root.GetProperty("q_center"));
        float[] rFreq = ReadJsonFloatArray(root.GetProperty("r_freq"));

        return new TriAttentionCalibrationResult(numLayers, numKvHeads, numQHeads, headDim, ropeDim, qCenter, rFreq);
    }

    private static float[] ReadJsonFloatArray(JsonElement arr)
    {
        if (arr.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException("Expected JSON array.");
        int len = arr.GetArrayLength();
        float[] result = new float[len];
        int idx = 0;
        foreach (JsonElement item in arr.EnumerateArray())
            result[idx++] = item.GetSingle();
        return result;
    }

    private static void WriteFloatSpanLittleEndian(Stream stream, ReadOnlySpan<float> values)
    {
        if (values.IsEmpty) return;
        if (BitConverter.IsLittleEndian)
        {
            stream.Write(MemoryMarshal.AsBytes(values));
            return;
        }

        byte[] buf = new byte[values.Length * sizeof(float)];
        for (int i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(i * 4, 4), values[i]);
        stream.Write(buf);
    }

    private static float[] ReadFloatArrayLittleEndian(Stream stream, int count)
    {
        if (count == 0) return [];
        byte[] bytes = new byte[checked(count * sizeof(float))];
        stream.ReadExactly(bytes);

        float[] result = new float[count];
        if (BitConverter.IsLittleEndian)
        {
            MemoryMarshal.Cast<byte, float>(bytes).CopyTo(result);
        }
        else
        {
            for (int i = 0; i < count; i++)
                result[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(i * 4, 4));
        }
        return result;
    }
}

/// <summary>
/// Streaming accumulator for offline TriAttention (arXiv:2604.04921) calibration of pre-RoPE
/// query centers and Mean Resultant Lengths <c>R_f</c> pooled by KV head (<c>H_kv</c>).
/// </summary>
public sealed class TriAttentionAccumulator
{
    private readonly int _numLayers;
    private readonly int _numKvHeads;
    private readonly int _numQHeads;
    private readonly int _qPerKv;
    private readonly int _headDim;
    private readonly int _ropeDim;
    private readonly int _freqCount;
    private readonly TriAttentionRopeLayout _layout;

    private readonly double[] _qSum;
    private readonly double[] _cosSum;
    private readonly double[] _sinSum;
    private readonly long[] _counts;

    public TriAttentionAccumulator(
        int numLayers,
        int numKvHeads,
        int numQHeads,
        int headDim,
        int ropeDim = -1,
        TriAttentionRopeLayout layout = TriAttentionRopeLayout.SplitHalf)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numLayers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numKvHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numQHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);

        if (numQHeads % numKvHeads != 0)
            throw new ArgumentException($"NumQHeads ({numQHeads}) must be divisible by NumKvHeads ({numKvHeads}).", nameof(numQHeads));

        int resolvedRopeDim = ropeDim < 0 ? headDim : ropeDim;
        if (resolvedRopeDim > headDim || (resolvedRopeDim & 1) != 0)
            throw new ArgumentException($"RopeDim ({resolvedRopeDim}) must be even and <= HeadDim ({headDim}).", nameof(ropeDim));

        _numLayers = numLayers;
        _numKvHeads = numKvHeads;
        _numQHeads = numQHeads;
        _qPerKv = numQHeads / numKvHeads;
        _headDim = headDim;
        _ropeDim = resolvedRopeDim;
        _freqCount = resolvedRopeDim / 2;
        _layout = layout;

        int totalKvHeads = checked(numLayers * numKvHeads);
        _qSum = new double[checked(totalKvHeads * resolvedRopeDim)];
        _cosSum = new double[checked(totalKvHeads * _freqCount)];
        _sinSum = new double[checked(totalKvHeads * _freqCount)];
        _counts = new long[totalKvHeads];
    }

    /// <summary>
    /// Accumulates a single token's pre-RoPE queries for one layer (<c>[NumQHeads, HeadDim]</c>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void AddLayerToken(int layer, ReadOnlySpan<float> layerPreRopeQ)
    {
        if ((uint)layer >= (uint)_numLayers)
            throw new ArgumentOutOfRangeException(nameof(layer));

        int expected = checked(_numQHeads * _headDim);
        if (layerPreRopeQ.Length < expected)
            throw new ArgumentException($"Expected at least {expected} floats, got {layerPreRopeQ.Length}.", nameof(layerPreRopeQ));

        int layerKvBase = layer * _numKvHeads;
        for (int qh = 0; qh < _numQHeads; qh++)
        {
            int kvHead = qh / _qPerKv;
            int lh = layerKvBase + kvHead;
            ReadOnlySpan<float> q = layerPreRopeQ.Slice(qh * _headDim, _ropeDim);

            int qOff = lh * _ropeDim;
            for (int d = 0; d < _ropeDim; d++)
            {
                float val = q[d];
                if (!float.IsFinite(val))
                    throw new ArgumentException("Pre-RoPE query activations contain NaN or Infinity.", nameof(layerPreRopeQ));
                _qSum[qOff + d] += val;
            }

            int fOff = lh * _freqCount;
            if (_layout == TriAttentionRopeLayout.SplitHalf)
            {
                for (int f = 0; f < _freqCount; f++)
                {
                    double x = q[f];
                    double y = q[f + _freqCount];
                    double r = Math.Sqrt(x * x + y * y);
                    if (r > 1e-12)
                    {
                        double invR = 1.0 / r;
                        _cosSum[fOff + f] += x * invR;
                        _sinSum[fOff + f] += y * invR;
                    }
                }
            }
            else
            {
                for (int f = 0; f < _freqCount; f++)
                {
                    double x = q[2 * f];
                    double y = q[2 * f + 1];
                    double r = Math.Sqrt(x * x + y * y);
                    if (r > 1e-12)
                    {
                        double invR = 1.0 / r;
                        _cosSum[fOff + f] += x * invR;
                        _sinSum[fOff + f] += y * invR;
                    }
                }
            }

            _counts[lh]++;
        }
    }

    /// <summary>
    /// Accumulates a batch of pre-RoPE queries laid out as <c>[numTokens, NumLayers, NumQHeads, HeadDim]</c>.
    /// </summary>
    public void AddBatch(ReadOnlySpan<float> preRopeQueries, int numTokens)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numTokens);
        long layerStride = checked((long)_numQHeads * _headDim);
        long tokenStride = checked((long)_numLayers * layerStride);
        long required = checked(numTokens * tokenStride);
        if (preRopeQueries.Length < required)
            throw new ArgumentException($"Expected at least {required} floats, got {preRopeQueries.Length}.", nameof(preRopeQueries));

        for (int t = 0; t < numTokens; t++)
        {
            long tOff = t * tokenStride;
            for (int l = 0; l < _numLayers; l++)
            {
                AddLayerToken(l, preRopeQueries.Slice(checked((int)(tOff + l * layerStride)), (int)layerStride));
            }
        }
    }

    /// <summary>
    /// Finalizes the accumulated statistics into <see cref="TriAttentionCalibrationResult"/>.
    /// </summary>
    public TriAttentionCalibrationResult Build()
    {
        float[] qCenter = new float[_qSum.Length];
        float[] rFreq = new float[_cosSum.Length];

        int totalKvHeads = _numLayers * _numKvHeads;
        for (int lh = 0; lh < totalKvHeads; lh++)
        {
            long cnt = _counts[lh];
            if (cnt <= 0)
                continue;

            double invCnt = 1.0 / cnt;
            int qOff = lh * _ropeDim;
            for (int d = 0; d < _ropeDim; d++)
                qCenter[qOff + d] = (float)(_qSum[qOff + d] * invCnt);

            int fOff = lh * _freqCount;
            for (int f = 0; f < _freqCount; f++)
            {
                double cx = _cosSum[fOff + f];
                double sy = _sinSum[fOff + f];
                double mrl = Math.Sqrt(cx * cx + sy * sy) * invCnt;
                rFreq[fOff + f] = (float)Math.Clamp(mrl, 0.0, 1.0);
            }
        }

        return new TriAttentionCalibrationResult(
            _numLayers,
            _numKvHeads,
            _numQHeads,
            _headDim,
            _ropeDim,
            qCenter,
            rFreq);
    }
}

/// <summary>
/// Offline calibrator and trigonometric scoring reference for TriAttention (arXiv:2604.04921).
/// Computes per-layer, per-KV-head pre-RoPE query centers and Mean Resultant Lengths <c>R_f</c>,
/// and exports compact <c>GLTRIA01</c> sidecars, GGUF metadata, and JSON.
/// </summary>
public static class TriAttentionCalibrator
{
    /// <summary>
    /// Calibrates pre-RoPE query centers and Mean Resultant Lengths <c>R_f</c> from a batch laid out as
    /// <c>[numTokens, numLayers, numQHeads, headDim]</c>.
    /// </summary>
    public static TriAttentionCalibrationResult Calibrate(
        ReadOnlySpan<float> preRopeQueries,
        int numTokens,
        int numLayers,
        int numKvHeads,
        int numQHeads,
        int headDim,
        int ropeDim = -1,
        TriAttentionRopeLayout layout = TriAttentionRopeLayout.SplitHalf)
    {
        var acc = new TriAttentionAccumulator(numLayers, numKvHeads, numQHeads, headDim, ropeDim, layout);
        acc.AddBatch(preRopeQueries, numTokens);
        return acc.Build();
    }

    /// <summary>
    /// Builds standard RoPE inverse frequencies <c>theta_f = ropeTheta^(-2f / ropeDim)</c> for <c>f in [0, ropeDim/2)</c>.
    /// </summary>
    public static float[] BuildRopeInverseFrequencies(int ropeDim, float ropeTheta = 10000.0f)
    {
        if (ropeDim < 0 || (ropeDim & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(ropeDim), ropeDim, "RopeDim must be a non-negative even integer.");
        if (ropeTheta <= 0.0f || !float.IsFinite(ropeTheta))
            throw new ArgumentOutOfRangeException(nameof(ropeTheta), ropeTheta, "RopeTheta must be positive and finite.");

        int freqCount = ropeDim / 2;
        float[] invFreq = new float[freqCount];
        for (int f = 0; f < freqCount; f++)
        {
            invFreq[f] = (float)Math.Pow(ropeTheta, -(2.0 * f) / ropeDim);
        }
        return invFreq;
    }

    /// <summary>
    /// Evaluates the TriAttention trigonometric importance score <c>S_trig(k, delta)</c> with adaptive
    /// <c>R_f</c>-weighted <c>||k||</c> fallback for a single cached key vector at relative distance <paramref name="delta"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float ScoreKey(
        ReadOnlySpan<float> qCenter,
        ReadOnlySpan<float> rFreq,
        ReadOnlySpan<float> invFreq,
        ReadOnlySpan<float> preRopeKey,
        int delta,
        TriAttentionRopeLayout layout = TriAttentionRopeLayout.SplitHalf,
        float normBackupWeight = 1.0f)
    {
        int ropeDim = qCenter.Length;
        int freqCount = ropeDim / 2;
        if (rFreq.Length != freqCount || invFreq.Length != freqCount)
            throw new ArgumentException("rFreq and invFreq lengths must equal qCenter.Length / 2.");
        if (preRopeKey.Length < ropeDim)
            throw new ArgumentException("preRopeKey length must be at least qCenter.Length.", nameof(preRopeKey));

        double score = 0.0;
        for (int f = 0; f < freqCount; f++)
        {
            float qx, qy, kx, ky;
            if (layout == TriAttentionRopeLayout.SplitHalf)
            {
                qx = qCenter[f];
                qy = qCenter[f + freqCount];
                kx = preRopeKey[f];
                ky = preRopeKey[f + freqCount];
            }
            else
            {
                qx = qCenter[2 * f];
                qy = qCenter[2 * f + 1];
                kx = preRopeKey[2 * f];
                ky = preRopeKey[2 * f + 1];
            }

            double angle = (double)delta * invFreq[f];
            (double sinA, double cosA) = Math.SinCos(angle);

            // Rotate q_center forward by delta: R(delta) * q_center
            double rqx = qx * cosA - qy * sinA;
            double rqy = qx * sinA + qy * cosA;
            double trig = rqx * kx + rqy * ky;

            double rf = rFreq[f];
            double kPairNorm = Math.Sqrt((double)kx * kx + (double)ky * ky);
            double qPairNorm = Math.Sqrt((double)qx * qx + (double)qy * qy);
            score += rf * trig + (1.0 - rf) * normBackupWeight * qPairNorm * kPairNorm;
        }

        // NoPE tail contribution if preRopeKey has unrotated dimensions beyond ropeDim
        if (preRopeKey.Length > ropeDim)
        {
            float nopeNorm = TensorPrimitives.Norm(preRopeKey[ropeDim..]);
            score += normBackupWeight * nopeNorm;
        }

        return (float)score;
    }
}
