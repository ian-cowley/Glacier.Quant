namespace Glacier.Quant.Kernels;

using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Diagnostics;
using System.IO;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;

/// <summary>
/// Selects which Pure .NET 10 SIMD microkernel executes each <see cref="LittleBit2Linear"/> projection
/// inside <see cref="LittleBit2QwenRunner"/>.
/// </summary>
public enum LittleBit2InferenceKernelMode
{
    /// <summary>Exact FP32-activation IEEE-754 sign-bit XOR SIMD kernel (<c>cos == 1.0</c> vs FP32 reference).</summary>
    SignXor = 0,

    /// <summary>8-bit odd-weighted bit-plane pure <c>ulong</c> XNOR-popcount SIMD kernel (<c>cos &gt;= 0.99994</c>, 2-3x faster on large layers).</summary>
    BitPlane8Xnor = 1,

    /// <summary>10-bit odd-weighted bit-plane pure <c>ulong</c> XNOR-popcount SIMD kernel (<c>cos &gt;= 0.99999</c>).</summary>
    BitPlane10Xnor = 2,

    /// <summary>1-bit binary-activation pure <c>ulong</c> XNOR-popcount SIMD kernel (peak throughput up to 134+ GOPS).</summary>
    BinaryXnor = 3
}

/// <summary>
/// Fixed 64-byte header for a complete <c>.lb2m</c> v1 sub-1-bit Qwen2/Llama-style model bundle.
/// </summary>
public sealed record LittleBit2ModelConfig(
    int VocabSize,
    int HiddenSize,
    int IntermediateSize,
    int NumLayers,
    int NumHeads,
    int NumKvHeads,
    int HeadDim,
    int EosTokenId,
    float RmsNormEps,
    float RopeTheta,
    bool TieWordEmbeddings)
{
    public int KvDim => NumKvHeads * HeadDim;

    public void Validate()
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(VocabSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(HiddenSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(IntermediateSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(NumLayers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(NumHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(NumKvHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(HeadDim);
        if (NumHeads * HeadDim != HiddenSize)
            throw new InvalidDataException($"NumHeads ({NumHeads}) * HeadDim ({HeadDim}) != HiddenSize ({HiddenSize}).");
        if (NumHeads % NumKvHeads != 0)
            throw new InvalidDataException($"NumHeads ({NumHeads}) must be divisible by NumKvHeads ({NumKvHeads}).");
        if (!float.IsFinite(RmsNormEps) || RmsNormEps <= 0f)
            throw new InvalidDataException($"Invalid RmsNormEps: {RmsNormEps}.");
        if (!float.IsFinite(RopeTheta) || RopeTheta <= 0f)
            throw new InvalidDataException($"Invalid RopeTheta: {RopeTheta}.");
    }
}

/// <summary>
/// Single transformer decoder block backed by 7 sub-1-bit <see cref="LittleBit2Linear"/> projections.
/// </summary>
public sealed class LittleBit2TransformerLayer
{
    public float[] InputLayerNorm { get; }
    public float[] PostAttentionLayerNorm { get; }
    public LittleBit2Linear QProj { get; }
    public LittleBit2Linear KProj { get; }
    public LittleBit2Linear VProj { get; }
    public LittleBit2Linear OProj { get; }
    public LittleBit2Linear GateProj { get; }
    public LittleBit2Linear UpProj { get; }
    public LittleBit2Linear DownProj { get; }

    public long TotalLinearPackedBytes =>
        QProj.PackedByteSize + KProj.PackedByteSize + VProj.PackedByteSize + OProj.PackedByteSize +
        GateProj.PackedByteSize + UpProj.PackedByteSize + DownProj.PackedByteSize;

    public LittleBit2TransformerLayer(
        float[] inputLayerNorm,
        float[] postAttentionLayerNorm,
        LittleBit2Linear qProj,
        LittleBit2Linear kProj,
        LittleBit2Linear vProj,
        LittleBit2Linear oProj,
        LittleBit2Linear gateProj,
        LittleBit2Linear upProj,
        LittleBit2Linear downProj)
    {
        InputLayerNorm = inputLayerNorm ?? throw new ArgumentNullException(nameof(inputLayerNorm));
        PostAttentionLayerNorm = postAttentionLayerNorm ?? throw new ArgumentNullException(nameof(postAttentionLayerNorm));
        QProj = qProj ?? throw new ArgumentNullException(nameof(qProj));
        KProj = kProj ?? throw new ArgumentNullException(nameof(kProj));
        VProj = vProj ?? throw new ArgumentNullException(nameof(vProj));
        OProj = oProj ?? throw new ArgumentNullException(nameof(oProj));
        GateProj = gateProj ?? throw new ArgumentNullException(nameof(gateProj));
        UpProj = upProj ?? throw new ArgumentNullException(nameof(upProj));
        DownProj = downProj ?? throw new ArgumentNullException(nameof(downProj));
    }
}

/// <summary>
/// Storage format for the tied token embedding / LM-head matrix inside a <c>.lb2m</c> bundle.
/// </summary>
public enum LittleBit2EmbeddingFormat
{
    /// <summary>Uncompressed IEEE-754 FP16 embeddings (<c>.lb2m</c> v1 default, 2.0 B/elem).</summary>
    Fp16 = 0,

    /// <summary>Symmetric per-row 8-bit integer embeddings + FP16 row scale (<c>.lb2m</c> v2, ~1.0 B/elem, ~2x smaller, cos &gt;= 0.9999).</summary>
    Q8PerRow = 1
}

/// <summary>
/// Symmetric per-row <c>Q8_0</c>-style quantized embedding / tied LM-head matrix
/// (<c>sbyte[VocabSize * HiddenSize]</c> + <c>Half[VocabSize]</c> per-row scale).
/// Cuts 151,936-vocab embedding payloads by ~2x while preserving cosine similarity &gt;= 0.9999.
/// </summary>
public sealed class LittleBit2QuantizedEmbeddings
{
    public int VocabSize { get; }
    public int HiddenSize { get; }
    public sbyte[] QuantizedRows { get; }
    public Half[] RowScales { get; }

    public long PackedByteSize => (long)QuantizedRows.Length + (long)RowScales.Length * 2L;

    public LittleBit2QuantizedEmbeddings(int vocabSize, int hiddenSize, sbyte[] quantizedRows, Half[] rowScales)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenSize);
        ArgumentNullException.ThrowIfNull(quantizedRows);
        ArgumentNullException.ThrowIfNull(rowScales);

        long expectedElems = (long)vocabSize * hiddenSize;
        if (quantizedRows.Length != expectedElems)
            throw new ArgumentException($"QuantizedRows length ({quantizedRows.Length}) != {expectedElems}.", nameof(quantizedRows));
        if (rowScales.Length != vocabSize)
            throw new ArgumentException($"RowScales length ({rowScales.Length}) != {vocabSize}.", nameof(rowScales));

        for (int i = 0; i < rowScales.Length; i++)
        {
            float s = (float)rowScales[i];
            if (!float.IsFinite(s) || s < 0f)
                throw new InvalidDataException($"Invalid Q8 embedding scale at row {i}: {s}.");
        }

        VocabSize = vocabSize;
        HiddenSize = hiddenSize;
        QuantizedRows = quantizedRows;
        RowScales = rowScales;
    }

    public static LittleBit2QuantizedEmbeddings QuantizeFromFp16(ReadOnlySpan<Half> fp16Embeddings, int vocabSize, int hiddenSize)
    {
        long expected = (long)vocabSize * hiddenSize;
        if (fp16Embeddings.Length != expected)
            throw new ArgumentException($"FP16 embedding length ({fp16Embeddings.Length}) != {expected}.", nameof(fp16Embeddings));

        sbyte[] q = new sbyte[expected];
        Half[] scales = new Half[vocabSize];

        for (int v = 0; v < vocabSize; v++)
        {
            int rowOff = v * hiddenSize;
            float maxAbs = 0f;
            for (int j = 0; j < hiddenSize; j++)
            {
                float val = MathF.Abs((float)fp16Embeddings[rowOff + j]);
                if (val > maxAbs) maxAbs = val;
            }

            if (maxAbs <= 0f)
            {
                scales[v] = (Half)0f;
                continue;
            }

            float scale = maxAbs / 127.0f;
            Half scaleHalf = (Half)scale;
            float effScale = (float)scaleHalf;
            if (effScale <= 0f) effScale = scale;
            scales[v] = scaleHalf;
            float invScale = 1.0f / effScale;

            for (int j = 0; j < hiddenSize; j++)
            {
                int qi = (int)MathF.Round((float)fp16Embeddings[rowOff + j] * invScale);
                q[rowOff + j] = (sbyte)Math.Clamp(qi, -127, 127);
            }
        }

        return new LittleBit2QuantizedEmbeddings(vocabSize, hiddenSize, q, scales);
    }

    public static LittleBit2QuantizedEmbeddings QuantizeFromFp32(ReadOnlySpan<float> fp32Embeddings, int vocabSize, int hiddenSize)
    {
        long expected = (long)vocabSize * hiddenSize;
        if (fp32Embeddings.Length != expected)
            throw new ArgumentException($"FP32 embedding length ({fp32Embeddings.Length}) != {expected}.", nameof(fp32Embeddings));

        sbyte[] q = new sbyte[expected];
        Half[] scales = new Half[vocabSize];

        for (int v = 0; v < vocabSize; v++)
        {
            int rowOff = v * hiddenSize;
            float maxAbs = 0f;
            for (int j = 0; j < hiddenSize; j++)
            {
                float val = MathF.Abs(fp32Embeddings[rowOff + j]);
                if (val > maxAbs) maxAbs = val;
            }

            if (maxAbs <= 0f)
            {
                scales[v] = (Half)0f;
                continue;
            }

            float scale = maxAbs / 127.0f;
            Half scaleHalf = (Half)scale;
            float effScale = (float)scaleHalf;
            if (effScale <= 0f) effScale = scale;
            scales[v] = scaleHalf;
            float invScale = 1.0f / effScale;

            for (int j = 0; j < hiddenSize; j++)
            {
                int qi = (int)MathF.Round(fp32Embeddings[rowOff + j] * invScale);
                q[rowOff + j] = (sbyte)Math.Clamp(qi, -127, 127);
            }
        }

        return new LittleBit2QuantizedEmbeddings(vocabSize, hiddenSize, q, scales);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void LookupRow(int tokenId, Span<float> dst)
    {
        if ((uint)tokenId >= (uint)VocabSize)
            throw new ArgumentOutOfRangeException(nameof(tokenId));
        if (dst.Length < HiddenSize)
            throw new ArgumentException($"dst length ({dst.Length}) < HiddenSize ({HiddenSize}).", nameof(dst));

        float scale = (float)RowScales[tokenId];
        int off = tokenId * HiddenSize;
        sbyte[] rows = QuantizedRows;
        for (int i = 0; i < HiddenSize; i++)
            dst[i] = rows[off + i] * scale;
    }

    public unsafe void ComputeLmHead(ReadOnlySpan<float> hNorm, Span<float> logitsOut)
    {
        if (hNorm.Length < HiddenSize)
            throw new ArgumentException($"hNorm length ({hNorm.Length}) < HiddenSize ({HiddenSize}).", nameof(hNorm));
        if (logitsOut.Length < VocabSize)
            throw new ArgumentException($"logitsOut length ({logitsOut.Length}) < VocabSize ({VocabSize}).", nameof(logitsOut));

        fixed (sbyte* pQ = QuantizedRows)
        fixed (Half* pScales = RowScales)
        fixed (float* pH = hNorm)
        fixed (float* pOut = logitsOut)
        {
            nint qAddr = (nint)pQ;
            nint sAddr = (nint)pScales;
            nint hAddr = (nint)pH;
            nint outAddr = (nint)pOut;

            int workers = Math.Max(1, Math.Min(Environment.ProcessorCount, VocabSize / 256));
            if (workers == 1 || VocabSize < 1024)
            {
                ComputeRange(pQ, pScales, pH, HiddenSize, pOut, 0, VocabSize);
                return;
            }

            int chunk = (VocabSize + workers - 1) / workers;
            Parallel.For(0, workers, w =>
            {
                int start = w * chunk;
                int end = Math.Min(VocabSize, start + chunk);
                ComputeRange((sbyte*)qAddr, (Half*)sAddr, (float*)hAddr, HiddenSize, (float*)outAddr, start, end);
            });
        }
    }

    private static unsafe void ComputeRange(sbyte* pQ, Half* pScales, float* pH, int hidden, float* pOut, int start, int end)
    {
        float[] rowBuf = ArrayPool<float>.Shared.Rent(hidden);
        try
        {
            ReadOnlySpan<float> hSpan = new(pH, hidden);
            Span<float> rSpan = rowBuf.AsSpan(0, hidden);
            for (int v = start; v < end; v++)
            {
                sbyte* row = pQ + (long)v * hidden;
                for (int i = 0; i < hidden; i++)
                    rowBuf[i] = row[i];
                pOut[v] = TensorPrimitives.Dot(rSpan, hSpan) * (float)pScales[v];
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rowBuf);
        }
    }
}

/// <summary>
/// Complete multi-layer sub-1-bit <c>.lb2m</c> v1/v2 model bundle (tied FP16 or per-row Q8 embeddings,
/// FP32 RMSNorms, and all <c>7 * NumLayers</c> CRC-32-verified <see cref="LittleBit2Linear"/> layers).
/// </summary>
public sealed class LittleBit2ModelBundle
{
    public const uint Lb2mMagic = 0x4D32424Cu; // "LB2M"
    public const uint Lb2mVersion = 1u;
    public const uint Lb2mVersionV2 = 2u;
    public const int HeaderByteSize = 64;

    public LittleBit2ModelConfig Config { get; }
    public LittleBit2EmbeddingFormat EmbeddingFormat { get; }
    public Half[] EmbedTokens { get; }
    public LittleBit2QuantizedEmbeddings? QuantizedEmbeddings { get; }
    public float[] FinalNorm { get; }
    public LittleBit2TransformerLayer[] Layers { get; }

    public long EmbeddingPackedBytes =>
        EmbeddingFormat == LittleBit2EmbeddingFormat.Q8PerRow && QuantizedEmbeddings is not null
            ? QuantizedEmbeddings.PackedByteSize
            : (long)EmbedTokens.Length * 2L;

    public long TotalLinearPackedBytes
    {
        get
        {
            long sum = 0;
            for (int i = 0; i < Layers.Length; i++) sum += Layers[i].TotalLinearPackedBytes;
            return sum;
        }
    }

    public LittleBit2ModelBundle(
        LittleBit2ModelConfig config,
        Half[] embedTokens,
        float[] finalNorm,
        LittleBit2TransformerLayer[] layers)
    {
        ArgumentNullException.ThrowIfNull(config);
        config.Validate();
        ArgumentNullException.ThrowIfNull(embedTokens);
        ArgumentNullException.ThrowIfNull(finalNorm);
        ArgumentNullException.ThrowIfNull(layers);

        long expectedEmbed = (long)config.VocabSize * config.HiddenSize;
        if (embedTokens.Length != expectedEmbed)
            throw new ArgumentException($"EmbedTokens length ({embedTokens.Length}) != {expectedEmbed}.", nameof(embedTokens));
        if (finalNorm.Length != config.HiddenSize)
            throw new ArgumentException($"FinalNorm length ({finalNorm.Length}) != {config.HiddenSize}.", nameof(finalNorm));
        if (layers.Length != config.NumLayers)
            throw new ArgumentException($"Layers count ({layers.Length}) != {config.NumLayers}.", nameof(layers));

        Config = config;
        EmbeddingFormat = LittleBit2EmbeddingFormat.Fp16;
        EmbedTokens = embedTokens;
        QuantizedEmbeddings = null;
        FinalNorm = finalNorm;
        Layers = layers;
    }

    public LittleBit2ModelBundle(
        LittleBit2ModelConfig config,
        LittleBit2QuantizedEmbeddings quantizedEmbeddings,
        float[] finalNorm,
        LittleBit2TransformerLayer[] layers)
    {
        ArgumentNullException.ThrowIfNull(config);
        config.Validate();
        ArgumentNullException.ThrowIfNull(quantizedEmbeddings);
        ArgumentNullException.ThrowIfNull(finalNorm);
        ArgumentNullException.ThrowIfNull(layers);

        if (quantizedEmbeddings.VocabSize != config.VocabSize || quantizedEmbeddings.HiddenSize != config.HiddenSize)
            throw new ArgumentException($"QuantizedEmbeddings shape [{quantizedEmbeddings.VocabSize}x{quantizedEmbeddings.HiddenSize}] != [{config.VocabSize}x{config.HiddenSize}].", nameof(quantizedEmbeddings));
        if (finalNorm.Length != config.HiddenSize)
            throw new ArgumentException($"FinalNorm length ({finalNorm.Length}) != {config.HiddenSize}.", nameof(finalNorm));
        if (layers.Length != config.NumLayers)
            throw new ArgumentException($"Layers count ({layers.Length}) != {config.NumLayers}.", nameof(layers));

        Config = config;
        EmbeddingFormat = LittleBit2EmbeddingFormat.Q8PerRow;
        EmbedTokens = Array.Empty<Half>();
        QuantizedEmbeddings = quantizedEmbeddings;
        FinalNorm = finalNorm;
        Layers = layers;
    }

    /// <summary>
    /// Converts an FP16 (<c>.lb2m</c> v1) bundle into a compact <c>.lb2m</c> v2 bundle using
    /// per-row symmetric <c>Q8_0</c> quantized embeddings (~2x smaller embedding payload).
    /// </summary>
    public LittleBit2ModelBundle ToQ8Embeddings()
    {
        if (EmbeddingFormat == LittleBit2EmbeddingFormat.Q8PerRow && QuantizedEmbeddings is not null)
            return this;
        var qEmb = LittleBit2QuantizedEmbeddings.QuantizeFromFp16(EmbedTokens, Config.VocabSize, Config.HiddenSize);
        return new LittleBit2ModelBundle(Config, qEmb, FinalNorm, Layers);
    }

    public void SaveLb2m(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string tmp = $"{filePath}.{Guid.NewGuid():N}.tmp";
        try
        {
            using (var fs = File.Create(tmp))
            {
                WriteLb2m(fs);
                fs.Flush(true);
            }
            File.Move(tmp, filePath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
            throw;
        }
    }

    public void WriteLb2m(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        bool isV2 = EmbeddingFormat != LittleBit2EmbeddingFormat.Fp16;
        Span<byte> header = stackalloc byte[HeaderByteSize];
        header.Clear();
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(0, 4), Lb2mMagic);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(4, 4), isV2 ? Lb2mVersionV2 : Lb2mVersion);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(8, 4), Config.VocabSize);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(12, 4), Config.HiddenSize);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(16, 4), Config.IntermediateSize);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(20, 4), Config.NumLayers);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(24, 4), Config.NumHeads);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(28, 4), Config.NumKvHeads);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(32, 4), Config.HeadDim);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(36, 4), Config.EosTokenId);
        BinaryPrimitives.WriteSingleLittleEndian(header.Slice(40, 4), Config.RmsNormEps);
        BinaryPrimitives.WriteSingleLittleEndian(header.Slice(44, 4), Config.RopeTheta);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(48, 4), Config.TieWordEmbeddings ? 1 : 0);
        if (isV2)
            BinaryPrimitives.WriteInt32LittleEndian(header.Slice(52, 4), (int)EmbeddingFormat);
        stream.Write(header);

        if (EmbeddingFormat == LittleBit2EmbeddingFormat.Q8PerRow && QuantizedEmbeddings is not null)
        {
            WriteHalfArray(stream, QuantizedEmbeddings.RowScales);
            stream.Write(MemoryMarshal.AsBytes(QuantizedEmbeddings.QuantizedRows.AsSpan()));
        }
        else
        {
            WriteHalfArray(stream, EmbedTokens);
        }
        WriteFloatArray(stream, FinalNorm);

        Span<byte> lenBuf = stackalloc byte[4];
        for (int l = 0; l < Layers.Length; l++)
        {
            var layer = Layers[l];
            WriteFloatArray(stream, layer.InputLayerNorm);
            WriteFloatArray(stream, layer.PostAttentionLayerNorm);

            WriteProjection(stream, layer.QProj, lenBuf);
            WriteProjection(stream, layer.KProj, lenBuf);
            WriteProjection(stream, layer.VProj, lenBuf);
            WriteProjection(stream, layer.OProj, lenBuf);
            WriteProjection(stream, layer.GateProj, lenBuf);
            WriteProjection(stream, layer.UpProj, lenBuf);
            WriteProjection(stream, layer.DownProj, lenBuf);
        }
    }

    public static LittleBit2ModelBundle LoadLb2m(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        if (!File.Exists(filePath))
            throw new FileNotFoundException($"LB2M model bundle not found: {filePath}", filePath);

        using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1 << 20);
        return ReadLb2m(fs);
    }

    public static LittleBit2ModelBundle ReadLb2m(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        Span<byte> header = stackalloc byte[HeaderByteSize];
        ReadExact(stream, header, "LB2M header");

        uint magic = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(0, 4));
        if (magic != Lb2mMagic)
            throw new InvalidDataException($"Invalid LB2M magic: 0x{magic:X8}.");
        uint version = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(4, 4));
        if (version != Lb2mVersion && version != Lb2mVersionV2)
            throw new InvalidDataException($"Unsupported LB2M version: {version}.");

        LittleBit2EmbeddingFormat embFmt = LittleBit2EmbeddingFormat.Fp16;
        if (version == Lb2mVersionV2)
        {
            int rawFmt = BinaryPrimitives.ReadInt32LittleEndian(header.Slice(52, 4));
            if (rawFmt != (int)LittleBit2EmbeddingFormat.Fp16 && rawFmt != (int)LittleBit2EmbeddingFormat.Q8PerRow)
                throw new InvalidDataException($"Unsupported LB2M v2 embedding format: {rawFmt}.");
            embFmt = (LittleBit2EmbeddingFormat)rawFmt;
        }

        var cfg = new LittleBit2ModelConfig(
            VocabSize: BinaryPrimitives.ReadInt32LittleEndian(header.Slice(8, 4)),
            HiddenSize: BinaryPrimitives.ReadInt32LittleEndian(header.Slice(12, 4)),
            IntermediateSize: BinaryPrimitives.ReadInt32LittleEndian(header.Slice(16, 4)),
            NumLayers: BinaryPrimitives.ReadInt32LittleEndian(header.Slice(20, 4)),
            NumHeads: BinaryPrimitives.ReadInt32LittleEndian(header.Slice(24, 4)),
            NumKvHeads: BinaryPrimitives.ReadInt32LittleEndian(header.Slice(28, 4)),
            HeadDim: BinaryPrimitives.ReadInt32LittleEndian(header.Slice(32, 4)),
            EosTokenId: BinaryPrimitives.ReadInt32LittleEndian(header.Slice(36, 4)),
            RmsNormEps: BinaryPrimitives.ReadSingleLittleEndian(header.Slice(40, 4)),
            RopeTheta: BinaryPrimitives.ReadSingleLittleEndian(header.Slice(44, 4)),
            TieWordEmbeddings: BinaryPrimitives.ReadInt32LittleEndian(header.Slice(48, 4)) != 0);
        cfg.Validate();

        int embedElems = checked(cfg.VocabSize * cfg.HiddenSize);
        Half[]? embedFp16 = null;
        LittleBit2QuantizedEmbeddings? embedQ8 = null;
        if (embFmt == LittleBit2EmbeddingFormat.Q8PerRow)
        {
            Half[] rowScales = ReadHalfArray(stream, cfg.VocabSize);
            sbyte[] qRows = new sbyte[embedElems];
            ReadExact(stream, MemoryMarshal.AsBytes(qRows.AsSpan()), "Q8 embedding rows");
            embedQ8 = new LittleBit2QuantizedEmbeddings(cfg.VocabSize, cfg.HiddenSize, qRows, rowScales);
        }
        else
        {
            embedFp16 = ReadHalfArray(stream, embedElems);
        }
        float[] finalNorm = ReadFloatArray(stream, cfg.HiddenSize);

        var layers = new LittleBit2TransformerLayer[cfg.NumLayers];
        Span<byte> lenBuf = stackalloc byte[4];
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            float[] inNorm = ReadFloatArray(stream, cfg.HiddenSize);
            float[] postNorm = ReadFloatArray(stream, cfg.HiddenSize);

            var q = ReadProjection(stream, lenBuf, cfg.HiddenSize, cfg.HiddenSize, $"L{l}.q_proj");
            var k = ReadProjection(stream, lenBuf, cfg.KvDim, cfg.HiddenSize, $"L{l}.k_proj");
            var v = ReadProjection(stream, lenBuf, cfg.KvDim, cfg.HiddenSize, $"L{l}.v_proj");
            var o = ReadProjection(stream, lenBuf, cfg.HiddenSize, cfg.HiddenSize, $"L{l}.o_proj");
            var gate = ReadProjection(stream, lenBuf, cfg.IntermediateSize, cfg.HiddenSize, $"L{l}.gate_proj");
            var up = ReadProjection(stream, lenBuf, cfg.IntermediateSize, cfg.HiddenSize, $"L{l}.up_proj");
            var down = ReadProjection(stream, lenBuf, cfg.HiddenSize, cfg.IntermediateSize, $"L{l}.down_proj");

            layers[l] = new LittleBit2TransformerLayer(inNorm, postNorm, q, k, v, o, gate, up, down);
        }

        return embFmt == LittleBit2EmbeddingFormat.Q8PerRow
            ? new LittleBit2ModelBundle(cfg, embedQ8!, finalNorm, layers)
            : new LittleBit2ModelBundle(cfg, embedFp16!, finalNorm, layers);
    }

    private static void WriteProjection(Stream stream, LittleBit2Linear proj, Span<byte> lenBuf)
    {
        byte[] blob = proj.ToLb2Bytes(includeCrc32: true);
        BinaryPrimitives.WriteUInt32LittleEndian(lenBuf, (uint)blob.Length);
        stream.Write(lenBuf);
        stream.Write(blob);
    }

    private static LittleBit2Linear ReadProjection(Stream stream, Span<byte> lenBuf, int expectedRows, int expectedCols, string name)
    {
        ReadExact(stream, lenBuf, $"{name} length");
        uint byteLen = BinaryPrimitives.ReadUInt32LittleEndian(lenBuf);
        if (byteLen < LittleBit2Linear.Lb2HeaderByteSize || byteLen > 128u * 1024u * 1024u)
            throw new InvalidDataException($"Invalid LB2 projection blob length ({byteLen} B) for {name}.");

        byte[] buf = ArrayPool<byte>.Shared.Rent((int)byteLen);
        try
        {
            ReadExact(stream, buf.AsSpan(0, (int)byteLen), $"{name} payload");
            LittleBit2Linear linear = LittleBit2Linear.FromLb2Bytes(buf.AsSpan(0, (int)byteLen));
            if (linear.Rows != expectedRows || linear.Cols != expectedCols)
                throw new InvalidDataException($"Projection {name} shape mismatch: expected [{expectedRows}x{expectedCols}], got [{linear.Rows}x{linear.Cols}].");
            return linear;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buf);
        }
    }

    private static void WriteHalfArray(Stream stream, Half[] values)
    {
        if (BitConverter.IsLittleEndian)
        {
            stream.Write(MemoryMarshal.AsBytes(values.AsSpan()));
            return;
        }
        Span<byte> buf = stackalloc byte[2];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(buf, BitConverter.HalfToUInt16Bits(values[i]));
            stream.Write(buf);
        }
    }

    private static Half[] ReadHalfArray(Stream stream, int count)
    {
        Half[] dst = new Half[count];
        if (BitConverter.IsLittleEndian)
        {
            ReadExact(stream, MemoryMarshal.AsBytes(dst.AsSpan()), "Half array");
            return dst;
        }
        byte[] raw = new byte[checked(count * 2)];
        ReadExact(stream, raw, "Half array");
        for (int i = 0; i < count; i++)
            dst[i] = BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2, 2)));
        return dst;
    }

    private static void WriteFloatArray(Stream stream, float[] values)
    {
        if (BitConverter.IsLittleEndian)
        {
            stream.Write(MemoryMarshal.AsBytes(values.AsSpan()));
            return;
        }
        Span<byte> buf = stackalloc byte[4];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(buf, values[i]);
            stream.Write(buf);
        }
    }

    private static float[] ReadFloatArray(Stream stream, int count)
    {
        float[] dst = new float[count];
        if (BitConverter.IsLittleEndian)
        {
            ReadExact(stream, MemoryMarshal.AsBytes(dst.AsSpan()), "Float array");
            return dst;
        }
        byte[] raw = new byte[checked(count * 4)];
        ReadExact(stream, raw, "Float array");
        for (int i = 0; i < count; i++)
            dst[i] = BinaryPrimitives.ReadSingleLittleEndian(raw.AsSpan(i * 4, 4));
        return dst;
    }

    private static void ReadExact(Stream stream, Span<byte> dst, string label)
    {
        int read = stream.ReadAtLeast(dst, dst.Length, throwOnEndOfStream: false);
        if (read < dst.Length)
            throw new InvalidDataException($"Unexpected EOF reading {label}: expected {dst.Length} B, got {read} B.");
    }
}

/// <summary>
/// Zero-reflection Native AOT UTF-8 token decoder loaded from <c>vocab.bin</c>.
/// </summary>
public sealed class LittleBit2VocabTable
{
    private readonly string[] _pieces;

    public int VocabSize => _pieces.Length;

    public LittleBit2VocabTable(string[] pieces)
    {
        _pieces = pieces ?? throw new ArgumentNullException(nameof(pieces));
    }

    public string DecodeToken(int tokenId) =>
        (uint)tokenId < (uint)_pieces.Length ? _pieces[tokenId] : string.Empty;

    public string Decode(ReadOnlySpan<int> tokenIds)
    {
        var sb = new StringBuilder(tokenIds.Length * 4);
        for (int i = 0; i < tokenIds.Length; i++)
            sb.Append(DecodeToken(tokenIds[i]));
        return sb.ToString();
    }

    public void Save(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        using var fs = File.Create(filePath);
        using var bw = new BinaryWriter(fs, Encoding.UTF8);
        bw.Write(_pieces.Length);
        for (int i = 0; i < _pieces.Length; i++)
        {
            byte[] utf8 = Encoding.UTF8.GetBytes(_pieces[i] ?? string.Empty);
            bw.Write((ushort)Math.Min(utf8.Length, ushort.MaxValue));
            bw.Write(utf8, 0, Math.Min(utf8.Length, ushort.MaxValue));
        }
    }

    public static LittleBit2VocabTable Load(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        using var fs = File.OpenRead(filePath);
        using var br = new BinaryReader(fs, Encoding.UTF8);
        int count = br.ReadInt32();
        if (count <= 0 || count > 2_000_000)
            throw new InvalidDataException($"Invalid vocab.bin size: {count}.");
        string[] pieces = new string[count];
        for (int i = 0; i < count; i++)
        {
            ushort len = br.ReadUInt16();
            byte[] bytes = br.ReadBytes(len);
            if (bytes.Length != len)
                throw new InvalidDataException($"Truncated vocab.bin entry at token {i}.");
            pieces[i] = Encoding.UTF8.GetString(bytes);
        }
        return new LittleBit2VocabTable(pieces);
    }
}

/// <summary>
/// Telemetry and output payload from a <see cref="LittleBit2QwenRunner"/> generation pass.
/// </summary>
public sealed record LittleBit2GenerationResult(
    int[] GeneratedTokenIds,
    string GeneratedText,
    double PrefillMs,
    double DecodeMs,
    double DecodeTokensPerSecond,
    int[] Step0TopIds,
    float[] Step0TopLogits);

/// <summary>
/// Pure .NET 10 Native AOT CPU autoregressive Transformer inference engine for <c>.lb2m</c> sub-1-bit models
/// (Qwen2.5 / Llama architecture: Pre-RMSNorm, Split-Half RoPE, GQA KV-cache, SwiGLU MLP, tied FP16 LM-head).
/// </summary>
public sealed class LittleBit2QwenRunner
{
    private readonly LittleBit2ModelBundle _bundle;
    private readonly LittleBit2VocabTable? _vocab;
    private readonly int _maxSeqLen;
    private readonly float[] _ropeCos;  // [maxSeqLen * (headDim / 2)]
    private readonly float[] _ropeSin;  // [maxSeqLen * (headDim / 2)]
    private readonly float[] _kCache;   // [numLayers * maxSeqLen * kvDim]
    private readonly float[] _vCache;   // [numLayers * maxSeqLen * kvDim]

    // Reusable zero-GC working buffers
    private readonly float[] _x;
    private readonly float[] _xNorm;
    private readonly float[] _q;
    private readonly float[] _k;
    private readonly float[] _v;
    private readonly float[] _attnOut;
    private readonly float[] _oOut;
    private readonly float[] _gate;
    private readonly float[] _up;
    private readonly float[] _mlpOut;
    private readonly float[] _scores;
    private readonly float[] _logits;

    public LittleBit2ModelBundle Bundle => _bundle;
    public int MaxSeqLen => _maxSeqLen;

    public LittleBit2QwenRunner(LittleBit2ModelBundle bundle, LittleBit2VocabTable? vocab = null, int maxSeqLen = 512)
    {
        _bundle = bundle ?? throw new ArgumentNullException(nameof(bundle));
        _vocab = vocab;
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSeqLen);
        _maxSeqLen = maxSeqLen;

        var c = bundle.Config;
        int halfDim = c.HeadDim / 2;
        _ropeCos = new float[checked(maxSeqLen * halfDim)];
        _ropeSin = new float[checked(maxSeqLen * halfDim)];
        PrecomputeRope(maxSeqLen, c.HeadDim, c.RopeTheta, _ropeCos, _ropeSin);

        _kCache = new float[checked((long)c.NumLayers * maxSeqLen * c.KvDim)];
        _vCache = new float[checked((long)c.NumLayers * maxSeqLen * c.KvDim)];

        _x = new float[c.HiddenSize];
        _xNorm = new float[c.HiddenSize];
        _q = new float[c.HiddenSize];
        _k = new float[c.KvDim];
        _v = new float[c.KvDim];
        _attnOut = new float[c.HiddenSize];
        _oOut = new float[c.HiddenSize];
        _gate = new float[c.IntermediateSize];
        _up = new float[c.IntermediateSize];
        _mlpOut = new float[c.HiddenSize];
        _scores = new float[maxSeqLen];
        _logits = new float[c.VocabSize];
    }

    public void ResetKvCache()
    {
        Array.Clear(_kCache);
        Array.Clear(_vCache);
    }

    /// <summary>
    /// Executes one full forward step for <paramref name="tokenId"/> at <paramref name="position"/>,
    /// updating KV-cache and optionally computing full vocabulary <paramref name="logitsOut"/>.
    /// </summary>
    public void ForwardToken(
        int tokenId,
        int position,
        Span<float> logitsOut,
        bool computeLogits = true,
        LittleBit2InferenceKernelMode kernelMode = LittleBit2InferenceKernelMode.SignXor)
    {
        var c = _bundle.Config;
        if ((uint)tokenId >= (uint)c.VocabSize)
            throw new ArgumentOutOfRangeException(nameof(tokenId), tokenId, $"Token ID must be in [0, {c.VocabSize}).");
        if ((uint)position >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(position), position, $"Position must be in [0, {_maxSeqLen}).");
        if (computeLogits && logitsOut.Length < c.VocabSize)
            throw new ArgumentException($"logitsOut length ({logitsOut.Length}) < VocabSize ({c.VocabSize}).", nameof(logitsOut));

        int hidden = c.HiddenSize;
        int kvDim = c.KvDim;
        int headDim = c.HeadDim;
        int halfDim = headDim / 2;
        int headsPerKv = c.NumHeads / c.NumKvHeads;
        float invSqrtD = 1.0f / MathF.Sqrt(headDim);

        // 1. Embedding lookup (FP16 or Q8PerRow -> FP32)
        if (_bundle.EmbeddingFormat == LittleBit2EmbeddingFormat.Q8PerRow && _bundle.QuantizedEmbeddings is not null)
        {
            _bundle.QuantizedEmbeddings.LookupRow(tokenId, _x);
        }
        else
        {
            int embOff = tokenId * hidden;
            Half[] embed = _bundle.EmbedTokens;
            for (int i = 0; i < hidden; i++)
                _x[i] = (float)embed[embOff + i];
        }

        int ropeOff = position * halfDim;
        ReadOnlySpan<float> cosRow = _ropeCos.AsSpan(ropeOff, halfDim);
        ReadOnlySpan<float> sinRow = _ropeSin.AsSpan(ropeOff, halfDim);

        // 2. Decoder layers
        for (int l = 0; l < c.NumLayers; l++)
        {
            LittleBit2TransformerLayer layer = _bundle.Layers[l];

            RmsNorm(_x, layer.InputLayerNorm, c.RmsNormEps, _xNorm);

            RunLinear(layer.QProj, _xNorm, _q, kernelMode);
            RunLinear(layer.KProj, _xNorm, _k, kernelMode);
            RunLinear(layer.VProj, _xNorm, _v, kernelMode);

            ApplySplitHalfRope(_q, c.NumHeads, headDim, cosRow, sinRow);
            ApplySplitHalfRope(_k, c.NumKvHeads, headDim, cosRow, sinRow);

            // Store K, V in layer KV cache
            long layerBase = (long)l * _maxSeqLen * kvDim;
            long posOff = layerBase + (long)position * kvDim;
            _k.AsSpan().CopyTo(_kCache.AsSpan((int)posOff, kvDim));
            _v.AsSpan().CopyTo(_vCache.AsSpan((int)posOff, kvDim));

            // Grouped-Query Causal Self-Attention over t = 0..position
            int seqLen = position + 1;
            Array.Clear(_attnOut);
            for (int h = 0; h < c.NumHeads; h++)
            {
                int kvH = h / headsPerKv;
                ReadOnlySpan<float> qHead = _q.AsSpan(h * headDim, headDim);
                float maxScore = float.NegativeInfinity;

                for (int t = 0; t < seqLen; t++)
                {
                    int kOff = (int)(layerBase + (long)t * kvDim + kvH * headDim);
                    float s = TensorPrimitives.Dot(qHead, _kCache.AsSpan(kOff, headDim)) * invSqrtD;
                    _scores[t] = s;
                    if (s > maxScore) maxScore = s;
                }

                float sumExp = 0.0f;
                for (int t = 0; t < seqLen; t++)
                {
                    float e = MathF.Exp(_scores[t] - maxScore);
                    _scores[t] = e;
                    sumExp += e;
                }
                float invSum = 1.0f / Math.Max(sumExp, 1e-20f);

                Span<float> outHead = _attnOut.AsSpan(h * headDim, headDim);
                for (int t = 0; t < seqLen; t++)
                {
                    float w = _scores[t] * invSum;
                    int vOff = (int)(layerBase + (long)t * kvDim + kvH * headDim);
                    TensorPrimitives.MultiplyAdd(_vCache.AsSpan(vOff, headDim), w, outHead, outHead);
                }
            }

            RunLinear(layer.OProj, _attnOut, _oOut, kernelMode);
            TensorPrimitives.Add(_x, _oOut, _x);

            // Post-attention RMSNorm + SwiGLU MLP
            RmsNorm(_x, layer.PostAttentionLayerNorm, c.RmsNormEps, _xNorm);
            RunLinear(layer.GateProj, _xNorm, _gate, kernelMode);
            RunLinear(layer.UpProj, _xNorm, _up, kernelMode);

            int inter = c.IntermediateSize;
            for (int i = 0; i < inter; i++)
            {
                float g = _gate[i];
                _gate[i] = (g / (1.0f + MathF.Exp(-g))) * _up[i];
            }

            RunLinear(layer.DownProj, _gate, _mlpOut, kernelMode);
            TensorPrimitives.Add(_x, _mlpOut, _x);
        }

        if (!computeLogits)
            return;

        // 3. Final RMSNorm + Parallel Tied LM-Head (FP16 or Q8PerRow)
        RmsNorm(_x, _bundle.FinalNorm, c.RmsNormEps, _xNorm);
        if (_bundle.EmbeddingFormat == LittleBit2EmbeddingFormat.Q8PerRow && _bundle.QuantizedEmbeddings is not null)
        {
            _bundle.QuantizedEmbeddings.ComputeLmHead(_xNorm, logitsOut);
        }
        else
        {
            ComputeTiedLmHead(_bundle.EmbedTokens, _xNorm, c.VocabSize, hidden, logitsOut);
        }
    }

    /// <summary>
    /// Runs prefill + greedy autoregressive decoding on CPU, reporting exact prefill/decode timings,
    /// tokens/sec, top-8 step-0 logits, and decoded text.
    /// </summary>
    public LittleBit2GenerationResult GenerateGreedy(
        ReadOnlySpan<int> promptTokenIds,
        int maxNewTokens = 64,
        LittleBit2InferenceKernelMode kernelMode = LittleBit2InferenceKernelMode.SignXor)
    {
        if (promptTokenIds.IsEmpty)
            throw new ArgumentException("Prompt token IDs must be non-empty.", nameof(promptTokenIds));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxNewTokens);
        if (promptTokenIds.Length + maxNewTokens > _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(maxNewTokens), $"prompt ({promptTokenIds.Length}) + maxNewTokens ({maxNewTokens}) exceeds MaxSeqLen ({_maxSeqLen}).");

        ResetKvCache();

        var swPrefill = Stopwatch.StartNew();
        for (int i = 0; i < promptTokenIds.Length - 1; i++)
            ForwardToken(promptTokenIds[i], i, Span<float>.Empty, computeLogits: false, kernelMode: kernelMode);
        ForwardToken(promptTokenIds[^1], promptTokenIds.Length - 1, _logits, computeLogits: true, kernelMode: kernelMode);
        swPrefill.Stop();

        ExtractTopK(_logits, 8, out int[] topIds, out float[] topLogits);

        int[] generated = new int[maxNewTokens];
        int genCount = 0;
        int nextTok = topIds[0];
        int eos = _bundle.Config.EosTokenId;

        var swDecode = Stopwatch.StartNew();
        for (int step = 0; step < maxNewTokens; step++)
        {
            if (nextTok == eos)
                break;
            generated[genCount++] = nextTok;
            if (step + 1 == maxNewTokens)
                break;

            int pos = promptTokenIds.Length + step;
            ForwardToken(nextTok, pos, _logits, computeLogits: true, kernelMode: kernelMode);
            nextTok = ArgMax(_logits);
        }
        swDecode.Stop();

        int[] trimmed = generated.AsSpan(0, genCount).ToArray();
        string text = _vocab is not null ? _vocab.Decode(trimmed) : string.Empty;
        double decodeSec = swDecode.Elapsed.TotalSeconds;
        double tps = genCount > 1 && decodeSec > 1e-6 ? (genCount - 1) / decodeSec : 0.0;

        return new LittleBit2GenerationResult(
            trimmed,
            text,
            swPrefill.Elapsed.TotalMilliseconds,
            swDecode.Elapsed.TotalMilliseconds,
            tps,
            topIds,
            topLogits);
    }

    /// <summary>
    /// Runs prefill + temperature/top-p/repetition-penalized autoregressive decoding on CPU
    /// (deterministic given <paramref name="seed"/>).
    /// </summary>
    public LittleBit2GenerationResult GenerateSampled(
        ReadOnlySpan<int> promptTokenIds,
        int maxNewTokens = 64,
        float temperature = 0.7f,
        float topP = 0.9f,
        float repetitionPenalty = 1.2f,
        int seed = 42,
        LittleBit2InferenceKernelMode kernelMode = LittleBit2InferenceKernelMode.SignXor)
    {
        if (promptTokenIds.IsEmpty)
            throw new ArgumentException("Prompt token IDs must be non-empty.", nameof(promptTokenIds));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxNewTokens);
        if (promptTokenIds.Length + maxNewTokens > _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(maxNewTokens), $"prompt ({promptTokenIds.Length}) + maxNewTokens ({maxNewTokens}) exceeds MaxSeqLen ({_maxSeqLen}).");
        if (!float.IsFinite(temperature) || temperature <= 0f)
            throw new ArgumentOutOfRangeException(nameof(temperature));
        if (!float.IsFinite(topP) || topP <= 0f || topP > 1f)
            throw new ArgumentOutOfRangeException(nameof(topP));
        if (!float.IsFinite(repetitionPenalty) || repetitionPenalty < 1f)
            throw new ArgumentOutOfRangeException(nameof(repetitionPenalty));

        ResetKvCache();
        var rng = new Random(seed);
        int[] history = new int[promptTokenIds.Length + maxNewTokens];
        promptTokenIds.CopyTo(history);
        int histLen = promptTokenIds.Length;

        var swPrefill = Stopwatch.StartNew();
        for (int i = 0; i < promptTokenIds.Length - 1; i++)
            ForwardToken(promptTokenIds[i], i, Span<float>.Empty, computeLogits: false, kernelMode: kernelMode);
        ForwardToken(promptTokenIds[^1], promptTokenIds.Length - 1, _logits, computeLogits: true, kernelMode: kernelMode);
        swPrefill.Stop();

        ExtractTopK(_logits, 8, out int[] topIds, out float[] topLogits);

        int[] generated = new int[maxNewTokens];
        int genCount = 0;
        int eos = _bundle.Config.EosTokenId;
        int nextTok = SampleToken(_logits, history.AsSpan(0, histLen), temperature, topP, repetitionPenalty, rng);

        var swDecode = Stopwatch.StartNew();
        for (int step = 0; step < maxNewTokens; step++)
        {
            if (nextTok == eos)
                break;
            generated[genCount++] = nextTok;
            history[histLen++] = nextTok;
            if (step + 1 == maxNewTokens)
                break;

            int pos = promptTokenIds.Length + step;
            ForwardToken(nextTok, pos, _logits, computeLogits: true, kernelMode: kernelMode);
            nextTok = SampleToken(_logits, history.AsSpan(0, histLen), temperature, topP, repetitionPenalty, rng);
        }
        swDecode.Stop();

        int[] trimmed = generated.AsSpan(0, genCount).ToArray();
        string text = _vocab is not null ? _vocab.Decode(trimmed) : string.Empty;
        double decodeSec = swDecode.Elapsed.TotalSeconds;
        double tps = genCount > 1 && decodeSec > 1e-6 ? (genCount - 1) / decodeSec : 0.0;

        return new LittleBit2GenerationResult(
            trimmed,
            text,
            swPrefill.Elapsed.TotalMilliseconds,
            swDecode.Elapsed.TotalMilliseconds,
            tps,
            topIds,
            topLogits);
    }

    private static int SampleToken(
        Span<float> logits,
        ReadOnlySpan<int> history,
        float temperature,
        float topP,
        float repetitionPenalty,
        Random rng)
    {
        if (repetitionPenalty > 1.0f)
        {
            for (int i = 0; i < history.Length; i++)
            {
                int id = history[i];
                if ((uint)id < (uint)logits.Length)
                {
                    float v = logits[id];
                    logits[id] = v > 0f ? v / repetitionPenalty : v * repetitionPenalty;
                }
            }
        }

        // Top-64 nucleus sampling (fast, O(V) selection with zero full-vocab sort!)
        const int TopK = 64;
        ExtractTopK(logits, TopK, out int[] ids, out float[] vals);
        float maxV = vals[0];
        double sum = 0.0;
        Span<double> probs = stackalloc double[ids.Length];
        for (int i = 0; i < ids.Length; i++)
        {
            double e = Math.Exp((vals[i] - maxV) / temperature);
            probs[i] = e;
            sum += e;
        }
        double inv = 1.0 / Math.Max(sum, 1e-30);
        double cum = 0.0;
        int cutoff = ids.Length;
        for (int i = 0; i < ids.Length; i++)
        {
            probs[i] *= inv;
            cum += probs[i];
            if (cum >= topP)
            {
                cutoff = i + 1;
                break;
            }
        }

        double norm = 0.0;
        for (int i = 0; i < cutoff; i++) norm += probs[i];
        double r = rng.NextDouble() * norm;
        double acc = 0.0;
        for (int i = 0; i < cutoff; i++)
        {
            acc += probs[i];
            if (r <= acc) return ids[i];
        }
        return ids[cutoff - 1];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void RunLinear(LittleBit2Linear layer, ReadOnlySpan<float> x, Span<float> y, LittleBit2InferenceKernelMode mode)
    {
        switch (mode)
        {
            case LittleBit2InferenceKernelMode.SignXor:
                layer.Forward(x, y);
                break;
            case LittleBit2InferenceKernelMode.BitPlane8Xnor:
                layer.ForwardBitPlaneXnor(x, y, bitPlanes: 8);
                break;
            case LittleBit2InferenceKernelMode.BitPlane10Xnor:
                layer.ForwardBitPlaneXnor(x, y, bitPlanes: 10);
                break;
            case LittleBit2InferenceKernelMode.BinaryXnor:
                layer.ForwardBinaryXnor(x, y);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(mode), mode, "Unsupported kernel mode.");
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void RmsNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, float eps, Span<float> dst)
    {
        float ss = TensorPrimitives.SumOfSquares(x);
        float invRms = 1.0f / MathF.Sqrt(ss / x.Length + eps);
        for (int i = 0; i < x.Length; i++)
            dst[i] = x[i] * invRms * weight[i];
    }

    private static void ApplySplitHalfRope(Span<float> vec, int numHeads, int headDim, ReadOnlySpan<float> cos, ReadOnlySpan<float> sin)
    {
        int half = headDim / 2;
        for (int h = 0; h < numHeads; h++)
        {
            int baseOff = h * headDim;
            for (int i = 0; i < half; i++)
            {
                float x1 = vec[baseOff + i];
                float x2 = vec[baseOff + half + i];
                float c = cos[i];
                float s = sin[i];
                vec[baseOff + i] = x1 * c - x2 * s;
                vec[baseOff + half + i] = x1 * s + x2 * c;
            }
        }
    }

    private static void PrecomputeRope(int maxSeqLen, int headDim, float theta, float[] cosOut, float[] sinOut)
    {
        int half = headDim / 2;
        double[] invFreq = new double[half];
        for (int i = 0; i < half; i++)
            invFreq[i] = 1.0 / Math.Pow(theta, (2.0 * i) / headDim);

        for (int pos = 0; pos < maxSeqLen; pos++)
        {
            int off = pos * half;
            for (int i = 0; i < half; i++)
            {
                double ang = pos * invFreq[i];
                cosOut[off + i] = (float)Math.Cos(ang);
                sinOut[off + i] = (float)Math.Sin(ang);
            }
        }
    }

    private static unsafe void ComputeTiedLmHead(Half[] embed, float[] hNorm, int vocabSize, int hidden, Span<float> logitsOut)
    {
        fixed (Half* pEmb = embed)
        fixed (float* pH = hNorm)
        fixed (float* pOut = logitsOut)
        {
            nint embAddr = (nint)pEmb;
            nint hAddr = (nint)pH;
            nint outAddr = (nint)pOut;

            int workers = Math.Max(1, Math.Min(Environment.ProcessorCount, vocabSize / 256));
            if (workers == 1 || vocabSize < 1024)
            {
                ComputeLmHeadRange(pEmb, pH, hidden, pOut, 0, vocabSize);
                return;
            }

            int chunk = (vocabSize + workers - 1) / workers;
            Parallel.For(0, workers, w =>
            {
                int start = w * chunk;
                int end = Math.Min(vocabSize, start + chunk);
                ComputeLmHeadRange((Half*)embAddr, (float*)hAddr, hidden, (float*)outAddr, start, end);
            });
        }
    }

    private static unsafe void ComputeLmHeadRange(Half* pEmb, float* pH, int hidden, float* pOut, int start, int end)
    {
        float[] rowBuf = ArrayPool<float>.Shared.Rent(hidden);
        try
        {
            ReadOnlySpan<float> hSpan = new(pH, hidden);
            Span<float> rSpan = rowBuf.AsSpan(0, hidden);
            for (int v = start; v < end; v++)
            {
                Half* row = pEmb + (long)v * hidden;
                for (int i = 0; i < hidden; i++)
                    rowBuf[i] = (float)row[i];
                pOut[v] = TensorPrimitives.Dot(rSpan, hSpan);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rowBuf);
        }
    }

    private static int ArgMax(ReadOnlySpan<float> values)
    {
        int bestIdx = 0;
        float bestVal = values[0];
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > bestVal)
            {
                bestVal = values[i];
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    private static void ExtractTopK(ReadOnlySpan<float> values, int k, out int[] topIds, out float[] topVals)
    {
        int n = Math.Min(k, values.Length);
        topIds = new int[n];
        topVals = new float[n];
        Array.Fill(topVals, float.NegativeInfinity);

        for (int i = 0; i < values.Length; i++)
        {
            float v = values[i];
            if (v <= topVals[n - 1])
                continue;
            int pos = n - 1;
            while (pos > 0 && v > topVals[pos - 1])
            {
                topVals[pos] = topVals[pos - 1];
                topIds[pos] = topIds[pos - 1];
                pos--;
            }
            topVals[pos] = v;
            topIds[pos] = i;
        }
    }
}
