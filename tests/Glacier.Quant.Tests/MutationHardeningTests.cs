namespace Glacier.Quant.Tests;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Quant.Affine;
using Glacier.Quant.Formats;
using Glacier.Quant.Kernels;
using Xunit;

public sealed class MutationHardeningTests : IDisposable
{
    private readonly string _tempDir;

    public MutationHardeningTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), "glacier_quant_mut_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_tempDir);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempDir))
                Directory.Delete(_tempDir, recursive: true);
        }
        catch
        {
            // Best-effort cleanup
        }
    }

    // -------------------------------------------------------------------------
    // BlockTypes
    // -------------------------------------------------------------------------

    [Fact]
    public unsafe void BlockTypes_SizesAndConstants_MatchSpecification()
    {
        Assert.Equal(32, BlockQ8_0.BlockSize);
        Assert.Equal(34, sizeof(BlockQ8_0));
        Assert.Equal(256, BlockQ4_K.BlockSize);
        Assert.Equal(144, sizeof(BlockQ4_K));
        Assert.Equal(64, BlockBinary1Bit.BlockSize);
        Assert.Equal(16, sizeof(BlockBinary1Bit));
    }

    // -------------------------------------------------------------------------
    // AffineQuantParams
    // -------------------------------------------------------------------------

    [Fact]
    public void AffineQuantParams_ValidationGuards_ThrowOnInvalidInputs()
    {
        Assert.Throws<ArgumentNullException>(() => new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, 0, null!, [0]));
        Assert.Throws<ArgumentNullException>(() => new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, 0, [1.0f], null!));
        Assert.Contains("empty", Assert.Throws<ArgumentException>(() => new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, 0, [], [])).Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("identical length", Assert.Throws<ArgumentException>(() => new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, 0, [1.0f, 2.0f], [0])).Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("non-negative", Assert.Throws<ArgumentOutOfRangeException>(() => new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, -1, [1.0f], [0])).Message, StringComparison.OrdinalIgnoreCase);
        Assert.Throws<ArgumentOutOfRangeException>(() => new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, 0, [0.0f], [0]));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, 0, [-1.0f], [0]));
        Assert.Contains("finite and positive", Assert.Throws<ArgumentOutOfRangeException>(() => new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, 0, [float.NaN], [0])).Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("outside", Assert.Throws<ArgumentOutOfRangeException>(() => new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, 0, [1.0f], [-128])).Message, StringComparison.OrdinalIgnoreCase);
        Assert.Throws<ArgumentOutOfRangeException>(() => new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, 0, [1.0f], [128]));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AffineQuantParams(AffineQuantDataType.UInt8, AffineQuantScheme.Asymmetric, 0, [1.0f], [-1]));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AffineQuantParams(AffineQuantDataType.UInt8, AffineQuantScheme.Asymmetric, 0, [1.0f], [256]));
        Assert.Throws<ArgumentOutOfRangeException>(() => AffineQuantParams.GetQuantBounds((AffineQuantDataType)99, AffineQuantScheme.Symmetric));
    }

    [Fact]
    public void AffineQuantParams_PerChannelAndMinMaxBoundaries()
    {
        var pc = new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, 1, [0.5f, 1.5f], [0, 1]);
        Assert.True(pc.IsPerChannel);
        Assert.Equal(1, pc.ChannelAxis);
        Assert.Equal(2, pc.ChannelCount);
        Assert.Equal(0.5f, pc.Scale);
        Assert.Equal(0, pc.ZeroPoint);
        Assert.Equal((-127, 127), (pc.QuantMin, pc.QuantMax));

        Assert.Contains("identical length", Assert.Throws<ArgumentException>(() => AffineQuantParams.FromMinMaxPerChannel([0f, 1f], [1f])).Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("positive", Assert.Throws<ArgumentException>(() => AffineQuantParams.FromMinMaxPerChannel([], [])).Message, StringComparison.OrdinalIgnoreCase);

        // Inverted min/max swaps cleanly.
        var swapped = AffineQuantParams.FromMinMax(12.7f, -12.7f, AffineQuantDataType.Int8, AffineQuantScheme.Symmetric);
        Assert.Equal(0.1f, swapped.Scale, precision: 5);
        Assert.Equal(0, swapped.ZeroPoint);

        // Tiny / zero symmetric range falls back to scale 1.0f; exact threshold 1e-12f also falls back.
        var tinySym = AffineQuantParams.FromMinMax(-1e-12f, 1e-12f, AffineQuantDataType.UInt8, AffineQuantScheme.Symmetric);
        Assert.Equal(1.0f, tinySym.Scale);
        Assert.Equal(128, tinySym.ZeroPoint);

        // Non-finite min/max replaced with 0.0f.
        var nonFin = AffineQuantParams.FromMinMax(float.NaN, float.PositiveInfinity, AffineQuantDataType.Int8, AffineQuantScheme.Asymmetric);
        Assert.Equal(1.0f, nonFin.Scale);
        Assert.Equal(0, nonFin.ZeroPoint);

        // Exact asymmetric threshold 1e-12f falls back to scale 1.0f, zp 0.
        var tinyAsym = AffineQuantParams.FromMinMax(0.0f, 1e-12f, AffineQuantDataType.Int8, AffineQuantScheme.Asymmetric);
        Assert.Equal(1.0f, tinyAsym.Scale);
        Assert.Equal(0, tinyAsym.ZeroPoint);

        // Asymmetric rounding away from zero & clamping.
        var asym = AffineQuantParams.FromMinMax(2.0f, 4.0f, AffineQuantDataType.UInt8, AffineQuantScheme.Asymmetric);
        Assert.Equal(4.0f / 255.0f, asym.Scale, precision: 6);
        Assert.Equal(0, asym.ZeroPoint);
    }

    // -------------------------------------------------------------------------
    // Fp8DynamicScaler
    // -------------------------------------------------------------------------

    [Fact]
    public void Fp8DynamicScaler_SmoothKeyChannelMeans_ValidatesAndCentersExactValues()
    {
        float[] data = [1f, 10f, 3f, 20f];
        float[] means = new float[2];

        Assert.Throws<ArgumentOutOfRangeException>(() => Fp8DynamicScaler.SmoothKeyChannelMeans(data, -1, 2, means));
        Assert.Throws<ArgumentOutOfRangeException>(() => Fp8DynamicScaler.SmoothKeyChannelMeans(data, 2, -1, means));
        Assert.Contains("does not match", Assert.Throws<ArgumentException>(() => Fp8DynamicScaler.SmoothKeyChannelMeans(data, 1, 2, means)).Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("too small", Assert.Throws<ArgumentException>(() => Fp8DynamicScaler.SmoothKeyChannelMeans(data, 2, 2, new float[1])).Message, StringComparison.OrdinalIgnoreCase);

        Fp8DynamicScaler.SmoothKeyChannelMeans(data, 2, 2, means);
        Assert.Equal([2f, 15f], means);
        Assert.Equal([-1f, -5f, 1f, 5f], data);

        // Zero tokens leaves means zeroed cleanly without NaN.
        float[] emptyMeans = [99f, 99f];
        Fp8DynamicScaler.SmoothKeyChannelMeans([], 0, 2, emptyMeans);
        Assert.Equal([0f, 0f], emptyMeans);
    }

    [Fact]
    public void Fp8DynamicScaler_ComputeDynamicScaleE4M3_CoversEmptyTinyLargeAndSampling()
    {
        Assert.Equal(1.0f, Fp8DynamicScaler.ComputeDynamicScaleE4M3([]));
        Assert.Equal(1.0f, Fp8DynamicScaler.ComputeDynamicScaleE4M3([0f, 1e-12f]));
        Assert.Equal(1.0f, Fp8DynamicScaler.ComputeDynamicScaleE4M3([1e-12f, 1e-12f]));
        Assert.Equal(448.0f / 448.0f, Fp8DynamicScaler.ComputeDynamicScaleE4M3([-448.0f, 100.0f]), precision: 5);

        float[] large = new float[8192];
        for (int i = 0; i < large.Length; i++) large[i] = i < 4096 ? 1.0f : 448.0f;
        float scaleHigh = Fp8DynamicScaler.ComputeDynamicScaleE4M3(large, percentile: 0.99f);
        float scaleLow = Fp8DynamicScaler.ComputeDynamicScaleE4M3(large, percentile: 0.25f);
        Assert.Equal(1.0f, scaleHigh, precision: 5);
        Assert.Equal(1.0f / 448.0f, scaleLow, precision: 5);
    }

    // -------------------------------------------------------------------------
    // SafetensorsWriter & SafetensorsReader
    // -------------------------------------------------------------------------

    [Fact]
    public void SafetensorsWriter_WriteToFile_OverloadsAndRoundTripWithMetadata()
    {
        string path1 = Path.Combine(_tempDir, "t1.safetensors");
        string path2 = Path.Combine(_tempDir, "t2.safetensors");
        var meta = new QuantTensorMetadata
        {
            Name = "w",
            Shape = [2, 2],
            Type = QuantType.FP32,
            DynamicScale = 0.25f,
            ScaleTensorName = "w.scale"
        };
        byte[] data = new byte[16];

        SafetensorsWriter.WriteToFile(path1, [(meta, data)]);
        using (var fs = File.OpenRead(path1))
        {
            var (defaultMeta, tensors, offset) = SafetensorsReader.ReadHeaderWithMetadata(fs);
            Assert.True(offset > 8);
            Assert.Equal("pt", defaultMeta["format"]);
            Assert.Equal(0.25f, tensors["w"].DynamicScale);
            Assert.Equal("0.25", defaultMeta["glacier.quant.scale.w"]);
            Assert.Equal("w.scale", tensors["w"].ScaleTensorName);
        }

        var customMeta = new Dictionary<string, string>
        {
            ["glacier.quant.ignored"] = "skip",
            ["format"] = "custom_pt",
            ["empty_val"] = null!
        };
        SafetensorsWriter.WriteToFile(path2, [(meta, data)], customMeta);
        using (var fs = File.OpenRead(path2))
        {
            var (parsedMeta, tensors, _) = SafetensorsReader.ReadHeaderWithMetadata(fs);
            Assert.Equal("custom_pt", parsedMeta["format"]);
            Assert.Equal(string.Empty, parsedMeta["empty_val"]);
            Assert.False(parsedMeta.ContainsKey("glacier.quant.ignored"));
            Assert.Equal("1", parsedMeta["glacier.quant.version"]);
            Assert.Equal(QuantType.FP32, tensors["w"].Type);
        }
    }

    [Fact]
    public void SafetensorsWriter_ValidationAndDtypeMappings()
    {
        var validInfo = new QuantTensorMetadata { Name = "w", Shape = [1], Type = QuantType.FP16 };
        Assert.Throws<ArgumentNullException>(() => SafetensorsWriter.WriteToStream(null!, []));
        Assert.Throws<ArgumentNullException>(() => SafetensorsWriter.WriteToStream(new MemoryStream(), null!));
        Assert.Throws<ArgumentNullException>(() => SafetensorsWriter.WriteToStream(new MemoryStream(), [(null!, [])]));
        Assert.Throws<ArgumentNullException>(() => SafetensorsWriter.WriteToStream(new MemoryStream(), [(validInfo, null!)]));
        Assert.Throws<ArgumentNullException>(() => SafetensorsWriter.WriteToStream(new MemoryStream(), [], CreateNullKeyDict()));

        var negShape = new QuantTensorMetadata { Name = "bad", Shape = [-1], Type = QuantType.FP32 };
        Assert.Contains("negative dimension", Assert.Throws<ArgumentOutOfRangeException>(() => SafetensorsWriter.WriteToStream(new MemoryStream(), [(negShape, [])])).Message, StringComparison.OrdinalIgnoreCase);

        // Zero-length dimension and empty payload are allowed.
        var zeroShape = new QuantTensorMetadata { Name = "empty", Shape = [0], Type = QuantType.FP32 };
        using (var ms = new MemoryStream())
        {
            SafetensorsWriter.WriteToStream(ms, [(zeroShape, [])]);
            ms.Position = 0;
            var (_, ts, _) = SafetensorsReader.ReadHeaderWithMetadata(ms);
            Assert.Equal(0UL, ts["empty"].DataLength);
        }

        Assert.Equal("F32", SafetensorsWriter.MapQuantTypeToSafetensorsDtype(QuantType.FP32));
        Assert.Equal("F16", SafetensorsWriter.MapQuantTypeToSafetensorsDtype(QuantType.FP16));
        Assert.Equal("I8", SafetensorsWriter.MapQuantTypeToSafetensorsDtype(QuantType.Q8_0));
        Assert.Equal("F8_E4M3", SafetensorsWriter.MapQuantTypeToSafetensorsDtype(QuantType.FP8_E4M3));
        Assert.Equal("F8_E5M2", SafetensorsWriter.MapQuantTypeToSafetensorsDtype(QuantType.FP8_E5M2));
        Assert.Equal("U64", SafetensorsWriter.MapQuantTypeToSafetensorsDtype(QuantType.Binary1Bit));
        Assert.Equal("U8", SafetensorsWriter.MapQuantTypeToSafetensorsDtype(QuantType.LittleBit2));
        Assert.Equal("U8", SafetensorsWriter.MapQuantTypeToSafetensorsDtype((QuantType)99));
    }

    [Fact]
    public void SafetensorsReader_RejectsMalformedHeadersAndInvalidQ8_0()
    {
        static MemoryStream WrapJson(string json, int extraPayload = 0)
        {
            byte[] jb = Encoding.UTF8.GetBytes(json);
            byte[] buf = new byte[8 + jb.Length + extraPayload];
            BinaryPrimitives.WriteUInt64LittleEndian(buf.AsSpan(0, 8), (ulong)jb.Length);
            jb.CopyTo(buf, 8);
            return new MemoryStream(buf);
        }

        Assert.Throws<ArgumentNullException>(() => SafetensorsReader.ReadHeaderWithMetadata(null!));

        // headerLen == 0
        Assert.Contains("invalid or exceeds", Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadHeaderWithMetadata(new MemoryStream(new byte[8]))).Message, StringComparison.OrdinalIgnoreCase);

        // headerLen > remaining
        byte[] huge = new byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(huge, 100);
        Assert.Contains("exceeds remaining", Assert.Throws<EndOfStreamException>(() => SafetensorsReader.ReadHeaderWithMetadata(new MemoryStream(huge))).Message, StringComparison.OrdinalIgnoreCase);

        // Non-object root, __metadata__, tensor, shape, negative dim, bad offsets, out-of-range end offset
        Assert.Contains("object", Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadHeaderWithMetadata(WrapJson("[]"))).Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("__metadata__", Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadHeaderWithMetadata(WrapJson("{\"__metadata__\":[]}"))).Message, StringComparison.Ordinal);
        Assert.Contains("JSON object", Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadHeaderWithMetadata(WrapJson("{\"w\":1}"))).Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("JSON array", Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadHeaderWithMetadata(WrapJson("{\"w\":{\"dtype\":\"F32\",\"shape\":1,\"data_offsets\":[0,0]}}"))).Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("negative dimension", Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadHeaderWithMetadata(WrapJson("{\"w\":{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,0]}}"))).Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("2-element", Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadHeaderWithMetadata(WrapJson("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0]}}"))).Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("data_offsets", Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadHeaderWithMetadata(WrapJson("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[-1,0]}}"))).Message, StringComparison.Ordinal);
        Assert.Contains("data_offsets", Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadHeaderWithMetadata(WrapJson("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,2]}}"))).Message, StringComparison.Ordinal);
        Assert.Contains("exceeds payload", Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadHeaderWithMetadata(WrapJson("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,10]}}", extraPayload: 4))).Message, StringComparison.OrdinalIgnoreCase);

        // Non-string __metadata__ value + dtype fallback mappings without glacier.quant.type
        using (var ms = WrapJson("{\"__metadata__\":{\"num\":42},\"a\":{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[0,2]},\"b\":{\"dtype\":\"F8_E4M3\",\"shape\":[1],\"data_offsets\":[0,1]},\"c\":{\"dtype\":\"F8_E5M2\",\"shape\":[1],\"data_offsets\":[0,1]},\"d\":{\"dtype\":\"U64\",\"shape\":[1],\"data_offsets\":[0,8]},\"e\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},\"f\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]}}", extraPayload: 8))
        {
            var (md, ts, _) = SafetensorsReader.ReadHeaderWithMetadata(ms);
            Assert.Equal("42", md["num"]);
            Assert.Equal(QuantType.FP16, ts["a"].Type);
            Assert.Equal(QuantType.FP8_E4M3, ts["b"].Type);
            Assert.Equal(QuantType.FP8_E5M2, ts["c"].Type);
            Assert.Equal(QuantType.Binary1Bit, ts["d"].Type);
            Assert.Equal(QuantType.Q4_K_M, ts["e"].Type);
            Assert.Equal(QuantType.FP32, ts["f"].Type);
        }

        // WriteQuantizedQ8_0 & ReadQuantizedQ8_0 validation
        Assert.Throws<ArgumentNullException>(() => SafetensorsWriter.WriteQuantizedQ8_0(null!, "w", [32], []));
        Assert.Throws<ArgumentException>(() => SafetensorsWriter.WriteQuantizedQ8_0(new MemoryStream(), "", [32], []));
        Assert.Throws<ArgumentNullException>(() => SafetensorsWriter.WriteQuantizedQ8_0(new MemoryStream(), "w", null!, []));
        Assert.Throws<ArgumentNullException>(() => SafetensorsReader.ReadQuantizedQ8_0(null!, "w"));
        Assert.Throws<ArgumentException>(() => SafetensorsReader.ReadQuantizedQ8_0(new MemoryStream(), ""));
        Assert.Contains("seekable", Assert.Throws<NotSupportedException>(() => SafetensorsReader.ReadQuantizedQ8_0(new NonSeekableReadStream(), "w")).Message, StringComparison.OrdinalIgnoreCase);

        using (var ms = WrapJson("{\"w\":{\"dtype\":\"I8\",\"shape\":[32],\"data_offsets\":[0,32]}} ", extraPayload: 32))
        {
            Assert.Contains("not found", Assert.Throws<KeyNotFoundException>(() => SafetensorsReader.ReadQuantizedQ8_0(ms, "missing")).Message, StringComparison.OrdinalIgnoreCase);
            ms.Position = 0;
            Assert.Contains("Companion scale", Assert.Throws<KeyNotFoundException>(() => SafetensorsReader.ReadQuantizedQ8_0(ms, "w")).Message, StringComparison.Ordinal);
        }

        using (var ms = WrapJson("{\"w\":{\"dtype\":\"I8\",\"shape\":[31],\"data_offsets\":[0,31]},\"w.scale\":{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[0,2]}}", extraPayload: 32))
        {
            Assert.Contains("not a multiple", Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadQuantizedQ8_0(ms, "w")).Message, StringComparison.OrdinalIgnoreCase);
        }

        using (var ms = WrapJson("{\"w\":{\"dtype\":\"I8\",\"shape\":[32],\"data_offsets\":[0,32]},\"w.scale\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[0,4]}}", extraPayload: 32))
        {
            Assert.Contains("does not match", Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadQuantizedQ8_0(ms, "w")).Message, StringComparison.OrdinalIgnoreCase);
        }

        // Custom companion scale tensor name via glacier.quant.scales.{name}
        using (var ms = new MemoryStream())
        {
            byte[] qbytes = new byte[32];
            byte[] sbytes = new byte[2];
            BinaryPrimitives.WriteUInt16LittleEndian(sbytes, BitConverter.HalfToUInt16Bits((Half)2.0f));
            SafetensorsWriter.WriteToStream(ms,
            [
                (new QuantTensorMetadata { Name = "w", Shape = [32], Type = QuantType.Q8_0, ScaleTensorName = "custom_sc" }, qbytes),
                (new QuantTensorMetadata { Name = "custom_sc", Shape = [1], Type = QuantType.FP16 }, sbytes),
            ]);
            ms.Position = 0;
            var blocks = SafetensorsReader.ReadQuantizedQ8_0(ms, "w");
            Assert.Single(blocks);
            Assert.Equal((Half)2.0f, blocks[0].Scale);
        }
    }

    private static IReadOnlyDictionary<string, string> CreateNullKeyDict()
    {
        return new NullKeyDictionary();
    }

    private sealed class NullKeyDictionary : IReadOnlyDictionary<string, string>
    {
        public string this[string key] => string.Empty;
        public IEnumerable<string> Keys => [null!];
        public IEnumerable<string> Values => ["v"];
        public int Count => 1;
        public bool ContainsKey(string key) => false;
        public IEnumerator<KeyValuePair<string, string>> GetEnumerator()
        {
            yield return new KeyValuePair<string, string>(null!, "v");
        }
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
        public bool TryGetValue(string key, out string value)
        {
            value = string.Empty;
            return false;
        }
    }

    private sealed class NonSeekableReadStream : Stream
    {
        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override void Flush() { }
        public override int Read(byte[] buffer, int offset, int count) => 0;
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}
