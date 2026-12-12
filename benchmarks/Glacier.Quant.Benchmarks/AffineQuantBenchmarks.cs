using System;
using BenchmarkDotNet.Attributes;
using Glacier.Quant.Affine;

namespace Glacier.Quant.Benchmarks;

[MemoryDiagnoser]
public class AffineQuantBenchmarks
{
    private const int VectorLen = 65_536;
    private const int Rows = 64;
    private const int Cols = 1024;
    private const int GemmM = 32;
    private const int GemmN = 128;
    private const int GemmK = 128;

    private float[] _src = null!;
    private sbyte[] _qInt8 = null!;
    private float[] _dqOut = null!;
    private AffineQuantParams _perTensorInt8 = null!;
    private AffineQuantParams _perChannelInt8 = null!;
    private int[] _shape2D = [Rows, Cols];

    private sbyte[] _aQ = null!;
    private sbyte[] _bQ = null!;
    private int[] _acc = null!;
    private sbyte[] _cQ = null!;
    private AffineQuantParams _qA = null!;
    private AffineQuantParams _qB = null!;
    private AffineQuantParams _qC = null!;

    [GlobalSetup]
    public void Setup()
    {
        _src = new float[VectorLen];
        for (int i = 0; i < VectorLen; i++)
            _src[i] = MathF.Sin(i * 0.01f) * 3.0f;

        _qInt8 = new sbyte[VectorLen];
        _dqOut = new float[VectorLen];
        _perTensorInt8 = AffineQuantizer.CalibratePerTensor(_src, AffineQuantDataType.Int8, AffineQuantScheme.Asymmetric);
        _perChannelInt8 = AffineQuantizer.CalibratePerChannel(_src, _shape2D, channelAxis: 0, AffineQuantDataType.Int8, AffineQuantScheme.Symmetric);

        _aQ = new sbyte[GemmM * GemmK];
        _bQ = new sbyte[GemmN * GemmK];
        _acc = new int[GemmM * GemmN];
        _cQ = new sbyte[GemmM * GemmN];
        for (int i = 0; i < _aQ.Length; i++) _aQ[i] = (sbyte)((i % 25) - 12);
        for (int i = 0; i < _bQ.Length; i++) _bQ[i] = (sbyte)((i % 19) - 9);

        _qA = new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Asymmetric, 0.02f, -3);
        float[] bScales = new float[GemmN];
        int[] bZps = new int[GemmN];
        Array.Fill(bScales, 0.015f);
        _qB = new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Symmetric, 0, bScales, bZps);
        _qC = new AffineQuantParams(AffineQuantDataType.Int8, AffineQuantScheme.Asymmetric, 0.05f, 0);
    }

    [Benchmark(Description = "AffineQuantizer QuantizePerTensor INT8 AVX2 (65,536 floats)")]
    public void QuantizePerTensorInt8()
    {
        AffineQuantizer.QuantizePerTensor(_src, _qInt8, _perTensorInt8);
    }

    [Benchmark(Description = "AffineQuantizer DequantizePerTensor INT8 AVX2 (65,536 floats)")]
    public void DequantizePerTensorInt8()
    {
        AffineQuantizer.DequantizePerTensor(_qInt8, _dqOut, _perTensorInt8);
    }

    [Benchmark(Description = "AffineQuantizer QuantizePerChannel INT8 (64x1024)")]
    public void QuantizePerChannelInt8()
    {
        AffineQuantizer.QuantizePerChannel(_src, _shape2D, _qInt8, _perChannelInt8);
    }

    [Benchmark(Description = "QuantizedGemmInt8.MatMulInt8 AVX2 (32x128 * 128x128)")]
    public void MatMulInt8Avx2()
    {
        QuantizedGemmInt8.MatMulInt8(_aQ, _qA.ZeroPoint, _bQ, 0, _acc, GemmM, GemmN, GemmK, transposeB: true);
    }

    [Benchmark(Description = "QuantizedGemmInt8.MatMulRequantizeInt8 (32x128 * 128x128)")]
    public void MatMulRequantizeInt8()
    {
        QuantizedGemmInt8.MatMulRequantizeInt8(_aQ, _qA, _bQ, _qB, _cQ, _qC, GemmM, GemmN, GemmK, transposeB: true);
    }
}
