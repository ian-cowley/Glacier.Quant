# Getting Started with Glacier.Quant

This guide walks through installing `Glacier.Quant`, applying a fast Walsh-Hadamard outlier rotation, and quantizing FP32 weights into `Q8_0` blocks using SIMD intrinsics.

## Prerequisites

- [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) or newer
- Windows, Linux, or macOS x64/ARM64 (`AVX-512F`, `AVX2`, `TensorPrimitives`, or scalar fallback)

## Step 1: Add the Package

```bash
dotnet new console -n QuantQuickStart
cd QuantQuickStart
dotnet add package Glacier.Quant
```

## Step 2: Rotate Outliers & Quantize to `Q8_0`

Replace `Program.cs` with the following snippet:

```csharp
using Glacier.Quant.Kernels;

float[] weights = new float[16_384];
for (int i = 0; i < weights.Length; i++)
{
    weights[i] = ((i % 29) - 14) * 0.1f;
}

// 1. Suppress weight outliers via normalized block Sylvester FWHT (H * H = I)
HadamardTransform.ApplySylvesterInPlace(weights, blockLen: 512);

// 2. Quantize 32-element blocks into Q8_0 using AVX-512 / AVX2
var q8Blocks = new BlockQ8_0[weights.Length / BlockQ8_0.BlockSize];
SimdQuantizer.QuantizeRowQ8_0(weights, q8Blocks);

Console.WriteLine($"Encoded {weights.Length} weights into {q8Blocks.Length} Q8_0 blocks.");
```

Run it with `dotnet run -c Release`.

## Step 3: Run the Demo & Test Suite

From a clone of `Glacier.Quant`, run the quantization round-trip demo (`Q8_0` and `Q4_K`) and the full test suite:

```bash
dotnet run -c Release --project samples/Glacier.Quant.Demo/Glacier.Quant.Demo.csproj
dotnet test Glacier.Quant.slnx -c Release
```

## Next Steps

- Read the [User Manual](../manual.md) for `AwqCalibrator`, `GptqCalibrator`, `ImatrixCalibrator`, `AffineQuantizer`, `NariQTrellisCodec`, `TriAttentionCalibrator`, `CsvSvdSidecarBuilder`, and `GgufWriter`.
- Review [Architecture](../architecture.md) for Hadamard register fusion, SWAR trellis decoding, and numerical conditioning details.
- Check [Benchmarks](../benchmarks.md) for measured AVX-512F and VNNI kernel latencies.
