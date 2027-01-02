# Changelog

All notable changes to `Glacier.Quant` are documented here.

## v1.11.0 (2027-01-01)

- **`.lb2m` v2 `Q8PerRow` Quantized Embeddings (`PR #57`):** Added `LittleBit2EmbeddingFormat` (`Fp16=0`, `Q8PerRow=1`), `LittleBit2QuantizedEmbeddings` (`sbyte[]` + `Half[]` row scales, `LookupRow`, multi-threaded pinned `ComputeLmHead`), backward-compatible `.lb2m` v1/v2 `ReadLb2m`/`WriteLb2m`, and `LittleBit2ModelBundle.ToQ8Embeddings()`. Cuts 151,936-vocab embeddings `1.996x` (`0.5B`: `272.3 -> 136.4 MB`; `3B`: `622.3 -> 311.5 MB`) with `cos >= 0.9999` and exact greedy top-1 match vs FP16 (`375/375` Release tests).

## v1.10.0 (2027-01-01)

- **Live Sub-1-Bit CPU Generation Runtime (`PR #55`):** Added `LittleBit2ModelBundle.LoadLb2m()` (CRC-32-verified `.lb2m` v1 loader) and zero-reflection Native AOT `LittleBit2QwenRunner` (tied LM head with pinned `Parallel.For`, SignXOR and BP8-XNOR dispatch, sampled & greedy generation). Verified end-to-end against Colab T4 full-scale `Qwen2.5-0.5B` STE QAT (`0.8766 BPW` / `37.50 MB`, `18.25x` compression, WikiText-2 PPL `118,654.87 -> 64.6664`): `238.2 ms` load, `96/96` exact greedy match vs PyTorch FP32, `22.80–29.35 tok/s` SignXOR / `23.63–25.16 tok/s` BP8-XNOR on CPU (`373/373` Release tests).

## v1.9.0 (2026-12-31)

- **Clean-Room LittleBit-2 Sub-1-Bit XNOR SIMD Runtime (`PR #53`):** Added `LittleBit2Linear` (Dual-SVID encoder/decoder, exact Sign-XOR SIMD GEMV/GEMM `cos=1.00000000`, 4-row register-blocked `ulong` XNOR-popcount microkernel with `BitOperations.PopCount` + AVX2 `vpshufb`/`vpsadbw` + ARM64 NEON `AdvSimd.PopCount`, `134.5 GOPS` BinXNOR / `30.9 GOPS` BP8-XNOR at `0.600 BPW` / `25.77x` compression, CRC-32-checked `.lb2` v1 codec; `371/371` Release tests).

## v1.8.0 (2026-12-28)

- **EoRA-Eig, TQ3 Key Centering, ExactBitHead & HIGGS Linearity Allocator (`PR #47`, `PR #49`, `PR #51`):** Added fine-tuning-free eigenspace low-rank compensation (`EoRaCalibrator`), `Tq3KeyCentering`, `ExactBitHeadPacker`, and `HiggsLinearityAllocator` exact MCKP bit-budget solver with ultra-low-bit guard.

## v1.7.0 (2026-12-21)

- Added ARM64 NEON (`AdvSimd`/`AdvSimd.Arm64`) hot paths across `AffineQuantizer` (`QuantizeSliceAdvSimd`, `QuantizeSliceAdvSimdUInt8`), `AwqCalibrator`, `HadamardTransform` (`FwhtSylvesterAllBlocksAdvSimd`), `Htq2Htq3SimdKernels` (`GemvHtq2AdvSimdCore`, `GemvHtq3AdvSimdCore`, inline `ConvertFourHalfToSingleAdvSimd`), `NariQTrellisCodec`, and `SimdQuantizer` (`QuantizeRowQ4_KAdvSimd`, Q8_0/FP8 E4M3 helpers), with Apple M6 parity tests (`Arm64NeonParityTests.cs`).
- Updated `Glacier.Strix` references to `Glacier.Engine` in `README.md`, `CsvSvdSidecarBuilder.cs`, and `Htq2Htq3SimdKernels.cs`.
- Apple M6 NEON benchmarks (`.NET 10.0.16`, `macOS 27.3.0`, single-thread Release medians): `hadamard_sylvester_256` (`256x256`) at `0.0122 ms` (`21.49 GB/s`, `7.57x` vs scalar), `q8_0_quantize` at `15.70 GB/s` (`5.42x`), `q8_0_dequantize` at `55.78 GB/s` (`4.80x`), `q4_k_quantize` at `9.329 GB/s` (`3.83x`), `q4_k_dequantize` at `56.99 GB/s` (`4.70x`), `fp8_e4m3_quantize` at `6.620 GB/s` (`4.57x`), `fp8_e4m3_dequantize` at `14.64 GB/s` (`1.35x`), `htq2_gemv_soa` (`1024x1024`) at `31.44 GFLOPS` (`3.23x`), `htq3_gemv_soa` (`1024x1024`) at `22.45 GFLOPS` (`3.76x`), and `nariq_dot_tile_row` (`4096x16`) at `318.75 M rows/s` (`3.02x`).

## v1.6.1

- Accelerated `QuantizedGemmInt8` with `AvxVnniInt8.V512`, `AvxVnni` (`vpdpbusd` with `0x80` bias identity), `Avx2`, and ARM64 `Dp.DotProduct` (`sdot`/`udot`) + `AdvSimd.Arm64` paths.
- Hoisted per-channel multiplier/shift precomputation out of inner loops (`stackalloc`/`ArrayPool`) and vectorized `MatMulRequantizeInt8` / `MatMulRequantizeUInt8` via AVX2 64-bit Q0.31 scaling and variable shift rounding (`33.51x` speedup: `429.280 us` at `1,072 B` down to `12.811 us` at `0 B`).
- Added randomized bit-exactness unit tests across odd `M/N/K` tails, `transposeB`, per-tensor/per-channel, and INT8/UINT8.

## v1.6.0

- Added `Glacier.Quant.Affine` (`AffineQuantParams`, `AffineQuantizer`, and `QuantizedGemmInt8`) supporting per-tensor and per-channel symmetric/asymmetric INT8 (`[-128, 127]` / `[-127, 127]`) and UINT8 (`[0, 255]`) quantization.
- Added `MinMax` and `Percentile` calibration modes, AVX2 round-to-nearest-even SIMD `Quantize`/`Dequantize`, `int32`-accumulated `MatMulInt8`/`MatMulUInt8`, and Q0.31 fixed-point multiplier requantization (`QuantizeMultiplier`, `MultiplyByQuantizedMultiplier`, `MatMulRequantizeInt8`/`UInt8`).
- Added `AffineQuantBenchmarks` in `Glacier.Quant.Benchmarks` and repository `LICENSE` (MIT).

## v1.5.0

- Added `TriAttentionCalibrator` (arXiv:2604.04921) for offline pre-RoPE Q center (`q_center[L, H_kv, rope_dim]`) and Mean Resultant Length (`r_freq[L, H_kv, rope_dim/2]`) calibration with GQA `H_kv` pooling, SplitHalf/Interleaved pairing, partial-RoPE/NoPE support, `GLTRIA01` binary sidecar export, `triattention.*` GGUF KV metadata export, and NativeAOT JSON serialization.
- Added `CsvSvdSidecarBuilder` implementing canonical `STXCSV64` v1 sidecar generation (`V_r`, Q8_0 `W_tilde` + `delta`, FP16 centroids, `rho`, `R_c`) and `FloatToHalfCeil` ceiling-rounded FP16 residual norm bounds for zero-false-negative branch-and-bound pruning.
- Accelerated `HadamardTransform` with AVX-512/AVX2 8-ZMM `h=1..64` + radix-4 outer Sylvester FWHT (`2.13x–2.47x` speedup) and 4-row-tiled `CrossPaleySimd` Kronecker transforms (`3.84x–4.76x` speedup), bit-exact with scalar.

## v1.4.2

- Aligned the `FP8_E4M3` GGUF tensor type ID to canonical `43u` while retaining legacy `104u` read compatibility.

## v1.4.0

- Added `HadamardTransform` with AVX-512F / AVX2 normalized Sylvester block FWHT, Paley Type-I (`m in {12, 20, 68}`), Kronecker Paley-Sylvester transforms (`m * 2^p`), and randomized sign rotations.
- Added `NariQTrellisCodec` supporting bit-exact `TRL1..TRL6` decoding (`DecodeStateSwar`), AVX-512/AVX2 `TileMatVecAdd`, and `TileErrorMetrics` diagnostics.

## v1.3.0

- Vectorized `LittleBit2Svd`, `LittleBit2Quantizer` ADMM refinement (`RefinePathAdmm`), and activation column scale folding (`ApplyInverseColumnScales`).
- Added `LittleBit2SamsungCodec` for bidirectional SamsungLabs LSB-first `uint32` checkpoint conversion.
- Added `ActivationSalientSelector` (`ActivationWeightedL2`, `WeightRms`, `WeightMaxAbs`, `Auto`) and `Log1p`-stabilized `KlDivergenceEvaluator`.
