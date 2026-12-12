# Changelog

All notable changes to `Glacier.Quant` are documented here.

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
