# Glacier.Quant Architecture

`Glacier.Quant` organizes quantization into standalone kernel primitives, second-order and activation-aware calibrators, quality evaluators, and streaming checkpoint serializers.

---

## Subsystem Pipeline

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart LR
    CalData["CalibrationDataset (Activations)"] --> Sal["ActivationSalientSelector / ImatrixCalibrator"]
    CalData --> PTQ["AwqCalibrator / GptqCalibrator"]
    Weights["FP32 Weights"] --> Had["HadamardTransform (Sylvester / Paley / Kronecker)"]
    Had --> Kernels["SimdQuantizer / AffineQuantizer / NariQTrellisCodec / LittleBit2Quantizer"]
    Sal --> Kernels
    PTQ --> Kernels
    Kernels --> Gemm["QuantizedGemmInt8 (int32 Accumulate + Q0.31 Requant)"]
    Kernels --> Eval["KlDivergenceEvaluator & QuantQualityChecker"]
    Kernels --> IO["GgufWriter (v3) / SafetensorsWriter"]

    style CalData fill:#181a20,stroke:#06b6d4,color:#e5e7eb
    style Weights fill:#131419,stroke:#0891b2,color:#e5e7eb
    style Kernels fill:#1e2028,stroke:#8b5cf6,color:#e5e7eb
    style Gemm fill:#181a20,stroke:#06b6d4,color:#e5e7eb
```

---

## Design & Kernel Details

### 1. Hadamard Transforms (`HadamardTransform`)

- **Sylvester FWHT:** Fuses the first `h = 1, 2, 4, 8` butterfly stages inside AVX-512F (`Vector512`) or AVX2 (`Vector256`) registers before iterating outer stages, then scales once by $1/\sqrt{\text{blockLen}}$.
- **Paley & Kronecker:** Precomputes padded Type-I Paley kernels for orders `12` (`stride 16`), `20` (`stride 32`), and `68` (`stride 80`) so dot products align to 16-float SIMD vectors without tail branches.

### 2. NariQ Circular Bitstream & SWAR Decoding (`NariQTrellisCodec`)

- Decodes `16x16` trellis tiles using the procedural multiplier `0x83DCD12Du` and a branch-free 32-bit SWAR horizontal byte sum (`(((xv >> 2) & 0x3F3F3F3Fu) * 0x01010101u) >> 24) - 126`) yielding exact integers in `[-126, +126]`.
- `TileMatVecAdd` fuses state decode directly with input activation dot products in AVX-512 / AVX2 registers.

### 3. LittleBit-2 Factorization & ADMM (`LittleBit2Quantizer`, `LittleBit2Svd`)

- Computes initial binary factors through SVD / Joint-ITQ orthogonal alignment and Dual-SVID tri-scale decomposition across parallel row tiles when element counts exceed `262,144`.
- `RefinePathAdmm` alternates coordinate-descent bit flips with closed-form continuous scale optimization under a strict monotonic Frobenius error guard.

### 4. Numerics in Calibration & Evaluation

- `AwqCalibrator` and `GptqCalibrator` accumulate activation norms and Hessians ($2 X^T X + \lambda I$) in `double` precision to preserve conditioning across thousands of calibration tokens, with up to `6` adaptive damping retries if Cholesky pivots dip below `1e-15`.
- `KlDivergenceEvaluator` computes log-probabilities with a `Log1p` formulation near the maximum logit so catastrophic cancellation never zeroes out divergence near `0`.
- `GgufWriter` aligns tensor sections cleanly to `DefaultAlignment = 32` and writes canonical `FP8_E4M3` ID `43u` while `GgufReader` / type tables retain legacy `104u` compatibility.

### 5. Edge INT8 / UINT8 Affine Quantization (`Glacier.Quant.Affine`)

- `AffineQuantParams` computes exact `(scale, zeroPoint)` pairs so `0.0f` maps to an integer `ZeroPoint` without drift (`[-128, 127]` or `[-127, 127]` for INT8; `[0, 255]` with `ZeroPoint = 128` for symmetric UINT8).
- `AffineQuantizer` calibrates per-tensor or per-channel ranges via `MinMax` or `Percentile` outlier clipping and executes AVX2 round-to-nearest-even (`Avx.RoundToNearestInteger`) pack/unpack kernels.
- `QuantizedGemmInt8` decomposes zero-point offsets algebraically, dispatches across `AvxVnniInt8.V512`, `AvxVnni` (`vpdpbusd` with `0x80` bias), `Avx2`, and ARM64 `Dp.DotProduct` (`sdot`/`udot`) + `AdvSimd.Arm64`, and runs AVX2 vectorized Q0.31 fixed-point requantization (`QuantizeMultiplier`, `SaturatingRoundingDoublingHighMul`, `RoundingDivideByPOT`).
