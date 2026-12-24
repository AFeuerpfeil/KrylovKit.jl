# Preallocated Strided Krylov Basis Benchmarks — Results & Interface Analysis

Empirical comparison of `StridedBasisProto` (contiguous `n × kmax` matrix, copy-in `push_scaled!`, BLAS-2/3 `gemv`/`gemm` kernels, optional flat weight vector for non-abelian `TensorMap`s) against `KrylovKit.OrthonormalBasis` (`v0.10.5`, commit `fdc8803`, `Vector{T}` of independently allocated vectors).

## 1. Hardware & Software Environment

| Environment | Host | CPU / GPU | Threads / BLAS | Julia / Packages |
| :--- | :--- | :--- | :--- | :--- |
| **CPU (12-thread)** | `afeuerpfeil-2.c.googlers.com` | 96-core x86_64, 236 GiB RAM | `-t 12`, `KrylovKit=12`, `OpenBLAS ILP64=12` | Julia `1.13.4`, `KrylovKit 0.10.5`, `TensorKit` fork (`main`) |
| **CPU (1-thread)** | `afeuerpfeil-2.c.googlers.com` | 96-core x86_64, 236 GiB RAM | `-t 1`, `KrylovKit=1`, `OpenBLAS ILP64=1` | Julia `1.13.4`, `KrylovKit 0.10.5`, `TensorKit` fork (`main`) |
| **GPU (A100)** | `afeuerpfeil-gpu-1.c.googlers.com` | **NVIDIA A100-SXM4-40GB** (cc 8.0, 39.4 GiB VRAM, **full-rate FP64** 1:2 vs FP32, not throttled) | CUDA runtime `12.9.0`, cuBLAS / cuSPARSE | Julia `1.13.4`, `CUDA.jl`, `TensorKitCUDAExt` |

### Correctness & Runtime Verification
- **Relative accuracy vs `KrylovKit.OrthonormalBasis`**: Every benchmarked `(op, kind, eltype, n, k)` case asserted relative error `<= 1e-10` for `Float64`/`ComplexF64` (actual: `0.0` to `9.4e-15`) and `<= 1e-4` for GPU `Float32`/`ComplexF32` (actual: `~1e-7` to `1e-6`).
- **Orthonormality `||V'V - I||_F`**: `~1e-16` to `2e-14` (`Float64`/`ComplexF64`) across all sizes up to `n = 4e6, k = 100`.
- **SU(2) weighted flat dot**: Verified `|dot(x.data, w .* y.data) - inner(x, y)| / |inner(x, y)| <= 1e-12` (`Float64`/`ComplexF64`) and `<= 1e-5` (`Float32`/`ComplexF32`) on both CPU and GPU before timing.
- **TensorMap column wrapping**:
  - **CPU**: `TensorMap{T,S,N1,N2,A}` enforces `A <: DenseVector{T}`, rejecting `view(M, :, j)` (`SubArray`) with a `TypeError`. Zero-offset `Memory`-wrapping (`Base.wrap(Array, unsafe_wrap(Memory{E}, pointer(M, 1 + (j-1)*n), n), (n,))` under `GC.@preserve M`) passes `TensorKit.permute` and `inner` with **`0.0` relative error**.
  - **GPU (`TensorKitCUDAExt`)**: All three symmetry kinds (`CuTM_Trivial`, `CuTM_U1`, `CuTM_SU2`) load and run cleanly with `KrylovKit` and `StridedBasisProto`. `view(CuMatrix, :, j)` yields a zero-offset `CuVector` backed by an offset `CuPtr` and passes `TensorKit.permute` and `inner` with **`0.0` relative error**.

### GPU `Float32`/`ComplexF32` cuBLAS CGS2 Accuracy vs `Float64` Reference
| Element Type | `n` | `k` | `||h32 - h64|| / ||h64||` | `||r32 - r64|| / ||r64||` | `||V'V - I||_F` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Float32` | 10,000 | 30 | `9.60e-08` | `3.69e-08` | `8.21e-06` |
| `Float32` | 100,000 | 100 | `2.85e-07` | `3.87e-08` | `1.40e-04` |
| `ComplexF32` | 10,000 | 30 | `1.29e-07` | `3.67e-08` | `1.15e-05` |
| `ComplexF32` | 100,000 | 100 | `4.97e-07` | `4.11e-08` | `3.83e-04` |

> Note: Plain FP32 cuBLAS `gemv` accumulates in FP32 and drifts to `~1.4e-4`–`3.8e-4` orthogonality at `n=10^5, k=100`, confirming why downstream FP32 GPU solvers (e.g. MPSKit `GPUKrylovVec`) benefit from FP64 accumulation when high orthogonality is required.

## 2. Headline Speedup Summary (Median Speedup `KK / StridedProto`)

### 2.1 CPU Multi-Threaded (`-t 12`, `BLAS=12`, `n ∈ [1e3, 4e6]`, `k ∈ {10, 30, 100}`, `Float64` & `ComplexF64`)

| Operation | Vector | TM_Trivial | TM_U1 | TM_SU2 | Overall Median (Min–Max) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `project!` | **1.83x** | **1.91x** | **1.81x** | **1.34x** | **1.80x** (0.34x–36.4x) |
| `unproject!` | **2.25x** | **2.15x** | **1.79x** | **1.93x** | **1.92x** (0.75x–24.1x) |
| `orth_CGS2` | **1.60x** | **2.18x** | **2.49x** | **2.07x** | **1.86x** (0.68x–34.8x) |
| `orth_MGS2` | **1.14x** | **1.02x** | **1.13x** | **0.52x** | **1.05x** (0.32x–36.2x) |
| `basistransform!` | **1.05x** | **2.83x** | **2.65x** | **3.38x** | **2.19x** (0.16x–18.8x) |
| `rmul_Givens!` | **0.99x** | **4.63x** | **4.82x** | **5.69x** | **4.06x** (0.55x–47.4x) |
| `push_scaled!` | **2.44x** | **3.68x** | **3.22x** | **4.03x** | **3.17x** (0.73x–29.0x) |

### 2.2 CPU Single-Threaded (`-t 1`, `BLAS=1`, `n ∈ [1e3, 1e5]`, `k ∈ {10, 30, 100}`, `Float64` & `ComplexF64`)

| Operation | Vector | TM_Trivial | TM_U1 | TM_SU2 | Overall Median (Min–Max) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `project!` | **1.09x** | **1.27x** | **1.62x** | **4.21x** | **1.61x** (0.66x–76.9x) |
| `unproject!` | **1.28x** | **1.28x** | **1.67x** | **1.54x** | **1.47x** (0.70x–4.6x) |
| `orth_CGS2` | **1.35x** | **1.17x** | **1.73x** | **3.57x** | **1.53x** (0.84x–44.6x) |
| `orth_MGS2` | **1.02x** | **1.04x** | **1.26x** | **1.68x** | **1.07x** (0.63x–27.5x) |
| `basistransform!` | **3.35x** | **3.63x** | **3.31x** | **3.02x** | **3.21x** (0.96x–10.1x) |
| `rmul_Givens!` | **0.98x** | **5.80x** | **5.62x** | **4.06x** | **3.32x** (0.57x–32.7x) |
| `push_scaled!` | **5.78x** | **6.09x** | **9.08x** | **5.71x** | **6.36x** (1.28x–45.0x) |

### 2.3 GPU NVIDIA A100 (`n ∈ [1e3, 1e6]`, `k ∈ {10, 30, 100}`, `Float32`, `ComplexF32`, `Float64`, `ComplexF64`)

| Operation | CuVector | CuTM_Trivial | CuTM_U1 | CuTM_SU2 | Overall Median (Min–Max) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `project!` | **14.84x** | **9.46x** | **9.38x** | **86.24x** | **22.08x** (3.29x–698.5x) |
| `unproject!` | **3.51x** | **3.11x** | **3.09x** | **2.92x** | **3.06x** (0.52x–28.0x) |
| `orth_CGS2` | **9.00x** | **6.70x** | **6.97x** | **52.53x** | **17.60x** (2.68x–1220.6x) |
| `orth_CGS2_devh` | **12.23x** | **9.83x** | **10.34x** | **76.45x** | **24.91x** (2.79x–1677.1x) |
| `orth_MGS2` | **1.01x** | **1.00x** | **1.01x** | **7.54x** | **1.02x** (0.78x–9.5x) |
| `basistransform!` | **43.72x** | **38.55x** | **35.54x** | **38.33x** | **38.07x** (2.88x–3394.5x) |
| `rmul_Givens!` | **1.91x** | **2.58x** | **2.77x** | **2.78x** | **2.46x** (1.00x–118.2x) |
| `push_scaled!` | **1.69x** | **2.46x** | **2.68x** | **2.61x** | **2.36x** (1.17x–315.9x) |

## 3. End-to-End Microbenchmarks (Arnoldi `k=30` & GMRES-like Restart `30 → 15`)

| Platform | Benchmark | Kind | Eltype | `n` | KrylovKit | StridedProto | Speedup | Alloc (KK → Proto) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| CPU t12 | `e2e_arnoldi_k30` | `SparseVector` | `Float64` | 100,000 | 193.30 ms | 99.69 ms | **1.94x** | 46.4 MiB → 24.4 MiB |
| CPU t12 | `e2e_gmres_restart_30to15` | `SparseVector` | `Float64` | 100,000 | 117.27 ms | 116.03 ms | **1.01x** | 57.9 MiB → 48.1 MiB |
| CPU t12 | `e2e_arnoldi_k30` | `SparseVector` | `ComplexF64` | 100,000 | 243.37 ms | 165.31 ms | **1.47x** | 92.2 MiB → 48.8 MiB |
| CPU t12 | `e2e_gmres_restart_30to15` | `SparseVector` | `ComplexF64` | 100,000 | 328.59 ms | 213.29 ms | **1.54x** | 115.1 MiB → 96.1 MiB |
| CPU t12 | `e2e_arnoldi_k30` | `TM_U1_contract` | `Float64` | 99,179 | 67.01 ms | 31.18 ms | **2.15x** | 45.8 MiB → 24.2 MiB |
| CPU t12 | `e2e_gmres_restart_30to15` | `TM_U1_contract` | `Float64` | 99,179 | 77.24 ms | 40.08 ms | **1.93x** | 57.2 MiB → 47.7 MiB |
| CPU t12 | `e2e_arnoldi_k30` | `TM_U1_contract` | `ComplexF64` | 99,179 | 154.05 ms | 147.40 ms | **1.04x** | 91.2 MiB → 48.5 MiB |
| CPU t12 | `e2e_gmres_restart_30to15` | `TM_U1_contract` | `ComplexF64` | 99,179 | 249.62 ms | 117.21 ms | **2.13x** | 113.9 MiB → 95.4 MiB |
| CPU t1 | `e2e_arnoldi_k30` | `SparseVector` | `Float64` | 100,000 | 390.31 ms | 196.97 ms | **1.98x** | 45.8 MiB → 24.4 MiB |
| CPU t1 | `e2e_gmres_restart_30to15` | `SparseVector` | `Float64` | 100,000 | 391.06 ms | 260.40 ms | **1.50x** | 57.2 MiB → 48.1 MiB |
| CPU t1 | `e2e_arnoldi_k30` | `SparseVector` | `ComplexF64` | 100,000 | 583.95 ms | 354.94 ms | **1.65x** | 91.6 MiB → 48.8 MiB |
| CPU t1 | `e2e_gmres_restart_30to15` | `SparseVector` | `ComplexF64` | 100,000 | 493.71 ms | 367.99 ms | **1.34x** | 114.5 MiB → 96.1 MiB |
| CPU t1 | `e2e_arnoldi_k30` | `TM_U1_contract` | `Float64` | 99,179 | 155.08 ms | 84.31 ms | **1.84x** | 45.4 MiB → 24.2 MiB |
| CPU t1 | `e2e_gmres_restart_30to15` | `TM_U1_contract` | `Float64` | 99,179 | 265.27 ms | 99.64 ms | **2.66x** | 56.8 MiB → 47.7 MiB |
| CPU t1 | `e2e_arnoldi_k30` | `TM_U1_contract` | `ComplexF64` | 99,179 | 414.08 ms | 297.41 ms | **1.39x** | 90.9 MiB → 48.5 MiB |
| CPU t1 | `e2e_gmres_restart_30to15` | `TM_U1_contract` | `ComplexF64` | 99,179 | 640.22 ms | 328.38 ms | **1.95x** | 113.6 MiB → 95.4 MiB |
| GPU A100 | `e2e_arnoldi_k30` | `CuSparseVector` | `Float32` | 100,000 | 48.99 ms | 7.54 ms | **6.50x** | 887.7 KiB → 198.8 KiB |
| GPU A100 | `e2e_gmres_restart_30to15` | `CuSparseVector` | `Float32` | 100,000 | 51.57 ms | 7.94 ms | **6.50x** | 1.0 MiB → 199.4 KiB |
| GPU A100 | `e2e_arnoldi_k30` | `CuSparseVector` | `Float64` | 100,000 | 49.34 ms | 8.06 ms | **6.12x** | 891.2 KiB → 205.9 KiB |
| GPU A100 | `e2e_gmres_restart_30to15` | `CuSparseVector` | `Float64` | 100,000 | 53.37 ms | 8.15 ms | **6.55x** | 1.0 MiB → 206.6 KiB |
| GPU A100 | `e2e_arnoldi_k30` | `CuSparseVector` | `ComplexF32` | 100,000 | 48.98 ms | 8.19 ms | **5.98x** | 891.2 KiB → 205.7 KiB |
| GPU A100 | `e2e_gmres_restart_30to15` | `CuSparseVector` | `ComplexF32` | 100,000 | 53.34 ms | 8.45 ms | **6.32x** | 1.0 MiB → 206.8 KiB |
| GPU A100 | `e2e_arnoldi_k30` | `CuSparseVector` | `ComplexF64` | 100,000 | 53.46 ms | 10.11 ms | **5.29x** | 903.1 KiB → 224.8 KiB |
| GPU A100 | `e2e_gmres_restart_30to15` | `CuSparseVector` | `ComplexF64` | 100,000 | 54.38 ms | 10.35 ms | **5.25x** | 1.0 MiB → 225.7 KiB |

## 4. Detailed Scaling Tables (Representative Slices)

### 4.1 CPU Multi-Threaded (`-t 12`, `Float64`) — `orth_CGS2`, `basistransform!`, `orth_MGS2`, `push_scaled!`

| Op | Kind | `n` | `k` | KK Median | Proto Median | Speedup | Alloc KK | Alloc Proto |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `orth_CGS2` | `Vector` | 1,000 | 10 | 291.9 us | 8.4 us | **34.81x** | 22.3 KiB | 0 B |
| `orth_CGS2` | `Vector` | 1,000 | 30 | 126.7 us | 22.7 us | **5.59x** | 22.5 KiB | 0 B |
| `orth_CGS2` | `Vector` | 1,000 | 100 | 133.1 us | 83.3 us | **1.60x** | 23.1 KiB | 0 B |
| `orth_CGS2` | `Vector` | 10,000 | 10 | 104.0 us | 101.8 us | **1.02x** | 22.3 KiB | 0 B |
| `orth_CGS2` | `Vector` | 10,000 | 30 | 173.1 us | 256.4 us | **0.68x** | 22.5 KiB | 0 B |
| `orth_CGS2` | `Vector` | 10,000 | 100 | 478.6 us | 366.1 us | **1.31x** | 23.1 KiB | 0 B |
| `orth_CGS2` | `Vector` | 100,000 | 10 | 1.06 ms | 432.1 us | **2.46x** | 22.3 KiB | 0 B |
| `orth_CGS2` | `Vector` | 100,000 | 30 | 2.42 ms | 772.5 us | **3.14x** | 22.5 KiB | 0 B |
| `orth_CGS2` | `Vector` | 100,000 | 100 | 15.99 ms | 12.24 ms | **1.31x** | 23.1 KiB | 0 B |
| `orth_CGS2` | `Vector` | 1,000,000 | 10 | 14.53 ms | 11.37 ms | **1.28x** | 22.3 KiB | 0 B |
| `orth_CGS2` | `Vector` | 1,000,000 | 30 | 27.05 ms | 25.15 ms | **1.07x** | 22.5 KiB | 0 B |
| `orth_CGS2` | `Vector` | 1,000,000 | 100 | 70.91 ms | 49.40 ms | **1.44x** | 23.1 KiB | 0 B |
| `orth_CGS2` | `Vector` | 4,000,000 | 10 | 43.36 ms | 38.92 ms | **1.11x** | 22.3 KiB | 0 B |
| `orth_CGS2` | `Vector` | 4,000,000 | 30 | 107.79 ms | 66.89 ms | **1.61x** | 22.5 KiB | 0 B |
| `orth_CGS2` | `Vector` | 4,000,000 | 100 | 299.45 ms | 175.46 ms | **1.71x** | 23.1 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 944 | 10 | 72.9 us | 4.9 us | **14.96x** | 12.5 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 944 | 30 | 113.1 us | 21.4 us | **5.28x** | 12.7 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 944 | 100 | 231.3 us | 64.4 us | **3.59x** | 13.3 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 9,971 | 10 | 314.0 us | 84.5 us | **3.72x** | 12.5 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 9,971 | 30 | 988.6 us | 269.0 us | **3.67x** | 12.7 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 9,971 | 100 | 1.07 ms | 212.7 us | **5.03x** | 13.3 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 99,179 | 10 | 1.04 ms | 446.1 us | **2.34x** | 12.5 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 99,179 | 30 | 1.61 ms | 605.8 us | **2.65x** | 12.7 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 99,179 | 100 | 21.52 ms | 8.14 ms | **2.64x** | 13.3 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 981,819 | 10 | 12.62 ms | 14.17 ms | **0.89x** | 12.5 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 981,819 | 30 | 44.42 ms | 26.47 ms | **1.68x** | 12.7 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 981,819 | 100 | 72.20 ms | 54.13 ms | **1.33x** | 13.3 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 3,927,276 | 10 | 37.35 ms | 38.26 ms | **0.98x** | 12.5 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 3,927,276 | 30 | 92.28 ms | 83.56 ms | **1.10x** | 12.7 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 882 | 10 | 114.3 us | 5.0 us | **22.89x** | 75.0 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 882 | 30 | 155.1 us | 15.9 us | **9.73x** | 200.2 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 882 | 100 | 403.2 us | 59.0 us | **6.84x** | 638.3 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 10,368 | 10 | 1.17 ms | 99.5 us | **11.77x** | 75.0 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 10,368 | 30 | 1.48 ms | 243.6 us | **6.08x** | 200.2 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 10,368 | 100 | 3.68 ms | 331.6 us | **11.09x** | 638.3 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 101,250 | 10 | 2.35 ms | 1.25 ms | **1.87x** | 75.0 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 101,250 | 30 | 3.37 ms | 1.23 ms | **2.74x** | 200.2 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 101,250 | 100 | 24.59 ms | 7.99 ms | **3.08x** | 638.3 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 1,002,528 | 10 | 14.91 ms | 16.07 ms | **0.93x** | 75.0 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 1,002,528 | 30 | 32.39 ms | 28.61 ms | **1.13x** | 200.2 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 1,002,528 | 100 | 102.84 ms | 64.61 ms | **1.59x** | 638.3 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 3,993,138 | 10 | 35.90 ms | 41.48 ms | **0.86x** | 75.0 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 3,993,138 | 30 | 97.80 ms | 76.23 ms | **1.28x** | 200.2 KiB | 0 B |
| `basistransform!` | `Vector` | 1,000 | 10 | 168.0 us | 21.6 us | **7.77x** | 84.6 KiB | 0 B |
| `basistransform!` | `Vector` | 1,000 | 30 | 120.0 us | 227.5 us | **0.53x** | 242.4 KiB | 0 B |
| `basistransform!` | `Vector` | 1,000 | 100 | 987.6 us | 455.3 us | **2.17x** | 794.8 KiB | 0 B |
| `basistransform!` | `Vector` | 10,000 | 10 | 184.2 us | 333.6 us | **0.55x** | 787.7 KiB | 0 B |
| `basistransform!` | `Vector` | 10,000 | 30 | 634.4 us | 734.9 us | **0.86x** | 2.3 MiB | 0 B |
| `basistransform!` | `Vector` | 10,000 | 100 | 6.51 ms | 3.48 ms | **1.87x** | 7.6 MiB | 0 B |
| `basistransform!` | `Vector` | 100,000 | 10 | 1.30 ms | 2.34 ms | **0.56x** | 7.6 MiB | 0 B |
| `basistransform!` | `Vector` | 100,000 | 30 | 5.34 ms | 7.24 ms | **0.74x** | 22.9 MiB | 0 B |
| `basistransform!` | `Vector` | 100,000 | 100 | 44.03 ms | 27.82 ms | **1.58x** | 76.3 MiB | 0 B |
| `basistransform!` | `Vector` | 1,000,000 | 10 | 7.43 ms | 19.54 ms | **0.38x** | 76.3 MiB | 0 B |
| `basistransform!` | `Vector` | 1,000,000 | 30 | 49.67 ms | 54.86 ms | **0.91x** | 228.9 MiB | 0 B |
| `basistransform!` | `Vector` | 1,000,000 | 100 | 312.42 ms | 184.25 ms | **1.70x** | 763.0 MiB | 0 B |
| `basistransform!` | `Vector` | 4,000,000 | 10 | 23.58 ms | 62.28 ms | **0.38x** | 305.2 MiB | 0 B |
| `basistransform!` | `Vector` | 4,000,000 | 30 | 116.74 ms | 198.45 ms | **0.59x** | 915.5 MiB | 0 B |
| `basistransform!` | `Vector` | 4,000,000 | 100 | 1.43 s | 885.98 ms | **1.62x** | 2.98 GiB | 0 B |
| `basistransform!` | `TM_U1` | 944 | 10 | 88.0 us | 20.1 us | **4.39x** | 82.2 KiB | 0 B |
| `basistransform!` | `TM_U1` | 944 | 30 | 427.3 us | 166.1 us | **2.57x** | 235.8 KiB | 0 B |
| `basistransform!` | `TM_U1` | 944 | 100 | 1.15 ms | 435.9 us | **2.63x** | 773.3 KiB | 0 B |
| `basistransform!` | `TM_U1` | 9,971 | 10 | 491.7 us | 309.3 us | **1.59x** | 787.8 KiB | 0 B |
| `basistransform!` | `TM_U1` | 9,971 | 30 | 1.48 ms | 864.7 us | **1.71x** | 2.3 MiB | 0 B |
| `basistransform!` | `TM_U1` | 9,971 | 100 | 8.14 ms | 4.20 ms | **1.94x** | 7.6 MiB | 0 B |
| `basistransform!` | `TM_U1` | 99,179 | 10 | 3.35 ms | 2.48 ms | **1.35x** | 7.6 MiB | 0 B |
| `basistransform!` | `TM_U1` | 99,179 | 30 | 26.60 ms | 9.05 ms | **2.94x** | 22.7 MiB | 0 B |
| `basistransform!` | `TM_U1` | 99,179 | 100 | 280.45 ms | 26.89 ms | **10.43x** | 75.7 MiB | 0 B |
| `basistransform!` | `TM_U1` | 981,819 | 10 | 45.06 ms | 17.72 ms | **2.54x** | 74.9 MiB | 0 B |
| `basistransform!` | `TM_U1` | 981,819 | 30 | 339.48 ms | 53.55 ms | **6.34x** | 224.7 MiB | 0 B |
| `basistransform!` | `TM_U1` | 981,819 | 100 | 3.38 s | 179.41 ms | **18.83x** | 749.1 MiB | 0 B |
| `basistransform!` | `TM_U1` | 3,927,276 | 10 | 154.96 ms | 51.48 ms | **3.01x** | 299.6 MiB | 0 B |
| `basistransform!` | `TM_U1` | 3,927,276 | 30 | 1.10 s | 132.24 ms | **8.33x** | 898.9 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 882 | 10 | 69.7 us | 14.2 us | **4.90x** | 77.8 KiB | 0 B |
| `basistransform!` | `TM_SU2` | 882 | 30 | 195.8 us | 160.3 us | **1.22x** | 222.6 KiB | 0 B |
| `basistransform!` | `TM_SU2` | 882 | 100 | 1.03 ms | 564.3 us | **1.83x** | 729.6 KiB | 0 B |
| `basistransform!` | `TM_SU2` | 10,368 | 10 | 1.35 ms | 649.9 us | **2.08x** | 818.4 KiB | 0 B |
| `basistransform!` | `TM_SU2` | 10,368 | 30 | 6.16 ms | 1.81 ms | **3.40x** | 2.4 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 10,368 | 100 | 62.37 ms | 4.62 ms | **13.50x** | 7.9 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 101,250 | 10 | 3.44 ms | 2.80 ms | **1.23x** | 7.7 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 101,250 | 30 | 29.57 ms | 8.16 ms | **3.62x** | 23.2 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 101,250 | 100 | 390.89 ms | 29.48 ms | **13.26x** | 77.3 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 1,002,528 | 10 | 38.62 ms | 17.80 ms | **2.17x** | 76.5 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 1,002,528 | 30 | 367.62 ms | 56.29 ms | **6.53x** | 229.5 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 1,002,528 | 100 | 3.55 s | 213.49 ms | **16.64x** | 764.9 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 3,993,138 | 10 | 141.41 ms | 69.77 ms | **2.03x** | 304.7 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 3,993,138 | 30 | 1.21 s | 195.55 ms | **6.18x** | 914.0 MiB | 0 B |
| `orth_MGS2` | `Vector` | 1,000 | 10 | 5.2 us | 6.8 us | **0.77x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 1,000 | 30 | 23.3 us | 20.4 us | **1.14x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 1,000 | 100 | 59.4 us | 52.1 us | **1.14x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 10,000 | 10 | 72.5 us | 74.8 us | **0.97x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 10,000 | 30 | 238.2 us | 214.1 us | **1.11x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 10,000 | 100 | 690.4 us | 655.1 us | **1.05x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 100,000 | 10 | 292.5 us | 337.1 us | **0.87x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 100,000 | 30 | 1.37 ms | 1.37 ms | **1.00x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 100,000 | 100 | 16.64 ms | 14.32 ms | **1.16x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 1,000,000 | 10 | 17.42 ms | 18.58 ms | **0.94x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 1,000,000 | 30 | 28.45 ms | 33.78 ms | **0.84x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 1,000,000 | 100 | 112.14 ms | 78.65 ms | **1.43x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 4,000,000 | 10 | 60.59 ms | 54.97 ms | **1.10x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 4,000,000 | 30 | 176.20 ms | 152.05 ms | **1.16x** | 0 B | 0 B |
| `orth_MGS2` | `Vector` | 4,000,000 | 100 | 322.87 ms | 334.70 ms | **0.96x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 944 | 10 | 8.3 us | 5.2 us | **1.58x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 944 | 30 | 32.6 us | 20.7 us | **1.58x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 944 | 100 | 85.6 us | 49.2 us | **1.74x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 9,971 | 10 | 74.5 us | 72.6 us | **1.03x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 9,971 | 30 | 245.7 us | 231.0 us | **1.06x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 9,971 | 100 | 767.5 us | 712.7 us | **1.08x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 99,179 | 10 | 417.0 us | 394.3 us | **1.06x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 99,179 | 30 | 999.4 us | 1.22 ms | **0.82x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 99,179 | 100 | 6.73 ms | 7.01 ms | **0.96x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 981,819 | 10 | 9.00 ms | 10.25 ms | **0.88x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 981,819 | 30 | 24.54 ms | 30.15 ms | **0.81x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 981,819 | 100 | 59.72 ms | 58.04 ms | **1.03x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 3,927,276 | 10 | 26.64 ms | 25.42 ms | **1.05x** | 0 B | 0 B |
| `orth_MGS2` | `TM_U1` | 3,927,276 | 30 | 67.42 ms | 59.90 ms | **1.12x** | 0 B | 0 B |
| `orth_MGS2` | `TM_SU2` | 882 | 10 | 210.7 us | 6.7 us | **31.25x** | 62.5 KiB | 0 B |
| `orth_MGS2` | `TM_SU2` | 882 | 30 | 677.1 us | 18.7 us | **36.19x** | 187.5 KiB | 0 B |
| `orth_MGS2` | `TM_SU2` | 882 | 100 | 1.78 ms | 66.0 us | **26.98x** | 625.0 KiB | 0 B |
| `orth_MGS2` | `TM_SU2` | 10,368 | 10 | 1.89 ms | 2.37 ms | **0.80x** | 62.5 KiB | 0 B |
| `orth_MGS2` | `TM_SU2` | 10,368 | 30 | 6.75 ms | 6.91 ms | **0.98x** | 187.5 KiB | 0 B |
| `orth_MGS2` | `TM_SU2` | 10,368 | 100 | 13.36 ms | 13.98 ms | **0.95x** | 625.0 KiB | 0 B |
| `orth_MGS2` | `TM_SU2` | 101,250 | 10 | 5.82 ms | 13.01 ms | **0.45x** | 62.5 KiB | 0 B |
| `orth_MGS2` | `TM_SU2` | 101,250 | 30 | 18.82 ms | 20.70 ms | **0.91x** | 187.5 KiB | 0 B |
| `orth_MGS2` | `TM_SU2` | 101,250 | 100 | 51.60 ms | 67.57 ms | **0.76x** | 625.0 KiB | 0 B |
| `orth_MGS2` | `TM_SU2` | 1,002,528 | 10 | 28.67 ms | 53.62 ms | **0.54x** | 62.5 KiB | 0 B |
| `orth_MGS2` | `TM_SU2` | 1,002,528 | 30 | 69.87 ms | 192.32 ms | **0.36x** | 187.5 KiB | 0 B |
| `orth_MGS2` | `TM_SU2` | 1,002,528 | 100 | 343.79 ms | 712.29 ms | **0.48x** | 625.0 KiB | 0 B |
| `orth_MGS2` | `TM_SU2` | 3,993,138 | 10 | 67.76 ms | 211.03 ms | **0.32x** | 62.5 KiB | 0 B |
| `orth_MGS2` | `TM_SU2` | 3,993,138 | 30 | 237.02 ms | 640.21 ms | **0.37x** | 187.5 KiB | 0 B |
| `push_scaled!` | `Vector` | 1,000 | 10 | 1.2 us | 0.1 us | **11.75x** | 7.9 KiB | 0 B |
| `push_scaled!` | `Vector` | 1,000 | 30 | 1.2 us | 0.2 us | **7.53x** | 7.9 KiB | 0 B |
| `push_scaled!` | `Vector` | 1,000 | 100 | 1.3 us | 0.1 us | **8.76x** | 7.9 KiB | 0 B |
| `push_scaled!` | `Vector` | 10,000 | 10 | 9.4 us | 2.3 us | **4.07x** | 78.2 KiB | 0 B |
| `push_scaled!` | `Vector` | 10,000 | 30 | 9.1 us | 2.3 us | **3.96x** | 78.2 KiB | 0 B |
| `push_scaled!` | `Vector` | 10,000 | 100 | 9.7 us | 2.3 us | **4.26x** | 78.2 KiB | 0 B |
| `push_scaled!` | `Vector` | 100,000 | 10 | 66.1 us | 38.9 us | **1.70x** | 781.3 KiB | 0 B |
| `push_scaled!` | `Vector` | 100,000 | 30 | 56.8 us | 33.9 us | **1.68x** | 781.3 KiB | 0 B |
| `push_scaled!` | `Vector` | 100,000 | 100 | 83.0 us | 33.4 us | **2.48x** | 781.3 KiB | 0 B |
| `push_scaled!` | `Vector` | 1,000,000 | 10 | 821.3 us | 509.9 us | **1.61x** | 7.6 MiB | 0 B |
| `push_scaled!` | `Vector` | 1,000,000 | 30 | 850.0 us | 344.3 us | **2.47x** | 7.6 MiB | 0 B |
| `push_scaled!` | `Vector` | 1,000,000 | 100 | 1.49 ms | 742.8 us | **2.01x** | 7.6 MiB | 0 B |
| `push_scaled!` | `Vector` | 4,000,000 | 10 | 3.80 ms | 4.27 ms | **0.89x** | 30.5 MiB | 0 B |
| `push_scaled!` | `Vector` | 4,000,000 | 30 | 2.46 ms | 2.31 ms | **1.07x** | 30.5 MiB | 0 B |
| `push_scaled!` | `Vector` | 4,000,000 | 100 | 2.50 ms | 3.44 ms | **0.73x** | 30.5 MiB | 0 B |
| `push_scaled!` | `TM_U1` | 944 | 10 | 2.5 us | 0.1 us | **28.25x** | 7.6 KiB | 0 B |
| `push_scaled!` | `TM_U1` | 944 | 30 | 2.6 us | 0.1 us | **28.98x** | 7.6 KiB | 0 B |
| `push_scaled!` | `TM_U1` | 944 | 100 | 2.7 us | 0.1 us | **18.62x** | 7.6 KiB | 0 B |
| `push_scaled!` | `TM_U1` | 9,971 | 10 | 18.6 us | 2.6 us | **7.10x** | 78.2 KiB | 0 B |
| `push_scaled!` | `TM_U1` | 9,971 | 30 | 16.8 us | 2.5 us | **6.71x** | 78.2 KiB | 0 B |
| `push_scaled!` | `TM_U1` | 9,971 | 100 | 15.3 us | 1.6 us | **9.32x** | 78.2 KiB | 0 B |
| `push_scaled!` | `TM_U1` | 99,179 | 10 | 103.7 us | 39.3 us | **2.64x** | 775.1 KiB | 0 B |
| `push_scaled!` | `TM_U1` | 99,179 | 30 | 102.5 us | 31.6 us | **3.24x** | 775.1 KiB | 0 B |
| `push_scaled!` | `TM_U1` | 99,179 | 100 | 77.9 us | 34.3 us | **2.27x** | 775.1 KiB | 0 B |
| `push_scaled!` | `TM_U1` | 981,819 | 10 | 953.3 us | 327.8 us | **2.91x** | 7.5 MiB | 0 B |
| `push_scaled!` | `TM_U1` | 981,819 | 30 | 1.11 ms | 1.11 ms | **0.99x** | 7.5 MiB | 0 B |
| `push_scaled!` | `TM_U1` | 981,819 | 100 | 989.6 us | 322.3 us | **3.07x** | 7.5 MiB | 0 B |
| `push_scaled!` | `TM_U1` | 3,927,276 | 10 | 5.22 ms | 2.54 ms | **2.06x** | 30.0 MiB | 0 B |
| `push_scaled!` | `TM_U1` | 3,927,276 | 30 | 7.32 ms | 2.96 ms | **2.47x** | 30.0 MiB | 0 B |
| `push_scaled!` | `TM_SU2` | 882 | 10 | 2.3 us | 0.1 us | **26.99x** | 7.2 KiB | 0 B |
| `push_scaled!` | `TM_SU2` | 882 | 30 | 2.1 us | 0.1 us | **17.65x** | 7.2 KiB | 0 B |
| `push_scaled!` | `TM_SU2` | 882 | 100 | 2.1 us | 0.1 us | **17.71x** | 7.2 KiB | 0 B |
| `push_scaled!` | `TM_SU2` | 10,368 | 10 | 15.2 us | 2.4 us | **6.38x** | 81.2 KiB | 0 B |
| `push_scaled!` | `TM_SU2` | 10,368 | 30 | 13.9 us | 2.7 us | **5.22x** | 81.2 KiB | 0 B |
| `push_scaled!` | `TM_SU2` | 10,368 | 100 | 15.1 us | 2.4 us | **6.36x** | 81.2 KiB | 0 B |
| `push_scaled!` | `TM_SU2` | 101,250 | 10 | 108.3 us | 40.6 us | **2.67x** | 791.3 KiB | 0 B |
| `push_scaled!` | `TM_SU2` | 101,250 | 30 | 108.0 us | 36.3 us | **2.98x** | 791.3 KiB | 0 B |
| `push_scaled!` | `TM_SU2` | 101,250 | 100 | 107.2 us | 41.9 us | **2.56x** | 791.3 KiB | 0 B |
| `push_scaled!` | `TM_SU2` | 1,002,528 | 10 | 938.6 us | 343.0 us | **2.74x** | 7.6 MiB | 0 B |
| `push_scaled!` | `TM_SU2` | 1,002,528 | 30 | 2.27 ms | 336.8 us | **6.74x** | 7.6 MiB | 0 B |
| `push_scaled!` | `TM_SU2` | 1,002,528 | 100 | 1.67 ms | 351.9 us | **4.76x** | 7.6 MiB | 0 B |
| `push_scaled!` | `TM_SU2` | 3,993,138 | 10 | 5.88 ms | 4.16 ms | **1.41x** | 30.5 MiB | 0 B |
| `push_scaled!` | `TM_SU2` | 3,993,138 | 30 | 6.09 ms | 4.46 ms | **1.36x** | 30.5 MiB | 0 B |

### 4.2 CPU Multi-Threaded (`-t 12`, `ComplexF64`) — `orth_CGS2` & `basistransform!`

| Op | Kind | `n` | `k` | KK Median | Proto Median | Speedup | Alloc KK | Alloc Proto |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `orth_CGS2` | `Vector` | 10,000 | 10 | 603.4 us | 144.2 us | **4.18x** | 22.4 KiB | 0 B |
| `orth_CGS2` | `Vector` | 10,000 | 30 | 1.45 ms | 223.4 us | **6.47x** | 22.8 KiB | 0 B |
| `orth_CGS2` | `Vector` | 10,000 | 100 | 1.98 ms | 700.3 us | **2.82x** | 23.8 KiB | 0 B |
| `orth_CGS2` | `Vector` | 100,000 | 10 | 2.77 ms | 1.64 ms | **1.69x** | 22.4 KiB | 0 B |
| `orth_CGS2` | `Vector` | 100,000 | 30 | 5.69 ms | 1.55 ms | **3.68x** | 22.8 KiB | 0 B |
| `orth_CGS2` | `Vector` | 100,000 | 100 | 26.20 ms | 20.23 ms | **1.29x** | 23.8 KiB | 0 B |
| `orth_CGS2` | `Vector` | 1,000,000 | 10 | 21.45 ms | 22.54 ms | **0.95x** | 22.4 KiB | 0 B |
| `orth_CGS2` | `Vector` | 1,000,000 | 30 | 36.08 ms | 37.56 ms | **0.96x** | 22.8 KiB | 0 B |
| `orth_CGS2` | `Vector` | 1,000,000 | 100 | 108.28 ms | 69.20 ms | **1.56x** | 23.8 KiB | 0 B |
| `orth_CGS2` | `Vector` | 4,000,000 | 10 | 75.41 ms | 56.04 ms | **1.35x** | 22.4 KiB | 0 B |
| `orth_CGS2` | `Vector` | 4,000,000 | 30 | 232.09 ms | 156.46 ms | **1.48x** | 22.8 KiB | 0 B |
| `orth_CGS2` | `Vector` | 4,000,000 | 100 | 756.61 ms | 457.10 ms | **1.66x** | 23.8 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 9,971 | 10 | 493.7 us | 108.3 us | **4.56x** | 12.6 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 9,971 | 30 | 1.16 ms | 162.5 us | **7.14x** | 13.0 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 9,971 | 100 | 4.70 ms | 360.4 us | **13.04x** | 14.0 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 99,179 | 10 | 1.53 ms | 912.8 us | **1.67x** | 12.6 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 99,179 | 30 | 3.31 ms | 1.43 ms | **2.32x** | 13.0 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 99,179 | 100 | 23.47 ms | 18.43 ms | **1.27x** | 14.0 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 981,819 | 10 | 23.74 ms | 22.75 ms | **1.04x** | 12.6 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 981,819 | 30 | 46.06 ms | 45.80 ms | **1.01x** | 13.0 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 981,819 | 100 | 123.23 ms | 130.85 ms | **0.94x** | 14.0 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 3,927,276 | 10 | 96.52 ms | 62.70 ms | **1.54x** | 12.6 KiB | 0 B |
| `orth_CGS2` | `TM_U1` | 3,927,276 | 30 | 225.05 ms | 143.93 ms | **1.56x** | 13.0 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 10,368 | 10 | 488.9 us | 214.6 us | **2.28x** | 75.1 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 10,368 | 30 | 1.10 ms | 287.2 us | **3.84x** | 200.5 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 10,368 | 100 | 3.50 ms | 565.1 us | **6.20x** | 639.0 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 101,250 | 10 | 1.73 ms | 2.38 ms | **0.73x** | 75.1 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 101,250 | 30 | 4.36 ms | 3.33 ms | **1.31x** | 200.5 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 101,250 | 100 | 26.49 ms | 22.00 ms | **1.20x** | 639.0 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 1,002,528 | 10 | 24.85 ms | 29.34 ms | **0.85x** | 75.1 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 1,002,528 | 30 | 56.86 ms | 53.43 ms | **1.06x** | 200.5 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 1,002,528 | 100 | 143.00 ms | 126.54 ms | **1.13x** | 639.0 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 3,993,138 | 10 | 84.41 ms | 93.19 ms | **0.91x** | 75.1 KiB | 0 B |
| `orth_CGS2` | `TM_SU2` | 3,993,138 | 30 | 219.08 ms | 144.95 ms | **1.51x** | 200.5 KiB | 0 B |
| `basistransform!` | `Vector` | 10,000 | 10 | 565.6 us | 3.56 ms | **0.16x** | 1.5 MiB | 0 B |
| `basistransform!` | `Vector` | 10,000 | 30 | 2.65 ms | 1.95 ms | **1.36x** | 4.6 MiB | 0 B |
| `basistransform!` | `Vector` | 10,000 | 100 | 13.10 ms | 8.04 ms | **1.63x** | 15.3 MiB | 0 B |
| `basistransform!` | `Vector` | 100,000 | 10 | 2.20 ms | 6.48 ms | **0.34x** | 15.3 MiB | 0 B |
| `basistransform!` | `Vector` | 100,000 | 30 | 9.84 ms | 17.91 ms | **0.55x** | 45.8 MiB | 0 B |
| `basistransform!` | `Vector` | 100,000 | 100 | 99.37 ms | 59.00 ms | **1.68x** | 152.6 MiB | 0 B |
| `basistransform!` | `Vector` | 1,000,000 | 10 | 10.94 ms | 35.21 ms | **0.31x** | 152.6 MiB | 0 B |
| `basistransform!` | `Vector` | 1,000,000 | 30 | 84.19 ms | 108.51 ms | **0.78x** | 457.8 MiB | 0 B |
| `basistransform!` | `Vector` | 1,000,000 | 100 | 988.06 ms | 370.92 ms | **2.66x** | 1.49 GiB | 0 B |
| `basistransform!` | `Vector` | 4,000,000 | 10 | 46.15 ms | 87.75 ms | **0.53x** | 610.4 MiB | 0 B |
| `basistransform!` | `Vector` | 4,000,000 | 30 | 354.81 ms | 287.63 ms | **1.23x** | 1.79 GiB | 0 B |
| `basistransform!` | `Vector` | 4,000,000 | 100 | 3.80 s | 1.96 s | **1.94x** | 5.96 GiB | 0 B |
| `basistransform!` | `TM_U1` | 9,971 | 10 | 822.3 us | 588.6 us | **1.40x** | 1.5 MiB | 0 B |
| `basistransform!` | `TM_U1` | 9,971 | 30 | 2.38 ms | 1.94 ms | **1.23x** | 4.6 MiB | 0 B |
| `basistransform!` | `TM_U1` | 9,971 | 100 | 11.91 ms | 6.27 ms | **1.90x** | 15.3 MiB | 0 B |
| `basistransform!` | `TM_U1` | 99,179 | 10 | 6.60 ms | 4.79 ms | **1.38x** | 15.1 MiB | 0 B |
| `basistransform!` | `TM_U1` | 99,179 | 30 | 46.51 ms | 13.05 ms | **3.56x** | 45.4 MiB | 0 B |
| `basistransform!` | `TM_U1` | 99,179 | 100 | 620.69 ms | 47.71 ms | **13.01x** | 151.4 MiB | 0 B |
| `basistransform!` | `TM_U1` | 981,819 | 10 | 71.33 ms | 33.71 ms | **2.12x** | 149.8 MiB | 0 B |
| `basistransform!` | `TM_U1` | 981,819 | 30 | 550.04 ms | 95.21 ms | **5.78x** | 449.5 MiB | 0 B |
| `basistransform!` | `TM_U1` | 981,819 | 100 | 7.06 s | 387.52 ms | **18.22x** | 1.46 GiB | 0 B |
| `basistransform!` | `TM_U1` | 3,927,276 | 10 | 296.23 ms | 109.92 ms | **2.69x** | 599.3 MiB | 0 B |
| `basistransform!` | `TM_U1` | 3,927,276 | 30 | 2.31 s | 359.26 ms | **6.42x** | 1.76 GiB | 0 B |
| `basistransform!` | `TM_SU2` | 10,368 | 10 | 1.26 ms | 580.9 us | **2.17x** | 1.6 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 10,368 | 30 | 6.64 ms | 1.98 ms | **3.35x** | 4.8 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 10,368 | 100 | 56.02 ms | 7.34 ms | **7.63x** | 15.9 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 101,250 | 10 | 6.94 ms | 5.07 ms | **1.37x** | 15.5 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 101,250 | 30 | 53.22 ms | 13.54 ms | **3.93x** | 46.4 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 101,250 | 100 | 736.33 ms | 47.88 ms | **15.38x** | 154.5 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 1,002,528 | 10 | 75.40 ms | 33.41 ms | **2.26x** | 153.0 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 1,002,528 | 30 | 710.39 ms | 102.25 ms | **6.95x** | 458.9 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 1,002,528 | 100 | 7.08 s | 388.25 ms | **18.24x** | 1.49 GiB | 0 B |
| `basistransform!` | `TM_SU2` | 3,993,138 | 10 | 287.23 ms | 108.83 ms | **2.64x** | 609.3 MiB | 0 B |
| `basistransform!` | `TM_SU2` | 3,993,138 | 30 | 1.91 s | 323.38 ms | **5.91x** | 1.79 GiB | 0 B |

### 4.3 GPU A100 (`Float64` & `Float32`) — `orth_CGS2`, `orth_CGS2_devh`, `basistransform!`, `project!`

| Op | Kind | Eltype | `n` | `k` | KK Median | Proto Median | Speedup | Host Alloc KK → Proto |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `orth_CGS2` | `CuVector` | `Float64` | 10,000 | 10 | 861.1 us | 129.8 us | **6.6x** | 16.4 KiB → 2.9 KiB |
| `orth_CGS2` | `CuVector` | `Float64` | 10,000 | 30 | 2.53 ms | 134.1 us | **18.9x** | 49.0 KiB → 3.1 KiB |
| `orth_CGS2` | `CuVector` | `Float64` | 10,000 | 100 | 8.80 ms | 153.6 us | **57.3x** | 163.4 KiB → 3.7 KiB |
| `orth_CGS2` | `CuVector` | `Float64` | 100,000 | 10 | 950.1 us | 138.5 us | **6.9x** | 16.4 KiB → 2.9 KiB |
| `orth_CGS2` | `CuVector` | `Float64` | 100,000 | 30 | 2.64 ms | 156.0 us | **16.9x** | 49.0 KiB → 3.1 KiB |
| `orth_CGS2` | `CuVector` | `Float64` | 100,000 | 100 | 9.85 ms | 388.0 us | **25.4x** | 163.2 KiB → 3.7 KiB |
| `orth_CGS2` | `CuVector` | `Float64` | 1,000,000 | 10 | 1.19 ms | 375.0 us | **3.2x** | 16.4 KiB → 2.9 KiB |
| `orth_CGS2` | `CuVector` | `Float64` | 1,000,000 | 30 | 3.67 ms | 870.3 us | **4.2x** | 49.0 KiB → 3.1 KiB |
| `orth_CGS2` | `CuVector` | `Float64` | 1,000,000 | 100 | 11.78 ms | 2.57 ms | **4.6x** | 163.4 KiB → 4.4 KiB |
| `orth_CGS2` | `CuVector` | `Float32` | 10,000 | 10 | 881.4 us | 134.7 us | **6.5x** | 16.3 KiB → 2.9 KiB |
| `orth_CGS2` | `CuVector` | `Float32` | 10,000 | 30 | 2.67 ms | 155.7 us | **17.2x** | 48.9 KiB → 3.0 KiB |
| `orth_CGS2` | `CuVector` | `Float32` | 10,000 | 100 | 9.02 ms | 188.9 us | **47.8x** | 163.0 KiB → 3.2 KiB |
| `orth_CGS2` | `CuVector` | `Float32` | 100,000 | 10 | 858.1 us | 129.1 us | **6.6x** | 16.3 KiB → 2.9 KiB |
| `orth_CGS2` | `CuVector` | `Float32` | 100,000 | 30 | 2.61 ms | 138.6 us | **18.9x** | 48.9 KiB → 3.0 KiB |
| `orth_CGS2` | `CuVector` | `Float32` | 100,000 | 100 | 9.11 ms | 202.8 us | **44.9x** | 163.0 KiB → 3.2 KiB |
| `orth_CGS2` | `CuVector` | `Float32` | 1,000,000 | 10 | 1.05 ms | 247.6 us | **4.2x** | 16.3 KiB → 2.9 KiB |
| `orth_CGS2` | `CuVector` | `Float32` | 1,000,000 | 30 | 3.24 ms | 509.5 us | **6.3x** | 48.9 KiB → 3.0 KiB |
| `orth_CGS2` | `CuVector` | `Float32` | 1,000,000 | 100 | 10.12 ms | 1.56 ms | **6.5x** | 163.0 KiB → 4.0 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float64` | 9,971 | 10 | 961.1 us | 138.8 us | **6.9x** | 16.4 KiB → 2.9 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float64` | 9,971 | 30 | 2.61 ms | 133.0 us | **19.6x** | 49.0 KiB → 3.1 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float64` | 9,971 | 100 | 8.65 ms | 138.4 us | **62.5x** | 163.4 KiB → 3.7 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float64` | 99,179 | 10 | 894.7 us | 140.1 us | **6.4x** | 16.4 KiB → 2.9 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float64` | 99,179 | 30 | 2.75 ms | 155.4 us | **17.7x** | 49.0 KiB → 3.1 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float64` | 99,179 | 100 | 9.78 ms | 350.9 us | **27.9x** | 163.4 KiB → 3.7 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float64` | 981,819 | 10 | 1.12 ms | 361.9 us | **3.1x** | 16.4 KiB → 2.9 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float64` | 981,819 | 30 | 3.52 ms | 835.6 us | **4.2x** | 49.0 KiB → 3.1 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float64` | 981,819 | 100 | 11.43 ms | 2.56 ms | **4.5x** | 177.8 KiB → 4.4 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float32` | 9,971 | 10 | 841.1 us | 128.7 us | **6.5x** | 16.3 KiB → 2.9 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float32` | 9,971 | 30 | 2.56 ms | 151.4 us | **16.9x** | 48.9 KiB → 3.0 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float32` | 9,971 | 100 | 8.53 ms | 154.7 us | **55.1x** | 162.8 KiB → 3.2 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float32` | 99,179 | 10 | 961.2 us | 139.4 us | **6.9x** | 16.3 KiB → 2.9 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float32` | 99,179 | 30 | 2.81 ms | 146.7 us | **19.2x** | 48.9 KiB → 3.0 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float32` | 99,179 | 100 | 9.30 ms | 210.5 us | **44.2x** | 163.0 KiB → 3.2 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float32` | 981,819 | 10 | 1.03 ms | 250.8 us | **4.1x** | 16.3 KiB → 2.9 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float32` | 981,819 | 30 | 3.09 ms | 485.9 us | **6.4x** | 48.9 KiB → 3.0 KiB |
| `orth_CGS2` | `CuTM_U1` | `Float32` | 981,819 | 100 | 10.32 ms | 1.47 ms | **7.0x** | 163.0 KiB → 4.0 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float64` | 10,368 | 10 | 7.52 ms | 146.9 us | **51.2x** | 234.2 KiB → 3.2 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float64` | 10,368 | 30 | 22.56 ms | 245.4 us | **91.9x** | 702.3 KiB → 3.4 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float64` | 10,368 | 100 | 78.06 ms | 162.0 us | **482.0x** | 2.3 MiB → 4.0 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float64` | 101,250 | 10 | 7.49 ms | 153.1 us | **48.9x** | 234.0 KiB → 3.2 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float64` | 101,250 | 30 | 24.85 ms | 180.1 us | **137.9x** | 702.5 KiB → 3.4 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float64` | 101,250 | 100 | 111.00 ms | 374.9 us | **296.1x** | 4.6 MiB → 4.0 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float64` | 1,002,528 | 10 | 8.35 ms | 427.6 us | **19.5x** | 234.2 KiB → 3.2 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float64` | 1,002,528 | 30 | 25.30 ms | 927.6 us | **27.3x** | 702.5 KiB → 3.4 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float64` | 1,002,528 | 100 | 102.75 ms | 2.65 ms | **38.7x** | 2.8 MiB → 4.8 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float32` | 10,368 | 10 | 7.44 ms | 138.0 us | **53.9x** | 234.2 KiB → 3.2 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float32` | 10,368 | 30 | 22.61 ms | 166.2 us | **136.1x** | 702.4 KiB → 3.3 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float32` | 10,368 | 100 | 75.93 ms | 165.2 us | **459.7x** | 2.3 MiB → 3.6 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float32` | 101,250 | 10 | 7.51 ms | 149.3 us | **50.3x** | 234.2 KiB → 3.2 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float32` | 101,250 | 30 | 22.19 ms | 163.4 us | **135.8x** | 702.4 KiB → 3.3 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float32` | 101,250 | 100 | 77.50 ms | 228.0 us | **340.0x** | 2.3 MiB → 3.6 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float32` | 1,002,528 | 10 | 8.21 ms | 311.9 us | **26.3x** | 234.2 KiB → 3.2 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float32` | 1,002,528 | 30 | 23.99 ms | 538.9 us | **44.5x** | 702.2 KiB → 3.3 KiB |
| `orth_CGS2` | `CuTM_SU2` | `Float32` | 1,002,528 | 100 | 84.30 ms | 1.68 ms | **50.2x** | 2.3 MiB → 4.3 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float64` | 10,000 | 10 | 861.1 us | 90.2 us | **9.5x** | 16.4 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float64` | 10,000 | 30 | 2.53 ms | 88.2 us | **28.7x** | 49.0 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float64` | 10,000 | 100 | 8.80 ms | 99.6 us | **88.4x** | 163.4 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float64` | 100,000 | 10 | 950.1 us | 93.5 us | **10.2x** | 16.4 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float64` | 100,000 | 30 | 2.64 ms | 102.9 us | **25.6x** | 49.0 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float64` | 100,000 | 100 | 9.85 ms | 305.7 us | **32.2x** | 163.2 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float64` | 1,000,000 | 10 | 1.19 ms | 320.7 us | **3.7x** | 16.4 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float64` | 1,000,000 | 30 | 3.67 ms | 827.2 us | **4.4x** | 49.0 KiB → 2.9 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float64` | 1,000,000 | 100 | 11.78 ms | 2.51 ms | **4.7x** | 163.4 KiB → 2.9 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float32` | 10,000 | 10 | 881.4 us | 93.3 us | **9.4x** | 16.3 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float32` | 10,000 | 30 | 2.67 ms | 112.4 us | **23.8x** | 48.9 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float32` | 10,000 | 100 | 9.02 ms | 118.2 us | **76.4x** | 163.0 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float32` | 100,000 | 10 | 858.1 us | 86.8 us | **9.9x** | 16.3 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float32` | 100,000 | 30 | 2.61 ms | 102.8 us | **25.4x** | 48.9 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float32` | 100,000 | 100 | 9.11 ms | 151.4 us | **60.2x** | 163.0 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float32` | 1,000,000 | 10 | 1.05 ms | 197.2 us | **5.3x** | 16.3 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float32` | 1,000,000 | 30 | 3.24 ms | 438.2 us | **7.4x** | 48.9 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuVector` | `Float32` | 1,000,000 | 100 | 10.12 ms | 1.47 ms | **6.9x** | 163.0 KiB → 2.9 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float64` | 9,971 | 10 | 961.1 us | 97.7 us | **9.8x** | 16.4 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float64` | 9,971 | 30 | 2.61 ms | 89.3 us | **29.3x** | 49.0 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float64` | 9,971 | 100 | 8.65 ms | 91.0 us | **95.1x** | 163.4 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float64` | 99,179 | 10 | 894.7 us | 94.4 us | **9.5x** | 16.4 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float64` | 99,179 | 30 | 2.75 ms | 106.3 us | **25.8x** | 49.0 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float64` | 99,179 | 100 | 9.78 ms | 305.1 us | **32.1x** | 163.4 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float64` | 981,819 | 10 | 1.12 ms | 308.7 us | **3.6x** | 16.4 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float64` | 981,819 | 30 | 3.52 ms | 808.9 us | **4.4x** | 49.0 KiB → 2.9 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float64` | 981,819 | 100 | 11.43 ms | 2.42 ms | **4.7x** | 177.8 KiB → 2.9 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float32` | 9,971 | 10 | 841.1 us | 87.3 us | **9.6x** | 16.3 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float32` | 9,971 | 30 | 2.56 ms | 105.6 us | **24.3x** | 48.9 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float32` | 9,971 | 100 | 8.53 ms | 111.8 us | **76.3x** | 162.8 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float32` | 99,179 | 10 | 961.2 us | 94.1 us | **10.2x** | 16.3 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float32` | 99,179 | 30 | 2.81 ms | 96.6 us | **29.1x** | 48.9 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float32` | 99,179 | 100 | 9.30 ms | 152.2 us | **61.1x** | 163.0 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float32` | 981,819 | 10 | 1.03 ms | 196.8 us | **5.2x** | 16.3 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float32` | 981,819 | 30 | 3.09 ms | 434.8 us | **7.1x** | 48.9 KiB → 2.5 KiB |
| `orth_CGS2_devh` | `CuTM_U1` | `Float32` | 981,819 | 100 | 10.32 ms | 1.36 ms | **7.6x** | 163.0 KiB → 2.9 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float64` | 10,368 | 10 | 7.52 ms | 103.4 us | **72.7x** | 234.2 KiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float64` | 10,368 | 30 | 22.56 ms | 117.3 us | **192.4x** | 702.3 KiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float64` | 10,368 | 100 | 78.06 ms | 115.5 us | **675.6x** | 2.3 MiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float64` | 101,250 | 10 | 7.49 ms | 104.5 us | **71.7x** | 234.0 KiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float64` | 101,250 | 30 | 24.85 ms | 123.5 us | **201.1x** | 702.5 KiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float64` | 101,250 | 100 | 111.00 ms | 317.0 us | **350.2x** | 4.6 MiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float64` | 1,002,528 | 10 | 8.35 ms | 380.7 us | **21.9x** | 234.2 KiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float64` | 1,002,528 | 30 | 25.30 ms | 917.8 us | **27.6x** | 702.5 KiB → 3.2 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float64` | 1,002,528 | 100 | 102.75 ms | 2.54 ms | **40.4x** | 2.8 MiB → 3.2 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float32` | 10,368 | 10 | 7.44 ms | 96.2 us | **77.3x** | 234.2 KiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float32` | 10,368 | 30 | 22.61 ms | 113.1 us | **200.0x** | 702.4 KiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float32` | 10,368 | 100 | 75.93 ms | 117.5 us | **646.2x** | 2.3 MiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float32` | 101,250 | 10 | 7.51 ms | 101.3 us | **74.2x** | 234.2 KiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float32` | 101,250 | 30 | 22.19 ms | 102.8 us | **216.0x** | 702.4 KiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float32` | 101,250 | 100 | 77.50 ms | 165.8 us | **467.4x** | 2.3 MiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float32` | 1,002,528 | 10 | 8.21 ms | 238.4 us | **34.5x** | 234.2 KiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float32` | 1,002,528 | 30 | 23.99 ms | 476.0 us | **50.4x** | 702.2 KiB → 2.8 KiB |
| `orth_CGS2_devh` | `CuTM_SU2` | `Float32` | 1,002,528 | 100 | 84.30 ms | 1.60 ms | **52.8x** | 2.3 MiB → 3.2 KiB |
| `basistransform!` | `CuVector` | `Float64` | 10,000 | 10 | 781.0 us | 26.1 us | **29.9x** | 33.9 KiB → 896 B |
| `basistransform!` | `CuVector` | `Float64` | 10,000 | 30 | 7.76 ms | 31.8 us | **243.8x** | 279.7 KiB → 896 B |
| `basistransform!` | `CuVector` | `Float64` | 10,000 | 100 | 76.89 ms | 45.0 us | **1707.9x** | 2.9 MiB → 896 B |
| `basistransform!` | `CuVector` | `Float64` | 100,000 | 10 | 806.4 us | 39.8 us | **20.2x** | 33.9 KiB → 896 B |
| `basistransform!` | `CuVector` | `Float64` | 100,000 | 30 | 7.24 ms | 94.0 us | **77.0x** | 279.7 KiB → 896 B |
| `basistransform!` | `CuVector` | `Float64` | 100,000 | 100 | 77.88 ms | 396.8 us | **196.3x** | 2.9 MiB → 896 B |
| `basistransform!` | `CuVector` | `Float64` | 1,000,000 | 10 | 1.37 ms | 418.3 us | **3.3x** | 33.9 KiB → 896 B |
| `basistransform!` | `CuVector` | `Float64` | 1,000,000 | 30 | 12.11 ms | 870.3 us | **13.9x** | 280.1 KiB → 1.3 KiB |
| `basistransform!` | `CuVector` | `Float64` | 1,000,000 | 100 | 126.26 ms | 3.49 ms | **36.2x** | 5.4 MiB → 1.3 KiB |
| `basistransform!` | `CuVector` | `Float32` | 10,000 | 10 | 850.3 us | 26.0 us | **32.7x** | 33.9 KiB → 896 B |
| `basistransform!` | `CuVector` | `Float32` | 10,000 | 30 | 7.49 ms | 29.1 us | **257.5x** | 279.7 KiB → 896 B |
| `basistransform!` | `CuVector` | `Float32` | 10,000 | 100 | 73.26 ms | 40.2 us | **1821.8x** | 2.9 MiB → 896 B |
| `basistransform!` | `CuVector` | `Float32` | 100,000 | 10 | 747.1 us | 33.0 us | **22.7x** | 33.9 KiB → 896 B |
| `basistransform!` | `CuVector` | `Float32` | 100,000 | 30 | 6.47 ms | 42.6 us | **151.9x** | 279.7 KiB → 896 B |
| `basistransform!` | `CuVector` | `Float32` | 100,000 | 100 | 74.27 ms | 253.4 us | **293.1x** | 2.9 MiB → 896 B |
| `basistransform!` | `CuVector` | `Float32` | 1,000,000 | 10 | 1.24 ms | 214.4 us | **5.8x** | 33.9 KiB → 896 B |
| `basistransform!` | `CuVector` | `Float32` | 1,000,000 | 30 | 9.79 ms | 419.4 us | **23.3x** | 280.1 KiB → 896 B |
| `basistransform!` | `CuVector` | `Float32` | 1,000,000 | 100 | 104.03 ms | 2.17 ms | **47.9x** | 2.9 MiB → 1.3 KiB |
| `basistransform!` | `CuTM_U1` | `Float64` | 9,971 | 10 | 862.9 us | 29.3 us | **29.5x** | 35.3 KiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float64` | 9,971 | 30 | 6.99 ms | 28.8 us | **243.2x** | 283.7 KiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float64` | 9,971 | 100 | 83.05 ms | 45.2 us | **1837.5x** | 3.0 MiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float64` | 99,179 | 10 | 797.3 us | 39.2 us | **20.3x** | 35.3 KiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float64` | 99,179 | 30 | 7.09 ms | 93.0 us | **76.3x** | 283.7 KiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float64` | 99,179 | 100 | 84.75 ms | 375.2 us | **225.9x** | 3.0 MiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float64` | 981,819 | 10 | 1.36 ms | 390.9 us | **3.5x** | 35.7 KiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float64` | 981,819 | 30 | 11.45 ms | 878.5 us | **13.0x** | 284.1 KiB → 1.5 KiB |
| `basistransform!` | `CuTM_U1` | `Float64` | 981,819 | 100 | 125.77 ms | 3.31 ms | **38.0x** | 3.0 MiB → 1.3 KiB |
| `basistransform!` | `CuTM_U1` | `Float32` | 9,971 | 10 | 791.7 us | 25.6 us | **31.0x** | 34.5 KiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float32` | 9,971 | 30 | 6.89 ms | 27.9 us | **246.8x** | 281.4 KiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float32` | 9,971 | 100 | 76.17 ms | 37.5 us | **2028.9x** | 2.9 MiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float32` | 99,179 | 10 | 793.0 us | 31.3 us | **25.4x** | 34.5 KiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float32` | 99,179 | 30 | 7.00 ms | 44.0 us | **159.0x** | 281.4 KiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float32` | 99,179 | 100 | 74.35 ms | 249.8 us | **297.6x** | 2.9 MiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float32` | 981,819 | 10 | 1.13 ms | 223.2 us | **5.0x** | 5.6 MiB → 1.3 KiB |
| `basistransform!` | `CuTM_U1` | `Float32` | 981,819 | 30 | 9.48 ms | 429.7 us | **22.1x** | 281.7 KiB → 896 B |
| `basistransform!` | `CuTM_U1` | `Float32` | 981,819 | 100 | 102.61 ms | 2.11 ms | **48.7x** | 2.9 MiB → 1.3 KiB |
| `basistransform!` | `CuTM_SU2` | `Float64` | 10,368 | 10 | 929.3 us | 28.9 us | **32.2x** | 35.3 KiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float64` | 10,368 | 30 | 7.21 ms | 28.6 us | **252.3x** | 283.7 KiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float64` | 10,368 | 100 | 83.57 ms | 47.7 us | **1751.9x** | 3.0 MiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float64` | 101,250 | 10 | 803.0 us | 39.5 us | **20.3x** | 35.3 KiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float64` | 101,250 | 30 | 8.10 ms | 95.6 us | **84.7x** | 283.7 KiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float64` | 101,250 | 100 | 76.00 ms | 407.7 us | **186.4x** | 3.0 MiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float64` | 1,002,528 | 10 | 1.59 ms | 399.3 us | **4.0x** | 35.7 KiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float64` | 1,002,528 | 30 | 12.22 ms | 887.7 us | **13.8x** | 284.1 KiB → 1.3 KiB |
| `basistransform!` | `CuTM_SU2` | `Float64` | 1,002,528 | 100 | 128.01 ms | 3.36 ms | **38.1x** | 3.0 MiB → 1.3 KiB |
| `basistransform!` | `CuTM_SU2` | `Float32` | 10,368 | 10 | 773.0 us | 24.0 us | **32.2x** | 34.5 KiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float32` | 10,368 | 30 | 6.76 ms | 27.1 us | **249.5x** | 281.4 KiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float32` | 10,368 | 100 | 89.30 ms | 37.6 us | **2377.4x** | 2.9 MiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float32` | 101,250 | 10 | 803.2 us | 31.5 us | **25.5x** | 34.5 KiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float32` | 101,250 | 30 | 6.84 ms | 44.1 us | **155.4x** | 281.4 KiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float32` | 101,250 | 100 | 75.96 ms | 251.8 us | **301.6x** | 2.9 MiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float32` | 1,002,528 | 10 | 1.14 ms | 226.0 us | **5.0x** | 491.8 KiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float32` | 1,002,528 | 30 | 11.69 ms | 471.9 us | **24.8x** | 281.7 KiB → 896 B |
| `basistransform!` | `CuTM_SU2` | `Float32` | 1,002,528 | 100 | 105.53 ms | 2.14 ms | **49.3x** | 2.9 MiB → 1.3 KiB |
| `project!` | `CuVector` | `Float64` | 10,000 | 10 | 344.5 us | 46.8 us | **7.4x** | 5.2 KiB → 944 B |
| `project!` | `CuVector` | `Float64` | 10,000 | 30 | 1.04 ms | 46.7 us | **22.3x** | 15.5 KiB → 944 B |
| `project!` | `CuVector` | `Float64` | 10,000 | 100 | 3.64 ms | 52.9 us | **68.9x** | 51.6 KiB → 944 B |
| `project!` | `CuVector` | `Float64` | 100,000 | 10 | 380.9 us | 49.0 us | **7.8x** | 5.2 KiB → 944 B |
| `project!` | `CuVector` | `Float64` | 100,000 | 30 | 1.09 ms | 68.3 us | **15.9x** | 15.5 KiB → 944 B |
| `project!` | `CuVector` | `Float64` | 100,000 | 100 | 3.96 ms | 111.3 us | **35.6x** | 51.6 KiB → 944 B |
| `project!` | `CuVector` | `Float64` | 1,000,000 | 10 | 457.5 us | 116.9 us | **3.9x** | 5.2 KiB → 944 B |
| `project!` | `CuVector` | `Float64` | 1,000,000 | 30 | 1.64 ms | 234.3 us | **7.0x** | 15.5 KiB → 944 B |
| `project!` | `CuVector` | `Float64` | 1,000,000 | 100 | 5.29 ms | 658.3 us | **8.0x** | 51.6 KiB → 944 B |
| `project!` | `CuVector` | `Float32` | 10,000 | 10 | 339.3 us | 47.8 us | **7.1x** | 5.0 KiB → 944 B |
| `project!` | `CuVector` | `Float32` | 10,000 | 30 | 1.05 ms | 48.0 us | **22.0x** | 15.5 KiB → 944 B |
| `project!` | `CuVector` | `Float32` | 10,000 | 100 | 3.57 ms | 52.8 us | **67.7x** | 51.6 KiB → 944 B |
| `project!` | `CuVector` | `Float32` | 100,000 | 10 | 365.0 us | 47.8 us | **7.6x** | 5.2 KiB → 944 B |
| `project!` | `CuVector` | `Float32` | 100,000 | 30 | 1.07 ms | 52.1 us | **20.5x** | 15.5 KiB → 944 B |
| `project!` | `CuVector` | `Float32` | 100,000 | 100 | 3.64 ms | 85.6 us | **42.5x** | 51.6 KiB → 944 B |
| `project!` | `CuVector` | `Float32` | 1,000,000 | 10 | 409.8 us | 91.6 us | **4.5x** | 5.2 KiB → 944 B |
| `project!` | `CuVector` | `Float32` | 1,000,000 | 30 | 1.26 ms | 146.7 us | **8.6x** | 15.5 KiB → 944 B |
| `project!` | `CuVector` | `Float32` | 1,000,000 | 100 | 4.06 ms | 405.5 us | **10.0x** | 51.6 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float64` | 9,971 | 10 | 385.4 us | 56.2 us | **6.9x** | 5.2 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float64` | 9,971 | 30 | 1.05 ms | 48.3 us | **21.7x** | 15.5 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float64` | 9,971 | 100 | 3.48 ms | 52.4 us | **66.4x** | 51.6 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float64` | 99,179 | 10 | 366.4 us | 49.2 us | **7.4x** | 5.2 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float64` | 99,179 | 30 | 1.09 ms | 68.0 us | **16.0x** | 15.5 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float64` | 99,179 | 100 | 3.97 ms | 108.7 us | **36.6x** | 51.6 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float64` | 981,819 | 10 | 429.4 us | 111.3 us | **3.9x** | 5.2 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float64` | 981,819 | 30 | 1.35 ms | 226.0 us | **6.0x** | 15.5 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float64` | 981,819 | 100 | 4.57 ms | 647.2 us | **7.1x** | 51.6 KiB → 1.3 KiB |
| `project!` | `CuTM_U1` | `Float32` | 9,971 | 10 | 348.7 us | 45.8 us | **7.6x** | 5.2 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float32` | 9,971 | 30 | 1.03 ms | 48.0 us | **21.5x** | 15.5 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float32` | 9,971 | 100 | 3.51 ms | 48.7 us | **72.1x** | 51.6 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float32` | 99,179 | 10 | 361.6 us | 48.0 us | **7.5x** | 5.2 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float32` | 99,179 | 30 | 1.12 ms | 52.7 us | **21.2x** | 15.5 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float32` | 99,179 | 100 | 4.16 ms | 87.0 us | **47.8x** | 51.6 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float32` | 981,819 | 10 | 398.9 us | 87.6 us | **4.6x** | 5.2 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float32` | 981,819 | 30 | 1.24 ms | 147.5 us | **8.4x** | 15.5 KiB → 944 B |
| `project!` | `CuTM_U1` | `Float32` | 981,819 | 100 | 4.10 ms | 397.8 us | **10.3x** | 51.6 KiB → 944 B |
| `project!` | `CuTM_SU2` | `Float64` | 10,368 | 10 | 3.63 ms | 52.0 us | **69.8x** | 114.1 KiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float64` | 10,368 | 30 | 11.12 ms | 55.2 us | **201.6x** | 342.2 KiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float64` | 10,368 | 100 | 37.67 ms | 61.0 us | **617.1x** | 1.1 MiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float64` | 101,250 | 10 | 3.69 ms | 55.7 us | **66.2x** | 114.1 KiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float64` | 101,250 | 30 | 11.48 ms | 77.4 us | **148.4x** | 342.0 KiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float64` | 101,250 | 100 | 39.26 ms | 122.7 us | **319.9x** | 1.1 MiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float64` | 1,002,528 | 10 | 4.10 ms | 124.7 us | **32.9x** | 114.1 KiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float64` | 1,002,528 | 30 | 12.23 ms | 239.1 us | **51.2x** | 342.2 KiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float64` | 1,002,528 | 100 | 51.53 ms | 720.3 us | **71.5x** | 1.5 MiB → 1.5 KiB |
| `project!` | `CuTM_SU2` | `Float32` | 10,368 | 10 | 3.74 ms | 51.2 us | **73.0x** | 114.1 KiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float32` | 10,368 | 30 | 10.92 ms | 63.9 us | **170.8x** | 342.2 KiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float32` | 10,368 | 100 | 36.48 ms | 54.3 us | **671.5x** | 1.1 MiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float32` | 101,250 | 10 | 3.73 ms | 54.8 us | **68.0x** | 114.1 KiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float32` | 101,250 | 30 | 10.74 ms | 62.8 us | **171.0x** | 342.2 KiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float32` | 101,250 | 100 | 37.62 ms | 98.5 us | **381.9x** | 1.1 MiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float32` | 1,002,528 | 10 | 4.12 ms | 98.4 us | **41.9x** | 114.1 KiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float32` | 1,002,528 | 30 | 12.00 ms | 155.7 us | **77.1x** | 342.0 KiB → 1.1 KiB |
| `project!` | `CuTM_SU2` | `Float32` | 1,002,528 | 100 | 38.94 ms | 408.1 us | **95.4x** | 1.1 MiB → 1.1 KiB |

### 4.4 GPU A100 (`ComplexF64` & `ComplexF32`) — `orth_CGS2_devh` & `basistransform!`

| Op | Kind | Eltype | `n` | `k` | KK Median | Proto Median | Speedup |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `orth_CGS2_devh` | `CuVector` | `ComplexF64` | 10,000 | 10 | 906.4 us | 91.7 us | **9.9x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF64` | 10,000 | 30 | 2.68 ms | 91.7 us | **29.3x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF64` | 10,000 | 100 | 9.79 ms | 111.5 us | **87.8x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF64` | 100,000 | 10 | 956.5 us | 128.7 us | **7.4x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF64` | 100,000 | 30 | 3.05 ms | 214.8 us | **14.2x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF64` | 100,000 | 100 | 10.07 ms | 567.9 us | **17.7x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF64` | 1,000,000 | 10 | 1.89 ms | 655.6 us | **2.9x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF64` | 1,000,000 | 30 | 5.54 ms | 1.59 ms | **3.5x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF64` | 1,000,000 | 100 | 18.78 ms | 4.67 ms | **4.0x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF32` | 10,000 | 10 | 936.2 us | 123.7 us | **7.6x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF32` | 10,000 | 30 | 2.64 ms | 110.4 us | **23.9x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF32` | 10,000 | 100 | 8.32 ms | 110.7 us | **75.1x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF32` | 100,000 | 10 | 976.8 us | 95.9 us | **10.2x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF32` | 100,000 | 30 | 2.93 ms | 123.2 us | **23.8x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF32` | 100,000 | 100 | 9.43 ms | 293.1 us | **32.2x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF32` | 1,000,000 | 10 | 1.18 ms | 319.2 us | **3.7x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF32` | 1,000,000 | 30 | 3.49 ms | 825.4 us | **4.2x** |
| `orth_CGS2_devh` | `CuVector` | `ComplexF32` | 1,000,000 | 100 | 11.54 ms | 2.43 ms | **4.8x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF64` | 9,971 | 10 | 1.02 ms | 97.9 us | **10.5x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF64` | 9,971 | 30 | 3.01 ms | 102.5 us | **29.3x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF64` | 9,971 | 100 | 9.11 ms | 115.7 us | **78.8x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF64` | 99,179 | 10 | 976.0 us | 126.9 us | **7.7x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF64` | 99,179 | 30 | 3.20 ms | 214.9 us | **14.9x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF64` | 99,179 | 100 | 10.25 ms | 552.1 us | **18.6x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF64` | 981,819 | 10 | 1.86 ms | 665.5 us | **2.8x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF64` | 981,819 | 30 | 5.55 ms | 1.62 ms | **3.4x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF64` | 981,819 | 100 | 17.61 ms | 4.66 ms | **3.8x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF32` | 9,971 | 10 | 890.6 us | 111.4 us | **8.0x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF32` | 9,971 | 30 | 2.81 ms | 112.6 us | **24.9x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF32` | 9,971 | 100 | 8.48 ms | 112.1 us | **75.7x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF32` | 99,179 | 10 | 908.5 us | 90.9 us | **10.0x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF32` | 99,179 | 30 | 2.84 ms | 109.4 us | **26.0x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF32` | 99,179 | 100 | 9.44 ms | 294.6 us | **32.0x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF32` | 981,819 | 10 | 1.19 ms | 313.6 us | **3.8x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF32` | 981,819 | 30 | 3.50 ms | 834.4 us | **4.2x** |
| `orth_CGS2_devh` | `CuTM_U1` | `ComplexF32` | 981,819 | 100 | 11.57 ms | 2.36 ms | **4.9x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF64` | 10,368 | 10 | 8.68 ms | 119.6 us | **72.6x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF64` | 10,368 | 30 | 25.32 ms | 116.0 us | **218.3x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF64` | 10,368 | 100 | 81.70 ms | 123.0 us | **664.5x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF64` | 101,250 | 10 | 8.56 ms | 142.0 us | **60.3x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF64` | 101,250 | 30 | 28.76 ms | 229.6 us | **125.3x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF64` | 101,250 | 100 | 103.81 ms | 581.4 us | **178.6x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF64` | 1,002,528 | 10 | 10.84 ms | 710.1 us | **15.3x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF64` | 1,002,528 | 30 | 54.51 ms | 1.73 ms | **31.5x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF64` | 1,002,528 | 100 | 96.35 ms | 4.85 ms | **19.9x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF32` | 10,368 | 10 | 7.62 ms | 1.82 ms | **4.2x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF32` | 10,368 | 30 | 24.06 ms | 118.8 us | **202.5x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF32` | 10,368 | 100 | 73.30 ms | 182.2 us | **402.4x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF32` | 101,250 | 10 | 7.42 ms | 98.2 us | **75.6x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF32` | 101,250 | 30 | 23.87 ms | 121.1 us | **197.1x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF32` | 101,250 | 100 | 82.00 ms | 323.9 us | **253.1x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF32` | 1,002,528 | 10 | 8.34 ms | 377.6 us | **22.1x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF32` | 1,002,528 | 30 | 27.04 ms | 955.7 us | **28.3x** |
| `orth_CGS2_devh` | `CuTM_SU2` | `ComplexF32` | 1,002,528 | 100 | 114.16 ms | 2.53 ms | **45.2x** |
| `basistransform!` | `CuVector` | `ComplexF64` | 10,000 | 10 | 772.2 us | 26.9 us | **28.7x** |
| `basistransform!` | `CuVector` | `ComplexF64` | 10,000 | 30 | 6.78 ms | 29.6 us | **229.1x** |
| `basistransform!` | `CuVector` | `ComplexF64` | 10,000 | 100 | 73.72 ms | 106.7 us | **691.1x** |
| `basistransform!` | `CuVector` | `ComplexF64` | 100,000 | 10 | 778.0 us | 61.9 us | **12.6x** |
| `basistransform!` | `CuVector` | `ComplexF64` | 100,000 | 30 | 8.33 ms | 210.7 us | **39.5x** |
| `basistransform!` | `CuVector` | `ComplexF64` | 100,000 | 100 | 79.21 ms | 942.1 us | **84.1x** |
| `basistransform!` | `CuVector` | `ComplexF64` | 1,000,000 | 10 | 3.56 ms | 626.4 us | **5.7x** |
| `basistransform!` | `CuVector` | `ComplexF64` | 1,000,000 | 30 | 27.23 ms | 1.68 ms | **16.2x** |
| `basistransform!` | `CuVector` | `ComplexF64` | 1,000,000 | 100 | 304.89 ms | 8.59 ms | **35.5x** |
| `basistransform!` | `CuVector` | `ComplexF32` | 10,000 | 10 | 912.9 us | 27.8 us | **32.8x** |
| `basistransform!` | `CuVector` | `ComplexF32` | 10,000 | 30 | 6.74 ms | 27.7 us | **243.0x** |
| `basistransform!` | `CuVector` | `ComplexF32` | 10,000 | 100 | 74.42 ms | 86.4 us | **861.3x** |
| `basistransform!` | `CuVector` | `ComplexF32` | 100,000 | 10 | 872.8 us | 53.1 us | **16.4x** |
| `basistransform!` | `CuVector` | `ComplexF32` | 100,000 | 30 | 7.89 ms | 108.3 us | **72.8x** |
| `basistransform!` | `CuVector` | `ComplexF32` | 100,000 | 100 | 73.41 ms | 773.8 us | **94.9x** |
| `basistransform!` | `CuVector` | `ComplexF32` | 1,000,000 | 10 | 1.38 ms | 475.0 us | **2.9x** |
| `basistransform!` | `CuVector` | `ComplexF32` | 1,000,000 | 30 | 12.10 ms | 933.0 us | **13.0x** |
| `basistransform!` | `CuVector` | `ComplexF32` | 1,000,000 | 100 | 127.22 ms | 7.01 ms | **18.2x** |
| `basistransform!` | `CuTM_U1` | `ComplexF64` | 9,971 | 10 | 889.9 us | 28.4 us | **31.4x** |
| `basistransform!` | `CuTM_U1` | `ComplexF64` | 9,971 | 30 | 7.14 ms | 36.1 us | **197.7x** |
| `basistransform!` | `CuTM_U1` | `ComplexF64` | 9,971 | 100 | 77.27 ms | 106.3 us | **727.2x** |
| `basistransform!` | `CuTM_U1` | `ComplexF64` | 99,179 | 10 | 805.9 us | 61.8 us | **13.0x** |
| `basistransform!` | `CuTM_U1` | `ComplexF64` | 99,179 | 30 | 8.07 ms | 215.2 us | **37.5x** |
| `basistransform!` | `CuTM_U1` | `ComplexF64` | 99,179 | 100 | 84.38 ms | 969.9 us | **87.0x** |
| `basistransform!` | `CuTM_U1` | `ComplexF64` | 981,819 | 10 | 3.45 ms | 614.8 us | **5.6x** |
| `basistransform!` | `CuTM_U1` | `ComplexF64` | 981,819 | 30 | 28.31 ms | 1.74 ms | **16.3x** |
| `basistransform!` | `CuTM_U1` | `ComplexF64` | 981,819 | 100 | 291.45 ms | 8.85 ms | **32.9x** |
| `basistransform!` | `CuTM_U1` | `ComplexF32` | 9,971 | 10 | 874.5 us | 26.8 us | **32.6x** |
| `basistransform!` | `CuTM_U1` | `ComplexF32` | 9,971 | 30 | 6.98 ms | 31.2 us | **223.3x** |
| `basistransform!` | `CuTM_U1` | `ComplexF32` | 9,971 | 100 | 76.04 ms | 86.4 us | **880.6x** |
| `basistransform!` | `CuTM_U1` | `ComplexF32` | 99,179 | 10 | 806.8 us | 52.8 us | **15.3x** |
| `basistransform!` | `CuTM_U1` | `ComplexF32` | 99,179 | 30 | 7.15 ms | 108.3 us | **66.0x** |
| `basistransform!` | `CuTM_U1` | `ComplexF32` | 99,179 | 100 | 75.93 ms | 771.7 us | **98.4x** |
| `basistransform!` | `CuTM_U1` | `ComplexF32` | 981,819 | 10 | 1.40 ms | 485.6 us | **2.9x** |
| `basistransform!` | `CuTM_U1` | `ComplexF32` | 981,819 | 30 | 11.49 ms | 947.5 us | **12.1x** |
| `basistransform!` | `CuTM_U1` | `ComplexF32` | 981,819 | 100 | 127.06 ms | 6.93 ms | **18.3x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF64` | 10,368 | 10 | 966.9 us | 29.8 us | **32.5x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF64` | 10,368 | 30 | 7.38 ms | 35.7 us | **206.8x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF64` | 10,368 | 100 | 84.87 ms | 106.2 us | **798.9x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF64` | 101,250 | 10 | 963.7 us | 64.4 us | **15.0x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF64` | 101,250 | 30 | 8.36 ms | 216.9 us | **38.5x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF64` | 101,250 | 100 | 89.06 ms | 1.01 ms | **87.8x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF64` | 1,002,528 | 10 | 3.55 ms | 622.4 us | **5.7x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF64` | 1,002,528 | 30 | 29.30 ms | 1.71 ms | **17.1x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF64` | 1,002,528 | 100 | 303.56 ms | 8.61 ms | **35.3x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF32` | 10,368 | 10 | 817.8 us | 26.2 us | **31.2x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF32` | 10,368 | 30 | 6.82 ms | 31.8 us | **214.8x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF32` | 10,368 | 100 | 74.54 ms | 83.8 us | **889.4x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF32` | 101,250 | 10 | 829.1 us | 53.3 us | **15.6x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF32` | 101,250 | 30 | 8.47 ms | 130.1 us | **65.1x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF32` | 101,250 | 100 | 75.10 ms | 795.1 us | **94.5x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF32` | 1,002,528 | 10 | 1.40 ms | 486.2 us | **2.9x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF32` | 1,002,528 | 30 | 14.32 ms | 952.6 us | **15.0x** |
| `basistransform!` | `CuTM_SU2` | `ComplexF32` | 1,002,528 | 100 | 126.91 ms | 7.05 ms | **18.0x** |

## 5. Analysis: Where Strided Wins, Where It Does Not, & Crossover Points

### Where Strided Wins Strongly
1. **GPU (all vector kinds, all sizes)**:
   - **`basistransform!`** achieves **35x–44x median** (and **36x at `n=1e6, k=100`**, **1700x–3000x at `n<=1e4, k=100`**). `OrthonormalBasis` executes `O(k^2)` sequential `scale!!`/`add!!` kernel launches (`10,000` launches at `k=100`), whereas `StridedBasisProto` executes **1 cuBLAS GEMM + 1 `copyto!`**.
   - **`project!` and `orth_CGS2`** achieve **9x–15x median** on `CuVector`/`CuTM_Trivial`/`CuTM_U1` (**10x–12x** with device-resident `h`), and **52x–86x median (up to 1677x!) on `CuTM_SU2`**. On `CuTM_SU2`, `TensorKit.inner` loops over sectors on the host and triggers a host-device synchronization on every sector of every basis vector (`k * N_blocks` syncs per pass); a single flat `w .* x` broadcast + cuBLAS `gemv` eliminates all of them.
   - **End-to-end GPU Arnoldi (`k=30`) & GMRES restart (`30 → 15`)** at `n=10^5` run **5.25x–6.55x faster** wall-clock across all four element types.
2. **CPU `TensorMap`s (`TM_Trivial`, `TM_U1`, `TM_SU2`)**:
   - `KrylovKit._use_multithreaded_array_kernel(T)` is `false` for `TensorMap` (`!(T <: Array)`). Consequently, `basistransform!` and `rmul!(V, Givens)` fall back to allocating, unblocked `VectorInterface` loops. `StridedBasisProto` delivers **2.65x–3.38x median** on `basistransform!`, **4.6x–5.7x median** on `rmul_Givens!`, **2.1x–2.5x median** on `orth_CGS2`, and **zero per-step allocations** (`0 B` vs `64 MiB–1.88 GiB` at `n=4e6`).
3. **Copy-in `push_scaled!` (CPU & GPU)**:
   - Eliminates `scale(r, 1/β)` allocation on every Krylov step: **2.4x–4.0x** faster on 12-thread CPU, **5.7x–9.1x** on 1-thread CPU, and **1.7x–2.7x** on GPU, with **0 B** allocated.
4. **Single-threaded CPU (`-t 1`)**:
   - `basistransform!` wins by **3.0x–3.6x** even on plain `Vector` (since KrylovKit disables its cache-blocked kernel when `get_num_threads() == 1`).

### Where Strided Does NOT Win (and Crossover Points)
1. **`orth_MGS2` (unweighted)**:
   - MGS is inherently sequential BLAS-1 (`dot` + `axpy!` per column), so strided storage gives **~1.00x–1.14x** (parity) on CPU and GPU for `Vector`, `TM_Trivial`, and `TM_U1`.
   - *Exception*: On `CuTM_SU2` (GPU), flat weighted MGS2 is still **7.5x faster** than `TensorKit.inner`'s per-sector host loop. Conversely, on 12-thread CPU `TM_SU2`, materializing `wb .= w .* vflat` inside the `2k` MGS loop drops speedup to **0.52x** — if weighted MGS is supported on CPU, it should use a fused 1-pass weighted dot loop without writing `wb`.
2. **Multi-threaded CPU `Vector` `basistransform!` at small `k` (`k <= 30`)**:
   - `KrylovKit.basistransform_linear_multithreaded!` uses a hand-tuned `BLOCKSIZE=4096` cache-blocked kernel directly into `b2` without a trailing `copyto!`. On plain `Vector` with 12 threads, OpenBLAS `gemm! + copyto!` is slower at `k=10` (`0.38x–0.56x`) and `k=30` (`0.59x–0.91x`), crossing over between **`k=30` and `k=100`**, where BLAS-3 GEMM wins by **1.58x–2.17x** while allocating **0 B** instead of `n * k * sizeof(E)` bytes.
   - *Note*: Swapping `b.data` and `b.work` pointers (double-buffering) eliminates the `copyto!` entirely, recovering ~30–40% of `basistransform!` time on CPU and GPU.
3. **Very large `n` (`n >= 1e6`) on CPU**:
   - Memory-bandwidth bound: `orth_CGS2` speedups narrow from **5x–35x** (`n <= 1e4`) to **1.1x–1.7x** (`n = 4e6`), though still consistently positive and allocation-free.

## 6. Concrete Recommendations for the `KrylovKit.Basis{T}` Interface

1. **Overridable Basis Kernels (the minimal high-leverage hook set)**:
   - `push!(V, x)` and a fused `push_scaled!(V, x, α)` (or `append_scaled!`) for zero-alloc copy-in during `expand!`.
   - `project!!(h, V, x, α, β, r)` and `unproject!!(y, V, h, α, β, r)` — these automatically accelerate CGS, CGS2, CGS-IR, and linear combinations (`V * h`).
   - `orthogonalize!!(v, V, h, alg)` / `reorthogonalize!!` — overriding CGS2 on a strided basis avoids the `s = similar(x)` allocation in `reorthogonalize!!` and (on GPU) allows keeping `h` on device between passes (worth an extra **1.4x** on GPU: `9.0x → 12.2x` on `CuVector`, `52.5x → 76.5x` on `CuTM_SU2`).
   - `basistransform!(V, U)` — single biggest win on GPU (**35x–44x**) and CPU `TensorMap`s (**2.7x–3.4x**). Allow double-buffer pointer swap (`V.data, V.work = V.work, V.data`) to eliminate the post-GEMM `copyto!`.
   - `rmul!(V, G::Givens)` and `rank1update!(V, y, x, α, β, r)` — important for GMRES/Givens and `TensorMap`s (**4.6x–5.7x** on CPU, **2.5x–2.8x** on GPU).
   - `resize!(V, k)` / `empty!(V)` / `sizehint!(V, kmax)` — preserve preallocated capacity across restarts (`shrink!`, `initialize!`).
2. **How Non-Euclidean / Quantum-Dimension Weights Should Be Expressed**:
   - Expose an opt-in trait `basis_weights(proto) -> Union{Nothing, AbstractVector}` (default `nothing`).
   - Keep basis columns **unweighted (raw)** so `unproject!`, `basistransform!`, `rmul!(V, G)`, and `getindex` remain pure unweighted linear algebra; apply `w` **only** inside `project!` (`V' * (w .* x)`) and `norm`.
   - For `TensorMap` with `!(FusionStyle(sectortype(t)) isa UniqueFusion)` (e.g. `SU2Irrep`), `basis_weights(t)` populates a real vector matching `t.data`'s device with `w[r] .= dim(c)` from `TensorKit.blockstructure(space(t))` once at basis construction.
3. **Is a `flatstorage` / `wrapflat` Trait Sufficient for `TensorMap` (incl. `CuArray`-backed)?**:
   - **Almost, with one critical CPU caveat**:
     - `flatstorage(t::TensorMap) = t.data` is completely sufficient for all BLAS-2/3 kernels (`project!`, `unproject!`, `basistransform!`, `rmul_Givens!`, `push_scaled!`), on both CPU and GPU.
     - For `getindex(V, j)` (needed to pass `V[j]` to `apply(operator, V[j])`):
       - On **GPU** (`CuMatrix`), `TensorMap(view(M, :, j), sp)` works directly with zero copies and zero offset bugs.
       - On **CPU** (`Matrix`), `TensorMap` requires `A <: DenseVector{T}` (rejecting `SubArray`), and `TensorKit.StridedSubblocks` assumes zero-offset storage. Therefore `wrapflat` on CPU **must** either (a) wrap column `j` as a zero-offset `Vector{E}` via `Base.wrap(Array, unsafe_wrap(Memory{E}, pointer(M, 1 + (j-1)*n), n), (n,))` (keeping `V.data` alive with `GC.@preserve` / a strong reference, or returning a safe wrapper), **or** (b) copy into a single preallocated scratch `TensorMap` when `getindex` escapes. Option (a) is zero-copy and verified `0.0` error on `permute` & `inner`, but `KrylovKit` should keep the trait strictly opt-in (e.g. `KrylovKit.StorageLayout` / `StridedBasis` constructor) so generic `VectorInterface` types remain 100% bit-identical on `OrthonormalBasis`.
4. **Raw TSV Data**: Full unaggregated benchmark outputs (`806` CPU-t12 rows, `512` CPU-t1 rows, `1400` GPU-A100 rows) were generated by `bench_cpu.jl` and `bench_gpu.jl` and archived in the swarm checkpoint directory.
