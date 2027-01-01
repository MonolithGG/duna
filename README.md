<p align="center">
  <img src="docs/art/cover.svg" alt="Duna / Monolith" width="100%">
</p>

<p align="center">
  <img src="docs/art/version.svg" alt="Duna v0.2.0">
  <img src="docs/art/api.svg" alt="API C++20">
  <img src="docs/art/gpu.svg" alt="GPU Wave64">
  <img src="docs/art/os.svg" alt="Windows and Linux x64">
</p>

<p align="center">
  <strong>FP32 compute backend in C++20 for AMD Polaris (RX 400 / RX 500) on Windows and Linux x86-64.</strong><br>
  Vulkan/SPIR-V, hand-written GCN 1.2 assembly kernels, and a lean public API.
</p>

---

## Overview

**Duna** executes vector operations (`AXPY`), matrix multiplication (`SGEMM`), and custom SPIR-V compute shaders directly on the GPU. The runtime combines two execution paths:

- **Vulkan / SPIR-V**: handles arbitrary matrix shapes (including irregular dimensions), batched kernel sequences on a single queue with pipeline/descriptor caching, and external SPIR-V modules.
- **Native GCN 1.2**: assembles AMDCL2 binaries from hand-written GCN assembly ([`axpy.s`](kernels/axpy.s) and [`gemm.s`](kernels/gemm.s)) and dispatches them via `clCreateProgramWithBinary` on the AMD OpenCL driver.

On the reference GPU (**AMD Radeon RX 580 2048SP 8 GiB**, 32 CUs, Vulkan driver `26.12.1`, OpenCL `3584.0 PAL,HSAIL`), Duna reaches **4.357 TFLOP/s** in FP32 SGEMM (`2048 × 2048 × 2048`, full reference run) and **186.9 GB/s** in AXPY (latest quick run; full reference run 187.33 GB/s).

> For multi-model LLM inference built on top of Duna (**Gemma 3 270M** at `464 tok/s` Q4 / `437 tok/s` mixed and **Qwen3.5-2B** at `96 tok/s` Q4 / `44 tok/s` BF16, banked v2 with BF16 rerank), see the companion repository **[Aria](https://github.com/MonolithGG/aria)**.

---

## Performance on RX 580 2048SP

GPU-only measurements with buffers resident in VRAM (medians from Vulkan timestamps / OpenCL events). Full report and history in [`RESULTADOS.md`](RESULTADOS.md) and [`reports/v02/`](reports/v02/).

| Operation | Vulkan / SPIR-V | Native GCN 1.2 | Winning time | Winning kernel |
| --- | ---: | ---: | ---: | --- |
| AXPY `8,388,608` elements | **186.91 GB/s** | 186.63 GB/s | `0.5386 ms` | `vk_axpy_x1_256` |
| AXPY `16,777,219` elements | 186.97 GB/s | **187.33 GB/s** | `1.0747 ms` | `gcn_axpy_x1_128` |
| SGEMM `512 × 512 × 512` | **2.129 TFLOP/s** | 1.816 TFLOP/s | `0.1261 ms` | `vk_load_16x16_4x4_k16_p0` |
| SGEMM `1024 × 1024 × 1024` | 3.426 TFLOP/s | **3.920 TFLOP/s** | `0.5478 ms` | `gcn_tile_128_k16` |
| SGEMM `1024 × 2048 × 512` | 3.610 TFLOP/s | **3.899 TFLOP/s** | `0.5507 ms` | `gcn_tile_128_k16` |
| SGEMM `2048 × 2048 × 2048` | 3.878 TFLOP/s | **4.357 TFLOP/s** | `3.9432 ms` | `gcn_tile_128_k16` |
| SGEMM `513 × 1025 × 257` | **1.506 TFLOP/s** | — *(irregular shape)* | `0.1795 ms` | `vk_edge64` |

Rows not re-run in the latest quick pass are from the v0.2 full reference run ([`reports/v02/full.csv`](reports/v02/full.csv)); the updated AXPY and 1024³ SGEMM rows come from the latest `reports/quick.csv`.

- **Batched sequences (`sequence`)**: 17 dependent Vulkan AXPY launches dropped from `1,316.4 µs` (per-launch wait) to **`149.3 µs`** (8.82x) in a single batch on the graphics+compute queue; GCN `2,576.5 -> 1,191.4 µs` (2.16x).
- **CPU–GPU transfers (Vulkan)**: double-buffered 64 MiB staging with two fences overlaps host copies with device copies; latest 16 MiB upload/download medians are **`4.49 / 5.63 ms`** (1 MiB: `0.323 / 0.282 ms`). GCN 16 MiB: `3.09 / 2.97 ms`.
- **Numerical accuracy**: max absolute error of **`6.913 × 10⁻⁶`** against a CPU FP64 reference on random FP32 matrices; 181 validated kernel/shape combinations on Vulkan and 76 on GCN ([`reports/v02/duna-validation.txt`](reports/v02/duna-validation.txt)).

---

## Quick start

Run `python benchmark.py` to inspect the GPU, validate all kernels, and execute the full benchmark suite, or invoke the CLI directly (use ./out/duna on Linux):

```powershell
.\out\duna.exe info
.\out\duna.exe test
.\out\duna.exe bench --quick
.\out\duna.exe bench --full
```

**Runtime requirements:** installed AMD GPU driver, Vulkan loader, and Visual C++ x64 runtime. The native GCN path also requires the 64-bit AMD OpenCL runtime with AMDCL2 ABI support. All kernels are embedded in the binary and static library.

---

## C++20 API

Include [`include/duna.hpp`](include/duna.hpp) and link against `out/duna.lib` with MSVC x64 (`/std:c++20 /MD`). Buffers take `float` element counts; `prepare` binds buffers and parameters for reuse across repeated `run()` calls. See the complete example in [`examples/gemm.cpp`](examples/gemm.cpp).

```cpp
#include "duna.hpp"

auto job = duna::Job::gemm(1024, 1024, 1024);
auto gpu = duna::Device::select(job, "reports/v02/full.profile");

auto a = gpu.allocate(1024 * 1024);
auto b = gpu.allocate(1024 * 1024);
auto c = gpu.allocate(1024 * 1024);
a.write(x);
b.write(y);

auto plan = gpu.prepare(job, a, b, c);
plan.run();
c.read(result);
```

### API reference

| Symbol | Description |
| --- | --- |
| `Job::gemm(m, n, k)` | Computes `C = A × B` (`M×K`, `K×N`, `M×N`), row-major, contiguous, non-transposed. |
| `Job::axpy(n, alpha)` | Computes `Z = αX + Y` into a separate output buffer. |
| `Device::select(job, profile)` | Picks the fastest matching backend and variant from a profile for the current GPU, driver, and shape; falls back to Vulkan if no match exists. |
| `Device(Backend::vulkan \| Backend::gcn, idx)` | Explicitly selects a backend and 0-based device index within that backend's enumeration. |
| `gpu.variants(job)` / `gpu.tune(...)` | Lists eligible kernels or benchmarks them on the supplied buffers and returns the fastest plan (checks finite outputs and `1e-5 + 1e-4·|ref|` tolerance). |
| `gpu.sequence(plans)` | Chains plans from the same session, keeping intermediate buffers in VRAM and synchronizing only once at the end. |
| `gpu.spirv(code, a, b, c, gx, gy, constants)` | Dispatches a custom SPIR-V module (`main` entry point, 3 SSBOs at set 0 bindings `0..2`, up to 128 B push constants). See [`tests/api.cpp`](tests/api.cpp). |
| `plan.run()` / `plan.time_ms()` | Synchronous execution on the session queue (`time_ms` times a single dispatch via device timestamps). |
| `plan.inspect()` | Returns VGPRs, SGPRs, LDS usage, and ISA disassembly when available (from CLRX on GCN or [`VK_AMD_shader_info`](https://docs.vulkan.org/refpages/latest/refpages/source/VK_AMD_shader_info.html) on Vulkan). |

---

## Optional PyTorch integration

[`bindings/duna_torch.py`](bindings/duna_torch.py) registers `torch.ops.duna.mm`, `torch.ops.duna.axpy`, and an autograd-enabled `Linear` layer:

```python
import torch
from bindings import duna_torch as duna

x = torch.randn(32, 640, requires_grad=True)
layer = duna.Linear(640, 128)
loss = layer(x).square().mean()
loss.backward()
```

These custom ops accept FP32 CPU tensors, transfer data to Duna, and return CPU tensors (Duna does not register a global `torch.device("duna")`). Copy overhead is measured in [`reports/v02/torch.csv`](reports/v02/torch.csv) (`14.81 ms` for `2048 x 2048` including transfers vs. `3.94 ms` GPU-only). Use the C++ API to keep buffers resident in VRAM across calls.

---

## Architecture & optimizations

- **Vulkan / SPIR-V**: parameterized kernel family in [`kernels/`](kernels/) varying workgroup geometry, per-thread accumulators, K-tile depth, and shared-memory layout (defaulting to `vk_load_16x16_4x8_k16_p0` on large shapes), plus a bounds-checked `vk_edge64` path for irregular shapes. The runtime caches compiled `VkPipeline`s by SPIR-V bytecode and `VkDescriptorSet`s by buffer triple, lazily records command buffers/query pools on first launch, elides redundant pipeline/descriptor/push-constant updates in `sequence()`, and streams large host–device transfers in 64 MiB chunks through two reusable staging buffers and fences so host copies overlap device copies.
- **Native GCN 1.2**: [`kernels/gemm.s`](kernels/gemm.s) partitions the output into `128 × 128` tiles with `256` threads per workgroup and `64` accumulators per thread (`128` VGPRs, `38` SGPRs, `16 KiB` LDS), overlapping next-tile loads with current-tile FMAs and supporting single- and double-buffered LDS variants.

---

## Repository layout

```text
├── include/duna.hpp      # Public C++20 API header
├── src/                  # Core implementation (Vulkan, GCN/AMDCL2, CLI, PyTorch bridge)
├── kernels/              # GLSL compute shaders (.comp) and GCN 1.2 assembly (.s)
├── bindings/             # Custom PyTorch operators
├── examples/             # Minimal SGEMM example (gemm.cpp)
├── tests/                # Public API, transfer, and PyTorch gradient tests
├── tools/                # Build and packaging scripts (build.py, package.py)
├── reports/              # CSVs, profiles, and validation logs (reference v0.1, v02, history)
└── RESULTADOS.md         # Detailed RX 580 2048SP benchmark write-up
```

---

## Building & methodology

Use Python 3.10+ and glslangValidator. Substitute python3 if needed.

- Windows x64 requires Visual Studio C++ x64 build tools. The shader compiler can also live in build/ or the Vulkan SDK Bin directory.
- Linux x86-64 requires a C++20 compiler, ar, Vulkan development libraries and a Vulkan driver. On Debian or Ubuntu install build-essential, libvulkan-dev and glslang-tools. Link out/libduna.a with -lvulkan -ldl -pthread. The CLI is ./out/duna. Install clrxasm and clrxdisasm for optional native kernels. Without CLRX the build uses Vulkan only. GCN requires a compatible AMD HSAIL OpenCL driver. Linux verification covers cross-compilation only. Published GPU results are from Windows.

```powershell
python build.py          # Build and run validation + quick benchmark suite
python build.py --full   # Build and run full benchmark suite across all shapes
```

On the first build, [`tools/build.py`](tools/build.py) downloads into `build/` and verifies SHA-256 checksums for [Vulkan-Headers v1.3.290](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.3.290), [OpenCL-Headers v2024.10.24](https://github.com/KhronosGroup/OpenCL-Headers/tree/v2024.10.24), and (on Windows) [CLRX 0.1.9](https://github.com/CLRX/CLRX-mirror/releases/tag/0.1.9). The build never modifies system drivers.

**Benchmark methodology:** every variant receives identical deterministic inputs (multiples of `1/32` for exact CPU verification) with outputs pre-filled with `NaN`. After 4 warmup runs, 11 to 41 samples are collected in shuffled order per backend, reporting P10, median, and P90 from device timestamps. SGEMM uses `2·M·N·K` FLOPs; AXPY counts `12 B/element` (2 reads + 1 write). Allocation, compilation, and CPU–GPU copies are excluded from kernel times and measured separately in `transfer.csv` and `sequence.csv`.

---

## Scope & limitations

- The native GCN backend requires **wave64** and the AMD PAL/HSAIL OpenCL driver. Pre-assembled binaries target `Ellesmere`, `Baffin`, and `gfx804` (hardware-validated on `Ellesmere`).
- Native GCN SGEMM requires `M` and `N` to be multiples of `128` and `K` a multiple of `8`; use Vulkan for all other shapes.
- Buffers use 32-bit byte addressing and are subject to driver and VRAM limits.
- The matrix/vector API targets FP32, contiguous buffers, and a single queue per session; there is no binary compatibility with CUDA or HIP.
