<p align="center">
  <img src="docs/art/cover.svg" alt="Duna / Monolith" width="100%">
</p>

<p align="center">
  <img src="docs/art/version.svg" alt="Duna v0.2.0">
  <img src="docs/art/api.svg" alt="API C++20">
  <img src="docs/art/gpu.svg" alt="GPU Wave64">
  <img src="docs/art/os.svg" alt="Windows x64">
</p>

<p align="center">
  <strong>Backend de computação FP32 em C++20 para AMD Polaris (RX 400 / RX 500) no Windows x64.</strong><br>
  Vulkan/SPIR-V, kernels escritos à mão em Assembly GCN 1.2 e API pública enxuta — sem ROCm, Vulkan SDK ou CLRX em tempo de execução.
</p>

---

## Visão geral

A **Duna** executa operações vetoriais (`AXPY`), multiplicação de matrizes (`SGEMM`) e shaders SPIR-V personalizados diretamente na GPU. O motor combina dois caminhos de execução:

- **Vulkan / SPIR-V**: cobre qualquer formato de matriz (inclusive dimensões irregulares), sequenciamento de kernels em lote na mesma fila e carregamento de módulos SPIR-V externos.
- **GCN 1.2 nativo**: monta binários AMDCL2 a partir de Assembly escrito à mão ([`axpy.s`](kernels/axpy.s) e [`gemm.s`](kernels/gemm.s)) e despacha via `clCreateProgramWithBinary` sobre o driver OpenCL AMD.

Na GPU de referência (**AMD Radeon RX 580 2048SP 8 GiB**, 32 CUs, driver Vulkan `26.12.1`, OpenCL `3584.0 PAL,HSAIL`), a Duna atinge **4,357 TFLOP/s** em SGEMM FP32 (`2048 × 2048 × 2048`) e **187,33 GB/s** em AXPY.

> Para inferência de LLM sobre a Duna, veja o projeto irmão **[Aria · Gemma 3 270M](https://github.com/MonolithGG/aria)**, que usa exclusivamente a API pública da Duna para rodar geração de texto na GPU.

---

## Desempenho na RX 580 2048SP (v0.2)

Medições de GPU com dados residentes em VRAM (medianas de timestamps Vulkan / eventos OpenCL). Relatório completo e histórico em [`RESULTADOS.md`](RESULTADOS.md) e [`reports/v02/`](reports/v02/).

| Operação | Vulkan / SPIR-V | GCN 1.2 nativo | Tempo vencedor | Kernel vencedor |
| --- | ---: | ---: | ---: | --- |
| AXPY `8.388.608` elementos | **186,86 GB/s** | **186,86 GB/s** | `0,5387 ms` | `vk_axpy_x1_256` / `gcn_axpy_x1_256` |
| AXPY `16.777.219` elementos | 186,97 GB/s | **187,33 GB/s** | `1,0747 ms` | `gcn_axpy_x1_128` |
| SGEMM `512 × 512 × 512` | **2,129 TFLOP/s** | 1,816 TFLOP/s | `0,1261 ms` | `vk_load_16x16_4x4_k16_p0` |
| SGEMM `1024 × 1024 × 1024` | 3,423 TFLOP/s | **3,931 TFLOP/s** | `0,5462 ms` | `gcn_tile_128_k16` |
| SGEMM `1024 × 2048 × 512` | 3,610 TFLOP/s | **3,899 TFLOP/s** | `0,5507 ms` | `gcn_tile_128_k16` |
| SGEMM `2048 × 2048 × 2048` | 3,878 TFLOP/s | **4,357 TFLOP/s** | `3,9432 ms` | `gcn_tile_128_k16` |
| SGEMM `513 × 1025 × 257` | **1,506 TFLOP/s** | — *(forma irregular)* | `0,1795 ms` | `vk_edge64` |

- **Encadeamento em lote (`sequence`)**: 17 lançamentos AXPY dependentes em Vulkan caíram de `1.321,7 µs` (espera por lançamento) para **`155,1 µs`** em lote único na fila gráfica/computação ([`reports/v02/sequence.csv`](reports/v02/sequence.csv)).
- **Precisão numérica**: erro absoluto máximo de **`6,913 × 10⁻⁶`** frente à referência FP64 na CPU em matrizes aleatórias FP32; 181 combinações validadas em Vulkan e 76 em GCN ([`reports/v02/duna-validation.txt`](reports/v02/duna-validation.txt)).

---

## Início rápido

Execute `.\benchmark.cmd` para inspecionar a GPU, validar todos os kernels e rodar a bateria completa, ou use o executável diretamente:

```powershell
.\out\duna.exe info
.\out\duna.exe test
.\out\duna.exe bench --quick
.\out\duna.exe bench --full
```

**Requisitos em tempo de execução:** driver AMD instalado, carregador Vulkan e runtime do Visual C++ x64. O caminho GCN nativo requer também o runtime OpenCL AMD 64 bits compatível com a ABI AMDCL2. Todos os kernels vêm embutidos no executável e na biblioteca estática.

---

## API C++20

Inclua [`include/duna.hpp`](include/duna.hpp) e vincule `out/duna.lib` com MSVC x64 (`/std:c++20 /MD`). Os buffers recebem contagens de elementos `float`; `prepare` vincula buffers e parâmetros para reutilização em múltiplas chamadas `run()`. Veja o exemplo completo em [`examples/gemm.cpp`](examples/gemm.cpp).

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

### Resumo da interface

| Símbolo | Descrição |
| --- | --- |
| `Job::gemm(m, n, k)` | Calcula `C = A × B` (`M×K`, `K×N`, `M×N`), row-major, contíguo, sem transposição. |
| `Job::axpy(n, alpha)` | Calcula `Z = αX + Y` com buffer de saída separado. |
| `Device::select(job, profile)` | Escolhe o backend e a variante mais rápida do perfil para a GPU, driver e dimensões; sem correspondência, usa Vulkan. |
| `Device(Backend::vulkan \| Backend::gcn, idx)` | Seleciona o backend explicitamente pelo índice na enumeração do respectivo backend. |
| `gpu.variants(job)` / `gpu.tune(...)` | Lista variantes elegíveis ou mede e retorna o plano mais rápido (validando finitude e tolerância `1e-5 + 1e-4·|ref|`). |
| `gpu.sequence(planos)` | Encadeia planos da mesma sessão preservando intermediários na VRAM e sincronizando apenas ao final. |
| `gpu.spirv(code, a, b, c, gx, gy, constants)` | Executa um módulo SPIR-V personalizado (entrada `main`, 3 SSBOs no set 0 bindings `0..2`, até 128 B de push constants). Veja [`tests/api.cpp`](tests/api.cpp). |
| `plan.run()` / `plan.time_ms()` | Execução síncrona na fila da sessão (`time_ms` mede um único despacho via timestamps da GPU). |
| `plan.inspect()` | Expõe VGPRs, SGPRs, LDS e listagem de ISA (via CLRX no GCN ou [`VK_AMD_shader_info`](https://docs.vulkan.org/refpages/latest/refpages/source/VK_AMD_shader_info.html) no Vulkan). |

---

## Integração opcional com PyTorch

O módulo [`bindings/duna_torch.py`](bindings/duna_torch.py) registra `torch.ops.duna.mm`, `torch.ops.duna.axpy` e a camada `Linear` com suporte a autograd:

```python
import torch
from bindings import duna_torch as duna

x = torch.randn(32, 640, requires_grad=True)
layer = duna.Linear(640, 128)
loss = layer(x).square().mean()
loss.backward()
```

Os operadores recebem tensores FP32 na CPU, transferem os dados para a Duna e retornam tensores na CPU (a Duna não registra `torch.device("duna")`). O impacto das cópias consta em [`reports/v02/torch.csv`](reports/v02/torch.csv) (`14,81 ms` em `2048 × 2048` com transferências, frente a `3,94 ms` na GPU). Para manter buffers residentes em VRAM entre operações, use a API C++.

---

## Arquitetura e otimizações

- **Vulkan / SPIR-V**: família de kernels em [`kernels/`](kernels/) variando tamanho de workgroup, acumuladores por thread, profundidade em K e layout de memória compartilhada, além de caminho dedicado com checagem de bordas (`vk_edge64`) para dimensões irregulares. O uso da fila com suporte a gráficos + computação reduziu a latência de sincronização entre despachos, e a sessão reaproveita memória de staging mapeada para cópias de até 128 MiB.
- **GCN 1.2 nativo**: [`kernels/gemm.s`](kernels/gemm.s) particiona a saída em tiles de `128 × 128` com `256` threads por grupo e `64` acumuladores por thread (`128` VGPRs, `38` SGPRs, `16 KiB` LDS), sobrepondo leituras do próximo bloco com as FMAs do bloco atual e suportando variantes de buffer simples ou duplo em LDS.

---

## Estrutura do repositório

```text
├── include/duna.hpp      # Cabeçalho da API pública C++20
├── src/                  # Implementação (Vulkan, GCN/AMDCL2, CLI, bridge PyTorch)
├── kernels/              # Shaders GLSL (.comp) e Assembly GCN 1.2 (.s)
├── bindings/             # Operadores personalizados para PyTorch
├── examples/             # Exemplo mínimo de SGEMM (gemm.cpp)
├── tests/                # Testes da API, transferências e gradientes PyTorch
├── tools/                # Scripts de build e empacotamento (build.py, package.py)
├── reports/              # CSVs, perfis e validações (reference v0.1, v02, history)
└── RESULTADOS.md         # Análise detalhada dos benchmarks na RX 580 2048SP
```

---

## Compilação e metodologia

**Pré-requisitos:** Visual Studio 2022 (ferramentas C++ x64), Python 3.10+ e `glslangValidator.exe` no `PATH`, em `build/` ou em `%VULKAN_SDK%\Bin` (testado com v15.1.0).

```powershell
.\build.cmd          # Compila e executa validação + bateria rápida
.\build.cmd --full   # Compila e executa a bateria completa em todos os tamanhos
```

Na primeira compilação, [`tools/build.py`](tools/build.py) baixa para `build/` e valida o SHA-256 de [Vulkan-Headers v1.3.290](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.3.290), [OpenCL-Headers v2024.10.24](https://github.com/KhronosGroup/OpenCL-Headers/tree/v2024.10.24) e [CLRX 0.1.9](https://github.com/CLRX/CLRX-mirror/releases/tag/0.1.9). O build não altera o driver do sistema.

**Metodologia de medição:** cada variante recebe entradas determinísticas (múltiplos de `1/32` para verificação exata contra a CPU) com saída pré-preenchida com `NaN`. Após 4 rodadas de aquecimento, são coletadas de 11 a 41 amostras em ordem embaralhada por backend, reportando P10, mediana e P90 via timestamps de dispositivo. SGEMM contabiliza `2·M·N·K` FLOPs; AXPY contabiliza `12 B/elemento` (2 leituras + 1 escrita). Alocação, compilação e transferências CPU–GPU ficam fora do tempo do kernel e são medidas separadamente em `transfer.csv` e `sequence.csv`.

---

## Escopo e limitações

- A camada GCN requer **wave64** e driver AMD PAL/HSAIL. Há binários montados para `Ellesmere`, `Baffin` e `gfx804` (validação em hardware real feita em `Ellesmere`).
- O SGEMM nativo GCN exige `M` e `N` múltiplos de `128` e `K` múltiplo de `8`; demais formatos devem usar Vulkan.
- Buffers utilizam endereçamento de bytes de 32 bits e respeitam os limites do driver e da VRAM.
- A API cobre FP32, buffers contíguos e uma fila por sessão; não há compatibilidade binária com CUDA ou HIP.
