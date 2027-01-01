# Duna 0.2 e Aria

Backend de computação FP32 em C++20 para Windows x64, com foco nas Radeon Polaris RX 400 e RX 500. A biblioteca executa operações vetoriais, multiplicação de matrizes e kernels SPIR-V personalizados. O caminho nativo usa Assembly GCN 1.2. A GPU validada foi uma Radeon RX 580 2048SP de 8 GiB.

## Gerar texto com Aria

Abra **Aria.cmd**. O motor separado usa a Duna para executar o Gemma 3 270M na GPU. O modelo base completa texto. Os pesos desta máquina foram obtidos na [distribuição pública da Unsloth](https://huggingface.co/unsloth/gemma-3-270m) e ficam fora do ZIP. O script **preparar.cmd** prepara uma instalação nova. Veja [instruções, modos e testes](aria/README.md) e [desempenho medido](RESULTADOS.md).

```powershell
.\Aria.cmd "A cidade de São Paulo é" --tokens 64
.\Aria.cmd "The capital of France is" --mode bf16 --tokens 32
```

## Rodar a bateria da Duna

Na pasta do projeto, abra **benchmark.cmd** para conferir o dispositivo, validar os kernels e executar a bateria completa. O executável fica em **out**. Veja o [relatório da RX 580](RESULTADOS.md) para consultar as medições de referência. Para usar o terminal no projeto, execute os comandos a seguir.

```powershell
.\out\duna.exe info
.\out\duna.exe test
.\out\duna.exe bench --quick
.\out\duna.exe bench --full
```

O programa usa o driver instalado, o carregador Vulkan e o runtime do Visual C++ x64. A execução nativa precisa também do OpenCL AMD de 64 bits compatível com a ABI AMDCL2. O executável contém os kernels compilados e dispensa ROCm, o Vulkan SDK e o CLRX em tempo de execução.

## Usar a biblioteca

Inclua **duna.hpp** e vincule **duna.lib** em um programa C++20 x64 com o runtime MSVC /MD. O exemplo [gemm.cpp](examples/gemm.cpp) é compilado e executado pela bateria de testes. Os buffers recebem quantidades de floats. A chamada a `prepare` fixa os buffers e os parâmetros. Cada nova chamada a `run` reutiliza o mesmo plano.

```cpp
auto job = duna::Job::gemm(1024, 1024, 1024);
auto gpu = duna::Device::select(job, "reports/full.profile");
auto a = gpu.allocate(1024 * 1024);
auto b = gpu.allocate(1024 * 1024);
auto c = gpu.allocate(1024 * 1024);
a.write(x);
b.write(y);
auto plan = gpu.prepare(job, a, b, c);
plan.run();
c.read(result);
```

- `Job::gemm(m, n, k)` calcula C = A × B. Os tamanhos são M × K, K × N e M × N, com linhas contíguas, sem transposição.
- `Job::axpy(n, alpha)` calcula Z = αX + Y, com saída separada.
- `Device::select` compara as medianas do perfil para a operação e as dimensões pedidas. Confere nome da placa, driver, destino e disponibilidade do kernel. Sem registro compatível usa Vulkan. O perfil seleciona o dispositivo para essa sessão. Para mudar de backend, crie outra sessão e envie novamente os dados.
- `Device(Backend::vulkan)` e `Device(Backend::gcn)` escolhem o caminho explicitamente. O índice opcional começa em zero e pertence à enumeração do respectivo backend.
- `gpu.variants(job)` lista os kernels elegíveis. `gpu.tune(job,a,b,c,9,referencia)` compara variantes desse dispositivo, sobrescreve C e devolve o plano vencedor. Forneça uma referência confiável para validar o cálculo. Sem ela, a comparação é com a primeira variante. O ajuste exige saídas finitas e usa tolerância absoluta de 1e-5 mais 1e-4 vezes o módulo da referência.
- `gpu.sequence(planos)` encadeia planos da mesma sessão na ordem fornecida. O lote preserva os buffers intermediários na GPU e espera somente no final. `run()` e `time_ms()` são síncronos e ambos executam o trabalho. Serialize as chamadas de uma mesma sessão.
- `gpu.spirv` aceita um módulo SPIR-V confiável como palavras de 32 bits, três buffers de armazenamento no conjunto 0 com bindings 0, 1 e 2, contagens de grupos em X e Y e até 128 bytes de constantes. Use o ponto de entrada `main` e recursos básicos de Vulkan 1.1. O chamador define os limites e a sincronização interna do shader. Consulte [tests/api.cpp](tests/api.cpp).
- `plan.inspect()` expõe os registradores, a memória compartilhada e a listagem de instruções quando disponíveis. No GCN a listagem sai do binário montado pelo CLRX. Em Vulkan, o driver pode fornecer a ISA por [VK_AMD_shader_info](https://docs.vulkan.org/refpages/latest/refpages/source/VK_AMD_shader_info.html).

## Integração opcional com PyTorch

O módulo [bindings/duna_torch.py](bindings/duna_torch.py) registra `torch.ops.duna.mm` e `torch.ops.duna.axpy` e fornece `Linear` com suporte a gradientes. Os operadores recebem tensores FP32 na CPU, transferem os dados para a Duna e devolvem tensores na CPU. O custo das cópias está nas medições de [torch.csv](reports/v02/torch.csv). Use a API C++ para manter buffers na VRAM entre chamadas.

```python
import torch
from bindings import duna_torch as duna

x = torch.randn(32, 640, requires_grad=True)
layer = duna.Linear(640, 128)
loss = layer(x).square().mean()
loss.backward()
```

Para instalar as dependências de teste, use `.\preparar.cmd --tests`. Para testar, execute `.\.venv\Scripts\python.exe tests\torch_ops.py`. É uma integração por operadores personalizados. A biblioteca não registra um dispositivo global `torch.device("duna")`.

## O que foi otimizado

Os shaders Vulkan são compilados para SPIR-V. As variantes de matriz variam o tamanho dos grupos, a quantidade de acumuladores, a profundidade do bloco e a organização da memória compartilhada. O caminho com verificações de borda cobre dimensões irregulares. Nesta Polaris, a fila com suporte a gráficos e computação reduziu a espera entre os kernels do motor. A sessão reaproveita a memória de transferência mapeada para cópias de até 128 MiB.

Os arquivos [axpy.s](kernels/axpy.s) e [gemm.s](kernels/gemm.s) usam instruções GCN escritas à mão. A Duna monta binários AMDCL2 e os envia ao driver por `clCreateProgramWithBinary`. O OpenCL gerencia memória, fila e execução. O kernel de matriz divide a saída em blocos de 128 × 128, com 256 threads por grupo e 64 acumuladores por thread. Sobrepõe as leituras do próximo bloco com os cálculos atuais e testa o uso de um ou dois blocos de memória compartilhada (LDS).

## Metodologia

A bateria grava `reports/full.csv` ou `reports/quick.csv`, um perfil de mesmo nome e as listagens em `reports/isa`. A execução seguinte do mesmo modo substitui esses arquivos. Os relatórios da versão 0.2 ficam em `reports/v02`. A pasta `reports/reference` preserva as medições da versão 0.1.

Cada variante recebe as mesmas entradas determinísticas. Antes dos tempos, a saída é preenchida com NaN e todos os elementos são comparados com a CPU. Os dados da bateria usam múltiplos de 1/32 para permitir verificação exata nas dimensões testadas. Os testes adicionais da compilação comparam entradas aleatórias FP32 com uma referência FP64, validam um módulo externo, a escolha pelo perfil e sequências de kernels.

São quatro rodadas de aquecimento por variante, seguidas de 11 a 41 amostras por caso. A ordem é embaralhada dentro de cada backend. Os tempos P10, mediana e P90 vêm de timestamps Vulkan ou eventos OpenCL. A taxa de SGEMM usa 2 × M × N × K operações. A taxa efetiva de AXPY conta 12 bytes por elemento, duas leituras e uma gravação. A alocação, a compilação e as cópias CPU–GPU ficam fora do tempo do kernel. No CSV principal, upload e download são observações individuais. Os relatórios `transfer.csv` e `sequence.csv` registram medianas de tempo de parede com sincronização.

## Compilar

Use o Visual Studio 2022 com ferramentas C++ x64 e Python 3.10 ou mais recente. Disponibilize `glslangValidator.exe` no PATH, em `build` ou em `%VULKAN_SDK%\Bin`. A versão usada aqui foi a 15.1.0. A primeira compilação baixa pacotes de desenvolvimento para `build` e verifica os respectivos SHA-256. Não modifica o driver.

```powershell
.\build.cmd
.\build.cmd --full
```

Cada compilação roda validação, benchmarks, testes da API pública, transferências e o exemplo. Com o PyTorch instalado no ambiente local, inclui também os testes de gradientes. Recompile a Aria com `.\aria\build.cmd` após alterar a biblioteca estática. O script [tools/build.py](tools/build.py) fixa as versões de [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.3.290), [OpenCL-Headers](https://github.com/KhronosGroup/OpenCL-Headers/tree/v2024.10.24) e [CLRX](https://github.com/CLRX/CLRX-mirror/releases/tag/0.1.9). O ZIP inclui a biblioteca, o executável, o código-fonte, os testes e os relatórios. Não redistribui as ferramentas de compilação.

## Alcance desta versão

A camada GCN requer wave64 e o driver AMD PAL/HSAIL reconhecido. Há binários para Ellesmere, Baffin e gfx804. Somente Ellesmere foi executado nesta máquina. O SGEMM nativo exige M e N múltiplos de 128 e K múltiplo de 8. Use Vulkan para os demais formatos. Cada buffer usa endereçamento de bytes de 32 bits e está sujeito aos limites do driver e da VRAM.

A API de matriz e vetor cobre FP32, buffers contíguos e execução em uma fila por sessão. Não há compatibilidade binária com CUDA, HIP ou extensões CUDA existentes. Os resultados variam por driver, frequência, carga concorrente e formato da operação.

