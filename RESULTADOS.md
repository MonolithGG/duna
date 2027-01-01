# Duna 0.2 e Aria · RX 580 2048SP

A placa de teste foi uma Radeon RX 580 2048SP de 8 GiB com 32 unidades de computação. O driver Vulkan informou 26.12.1 e o OpenCL AMD informou 3584.0 (PAL,HSAIL). Todos os números de texto foram obtidos com o [Gemma 3 270M base distribuído pela Unsloth](https://huggingface.co/unsloth/gemma-3-270m), executado na Aria com a Duna. A referência independente usou os mesmos pesos em Transformers na CPU.

## Velocidade e fidelidade

**O modo misto é o padrão.** Na continuação de “A cidade de São Paulo é”, processou 399,4 tokens/s depois do primeiro token. A mediana de ponta a ponta foi de 384,7 tokens/s com o modelo já carregado e a entrada tokenizada. A taxa imediata de geração varia com a janela de contexto e a frequência da GPU.

| Modo | Geração em português, tokens/s | Primeiro token em ms | Geração após 122 tokens de entrada, tokens/s | Prefixos coincidentes com a referência |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 252,8 | 16,58 | 241,3 | 51/51 |
| Q8 | 379,8 | 12,43 | 340,3 | 29/51 |
| Misto com reavaliação BF16 | 399,4 | 12,72 | 371,5 | 46/51 |
| Fast sem reavaliação | 421,9 | 12,52 | 389,0 | 3/51 |
| Q4 experimental | 464,7 | 11,46 | 431,9 | 5/51 |

Cada geração usou 129 tokens em sequência única. A mediana da geração conta os 128 tokens seguintes ao primeiro, incluindo comunicação entre o processo C++ e o controlador. Foram sete repetições com entradas curtas e cinco com a de 122 tokens, após aquecimento. O teste mantém a carga constante mesmo se aparecer EOS. O carregamento do motor leva aproximadamente dois segundos com o cache pronto. Consulte [tempos, percentis e parâmetros](reports/v02/aria-performance.csv).

O contador de prefixos soma os tokens corretos até a primeira divergência de cada um de cinco prompts. As continuações podem mudar completamente depois de uma única escolha diferente. O indicador serve para comparar estas execuções e não mede qualidade geral da linguagem. O maior erro absoluto dos 1.310.720 valores de saída comparados em BF16 foi 0,000044. A entrada mais longa da validação teve 552 tokens. Os [resultados individuais](reports/v02/aria-correctness.csv) incluem os IDs gerados. No modo misto, os valores de saída do teste numérico vêm da primeira seleção aproximada e os IDs incluem a segunda seleção BF16.

## Otimizações medidas

- A fila de computação com suporte a gráficos reduziu o custo das sincronizações nesta Polaris. Na bateria de 17 operações AXPY, o lote Vulkan levou 155,1 µs, contra 1.321,7 µs com espera após cada operação. O [teste de sequências](reports/v02/sequence.csv) usa tempo de parede e 41 amostras.
- A leitura de oito posições em paralelo reduziu o tempo até o primeiro token em BF16 de 259,8 para 66,4 ms no prompt de 122 tokens. Veja o [teste anterior](reports/history/aria-performance.csv) e o [atual](reports/v02/aria-performance.csv).
- O ajuste dos grupos na projeção final elevou o Q4 de 442,5 para 464,7 tokens/s com o prompt em português. O [teste com outras configurações](reports/aria-tuning.csv) usa 97 tokens e foi mantido separado da bateria de 129 tokens.
- A multiplicação FP32 de 2048 × 2048 levou 3,9432 ms na GPU pela ISA nativa, equivalentes a 4,357 TFLOP/s. O melhor Vulkan levou 4,4296 ms. A execução de [mm pelo PyTorch](reports/v02/torch.csv) levou 14,81 ms incluindo cópias. Os [151 resultados da Duna](reports/v02/full.csv) incluem variações de tamanhos e de algoritmos.

Os registros de [validação da Duna](reports/v02/duna-validation.txt) e [validação da Aria](reports/v02/aria-validation.txt) documentam os testes iniciais da versão. A coluna Q4 acima incorpora a [repetição final com o grupo escolhido](reports/v02/aria-performance.csv). O pacote contém o código e os testes. Os pesos permanecem locais e não fazem parte do ZIP.

---

## Histórico da versão 0.1

A execução de referência usou a placa AMD Radeon RX 580 2048SP, 32 unidades de computação, wave64, 8 GiB e Windows x64. O driver Vulkan informou 26.12.1 e o OpenCL AMD informou 3584.0 (PAL,HSAIL). O host é um Intel Xeon E5-2673 v3.

**A versão nativa chegou a 4,346 TFLOP/s** na multiplicação de duas matrizes FP32 de 2048 × 2048. O tempo mediano de GPU foi de 3,953 ms. Nesse caso, a taxa de cálculo superou em 18,8% a da melhor variante Vulkan medida, que levou 4,697 ms. Para matrizes de 512 × 512, Vulkan venceu. O [perfil](reports/reference/full.profile) permite selecionar a variante mais rápida entre as testadas para cada tamanho.

## Operações com dados já na placa

Os tamanhos de matriz seguem M × N × K. A matriz de saída tem M linhas e N colunas. Cada célula mostra o melhor resultado mediano dentro do respectivo backend.

| Operação | Vulkan e SPIR-V | GCN nativo | Tempo vencedor | Amostras por variante |
| --- | ---: | ---: | ---: | ---: |
| AXPY com 8.388.608 elementos | 185,37 GB/s | **187,36 GB/s** | 0,5373 ms | 41 |
| AXPY com 16.777.219 elementos | 186,22 GB/s | **187,25 GB/s** | 1,0752 ms | 31 |
| SGEMM 512 × 512 × 512 | **2,095 TFLOP/s** | 1,816 TFLOP/s | 0,1282 ms | 31 |
| SGEMM 1024 × 1024 × 1024 | 3,258 TFLOP/s | **3,926 TFLOP/s** | 0,5470 ms | 31 |
| SGEMM 1024 × 2048 × 512 | 3,298 TFLOP/s | **3,896 TFLOP/s** | 0,5512 ms | 25 |
| SGEMM 2048 × 2048 × 2048 | 3,657 TFLOP/s | **4,346 TFLOP/s** | 3,9530 ms | 17 |
| SGEMM 513 × 1025 × 257 | **1,455 TFLOP/s** | Forma incompatível | 0,1858 ms | 17 |

O kernel vencedor para 2048 usou 128 VGPRs, 38 SGPRs e 16 KiB de LDS. O intervalo entre P10 e P90 foi de 3,929 a 3,970 ms. O kernel escalar Vulkan da própria Duna levou 53,584 ms. Todos os tempos e as demais variantes estão no [CSV completo](reports/reference/full.csv).

A entrada e a saída podem custar mais do que a computação. No caso 2048, o envio inicial das duas matrizes pela via GCN levou 7,94 ms e a leitura de C levou 2,92 ms em observações individuais. Para aplicações reais, mantenha os dados na VRAM entre operações.

## Operações encadeadas e transferências

O teste de [execução em lote](reports/reference/sequence.csv) aplicou 17 operações AXPY dependentes sobre 32.771 elementos. Após aquecimento, a mediana de 41 medições de tempo de parede caiu de 3,393 para 1,233 ms no Vulkan e de 2,476 para 1,181 ms no GCN. Esses tempos incluem a espera da CPU pela conclusão. O envio inicial e a leitura final ficaram de fora.

Os [testes de transferência](reports/reference/transfer.csv) verificam todos os valores após cada cópia. O reaproveitamento de memória de transferência Vulkan reduziu o envio de 16 MiB de 8,574 para 4,904 ms e a leitura de 9,592 para 5,803 ms em comparação com a [medição anterior](reports/history/transfer-before.csv). Cada número é a mediana de 11 amostras após três aquecimentos.

## Validação e limites

O [registro de validação](reports/reference/validation.txt) mostra 181 combinações de kernels e formas no Vulkan e 76 no GCN. A bateria também validou dimensões irregulares, tamanhos inválidos, saída sobreposta, sequências, leitura do perfil e um módulo SPIR-V externo. Na matriz aleatória de 128 × 128, o maior erro absoluto das variantes FP32 frente à CPU em FP64 foi de 6,913 × 10⁻⁶.

Os resultados representam esta placa e esta carga. Não houve comparação com CUDA, ROCm, bibliotecas BLAS externas ou outras placas. A execução nativa usa o driver OpenCL AMD. A Duna não requer instalação de ROCm.
