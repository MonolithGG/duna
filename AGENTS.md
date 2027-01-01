# Duna

Em cada alteração de implementação, execute os testes de desempenho na GPU e valide os resultados numéricos. O comando `.\build.cmd` compila e roda a bateria rápida. Use `.\build.cmd --full` para comparar otimizações em vários tamanhos. Informe a placa, o driver, a carga, a mediana e se a medição cobre somente a GPU ou inclui transferências.

Compare com os resultados anteriores nas mesmas dimensões. Preserve os CSV de referência ao fazer novas medições. Se o hardware estiver indisponível, informe quais medições faltaram.
