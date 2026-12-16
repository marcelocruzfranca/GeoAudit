# GeoAudit Local 1.4.0 — interface Python das três camadas

O estudo utilizou o [GeoAudit v1.4.0](https://github.com/marcelocruzfranca/GeoAudit/releases/tag/v1.4.0).

Os [materiais suplementares para avaliação e reprodução dos resultados](./suplementos/) estão organizados em três pacotes:

- **S1 — Resultados do experimento principal.** Partições, anotações por item, previsões, métricas e índice para conferência das tabelas do artigo.
- **S2 — Testes das Camadas 1 e 2.** Entradas, scripts e saídas do teste geométrico sintético e da análise de sensibilidade dos alertas estatísticos.
- **S3 — Busca complementar de D4 classe 0.** Inventários, critérios de triagem e evidências por feição em Louveira, Jundiaí e Campinas, com a conferência dos casos adjudicados no experimento principal.

Para começar, abra a pasta [suplementos](./suplementos/) e escolha o pacote correspondente ao resultado que deseja conferir.

Consulte `REVISAO_ORIENTADOR.md` para as correções de reprodutibilidade, os comandos de reexecução e as pendências científicas. A revisão atual está em `REVISAO_1_4.md`, com testes em `VALIDACAO_1_4.txt`. Python mínimo: 3.10. Os registros anteriores são históricos.

Aplicativo de desktop com abas, processamento local, tabelas, prévia geométrica e exportação de evidências. Os três scripts v3 estão preservados na pasta `motores`; `laboratorio.py` integra sua execução. Não exige navegador nem servidor.

## Instalação no Windows

1. Instale Python 3.11 ou 3.12 de 64 bits, com a opção de adicionar ao PATH.
2. Extraia todo o ZIP em uma pasta com permissão de escrita.
3. Execute `INSTALAR_WINDOWS.bat`. A primeira instalação precisa de internet para obter as dependências.
4. Execute `INICIAR_WINDOWS.bat` para abrir a janela. Nas próximas vezes, basta este arquivo.

Se houver mais de uma versão do Python, use explicitamente a versão desejada no terminal, dentro da pasta do aplicativo:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe laboratorio.py
```

No Linux, crie um ambiente com `python3 -m venv .venv`, instale `requirements.txt` com o Python desse ambiente e execute `laboratorio.py` em uma sessão gráfica. O pacote contém código Python, não um executável autônomo.

## Primeiro teste

Na aba **Base e execução**, use o botão da amostra sintética. Escolha a pasta de resultados e clique em **Executar as três camadas**. A amostra serve para conferir o funcionamento; não representa resultados científicos de uma base real. A camada 3 inicia em modo de preparação.

Consulte a aba **Resultados** para abrir tabelas, arquivos de texto ou geometrias. Na prévia, use a roda do mouse para zoom e duplo clique para enquadrar. O botão **Exportar pacote ZIP** reúne os arquivos da execução e verifica sua integridade.

## Outras fontes além de OSM, Louveira e CAR

A entrada é configurável e aceita bases de polígonos e multipolígonos em **GeoJSON, GeoPackage e Shapefile**. Pode ser cadastro municipal, parcelas, uso do solo, áreas ambientais ou outra fonte com geometria compatível. O aplicativo não baixa automaticamente bases de provedores.

- Informe o nome da fonte e, quando conhecido, o estágio de preparação dos dados.
- Inspecione os metadados. Em GeoPackage com várias camadas, indique o nome da camada desejada.
- Informe a coluna identificadora quando houver um identificador estável.
- Confira o CRS de origem. Declarar um CRS ausente não transforma as coordenadas: a declaração deve corresponder ao sistema real da fonte.
- Use um CRS métrico apropriado à área de estudo quando as regras dependem de distância ou área; não reutilize automaticamente a projeção de Louveira para outra região.
- Mantenha juntos os componentes do Shapefile, inclusive `.shp`, `.shx`, `.dbf` e, quando existente, `.prj`. A importação preserva os originais e registra hashes, CRS e conversão. A auditoria geométrica opera sobre a geometria decodificada pelo leitor.

Dados raster, redes de linhas e pontos não constituem entradas equivalentes para este protocolo de polígonos. Máscaras devem ter formato compatível; prefira GeoJSON ou um GeoPackage com uma única camada para a máscara.

## Função de cada aba

**Camada 1 — integridade geométrica e topológica.** Configura áreas mínimas, sobreposições, atributos obrigatórios, regras de vizinhança, máscara e reparos. Reparos e remoções exigem escolhas explícitas; a aplicação não presume que toda ocorrência deve ser corrigida. O modo somente auditoria funciona individualmente e não alimenta automaticamente a sequência completa.

**Camada 2 — inconsistências e outliers.** Consome a saída da camada 1 ou uma base independente. Permite ajustar limiares estatísticos, vizinhança e regras, além de informar rótulos e referências. Alertas são candidatos à revisão, não prova automática de erro.

**Camada 3 — evidências e avaliação.** Consome a saída da camada 2 ou um projeto compatível. O modo `preparar` organiza o projeto e as pendências. O modo `avaliar` utiliza as informações de avaliação fornecidas. O modo `experimentos` requer evidências, anotações e partições e executa os modelos implementados. Sem esses insumos, as métricas dependentes deles permanecem indisponíveis; concluir a preparação não significa concluir a validação multimodal.

O encoder padrão de descritores visuais é uma referência simples, não CLIP. Para CLIP, instale as dependências opcionais e selecione um diretório local com os pesos compatíveis:

```bat
.venv\Scripts\python.exe -m pip install -r requirements-clip.txt
```

Os pesos não estão incluídos. O aplicativo não os baixa automaticamente. A integração existente não equivale a um VLM gerador de explicações.

Cada aba permite execução individual. O botão global encadeia as três camadas. Os campos de configuração JSON avançada complementam ou substituem os parâmetros da respectiva camada; seus valores têm prioridade sobre os campos correspondentes da janela.

## Resultados e rastreabilidade

Cada execução cria uma pasta nova, com configurações, cópia do código executado, entradas preservadas pelos motores, logs, resultados e `sessao.json`. Execuções individuais que usam resultados anteriores incorporam as evidências necessárias. É possível carregar uma execução anterior pela aba Resultados.

O ZIP inclui inventário SHA-256 e estado da execução, além dos manifestos das camadas. A exportação verifica os arquivos concluídos e o conteúdo compactado. Uma execução cancelada ou com falha pode ser exportada para diagnóstico, mas fica identificada como parcial; não deve ser confundida com uma execução completa.

A prévia limita tabelas a 2.000 linhas, geometrias a 5.000 feições/100.000 vértices e leitura de arquivos a 20 MiB. Esses limites são da visualização e não truncam os arquivos de análise. Os motores têm seus próprios limites configuráveis de processamento. Bases extensas exigem dimensionamento de memória e um protocolo adequado de recorte e validação.

## Verificação realizada

O registro desta versão está em `VALIDACAO.txt`. A suíte inclui testes de integração e pytest com motores falsos, adulteração de arquivos/manifestos, falhas de exportação, recuperação de estados órfãos e reexecução de um pacote movido, sem suas fontes originais.

O fluxo da janela foi exercitado em Linux com renderização Qt offscreen. Windows e um build PyInstaller não foram executados neste ambiente. CLIP com pesos reais e experimentos científicos com avaliadores permanecem pendentes.

Os testes verificam software e rastreabilidade. A reprodução dos resultados do artigo depende das mesmas bases, regras, evidências, rótulos e partições experimentais. A interface não amplia, por si só, a cobertura metodológica dos três motores. Consulte a matriz de pendências em `REVISAO_ORIENTADOR.md`.
