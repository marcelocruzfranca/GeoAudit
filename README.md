# GeoAudit 1.4.0

O GeoAudit é um aplicativo de desktop em Python para auditoria de dados geoespaciais. Esta versão foi utilizada no artigo *GeoAudit: um framework de três camadas para auditoria reproduzível da integridade de dados geoespaciais em estudos urbanos e territoriais*.

## Camadas de auditoria

1. **Geometria e topologia.** Verifica a validade dos polígonos e as relações espaciais entre feições.
2. **Detecção de anomalias.** Identifica feições com características atípicas para revisão.
3. **Avaliação multimodal.** Integra texto, imagens e atributos para avaliar a consistência das feições segundo uma rubrica.

## Executar no Windows

1. Instale o Python de 64 bits. A distribuição recomenda Python 3.11 ou 3.12. Durante a instalação, habilite a opção de adicionar o Python ao PATH.
2. Extraia todos os arquivos em uma pasta com permissão de escrita.
3. Abra **INSTALAR_WINDOWS.bat** e aguarde a mensagem de conclusão. A primeira instalação requer acesso à internet para obter as dependências.
4. Abra **INICIAR_WINDOWS.bat**. Nas próximas sessões, use esse mesmo arquivo para iniciar o aplicativo.

## Experimentar com a amostra sintética

Na aba **Base e execução**, selecione a amostra sintética, escolha a pasta de resultados e clique em **Executar as três camadas**. Consulte os arquivos gerados na aba **Resultados**. Nesse exemplo, a Camada 3 inicia em modo de preparação. O treinamento supervisionado requer evidências, anotações e partições apropriadas.

## Conteúdo do repositório

| Arquivo ou pasta | Conteúdo |
| --- | --- |
| `laboratorio.py` | Interface do aplicativo |
| `motores/` | Implementação das três camadas |
| `amostras/` | Base sintética para verificar o funcionamento |
| `testes/` | Testes da distribuição |
| `requirements.txt` | Dependências principais |
| `requirements-testes.txt` e `requirements-clip.txt` | Dependências de testes e do codificador visual opcional |
| [LEIA_ME.md](LEIA_ME.md) | Manual original com instruções adicionais |
| `VERSOES_1_4.json` | Registro de ambiente da distribuição |
| `CODIGO_SHA256.json` | Manifesto SHA-256 da distribuição original, incluindo entradas para documentos históricos arquivados separadamente |

## Relação com o artigo

Os experimentos com edificações de Louveira/SP e Vinhedo/SP utilizaram descritores visuais RGB na Camada 3. Para reproduzir os resultados municipais, são necessários também os dados, os recortes de referência, as anotações, as partições e as configurações das respectivas execuções. A amostra disponibilizada aqui é sintética.
