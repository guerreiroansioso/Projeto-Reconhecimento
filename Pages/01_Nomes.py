import streamlit as st
import pandas as pd

from Pages.Inc.Data import PortugueseData
from Pages.Inc.Processor import NameProcessor
from Pages.Inc.Processor import WordProcessor
from Pages.Inc.Writer import JsonDatasetWriter


st.set_page_config(
    page_title="Projeto prático - 1. Criação de conjunto de dados contendo "
        "nomes e palavras",
    page_icon="📊",
)

st.title("🔎 Página 1 - Criação de conjunto de dados contendo nomes e palavras")

st.markdown(
    """
### Visão geral

Nessa página é feita a criação do conjunto de dados com nomes e palavras não 
relacionadas a nomes.

Ex.:
- Felipe: name;
- Arvore: word.

Para os nomes eu consegui extraindo da base de dados de nomes feito pelo ibge
em 2010, eu queria fazer de 2025 mas ainda não é possível acessar todo o 
conjunto de dados, apenas pelo site promocional.

Os nomes tem vários alternativas possíveis, como Filipe que é uma variação de
Felipe. Assim criei um novo conjunto de dados com todas as variações dos nomes 
organizado na mesma coluna, no original ele estava apenas como uma espécie de 
comentário, em uma coluna em forma de lista. Salvei na pasta Csv como Name.csv.

Para criar um conjunto que posso usar para treino preciso de palavras, da mesma 
quantidade se possível, que não sejam nomes. Assim tive a idéia de selecionar 
uma base de dados do hugginface que esteja em pt-BR. Selecionei uma chamada 
**divergente/wikitext-ptbr-1** que contém amostras extraídas do Wikipedia em 
pt-BR.

Faço o carregamento em modo streamming para não lotar a memória e armazenamento, 
com isso dá até para carregar o HuggungFaceFw/FineWeb que tem terabytes. 
Previamente testei esse mas a maioria do conteúdo está em en-US, então, seria 
preciso mais recurso do computador para selecionar só pt-BR apartir dele.

Percorri o conjunto do wiki, com máximo selecionado no streamlit, para coletar 
as palavras únicas e verificar se é diferentes das nomes. 

NOTE que se selecionar o máximo como 10.000 ainda não é suficiente para tem a 
mesma quantidade de palavras e nomes, pra ficar balanceado. O tamanho máximo do 
divergente/wikitext-ptbr-1 é **20.000**.

Portanto depois foi criado 3 conjunto de dados, um com os nomes mas salvo em 
json, um com as palavras coletas e outra concatenado chamado **Dataset.json**, 
já com label adicionada.

A seguir tem o processo iterativo.
"""
)

st.divider()


# Parâmetros.
st.subheader("Selecione a quantidade de amostras que deseja selecionar para "
    "procurar palavras que não sejam nomes, o máximo é 20.000. Verifique se "
    "selecionou quantidade insuficiente.")

numSamples = st.number_input(
    "Quantidade de amostras do conjunto de dados em pt-BR:",
    min_value=1000,
    max_value=20000,
    value=10000,
    step=100,
    help="Selecione até o máximo de 20.000."
)

st.info("Ajuste o valor acima e depois clique no botão para começar.")

startButton = st.button("🚀 Procurar as palavras")

if not startButton:
    st.caption("Aguardando clique no botão para iniciar o processamento...")
    st.stop()
else:
    if numSamples <= 10000:
        st.warning("Quantidade pode não ser suficiente para o conjunto de "
            "dados final ficar balanceado. Aumente a quantidade.")

st.divider()


# Inicialização.
st.subheader("1️⃣ Inicialização do conjunto de dados com conteúdo em língua " \
    "portuguesa em streaming")
st.markdown("Está carregando o chache do conjunto de dados do HuggingFace, por"
    "mais que não baixe o conjunto inteiro é necessário um buffer inicial.")

if "dataClient" not in st.session_state:
    with st.spinner("Inicializando cliente de dados (PortugueseData)..."):
        try:
            st.session_state.dataClient = PortugueseData()
            st.success("Cliente de dados inicializado com sucesso.")
        except Exception as e:
            st.error(f"Erro ao inicializar PortugueseData: {e}")
            st.stop()
else:
    st.caption("Cliente de dados já estava inicializado.")

dataClient = st.session_state.dataClient

st.divider()


# Leitura do csv.
st.subheader("2️⃣ Leitura e limpeza dos nomes")
st.markdown("Aqui será carregado os dados do arquivo Nomes.csv e realizado "
    "ajustes/limpesas.")

nameProcessor = NameProcessor("Csv/Name.csv")

st.markdown("""**Início** do conjunto de dados dos nomes carregado.""")
try:
    nameDf = nameProcessor.load()
except Exception as e:
    st.error(f"Erro ao processar nomes: {e}")
    st.stop()

totalNames = len(nameDf)

st.success(f"{totalNames} nomes válidos carregados e limpos.")
st.dataframe(nameDf.head(), width="stretch")

st.divider()


st.subheader("3️⃣ Coleta de palavras")

progressBar = st.progress(0, text="Iniciando varredura do dataset em "
    "streaming...")
wordsInfo = st.empty()

def progressCallback(current: int, total: int, collectedCount: int):
    fraction = current / total if total > 0 else 0
    progressBar.progress(
        fraction,
        text=f"Lendo amostras... ({current}/{total}) | "
             f"Palavras únicas: {collectedCount}"
    )

wordProcessor = WordProcessor(
    dataClient=dataClient,
    nameDf=nameDf,
    maxWords=totalNames,
    numSamples=numSamples,
)

try:
    collectedWords = wordProcessor.collect(
        progressCallback=progressCallback
    )
except Exception as e:
    st.error(f"Erro durante a coleta de palavras: {e}")
    st.stop()

if not collectedWords:
    st.error("Nenhuma palavra válida foi coletada do conjunto de dados.")
    st.stop()

wordsSeries = pd.Series(list(collectedWords), name="token")

wordsSeries = (
    wordsSeries.astype(str)
    .str.strip()
    .str.lower()
)
wordsSeries = wordsSeries.dropna()
wordsSeries = wordsSeries[wordsSeries != ""]
wordsSeries = wordsSeries[~wordsSeries.str.contains(r"[;%]", regex=True)]
wordsSeries = wordsSeries.drop_duplicates()

if len(wordsSeries) < totalNames:
    targetLength = len(wordsSeries)
else:
    targetLength = totalNames

wordsSeries = wordsSeries.iloc[:targetLength]

wordDf = pd.DataFrame({"token": wordsSeries})
wordDf["token"] = wordDf["token"].astype(str)
wordDf["label"] = "word"

st.success(f"Total de registros adicionados após limpeza: **{len(wordDf)}**.")

st.markdown("""**Início** da conjunto de palavras.""")
st.dataframe(wordDf.head(), width="stretch")

st.markdown("""**Final** da conjunto de palavras.""")
st.dataframe(wordDf.tail(), width="stretch")

st.divider()


# Salvar os conjuntos de dados criados.
st.subheader("4️⃣ Salvando as bases de dados criadas")

jsonWriter = JsonDatasetWriter(jsonDir="Json")


# Salvar o name.json
try:
    jsonWriter.saveName(nameDf)

except Exception as e:
    st.error(f"Erro ao salvar **name.json**: {e}")
    st.stop()


# Salvar o word.json.
try:
    jsonWriter.saveWord(wordDf)

except Exception as e:
    st.error(f"Erro ao salvar **word.json**: {e}")
    st.stop()


# Salvar o dataset.json.
try:
    _, datasetDf = jsonWriter.saveDataset(
        nameDf=nameDf, wordDf=wordDf
    )

    st.success(
        "O conjunto de dados foi salvo como **dataset.json** com um total de "
        f"{len(datasetDf)} registros."
    )

    st.markdown("""**Início** da conjunto de dados gerados.""")
    st.dataframe(datasetDf.head(), width="stretch")

    st.markdown("""**Final** da conjunto de dados gerados.""")
    st.dataframe(datasetDf.tail(), width="stretch")

    st.session_state.nameComplete = True

except Exception as e:
    st.error(f"Erro ao salvar **dataset.json**: {e}")
    st.stop()