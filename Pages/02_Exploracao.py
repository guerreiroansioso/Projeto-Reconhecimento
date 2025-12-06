import streamlit as st
import pandas as pd
import json
import string
from pathlib import Path

st.set_page_config(
    page_title="Projeto prático - 2. Exploração dos conjuntos de dados criados",
    page_icon="📊",
)

st.title("📊 Página 2 - Exploração dos conjuntos de dados criados")

st.markdown("""
Nesta página você pode explorar os três conjuntos de dados criados:
- **Name.json**
- **Word.json**
- **Dataset.json**

Inclui ferramentas de visualização, filtro por inicial e seleção de 
porcentagem do carregamento.
""")

st.divider()


# Auxiliares.
def loadJson(path: str):
    filePath = Path(path)

    if not filePath.exists():
        st.error(f"Arquivo não encontrado: {path}")
        return pd.DataFrame()
    
    with open(filePath, "r", encoding="utf-8") as file:
        data = json.load(file)
        return pd.DataFrame(data)


def loadWithPercentage(df: pd.DataFrame, pct: int):
    if df.empty:
        return df

    n = int(len(df) * (pct / 100))
    return df.iloc[:max(1, n)]


# Carregar os dados.
st.subheader("📁 Carregamento dos conjuntos")

col1, col2, col3 = st.columns(3)

with col1:
    pctName = st.slider("Name.json (%)", 1, 100, 100)
with col2:
    pctWord = st.slider("Word.json (%)", 1, 100, 100)
with col3:
    pctDataset = st.slider("Dataset.json (%)", 1, 100, 100)

nameDf = loadJson("Json/Name.json")
wordDf = loadJson("Json/Word.json")
datasetDf = loadJson("Json/Dataset.json")

nameDf = loadWithPercentage(nameDf, pctName)
wordDf = loadWithPercentage(wordDf, pctWord)
datasetDf = loadWithPercentage(datasetDf, pctDataset)

# 🔧 Normalização dos tokens (sem criar def nova)
for df in (nameDf, wordDf, datasetDf):
    if not df.empty and "token" in df.columns:
        df["token"] = (
            df["token"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

st.success("Conjuntos carregados com sucesso!")


# Estatísticas.
st.subheader("📊 Estatísticas gerais")

colA, colB, colC = st.columns(3)
colA.metric("Total de nomes", len(nameDf))
colB.metric("Total de palavras", len(wordDf))
colC.metric("Total geral (dataset.json)", len(datasetDf))

st.divider()


# Visualização.
st.subheader("👀 Visualização dos conjuntos")

tabs = st.tabs(["🔠 Name.json", "🔤 Word.json", "🧩 Dataset.json"])

with tabs[0]:
    st.write("### 🔠 Conjunto de Nomes (Name.json)")
    st.dataframe(nameDf, height=300)

with tabs[1]:
    st.write("### 🔤 Conjunto de Palavras (Word.json)")
    st.dataframe(wordDf, height=300)

with tabs[2]:
    st.write("### 🧩 Conjunto Completo (Dataset.json)")
    st.dataframe(datasetDf, height=300)

st.divider()


# Filtro.
st.subheader("🔎 Filtrar nomes/palavras por letra inicial")

letters = list(string.ascii_lowercase)
# se quiser incluir ç depois: letters = list("abcdefghijklmnopqrstuvwxyzç")

selectedLetter = st.radio(
    "Selecione a letra:",
    letters,
    horizontal=True
)

st.write(f"### Resultados para a letra **{selectedLetter.upper()}**")

if not nameDf.empty and "token" in nameDf.columns:
    filteredNames = nameDf[nameDf["token"].str.startswith(selectedLetter, na=False)]
else:
    filteredNames = pd.DataFrame()

if not wordDf.empty and "token" in wordDf.columns:
    filteredWords = wordDf[wordDf["token"].str.startswith(selectedLetter, na=False)]
else:
    filteredWords = pd.DataFrame()

colN, colW = st.columns(2)

with colN:
    st.write("#### Nomes:")
    st.dataframe(filteredNames, height=260)

with colW:
    st.write("#### Palavras:")
    st.dataframe(filteredWords, height=260)

st.info(
    "Exploração concluída. Ajuste os parâmetros acima para continuar "
    "analisando os dados."
)