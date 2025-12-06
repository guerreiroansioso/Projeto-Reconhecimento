# pages/04_Exploracao_Numeros.py
import streamlit as st
import pandas as pd
from pathlib import Path
import re  # 🔧 para tratar só dígitos

from Pages.Inc.Helper import JsonHelper


st.set_page_config(
    page_title="Projeto prático - 4. Exploração de números e telefones",
    page_icon="📊",
)

st.title("📞 Página 4 - Exploração de números e telefones")

st.markdown(
    """
### Visão geral

Essa página é focada **apenas** nos conjuntos de **números** e **telefones**:

- **Number.json** → tokens etiquetados como `number`;
- **Phone.json** → tokens etiquetados como `phone`;
- **Dataset.json** → versão consolidada, da qual iremos filtrar apenas 
  `number` e `phone`.
"""
)

st.divider()


# Auxiliares.
def loadWithPercentage(df: pd.DataFrame, pct: int) -> pd.DataFrame:
    if df.empty:
        return df

    n = int(len(df) * (pct / 100))
    return df.iloc[:max(1, n)]


def applyFilters(
    df: pd.DataFrame,
    minLen: int,
    maxLen: int,
    filterMode: str,
    filterText: str,
    dropDuplicates: bool
) -> pd.DataFrame:
    if df.empty:
        return df

    workDf = df.copy()
    workDf["token"] = workDf["token"].astype(str).str.strip()

    # 🔧 AGORA: comprimento baseado só em dígitos
    # - Number.json: continua igual (só dígitos).
    # - Phone.json: ignora (), -, espaços, + etc.
    digitOnly = workDf["token"].str.replace(r"\D", "", regex=True)
    tokenLen = digitOnly.str.len()

    workDf = workDf[(tokenLen >= minLen) & (tokenLen <= maxLen)]

    # Filtro de texto.
    if filterText:
        if filterMode == "Começa com":
            workDf = workDf[workDf["token"].str.startswith(filterText)]
        elif filterMode == "Termina com":
            workDf = workDf[workDf["token"].str.endswith(filterText)]
        elif filterMode == "Contém":
            workDf = workDf[workDf["token"].str.contains(filterText)]

    # Duplicados.
    if dropDuplicates:
        workDf = workDf.drop_duplicates(subset=["token", "label"])

    return workDf.reset_index(drop=True)


def computeLengthDistribution(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["length", "count"])

    lengthSeries = df["token"].astype(str).str.len()
    dist = lengthSeries.value_counts().sort_index()
    return pd.DataFrame({"length": dist.index, "count": dist.values})


def computeDigitFrequency(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["digit", "count"])

    tokens = df["token"].astype(str)
    rows = []
    for d in range(10):
        digitStr = str(d)
        count = tokens.str.count(digitStr).sum()
        rows.append({"digit": digitStr, "count": int(count)})

    freqDf = pd.DataFrame(rows)
    return freqDf.sort_values("digit").reset_index(drop=True)


def getDatasetNumbersPhones(datasetDf: pd.DataFrame) -> pd.DataFrame:
    if datasetDf.empty:
        return datasetDf
    return datasetDf[datasetDf["label"].isin(["number", "phone"])]


# Instâncias.
jsonHelper = JsonHelper()

st.subheader("1️⃣ Carregamento dos conjuntos de dados")

numberDf = jsonHelper.loadJson("Json/Number.json")
phoneDf = jsonHelper.loadJson("Json/Phone.json")
datasetDf = jsonHelper.loadJson("Json/Dataset.json")

if numberDf.empty:
    st.error(
        "Não foi possível carregar **Number.json** ou ele está vazio. "
        "Finalize a Página 3 (Números) e verifique a geração dos arquivos."
    )
    st.stop()

if phoneDf.empty:
    st.error(
        "Não foi possível carregar **Phone.json** ou ele está vazio. "
        "Finalize a Página 3 (Números) e verifique a geração dos arquivos."
    )
    st.stop()

if datasetDf.empty:
    st.error(
        "Não foi possível carregar **Dataset.json** ou ele está vazio. "
        "Finalize as páginas anteriores e verifique a geração do dataset."
    )
    st.stop()

datasetNumbersPhonesDf = getDatasetNumbersPhones(datasetDf)

colPct1, colPct2, colPct3 = st.columns(3)

with colPct1:
    pctNumber = st.slider("Number.json (%)", 1, 100, 100)

with colPct2:
    pctPhone = st.slider("Phone.json (%)", 1, 100, 100)

with colPct3:
    pctDataset = st.slider(
        "Dataset.json (ambos) (%)",
        1,
        100,
        100
    )

numberDf = loadWithPercentage(numberDf, pctNumber)
phoneDf = loadWithPercentage(phoneDf, pctPhone)
datasetNumbersPhonesDf = loadWithPercentage(datasetNumbersPhonesDf, pctDataset)

st.success("Conjuntos carregados com sucesso para exploração!")

st.divider()


# Estatísticas gerais.
st.subheader("2️⃣ Estatísticas gerais")

colA, colB, colC = st.columns(3)
colA.metric("Total em Number.json", len(numberDf))
colB.metric("Total em Phone.json", len(phoneDf))
colC.metric(
    "Total em Dataset.json (ambos)",
    len(datasetNumbersPhonesDf)
)

st.caption(
    "Os valores acima refletem a porcentagem selecionada de cada conjunto."
)

st.divider()


# Visualização bruta.
st.subheader("3️⃣ Visualização básica dos conjuntos")

tabsRaw = st.tabs(
    ["📄 Number.json", "📞 Phone.json", "🧩 Dataset (ambos)"]
)

with tabsRaw[0]:
    st.write("### 📄 Conjunto de Números (Number.json)")
    st.dataframe(numberDf, height=300)

with tabsRaw[1]:
    st.write("### 📞 Conjunto de Telefones (Phone.json)")
    st.dataframe(phoneDf, height=300)

with tabsRaw[2]:
    st.write("### 🧩 Dataset filtrado para números e telefones")
    st.dataframe(datasetNumbersPhonesDf, height=300)

st.divider()


# Filtros interativos.
st.subheader("4️⃣ Filtros interativos")

colSource, colMode = st.columns(2)

with colSource:
    sourceChoice = st.radio(
        "Fonte dos dados para explorar:",
        [
            "Number.json",
            "Phone.json"
        ]
    )

if sourceChoice == "Number.json":
    baseDf = numberDf
elif sourceChoice == "Phone.json":
    baseDf = phoneDf

with colMode:
    filterMode = st.selectbox(
        "Modo de filtro de texto:",
        ["Contém", "Começa com", "Termina com"]
    )

colLen1, colLen2 = st.columns(2)

with colLen1:
    minLen = st.number_input(
        "Comprimento mínimo do token (em dígitos):",
        min_value=1,
        value=1,
        step=1
    )

with colLen2:
    maxLen = st.number_input(
        "Comprimento máximo do token (em dígitos):",
        min_value=minLen,
        value=max(5, minLen + 5),
        step=1
    )

colText1, colText2 = st.columns([2, 1])

with colText1:
    filterText = st.text_input(
        "Filtro de texto (opcional)",
        value="",
        placeholder="Ex.: 9, (11), +55, 0800, etc."
    )

with colText2:
    dropDuplicates = st.checkbox(
        "Remover duplicados",
        value=True
    )

filteredDf = applyFilters(
    df=baseDf,
    minLen=minLen,
    maxLen=maxLen,
    filterMode=filterMode,
    filterText=filterText,
    dropDuplicates=dropDuplicates
)

st.write("### 📌 Resultado do filtro")

colRes1, colRes2, colRes3 = st.columns(3)

colRes1.metric("Registros filtrados", len(filteredDf))
if not filteredDf.empty:
    avgLen = filteredDf["token"].astype(str).str.len().mean()
    colRes2.metric("Comprimento médio (caracteres)", f"{avgLen:.2f}")
    uniqueTokens = filteredDf["token"].nunique()
    colRes3.metric("Tokens únicos", uniqueTokens)
else:
    colRes2.metric("Comprimento médio (caracteres)", "-")
    colRes3.metric("Tokens únicos", "-")

st.dataframe(filteredDf, height=320)

st.download_button(
    "⬇️ Baixar resultado filtrado (CSV)",
    data=filteredDf.to_csv(index=False).encode("utf-8"),
    file_name="exploracaoFiltrado.csv",
    mime="text/csv"
)

st.divider()


# Visualizações de distribuição.
st.subheader("5️⃣ Visualizações de distribuição")

tabsViz = st.tabs(["📏 Comprimento dos tokens", "🔢 Frequência de dígitos"])

with tabsViz[0]:
    st.write("### 📏 Distribuição do comprimento dos tokens")

    colDistChoice, _ = st.columns([2, 1])
    with colDistChoice:
        distSourceChoice = st.selectbox(
            "Escolha o conjunto para a distribuição de comprimento:",
            [
                "Mesma fonte dos filtros",
                "Number.json",
                "Phone.json"
            ]
        )

    if distSourceChoice == "Mesma fonte dos filtros":
        distDf = baseDf
    elif distSourceChoice == "Number.json":
        distDf = numberDf
    elif distSourceChoice == "Phone.json":
        distDf = phoneDf
    else:
        distDf = datasetNumbersPhonesDf

    distDf = distDf.copy()
    if not distDf.empty:
        distDf["token"] = distDf["token"].astype(str).str.strip()

    lengthDistDf = computeLengthDistribution(distDf)

    if lengthDistDf.empty:
        st.warning("Não há dados suficientes para calcular a distribuição.")
    else:
        st.bar_chart(
            data=lengthDistDf.set_index("length")["count"],
            width='stretch'
        )
        st.dataframe(lengthDistDf, height=260)

with tabsViz[1]:
    st.write("### 🔢 Frequência de dígitos (0–9)")

    colDigitChoice, _ = st.columns([2, 1])
    with colDigitChoice:
        digitSourceChoice = st.selectbox(
            "Escolha o conjunto para análise de dígitos:",
            [
                "Mesma fonte dos filtros",
                "Resultado filtrado",
                "Number.json",
                "Phone.json"
            ]
        )

    if digitSourceChoice == "Mesma fonte dos filtros":
        digitDf = baseDf
    elif digitSourceChoice == "Resultado filtrado":
        digitDf = filteredDf
    elif digitSourceChoice == "Number.json":
        digitDf = numberDf
    elif digitSourceChoice == "Phone.json":
        digitDf = phoneDf
    else:
        digitDf = datasetNumbersPhonesDf

    digitFreqDf = computeDigitFrequency(digitDf)

    if digitFreqDf.empty:
        st.warning("Não há dados suficientes para calcular frequência.")
    else:
        st.bar_chart(
            data=digitFreqDf.set_index("digit")["count"],
            width='stretch'
        )
        st.dataframe(digitFreqDf, height=260)

st.divider()


# Amostragem aleatória.
st.subheader("6️⃣ Exploração por amostragem aleatória")

st.markdown(
    "A amostragem abaixo utiliza **sempre o resultado filtrado** "
    "(se não houver filtro, usa o conjunto selecionado na fonte)."
)

sampleBaseDf = filteredDf if not filteredDf.empty else baseDf

sampleSize = st.number_input(
    "Quantidade de registros para sortear:",
    min_value=1,
    max_value=max(1, len(sampleBaseDf)),
    value=min(10, max(1, len(sampleBaseDf))),
    step=1
)

sampleButton = st.button("🔀 Sortear amostra")

if sampleButton:
    if sampleBaseDf.empty:
        st.error("Não há dados disponíveis para amostragem.")
    else:
        sampleDf = sampleBaseDf.sample(
            n=min(sampleSize, len(sampleBaseDf)),
            random_state=None
        ).reset_index(drop=True)

        st.write("### 🎯 Amostra aleatória")
        st.dataframe(sampleDf, height=320)

        st.download_button(
            "⬇️ Baixar amostra como CSV",
            data=sampleDf.to_csv(index=False).encode("utf-8"),
            file_name="amostra_exploracao_numeros_telefones.csv",
            mime="text/csv"
        )

st.info(
    "Ajuste os filtros, a fonte dos dados e a quantidade de amostras para "
    "continuar explorando o comportamento de números e telefones no dataset."
)