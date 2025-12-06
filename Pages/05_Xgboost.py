import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb

from Pages.Inc.Helper import JsonDatasetLoader, JsonHelper
from Pages.Inc.Trainer import XgbModelIo, XgbTrainer


st.set_page_config(
    page_title="Projeto prático - 5. Classificador XGBoost",
    page_icon="📊",
)

st.title("📊 Página 5 - Classificador XGBoost")

st.markdown(
    """
### Visão geral

Nessa página ocorre o treinamento de um modelo usando XGBoost.
Pode modificar os hiperparâmetros livremente.
"""
)

st.divider()


# Classes.
class SessionModelManager:
    """
    Responsável por ler/escrever modelo e métricas no session_state.
    """

    @staticmethod
    def storeModel(booster, vectorizer, labelEncoder, problemMode: str):
        st.session_state.xgbBooster = booster
        st.session_state.xgbVectorizer = vectorizer
        st.session_state.xgbLabelEncoder = labelEncoder
        st.session_state.xgbProblemMode = problemMode

    @staticmethod
    def storeTrainResult(
        accuracy: float,
        f1: float,
        report: str,
        cm: np.ndarray,
        classes: np.ndarray,
    ):
        st.session_state.xgbLastAccuracy = float(accuracy)
        st.session_state.xgbLastF1 = float(f1)
        st.session_state.xgbLastReport = report
        st.session_state.xgbLastConfusionMatrix = cm
        st.session_state.xgbLastClasses = classes.tolist()

    @staticmethod
    def getModel():
        if (
            "xgbBooster" not in st.session_state
            or "xgbVectorizer" not in st.session_state
            or "xgbLabelEncoder" not in st.session_state
        ):
            return None, None, None, None
        return (
            st.session_state.xgbBooster,
            st.session_state.xgbVectorizer,
            st.session_state.xgbLabelEncoder,
            st.session_state.get("xgbProblemMode", "name_vs_rest"),
        )

    @staticmethod
    def hasTrainResult() -> bool:
        return "xgbLastAccuracy" in st.session_state

    @staticmethod
    def getTrainResult():
        if not SessionModelManager.hasTrainResult():
            return None
        accuracy = st.session_state.xgbLastAccuracy
        f1 = st.session_state.xgbLastF1
        report = st.session_state.xgbLastReport
        cm = np.array(st.session_state.xgbLastConfusionMatrix)
        classes = np.array(st.session_state.xgbLastClasses)
        return accuracy, f1, report, cm, classes


# Carregamento do Dataset.
jsonHelper = JsonHelper()
datasetLoader = JsonDatasetLoader(jsonHelper)

st.subheader("1️⃣ Carregamento do Dataset.json")

datasetDf = datasetLoader.loadDataset("Json/Dataset.json")

if datasetDf.empty:
    st.error(
        "Não foi possível carregar **Dataset.json** ou ele está vazio. "
        "Finalize as páginas anteriores e gere o dataset completo."
    )
    st.stop()

colPct, colInfo = st.columns([1, 2])

with colPct:
    pctDataset = st.slider(
        "Porcentagem de dados para usar nesta página:",
        5,
        100,
        100,
        help="Use uma porcentagem menor para treinar mais rápido.",
    )

subsetSize = max(1, int(len(datasetDf) * (pctDataset / 100)))
datasetDf = datasetDf.iloc[:subsetSize].reset_index(drop=True)

with colInfo:
    st.metric("Registros carregados", len(datasetDf))

labelCounts = datasetDf["label"].value_counts().sort_index()
st.markdown("**Distribuição das classes**")
st.dataframe(
    labelCounts.rename("count").to_frame(),
    width='stretch',
)

st.divider()


# Configuração dos hiperparâmetros.
st.subheader("2️⃣ Configuração do problema e hiperparâmetros")

colProblem, colNgrams = st.columns(2)

with colProblem:
    problemMode = st.radio(
        "Tipo de problema:",
        options=[
            "name_vs_rest",
            "multiclasse",
        ],
        format_func=lambda x: (
            "Binário: `name` vs `not_name`"
            if x == "name_vs_rest"
            else "Multiclasse: todas as labels (name, word, number, phone, ...)"
        ),
        help=(
            "• Binário: transforma qualquer label diferente de `name` em "
            "`notName`.\n"
            "• Multiclasse: usa todas as classes originais do Dataset.json."
        ),
    )

with colNgrams:
    ngramMin = st.number_input(
        "N-gram mínimo (caracteres)",
        min_value=1,
        max_value=5,
        value=2,
        step=1,
        help=(
            "Define o tamanho mínimo dos pedaços de texto (caracteres) usados "
            "na vetorização. Ex.: 2 = bi-gramas de caracteres."
        ),
    )
    ngramMax = st.number_input(
        "N-gram máximo (caracteres)",
        min_value=ngramMin,
        max_value=6,
        value=4,
        step=1,
        help=(
            "Define o tamanho máximo dos pedaços de texto (caracteres). "
            "Combinar min=2 e max=4 gera bi-gramas, tri-gramas e 4-gramas."
        ),
    )

st.markdown("#### ⚙️ Hiperparâmetros do XGBoost")

colDepth, colEstimators = st.columns(2)

with colDepth:
    maxDepth = st.slider(
        "Profundidade máxima das árvores (max_depth)",
        min_value=1,
        max_value=20,
        value=5,
        step=1,
        help=(
            "Controla a complexidade das árvores de decisão. Valores maiores "
            "podem capturar relações mais complexas, mas aumentam o risco de "
            "overfitting."
        ),
    )

with colEstimators:
    nEstimators = st.slider(
        "Quantidade de árvores (n_estimators)",
        min_value=50,
        max_value=1000,
        value=200,
        step=50,
        help=(
            "Número de árvores (iterações de boosting). Mais árvores "
            "podem melhorar a performance, mas aumentam o tempo de treino."
        ),
    )

colLr, colSplit = st.columns(2)

with colLr:
    learningRate = st.slider(
        "Taxa de aprendizado (learning_rate)",
        min_value=0.01,
        max_value=0.5,
        value=0.1,
        step=0.01,
        help=(
            "Fator de quanto cada árvore corrige o erro das anteriores. "
            "Valores menores treinam mais devagar, mas tendem a ser mais "
            "estáveis."
        ),
    )

with colSplit:
    testSizePct = st.slider(
        "Tamanho do conjunto de teste (%)",
        min_value=5,
        max_value=40,
        value=20,
        step=5,
        help=(
            "Define qual porcentagem dos dados será separada para teste. "
            "O restante será usado para treino."
        ),
    )

testSize = testSizePct / 100.0
subsample = 1.0 - testSize

colColsample, _ = st.columns(2)
with colColsample:
    colsampleByTree = st.slider(
        "Proporção de features por árvore (colsample_bytree)",
        min_value=0.5,
        max_value=1.0,
        value=0.8,
        step=0.05,
        help=(
            "Fração das colunas (features) amostradas para cada árvore. "
            "Valores menores aumentam diversidade entre as árvores."
        ),
    )

randomState = st.number_input(
    "Semente aleatória (random_state)",
    min_value=0,
    value=42,
    step=1,
    help=(
        "Usada para tornar o experimento reprodutível. "
        "Mantendo o mesmo valor, o split e o treino serão iguais."
    ),
)

st.divider()


# Treinamento.
st.subheader("3️⃣ Treinamento do modelo XGBoost")

trainButton = st.button("🚀 Treinar modelo")

trainer = XgbTrainer(
    problemMode=problemMode,
    ngramMin=ngramMin,
    ngramMax=ngramMax,
    maxDepth=maxDepth,
    nEstimators=nEstimators,
    learningRate=learningRate,
    testSize=testSize,
    subsample=subsample,
    colsampleByTree=colsampleByTree,
    randomState=randomState,
)

xgbModelIo = XgbModelIo(modelsDir="Models")

if trainButton:
    progressBar = st.progress(0, text="0% - Iniciando treinamento...")

    def progressCallback(fraction: float, text: str):
        percent = max(0, min(100, int(fraction * 100)))
        progressBar.progress(percent, text=text)

    try:
        result = trainer.train(datasetDf, progressCallback=progressCallback)
    except Exception as e:
        st.error(f"Erro durante o treinamento do modelo: {e}")
        st.stop()
    else:
        booster = result["booster"]
        vectorizer = result["vectorizer"]
        labelEncoder = result["labelEncoder"]

        SessionModelManager.storeModel(
            booster, vectorizer, labelEncoder, problemMode
        )
        SessionModelManager.storeTrainResult(
            result["accuracy"],
            result["f1"],
            result["report"],
            result["confusionMatrix"],
            labelEncoder.classes_,
        )

        modelPath = xgbModelIo.saveBooster(
            booster,
            name="XgbDataset.json",
        )

        st.success("Treinamento concluído com sucesso! ✅")
        st.info(f"Modelo XGBoost salvo em: `{modelPath}`")

if SessionModelManager.hasTrainResult():
    accuracy, f1, report, cm, classes = SessionModelManager.getTrainResult()

    st.markdown("### 📈 Resultado do último treinamento")

    colMetric1, colMetric2 = st.columns(2)
    colMetric1.metric("Acurácia (teste)", f"{accuracy:.4f}")
    colMetric2.metric("F1-score (média ponderada)", f"{f1:.4f}")

    st.markdown("#### 📋 Relatório de classificação")
    st.code(report)

    st.markdown("#### 🔢 Matriz de confusão")
    cmDf = pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in classes],
        columns=[f"pred_{c}" for c in classes],
    )
    st.dataframe(cmDf, width='stretch')

st.divider()


# 4️⃣ Teste de previsões individuais.
st.subheader("4️⃣ Teste de previsões individuais")

booster, vectorizer, labelEncoder, storedProblemMode = \
    SessionModelManager.getModel()

if booster is None:
    st.info(
        "Treine o modelo na seção acima para habilitar a área de "
        "previsão individual."
    )
    st.stop()

inputToken = st.text_input(
    "Digite um token (nome, palavra, número, telefone, etc.) para testar:",
    value="felipe",
)

predictButton = st.button("🔮 Fazer previsão")

if predictButton:
    tokenClean = str(inputToken).strip()
    if not tokenClean:
        st.warning("Informe um token válido para realizar a previsão.")
    else:
        try:
            XVec = vectorizer.transform([tokenClean])
            dInput = xgb.DMatrix(XVec)
            proba = booster.predict(dInput)

            numClasses = len(labelEncoder.classes_)

            if numClasses == 2:
                pNome = float(proba[0])
                probaVector = np.array([1 - pNome, pNome])
                predIdx = int(pNome >= 0.5)
                
            else:
                probaVector = proba[0]
                predIdx = int(np.argmax(probaVector))

            predLabel = labelEncoder.inverse_transform([predIdx])[0]

            st.markdown("### 🧾 Resultado da previsão")
            st.write(f"**Token:** `{tokenClean}`")
            st.write(f"**Classe prevista:** `{predLabel}`")

            probaDf = pd.DataFrame(
                {
                    "classe": labelEncoder.classes_,
                    "probabilidade": probaVector,
                }
            ).sort_values("probabilidade", ascending=False)

            st.markdown("#### Distribuição de probabilidades por classe")
            st.dataframe(
                probaDf.reset_index(drop=True),
                width='stretch',
            )

        except Exception as e:
            st.error(f"Erro ao realizar a previsão: {e}")

st.info(
    "Ajuste os hiperparâmetros, treine novamente e compare os resultados de "
    "acurácia, F1-score e matriz de confusão."
)