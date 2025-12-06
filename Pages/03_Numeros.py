import streamlit as st
import pandas as pd
from pathlib import Path

from Pages.Inc.Helper import JsonHelper
from Pages.Inc.Helper import PatternParser
from Pages.Inc.Helper import DatasetUpdater
from Pages.Inc.Generator import NumberGenerator
from Pages.Inc.Generator import PhoneGenerator


st.set_page_config(
    page_title="Projeto prático - 3. Criação de conjunto de dados contendo "
        "números e telefones",
    page_icon="📊",
)

st.title("📊 Página 3 - Criação de conjunto de dados contendo números e telefones")

st.markdown(
    """
### Visão geral

Nessa página será criado um novo conjunto de dados contendo:

- **Números genéricos** (apenas dígitos, únicos e aleatórios) até **número 
máximo** definido.
- **Números de telefone** em padrões selecionáveis, incluindo:
  - Padrões pré-definidos:
    - `(##)`
    - `#####-####`
    - `####-####`
  - Padrões personalizados, onde:
    - `#` representa um dígito (`0-9`).

Essas amostras serão concatenados em **Dataset.json**, junto com os dados
já existentes.
"""
)

st.divider()


# Instâncias.
jsonHelper = JsonHelper()
patternParser = PatternParser()


# Carregamento.
st.subheader("1️⃣ Definindo quantidade de registros a serem carregados")
st.markdown("O número será baseado na quantidade dos outros conjunto já "
    "gerados para o conjunto final ser bem distribuído.")

wordDf = jsonHelper.loadJson("Json/Word.json")

if wordDf.empty:
    st.error(
        "Não foi possível carregar **Word.json** ou ele está vazio. "
        "Finalize a Página 1 (Nomes) e verifique a geração dos arquivos."
    )
    st.stop()

baseCount = len(wordDf)

colA, colB = st.columns(2)
colA.metric("Amostras à ser gerado por tipo", baseCount)
colB.metric("Total à ser gerado (números + telefones)", baseCount * 2)

st.divider()


# Parâmetros.
st.subheader("2️⃣ Parâmetros para geração")

col1, col2 = st.columns(2)

with col1:
    maxNumberValue = st.number_input(
        "Valor máximo para geração dos números (1 até 6 dígitos):",
        min_value=1,
        value=max(1000, 999999),
        step=1,
        help=(
            "Os números serão únicos e aleatórios entre 1 e este valor. "
            "Quando possível, haverá ao menos 1 número para cada quantidade "
            "de dígitos até esse máximo."
        )
    )

with col2:
    st.markdown(
        """
        **Dica**: 
        
        Use `#` para dígitos.
        """
        )

defaultPatterns = [
    "(##)",
    "#####-####",
    "####-####",
]

selectedDefaultPatterns = st.multiselect(
    "Selecione os formatos pré-definidos:",
    options=defaultPatterns,
    default=defaultPatterns,
    help="Você pode selecionar um, dois ou os três formatos padrões."
)

customPatternsText = st.text_area(
    "Padrões adicionais (opcional)",
    value="",
    placeholder="Exemplos:\n(##) #####-####\n+55 (##) ####-####",
    help=(
        "Digite um padrão por linha ou separados por vírgula. "
        "Use '#' para representar dígitos."
    )
)

customPatterns = patternParser.parse(customPatternsText)

allPatterns = selectedDefaultPatterns + customPatterns

if maxNumberValue < baseCount:
    st.warning(
        "O valor máximo precisa ser **maior ou igual** à esse valor: "
        "{baseCount}."
    )

if not allPatterns:
    st.warning(
        "Selecione pelo menos **um** padrão de telefone ou informe "
        "padrões personalizados."
    )

invalidPatterns = [p for p in allPatterns if "#" not in p]
if invalidPatterns:
    st.warning(
        "Os seguintes padrões serão ignorados por não conterem '#': "
        + ", ".join(invalidPatterns)
    )

validPatterns = [p for p in allPatterns if "#" in p]

maxDigits = len(str(int(maxNumberValue)))
st.caption(
    f"Números possíveis terão de 1 até **{maxDigits} dígitos** "
    f"(até {maxNumberValue})."
)

st.divider()


# Botão para iniciar.
st.subheader("3️⃣ Iniciar geração")

startButton = st.button("🚀 Gerar conjuntos de números e telefones")

if not startButton:
    st.caption("Aguardando clique no botão para iniciar a geração...")
    st.stop()

if maxNumberValue < baseCount:
    st.error(
        "Não é possível continuar: o valor máximo é menor que a quantidade "
        "de registros necessários. Ajuste o valor máximo e tente novamente."
    )
    st.stop()

if not validPatterns:
    st.error(
        "Não é possível continuar: nenhum padrão válido foi encontrado. "
        "Use '#' para representar dígitos nos padrões."
    )
    st.stop()

st.divider()


# Geração dos números.
st.subheader("4️⃣ Geração do conjunto de números (únicos, aleatórios e com "
    "variação de dígitos)")

numberGenerator = NumberGenerator(int(maxNumberValue))

try:
    with st.spinner("Gerando números..."):
        numberTokens = numberGenerator.generateTokens(baseCount)

except Exception as e:
    st.error(f"Erro ao gerar números: {e}")
    st.stop()

if not numberTokens:
    st.error("Nenhum número foi gerado.")
    st.stop()

numberDf = pd.DataFrame(
    {
        "token": numberTokens,
        "label": ["number"] * len(numberTokens),
    }
)

st.success(
    f"Foram gerados **{len(numberDf)}** números únicos."
)

st.markdown("**Início** do conjunto de números.")
st.dataframe(numberDf.head(), width="stretch")
st.markdown("**Final** do conjunto de números.")
st.dataframe(numberDf.tail(), width="stretch")

st.divider()


# Geração dos telefones.
st.subheader("5️⃣ Geração do conjunto de telefones")

try:
    phoneGenerator = PhoneGenerator(validPatterns)
except Exception as e:
    st.error(f"Erro na configuração dos padrões de telefone: {e}")
    st.stop()

try:
    with st.spinner("Gerando números de telefone..."):
        phoneTokens = phoneGenerator.generateTokens(baseCount)

except Exception as e:
    st.error(f"Erro ao gerar telefones: {e}")
    st.stop()

if not phoneTokens:
    st.error("Nenhum telefone foi gerado.")
    st.stop()

phoneDf = pd.DataFrame(
    {
        "token": phoneTokens,
        "label": ["phone"] * len(phoneTokens),
    }
)

st.success(
    f"Foram gerados **{len(phoneDf)}** telefones."
)

st.markdown("**Início** do conjunto de telefones.")
st.dataframe(phoneDf.head(), width="stretch")
st.markdown("**Final** do conjunto de telefones.")
st.dataframe(phoneDf.tail(), width="stretch")

st.divider()


# Salvando Number e Phone.
st.subheader("6️⃣ Salvando os conjuntos Number.json e Phone.json")

jsonDir = Path("Json")
numberPath = jsonDir / "Number.json"
phonePath = jsonDir / "Phone.json"
datasetPath = jsonDir / "Dataset.json"


# Salvar Number.json.
try:
    numberRecords = numberDf.to_dict(orient="records")
    if not numberRecords:
        raise ValueError("Nenhum registro para salvar em Number.json.")

    jsonHelper.saveJson(numberRecords, numberPath)
    st.success(
        f"Conjunto de números salvo como **{numberPath.name}** com "
        f"{len(numberRecords)} registros."
    )
except Exception as e:
    st.error(f"Erro ao salvar **Number.json**: {e}")
    st.stop()


# Salvar Phone.json.
try:
    phoneRecords = phoneDf.to_dict(orient="records")
    if not phoneRecords:
        raise ValueError("Nenhum registro para salvar em Phone.json.")

    jsonHelper.saveJson(phoneRecords, phonePath)
    st.success(
        f"Conjunto de telefones salvo como **{phonePath.name}** com "
        f"{len(phoneRecords)} registros."
    )
except Exception as e:
    st.error(f"Erro ao salvar **Phone.json**: {e}")
    st.stop()

st.divider()


# Concatenar Number + Phone em Dataset.json.
st.subheader("7️⃣ Atualizando Dataset.json com números e telefones")

datasetUpdater = DatasetUpdater(datasetPath, jsonHelper)
existingDf = datasetUpdater.loadExisting()

try:
    datasetDf = datasetUpdater.updateWith(existingDf, numberDf, phoneDf)

    st.success(
        "O conjunto **Dataset.json** foi atualizado concatenando "
        "nomes/palavras com **números** e **telefones**. "
        f"Total final: {len(datasetDf)} registros."
    )

    st.markdown("**Início** do Dataset.json atualizado.")
    st.dataframe(datasetDf.head(), width="stretch")

    st.markdown("**Final** do Dataset.json atualizado.")
    st.dataframe(datasetDf.tail(), width="stretch")

    st.session_state.numbersComplete = True

except Exception as e:
    st.error(f"Erro ao criar/atualizar **Dataset.json**: {e}")
    st.stop()

st.info(
    "Concluído a construção do **Dataset.json**."
)