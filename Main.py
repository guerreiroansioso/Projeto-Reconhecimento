import streamlit as st

st.set_page_config(
    page_title = "Projeto Prático de Aprendizado de Máquina com Streamlit"
        "com FineWeb",
    page_icon = "📊",
)

st.title("📊 Projeto Prático de Aprendizado de Máquina com Streamlit")

st.markdown(
"""
#### Objetivo:

Criar uma aplicação prática utilizando Streamlit que incorpore pelo menos um 
dos algoritmos aprendidos na disciplina. O foco do projeto é proporcionar uma 
experiência integrada, onde o aluno aplique conceitos de aprendizado de 
máquina, se preocupe com a interface da aplicação e a escolha dos parâmetros 
dos modelos.

#### Descrição da Atividade:
Os alunos devem desenvolver uma aplicação interativa que utilize pelo menos 
um algoritmo de aprendizado de máquina estudado (classificação, regressão, 
clustering, ensembles, etc.). Além de desenvolver o backend (o modelo), eles 
devem pensar em como apresentar os resultados e permitir a interação com os 
usuários por meio da interface construída com Streamlit.

### Sobre meu projeto

A intensão do meu projeto é criar um conjunto de dados com nomes, números, 
telefone e palavras sem classificação para criar modelos para classificar 
palavras em texto para assim detectar conteúdo sensível.

No semestre anterior fiz um trabalho para criar uma biblioteca para detectar 
conteúdo sensível e trocar por algum placeholder para usar os textos através 
de llm, assim não expondo conteúdo de clientes de sua empresa por exemplo.

Mas no projeto anterior usei somente classificadores já disponíveis na 
comunidade python. Então decidi criar um classificar com informações em pt-BR.

Para começar a iteragir acesse a página Nomes ou clique no botão.
"""
)

if st.button("Começar - Encontrar nomes e palavras"):
    st.switch_page("Pages/01_Nomes.py")