import streamlit as st
import pandas as pd
import json
from pathlib import Path

class JsonHelper:
    def loadJson(self, path: str) -> pd.DataFrame:
        """
        Carrega um arquivo JSON para DataFrame.
        Exibe mensagem de erro na interface caso o arquivo não exista.
        """
        filePath = Path(path)

        if not filePath.exists():
            st.error(f"Arquivo não encontrado: {path}")
            return pd.DataFrame()
        
        with open(filePath, "r", encoding="utf-8") as file:
            data = json.load(file)
            return pd.DataFrame(data)

    def saveJson(self, records: list[dict], path: Path):
        """
        Salva registros em um arquivo JSON formatado.
        Garante a criação das pastas necessárias antes da gravação.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as jsonFile:
            json.dump(records, jsonFile, ensure_ascii=False, indent=4)


class PatternParser:
    def parse(self, rawText: str) -> list[str]:
        """
        Recebe uma string com padrões separados por vírgula ou quebra de linha
        e retorna uma lista de padrões limpos.
        """
        if not rawText:
            return []

        separators = [",", ";", "\n"]
        temp = rawText
        for sep in separators:
            temp = temp.replace(sep, "\n")

        patterns = [p.strip() for p in temp.split("\n")]
        patterns = [p for p in patterns if p]

        return patterns


class DatasetUpdater:
    def __init__(self, datasetPath: Path, jsonHelper: JsonHelper):
        self.datasetPath = datasetPath
        self.jsonHelper = jsonHelper

    def loadExisting(self):
        """
        Carrega o dataset existente em DataFrame, se houver.
        Exibe mensagens na interface e recria uma estrutura vazia em caso de 
        erro.
        """
        if self.datasetPath.exists():
            try:
                with open(
                    self.datasetPath, "r", encoding="utf-8"
                ) as datasetFile:
                    existingData = json.load(datasetFile)

                existingDf = pd.DataFrame(existingData)

                st.caption(
                    f"Dataset existente carregado com {len(existingDf)} "
                    "registros."
                )
                return existingDf
            
            except Exception as e:
                st.error(
                    f"Erro ao carregar Dataset.json existente. "
                    f"O arquivo será recriado do zero. Detalhes: {e}"
                )
                return pd.DataFrame(columns=["token", "label"])
            
        else:
            st.caption("Nenhum Dataset.json existente encontrado. Será criado "
                "um novo.")
            return pd.DataFrame(columns=["token", "label"])

    def updateWith(self, existingDf: pd.DataFrame, *newDfs: pd.DataFrame):
        """
        Atualiza o dataset com novos registros e aplica limpeza básica.
        Remove entradas inválidas, embaralha os dados e salva o resultado em 
        JSON.
        """
        datasetDf = pd.concat(
            [existingDf, *newDfs],
            ignore_index=True
        )

        datasetDf = datasetDf.dropna(subset=["token", "label"])
        datasetDf["token"] = datasetDf["token"].astype(str).str.strip()
        datasetDf["label"] = datasetDf["label"].astype(str).str.strip()
        datasetDf = datasetDf[
            (datasetDf["token"] != "") &
            (datasetDf["label"] != "")
        ]
        datasetDf = datasetDf[
            ~datasetDf["token"].str.contains(r"[;%]", regex=True)
        ]

        datasetDf = datasetDf.sample(
            frac=1.0,
            random_state=42
        ).reset_index(drop=True)

        datasetRecords = datasetDf.to_dict(orient="records")
        
        self.jsonHelper.saveJson(datasetRecords, self.datasetPath)
        return datasetDf
    

class JsonDatasetLoader:
    def __init__(self, jsonHelper: JsonHelper):
        self.jsonHelper = jsonHelper

    def loadDataset(self, path: str) -> pd.DataFrame:
        df = self.jsonHelper.loadJson(path)
        if not df.empty:
            df["token"] = df["token"].astype(str).str.strip()
            df["label"] = df["label"].astype(str).str.strip()
            df = df[(df["token"] != "") & (df["label"] != "")]
        return df
    
class LabelPreparer:
    def prepareLabels(self, datasetDf: pd.DataFrame, problemMode: str) -> pd.DataFrame:
        df = datasetDf.copy()

        if problemMode == "name_vs_rest":
            df["label_mapped"] = df["label"].apply(
                lambda x: "name" if x == "name" else "not_name"
            )
        else:
            df["label_mapped"] = df["label"]

        return df