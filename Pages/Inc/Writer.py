import pandas as pd
import json
from pathlib import Path


class JsonDatasetWriter:
    def __init__(self, jsonDir: str = "json"):
        self.jsonDir = Path(jsonDir)
        self.jsonDir.mkdir(parents=True, exist_ok=True)

    def saveName(self, nameDf: pd.DataFrame):
        nameDf["token"] = (
            nameDf["token"]
            .astype(str)
            .str.strip()
        )
        nameDf = nameDf[nameDf["token"] != ""]
        nameDf = nameDf[~nameDf["token"].str.contains(r"[;%]", regex=True)]

        nameRecords = [
            {"token": token, "label": "name"}
            for token in nameDf["token"].tolist()
        ]

        if not nameRecords:
            raise ValueError("Nenhum nome válido para salvar em Name.json.")

        namePath = self.jsonDir / "Name.json"
        with open(namePath, "w", encoding="utf-8") as jsonFile:
            json.dump(nameRecords, jsonFile, ensure_ascii=False, indent=4)

        return namePath

    def saveWord(self, wordDf: pd.DataFrame) -> Path:
        wordDf = wordDf.dropna(subset=["token", "label"])
        wordDf["token"] = wordDf["token"].astype(str).str.strip()
        wordDf["label"] = wordDf["label"].astype(str).str.strip()
        wordDf = wordDf[wordDf["token"] != ""]
        wordDf = wordDf[wordDf["label"] != ""]

        wordRecords = wordDf.to_dict(orient="records")
        if not wordRecords:
            raise ValueError(
                "Nenhuma palavra válida para salvar em word.json."
            )

        wordPath = self.jsonDir / "Word.json"
        with open(wordPath, "w", encoding="utf-8") as jsonFile:
            json.dump(wordRecords, jsonFile, ensure_ascii=False, indent=4)
        return wordPath

    def saveDataset(
        self,
        nameDf: pd.DataFrame,
        wordDf: pd.DataFrame
    ):
        datasetTokens: list[str] = []
        datasetLabels: list[str] = []

        # Salvar com label name.
        for tokenName in nameDf["token"].tolist():
            token = str(tokenName).strip()
            if token and ";" not in token and "%" not in token:
                datasetTokens.append(token)
                datasetLabels.append("name")

        # Salvar com label word.
        for tokenWord in wordDf["token"].tolist():
            token = str(tokenWord).strip()
            if token and ";" not in token and "%" not in token:
                datasetTokens.append(token)
                datasetLabels.append("word")

        if not datasetTokens:
            raise ValueError(
                "Nenhum token válido para escrever em dataset.json."
            )

        datasetDf = pd.DataFrame(
            {
                "token": datasetTokens,
                "label": datasetLabels,
            }
        )

        datasetDf = datasetDf.dropna(subset=["token", "label"])
        datasetDf = datasetDf[datasetDf["token"].str.strip() != ""]
        datasetDf = datasetDf[datasetDf["label"].str.strip() != ""]
        datasetDf["token"] = datasetDf["token"].astype(str)
        datasetDf["label"] = datasetDf["label"].astype(str)

        datasetRecords = datasetDf.to_dict(orient="records")
        datasetPath = self.jsonDir / "Dataset.json"

        with open(datasetPath, "w", encoding="utf-8") as jsonFile:
            json.dump(datasetRecords, jsonFile, ensure_ascii=False, indent=4)

        return datasetPath, datasetDf