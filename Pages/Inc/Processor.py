import pandas as pd
import re
from pathlib import Path

from Pages.Inc.Data import PortugueseData

class NameProcessor:
    def __init__(self, csvPath: str):
        self.csvPath = Path(csvPath)
        self.nameDf: pd.DataFrame = pd.DataFrame()

    def load(self) -> pd.DataFrame:
        if not self.csvPath.exists():
            raise FileNotFoundError(
                f"Arquivo '{self.csvPath}' não foi encontrado."
            )

        rawNamesDf = pd.read_csv(self.csvPath, sep=None, engine="python")

        if "token" not in rawNamesDf.columns:
            raise ValueError(
                "O arquivo de nomes precisa ter a coluna 'token'."
            )

        nameTokens = (
            rawNamesDf["token"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        nameTokens = nameTokens.dropna()
        nameTokens = nameTokens[nameTokens != ""]
        nameTokens = nameTokens[~nameTokens.str.contains(r"[;%]", regex=True)]

        nameSet = set(nameTokens.tolist())

        if not nameSet:
            raise ValueError(
                "Após limpeza, nenhum nome válido sobrou."
            )

        nameList = sorted(nameSet)

        self.nameDf = pd.DataFrame({"token": nameList})
        self.nameDf["token"] = self.nameDf["token"].astype(str)

        return self.nameDf

    def getDf(self) -> pd.DataFrame:
        return self.nameDf


class WordProcessor:
    def __init__(
        self,
        dataClient: PortugueseData,
        nameDf: pd.DataFrame,
        maxWords: int,
        numSamples: int
    ):
        self.dataClient = dataClient
        self.nameDf = nameDf
        self.maxWords = maxWords
        self.numSamples = int(numSamples)
        self.collectedWords = set()
        self.wordDf: pd.DataFrame = pd.DataFrame()

    def collect(self, progressCallback=None):
        pattern = re.compile(r"\b\w+\b", re.UNICODE)

        nameSet = set(
            self.nameDf["token"].astype(str).str.strip().str.lower().tolist()
        )

        for i in range(self.numSamples):
            try:
                textSample = self.dataClient.getNext()

            except StopIteration:
                break

            for token in pattern.findall(textSample):
                tokenLower = token.lower()
                
                if not tokenLower.isalpha(): continue
                if tokenLower in nameSet: continue

                self.collectedWords.add(tokenLower)

            if progressCallback is not None:
                progressCallback(
                    i + 1, self.numSamples, len(self.collectedWords)
                )
        return self.collectedWords