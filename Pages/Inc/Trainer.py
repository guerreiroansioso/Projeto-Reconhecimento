import pandas as pd
import numpy as np
from pathlib import Path
import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from Pages.Inc.Helper import LabelPreparer

class XgbModelIo:
    """
    Responsável por salvar e carregar o Booster XGBoost em JSON
    na pasta Models.
    """

    def __init__(self, modelsDir: str = "Models"):
        self.modelsDir = Path(modelsDir)
        self.modelsDir.mkdir(parents=True, exist_ok=True)

    def getModelPath(self, name: str = "XgbDataset.json"):
        return self.modelsDir / name

    def saveBooster(self, booster: xgb.Booster, name: str = "XgbDataset.json"):
        modelPath = self.getModelPath(name)
        booster.save_model(str(modelPath))
        return modelPath

    def loadBooster(self, name: str = "XgbDataset.json"):
        modelPath = self.getModelPath(name)
        if not modelPath.exists():
            raise FileNotFoundError(
                f"Modelo XGBoost não encontrado em: {modelPath}"
            )
        booster = xgb.Booster()
        booster.load_model(str(modelPath))
        return booster


class TrainingProgressCallback(xgb.callback.TrainingCallback):
    """
    Callback genérico de progresso para o XGBoost.
    Não conhece Streamlit, apenas chama uma função de notificação.
    """

    def __init__(
        self,
        totalRounds: int,
        baseFrac: float,
        spanFrac: float,
        notifyFn,
        phaseLabel: str,
    ):
        super().__init__()
        self.totalRounds = max(1, int(totalRounds))
        self.baseFrac = float(baseFrac)
        self.spanFrac = float(spanFrac)
        self.notifyFn = notifyFn
        self.phaseLabel = phaseLabel

    def after_iteration(self, model, epoch: int, evals_log):
        currentRound = epoch + 1
        fracRounds = currentRound / self.totalRounds
        globalFrac = self.baseFrac + self.spanFrac * fracRounds
        globalFrac = max(0.0, min(1.0, globalFrac))

        if self.notifyFn is not None:
            percent = int(globalFrac * 100)
            text = (
                f"{self.phaseLabel} "
                f"({currentRound}/{self.totalRounds} árvores - {percent}%)"
            )
            self.notifyFn(globalFrac, text)
        return False


class XgbTrainer:
    """
    Responsável por rodar o pipeline de treinamento do XGBoost.
    Não sabe nada sobre Streamlit, apenas recebe uma função de progresso.
    """

    def __init__(
        self,
        problemMode: str,
        ngramMin: int,
        ngramMax: int,
        maxDepth: int,
        nEstimators: int,
        learningRate: float,
        testSize: float,
        subsample: float,
        colsampleByTree: float,
        randomState: int,
    ):
        self.problemMode = problemMode
        self.ngramMin = int(ngramMin)
        self.ngramMax = int(ngramMax)
        self.maxDepth = int(maxDepth)
        self.nEstimators = int(nEstimators)
        self.learningRate = float(learningRate)
        self.testSize = float(testSize)
        self.subsample = float(subsample)
        self.colsampleByTree = float(colsampleByTree)
        self.randomState = int(randomState)

        self.labelPreparer = LabelPreparer()

    def train(self, datasetDf: pd.DataFrame, progressCallback=None) -> dict:
        """
        Roda o pipeline completo.
        progressCallback: função (fraction: float 0–1, text: str) -> None
        Retorna dict com booster, vectorizer, labelEncoder, accuracy, f1, 
        report, cm.
        """
        def notify(frac: float, text: str):
            if progressCallback is not None:
                progressCallback(frac, text)

        # 1) Preparar labels
        notify(0.10, "1/6 - Preparando labels (mapeamento do problema)...")
        preparedDf = self.labelPreparer.prepareLabels(
            datasetDf, self.problemMode
        )

        tokens = preparedDf["token"]
        labels = preparedDf["label_mapped"]

        notify(0.25, "2/6 - Codificando classes (LabelEncoder)...")
        labelEncoder = LabelEncoder()
        yEncoded = labelEncoder.fit_transform(labels)

        notify(0.40, "3/6 - Separando treino e teste (train_test_split)...")
        XTrain, XTest, yTrain, yTest = train_test_split(
            tokens,
            yEncoded,
            test_size=self.testSize,
            random_state=self.randomState,
            stratify=yEncoded,
        )

        notify(0.55, "4/6 - Vetorizando tokens (n-gramas de caracteres)...")
        vectorizer = CountVectorizer(
            analyzer="char",
            ngram_range=(self.ngramMin, self.ngramMax),
        )

        XTrainVec = vectorizer.fit_transform(XTrain)
        XTestVec = vectorizer.transform(XTest)

        dTrain = xgb.DMatrix(XTrainVec, label=yTrain)
        dTest = xgb.DMatrix(XTestVec, label=yTest)

        notify(0.75, "5/6 - Iniciando treinamento do XGBoost...")

        numClasses = len(labelEncoder.classes_)

        params = {
            "max_depth": self.maxDepth,
            "eta": self.learningRate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsampleByTree,
            "tree_method": "hist",
        }

        if numClasses == 2:
            params["objective"] = "binary:logistic"
            params["eval_metric"] = "logloss"
        else:
            params["objective"] = "multi:softprob"
            params["eval_metric"] = "mlogloss"
            params["num_class"] = numClasses

        trainingCallback = TrainingProgressCallback(
            totalRounds=self.nEstimators,
            baseFrac=0.75,
            spanFrac=0.15,
            notifyFn=progressCallback,
            phaseLabel="5/6 - Treinando modelo XGBoost",
        )

        booster = xgb.train(
            params=params,
            dtrain=dTrain,
            num_boost_round=self.nEstimators,
            evals=[(dTrain, "train")],
            callbacks=[trainingCallback],
        )

        notify(0.92, "6/6 - Avaliando modelo no conjunto de teste...")

        yProba = booster.predict(dTest)

        if numClasses == 2:
            yPred = (yProba >= 0.5).astype(int)
        else:
            yPred = np.argmax(yProba, axis=1)

        accuracy = accuracy_score(yTest, yPred)
        f1 = f1_score(yTest, yPred, average="weighted")
        report = classification_report(
            yTest,
            yPred,
            target_names=labelEncoder.classes_,
            zero_division=0,
        )
        cm = confusion_matrix(yTest, yPred)

        notify(1.0, "✅ Pipeline de treinamento concluído!")

        return {
            "booster": booster,
            "vectorizer": vectorizer,
            "labelEncoder": labelEncoder,
            "accuracy": accuracy,
            "f1": f1,
            "report": report,
            "confusionMatrix": cm,
        }