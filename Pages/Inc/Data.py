from datasets import load_dataset

class PortugueseData:
    def __init__(self):
        self._iterator = self._createIterator()

    def _createIterator(self):
        """
        Cria o iterador da base de dados divergente/wikitext-ptbr-1
        em modo streaming (sem carregar tudo em memória).
        """
        dataset = load_dataset(
            "divergente/wikitext-ptbr-1",
            split="train",
            streaming=True,
        )
        return iter(dataset)

    def getNext(self):
        """
        Pega apenas o próximo item do dataset onde cada chamada anda 1 passo
        no stream.
        """
        row = next(self._iterator)
        return row["text"]