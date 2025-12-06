import random

class NumberGenerator:
    def __init__(self, maxValue: int):
        self.maxValue = int(maxValue)

    def generateTokens(self, count: int) -> list[str]:
        """
        Gera uma lista de números únicos como strings.
        Mantém os valores dentro do intervalo configurado e tenta variar a 
        quantidade de dígitos.
        """
        if self.maxValue < 1:
            raise ValueError("O valor máximo deve ser pelo menos 1.")

        if count > self.maxValue:
            raise ValueError(
                "Não é possível gerar números únicos suficientes: "
                f"count={count} > maxValue={self.maxValue}."
            )

        allNumbers = list(range(1, self.maxValue + 1))

        digitGroups: dict[int, list[int]] = {}
        for n in allNumbers:
            d = len(str(n))
            if d not in digitGroups:
                digitGroups[d] = []

            digitGroups[d].append(n)

        digitKinds = sorted(digitGroups.keys())
        selected: set[int] = set()

        if count >= len(digitKinds):
            for d in digitKinds:
                selected.add(random.choice(digitGroups[d]))

            remaining = count - len(selected)

            if remaining > 0:
                remainingChoices = list(set(allNumbers) - selected)

                if remaining > len(remainingChoices):
                    remaining = len(remainingChoices)

                selected.update(random.sample(remainingChoices, remaining))
        else:
            selected.update(random.sample(allNumbers, count))

        return [str(n) for n in selected]


class PhoneGenerator:
    def __init__(self, patterns: list[str]):
        self.rawPatterns = patterns
        self.validPatterns = [p for p in patterns if "#" in p]

        if not self.validPatterns:
            raise ValueError(
                "Nenhum dos padrões possui o caractere '#'. "
                "Use '#' para representar dígitos."
            )

    def buildTokenFromPattern(self, pattern: str) -> str:
        """
        Monta um telefone substituindo '#' por dígitos aleatórios.
        Mantém todos os demais caracteres do padrão exatamente como foram 
        definidos.
        """
        chars = []
        for ch in pattern:
            if ch == "#":
                chars.append(str(random.randint(0, 9)))
            else:
                chars.append(ch)
        return "".join(chars)

    def generateTokens(self, count: int) -> list[str]:
        """
        Gera uma lista de telefones a partir dos padrões válidos.
        Distribui a quantidade pedida de forma aproximadamente uniforme entre 
        os formatos.
        """
        if count <= 0:
            return []

        phoneTokens: list[str] = []

        numPatterns = len(self.validPatterns)
        basePerPattern = count // numPatterns
        remainder = count % numPatterns

        patternCounts: dict[str, int] = {}
        for i, pattern in enumerate(self.validPatterns):
            patternCounts[pattern] = basePerPattern

            if i < remainder:
                patternCounts[pattern] += 1

        for pattern, qty in patternCounts.items():
            for _ in range(qty):
                phoneTokens.append(self.buildTokenFromPattern(pattern))
        return phoneTokens