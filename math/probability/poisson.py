#!/usr/bin/env python3
"""Poisson Class represents a poisson distribution:"""


class Poisson:
    """
    Poisson Class represents a poisson distribution
    Modélise le nombre d'événements sur une durée donnée
    """

    def __init__(self, data=None, lambtha=1.):
        """
        init Poisson class
        @data : relevés réels (compté sur des périodes de même durée)
        toujours des entiers positifs ou nuls
        @lambtha (λ) : nombre moyen attendu d'événements par période
        si pas de data: on utilise lambtha (1.0 par défaut), qui doit être > 0
        si data: lambtha calculé comme moyenne de data
        """
        if data is None:
            if lambtha <= 0:
                raise ValueError("lambtha must be a positive value")
            else:
                self.lambtha = lambtha / 1
        elif not isinstance(data, list):
            raise TypeError("data must be a list")
        elif len(data) < 2:
            raise ValueError("data must contain multiple values")
        else:
            self.data = data
            self.lambtha = sum(data) / len(data)

    def pmf(self, k):
        """
        Calculates the value of the PMF for a given number of successes
        k is the number of "successes"
        utilise λ pour répondre à : "quelle est la probabilité d'avoir
        exactement k événements pendant une période ?"
        """
        k = int(k)

        if k < 0:
            return 0

        poids = 1
        factoriel = 1

        for i in range(1, k + 1):
            poids = self.lambtha * poids
            factoriel = factoriel * i

        e = 2.7182818285
        normalizer = e ** (-self.lambtha)

        return ((poids * normalizer) / factoriel)

    def cdf(self, k):
        """
        Calculates the value of the CDF for a given number of "successes"
        utilise λ pour répondre à : "quelle est la probabilité d'avoir
        moins de (ou exactement) k événements pendant une période ?"
        k is the number of "successes"
        """
        k = int(k)

        if k < 0:
            return 0

        probability = 0

        for i in range(k + 1):
            probability += self.pmf(i)

        return (probability)
