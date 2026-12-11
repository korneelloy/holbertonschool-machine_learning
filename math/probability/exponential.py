#!/usr/bin/env python3
"""Exponential class representing an exponential distribution"""


class Exponential:
    """
    Exponential class representing an exponential distribution
    Modélise le temps d'attente entre 2 événements
    """

    def __init__(self, data=None, lambtha=1.):
        """
        data is a list of the data to be used to estimate the distribution
        des temps d'attente
        lambtha is the expected number of occurences in a given time frame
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
            self.lambtha = len(data) / sum(data)

    def pdf(self, x):
        """
        Calculates the value of the PDF for a given time period
        repond à la question: "À quel point est-ce probable que le
        prochain événement arrive au bout de x ?"
        x is the time period
        """
        if x < 0:
            return (0)

        e = 2.7182818285
        normalizer = e ** (-self.lambtha * x)

        return (self.lambtha * normalizer)

    def cdf(self, x):
        """
        Calculates the value of the CDF for a given time period
        x is the time period
        repond a la question: "quelle est la probabilité qu'au bout de X temps
        au moins un évenement soit arrivé?"
        """
        if x < 0:
            return (0)

        e = 2.7182818285

        negative_probability = e ** (-self.lambtha * x)

        return (1-negative_probability)
