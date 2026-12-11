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
