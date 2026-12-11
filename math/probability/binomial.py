#!/usr/bin/env python3
"""Class Binomial representing a binomial distribution"""


class Binomial:
    """
    Class Binomial representing a binomial distribution:
    """

    def __init__(self, data=None, n=1, p=0.5):
        """
        data is a list of the data to be used to estimate the distribution
        n is the number of Bernoulli trials
        p is the probability of a "success"

        Saves n as an integer and p as a float


        If data is given:
        Calculate n and p from data
        Round n to the nearest integer (rounded, not casting! The difference is important: int(3.7) is not the same as round(3.7))
        Hint 1: Calculate p first and then calculate n. Then recalculate p. Think about why you would want to do it this way?
        Hint 2: Method of Moments

        """
        if data is None:
            if n <= 0:
                raise ValueError("n must be a positive value")
            if not 0 < p < 1:
                raise ValueError("p must be greater than 0 and less than 1")
            else:
                self.n = int(n)
                self.p = p / 1

        elif not isinstance(data, list):
            raise TypeError("data must be a list")
        elif len(data) < 2:
            raise ValueError("data must contain multiple values")
        else:
            self.data = data

            mean = sum(data) / len(data)
            sum_ecart_au_carre = 0
            for el in data:
                ecart = el - mean
                sum_ecart_au_carre += ecart * ecart
            variance = sum_ecart_au_carre / len(data)
            p = -(variance / mean) + 1

            self.n = round(mean / p)
            self.p = mean/self.n
