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

    def pmf(self, k):
        """
        Calculates the value of the PMF for a given number of "successes"
        k is the number of "successes"
        If k is not an integer, convert it to an integer
        If k is out of range, return 0
        Returns the PMF value for k
        """
        k = int(k)

        if k < 0 or k > self.n:
            return 0

        trials_factoriel = factorial(self.n)
        successes_factoriel = factorial(k)
        result_factoriel = factorial(self.n - k)

        return (((trials_factoriel) / (successes_factoriel * result_factoriel))
                * self.p ** k * (1-self.p)**(self.n-k))

    def cdf(self, k):
        """
        Calculates the value of the CDF for a given number of "successes"
        k is the number of "successes"
        """
        k = int(k)

        if k < 0 or k > self.n:
            return 0

        probability = 0

        for i in range(k + 1):
            probability += self.pmf(i)

        return (probability)


def factorial(m):
    """calcul en renvoie le factoriel de m"""
    result = 1
    for i in range(1, m + 1):
        result *= i
    return (result)
