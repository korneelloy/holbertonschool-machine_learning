#!/usr/bin/env python3
"""Class Normal representing a normal distribution"""


class Normal:
    """
    Class Normal representing a normal distribution:
    """

    def __init__(self, data=None, mean=0., stddev=1.):
        """
        data is a list of the data to be used to estimate the distribution
        mean is the mean of the distribution
        stddev is the standard deviation of the distribution
        si pas de data: on utilise mean et stddev(0 et 1 par défaut)
        si data: mean et stddev calculés
        """
        if data is None:
            if stddev <= 0:
                raise ValueError("stddev must be a positive value")
            else:
                self.stddev = stddev / 1
                self.mean = mean / 1

        elif not isinstance(data, list):
            raise TypeError("data must be a list")
        elif len(data) < 2:
            raise ValueError("data must contain multiple values")
        else:
            self.data = data
            self.mean = sum(data) / len(data)
            sum_ecart_au_carre = 0
            for el in data:
                ecart = el - self.mean
                sum_ecart_au_carre += ecart * ecart
            variance = sum_ecart_au_carre / len(data)
            self.stddev = variance ** 0.5

    def z_score(self, x):
        """
        Calculates the z-score of a given x-value
        """
        ecart_value = x - self.mean
        ecart_stddev = ecart_value / self.stddev
        return (ecart_stddev)

    def x_value(self, z):
        """
        Calculates the x-value of a given z-score
        """
        value = self.mean + (self.stddev * z)
        return (value)

    def pdf(self, x):
        """Calculates the value of the PDF for a given x-value"""
        z_score = self.z_score(x)
        π = 3.1415926536
        e = 2.7182818285

        exponent = - z_score * z_score / 2
        shape = e ** exponent
        coefficient = 1 / (self.stddev * (2*π)**0.5)
        return (coefficient * shape)

    def cdf(self, x):
        """Calculates the value of the CDF for a given x-value"""
        π = 3.1415926536

        t = (x - self.mean) / (self.stddev * 2 ** 0.5)

        erf = 2/(π**0.5) * (t - (t ** 3)/3 + (t ** 5) /
                            10 - (t ** 7)/42 + (t ** 9)/216)

        return (0.5 * (1 + erf))
