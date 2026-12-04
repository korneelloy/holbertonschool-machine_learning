#!/usr/bin/env python3
"""Poisson Class represents a poisson distribution:"""


class Poisson:
    """Poisson Class represents a poisson distribution:"""

    def __init__(self, data=None, lambtha=1.):
        """init Poisson class"""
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
