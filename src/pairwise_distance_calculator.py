import numpy as np


class PairwiseDistanceCalculator:
    def __init__(self, vectors_1: np.ndarray, vectors_2: np.ndarray):
        self.vectors_1 = vectors_1
        self.vectors_2 = vectors_2

        self.__n_1 = 0
        self.__n_2 = 0 # láthatósági szint jelölés (publikus[_], privát[__] és öröklődéssel összefüggő[_])

    @property # dekorátor; itt mint egy tagváltozó hívódik meg (nem kell üres zárójel)
    def n_1(self) -> int:
        self.__n_1 = len(self.vectors_1)
        return self.__n_1

    @property
    def n_2(self) -> int:
        self.__n_2 = len(self.vectors_2)
        return self.__n_2

        n_1 = len(self.vectors_1) # vektoroknál sorok száma
        n_2 = len(self.vectors_2)

    def compute_distance_no_loop(self) -> np.ndarray:
        v2 = np.sum(self.vectors_1 ** 2, axis=1).reshape((self.n_1, 1)) # sorfolytonosan alakít át
        vw = self.vectors_1 @ self.vectors_2.T # mátrixszorzás a kukac, a T egy porperty
        w2 = np.sum(self.vectors_2 ** 2, axis=1)
        result = v2 - 2 * vw + w2
        return np.sqrt(result)
