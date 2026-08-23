"""Two-agent coordination matrix game without mismatch penalties."""

import numpy as np

from .matrix_game import MatrixGame


class MatrixGameSparse(MatrixGame):
    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.payoff_matrix = np.asarray([[2.0, 0.0], [0.0, 5.0]], dtype=np.float32)
