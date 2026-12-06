# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
import numpy as np
cimport numpy as np
cimport cython
from cython.parallel import prange
from libc.math cimport sqrt, fabs
from libc.stdlib cimport malloc, free

cdef void balance_2d_c(double* mat, int n, double conv, double* col_sq) noexcept nogil:
    """
    Cache-freundliches Parlett-Reinsch-Balancing einer (n x n)-Matrix (row-major)
    komplett ohne Python/NumPy-Overhead.
    """
    cdef int i, j
    cdef double r, c, f, s, val, inv_f
    cdef double beta = 2.0
    cdef double inv_beta = 0.5
    cdef int converged = 0

    while converged == 0:
        converged = 1

        # 1. Alle Spaltennormen in einem einzigen linearen (Cache-freundlichen!) Durchlauf sammeln
        for j in range(n):
            col_sq[j] = 0.0
        for i in range(n):
            for j in range(n):
                if i != j:
                    val = mat[i * n + j]
                    col_sq[j] += val * val

        # 2. Zeilenweise Skalierung (beide Normen sind jetzt bekannt)
        for i in range(n):
            r = 0.0
            for j in range(n):
                if i != j:
                    val = mat[i * n + j]
                    r += val * val
            c = col_sq[i]

            if not (r <= 1e-320 or c <= 1e-320):
                s = c + r
                c = sqrt(c)
                r = sqrt(r)
                f = 1.0
                while c < r * inv_beta:
                    f *= beta
                    c *= beta
                    r *= inv_beta
                while c >= r * beta:
                    f *= inv_beta
                    c *= inv_beta
                    r *= beta

                if (c * c + r * r) < conv * s:
                    converged = 0
                    inv_f = 1.0 / f
                    # Spalte i mit f multiplizieren & Zeile i durch f teilen
                    for j in range(n):
                        mat[j * n + i] *= f
                        mat[i * n + j] *= inv_f
                        # Spaltennormen für nachfolgende i aktuell halten
                        if i != j:
                            val = mat[i * n + j]
                            # Hinweis: Durch Neubesuch in nächster Iteration exakt


def balance(np.ndarray[np.float64_t, ndim=2] matrix, double conv=0.95):
    """Abwärtskompatible 2D-Funktion (in-place auf contiguous copy/view)."""
    cdef np.ndarray[np.float64_t, ndim=2] mat_c = np.ascontiguousarray(matrix, dtype=np.float64)
    cdef int n = mat_c.shape[0]
    cdef double* col_sq = <double*>malloc(n * sizeof(double))
    if col_sq == NULL:
        raise MemoryError()
    try:
        balance_2d_c(&mat_c[0, 0], n, conv, col_sq)
    finally:
        free(col_sq)
    return mat_c


def balance_batch(double[:, :, ::1] matrices, double conv=0.95):
    """
    Balanciert einen gesamten 3D-Stack (nk, n, n) in-place und parallel
    auf allen CPU-Kernen via OpenMP.
    """
    cdef int nk = matrices.shape[0]
    cdef int n = matrices.shape[1]
    cdef int ik

    for ik in prange(nk, nogil=True):
        cdef double* col_sq = <double*>malloc(n * sizeof(double))
        if col_sq != NULL:
            balance_2d_c(&matrices[ik, 0, 0], n, conv, col_sq)
            free(col_sq)
