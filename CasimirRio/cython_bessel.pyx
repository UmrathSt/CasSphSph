# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
import numpy as np
cimport numpy as np
cimport cython
from cython.parallel import prange
from libc.math cimport exp, log, log1p, expm1, fabs

cdef double LN_PI_HALF = 0.45158270528945486472619522989488214  # log(pi / 2)

cdef inline double calc_fnu_lentz(double x, double nu) noexcept nogil:
    """
    Berechnet das Verhältnis I_{nu}(x) / I_{nu+1}(x) mittels modifiziertem
    Lentz-Algorithmus bis zur Maschinengenauigkeit (~1e-16).
    """
    cdef double tiny = 1e-300
    cdef double eps = 1e-16
    cdef double inv_x = 2.0 / x
    cdef double b0 = (nu + 1.0) * inv_x
    cdef double f = b0 if b0 != 0.0 else tiny
    cdef double C = f
    cdef double D = 0.0
    cdef double bn, delta
    cdef int n

    for n in range(2, 10000):
        bn = (nu + <double>n) * inv_x
        D = bn + D
        if fabs(D) < tiny:
            D = tiny
        C = bn + 1.0 / C
        if fabs(C) < tiny:
            C = tiny
        D = 1.0 / D
        delta = C * D
        f *= delta
        if fabs(delta - 1.0) < eps:
            break
    return f


cdef void lnknu_row_c(double x, int lmax, double* out) noexcept nogil:
    """Berechnet ln(k_l(x)) für l = 0 .. lmax für ein einzelnes x."""
    cdef double ln_x = log(x)
    cdef double inv_x = 1.0 / x
    cdef int l
    cdef double prev2, prev1, curr

    prev2 = LN_PI_HALF - ln_x - x
    out[0] = prev2
    if lmax == 0:
        return

    prev1 = LN_PI_HALF - 2.0 * ln_x - x + log1p(x)
    out[1] = prev1
    if lmax == 1:
        return

    for l in range(2, lmax + 1):
        curr = prev1 + log(exp(prev2 - prev1) + <double>(2 * l - 1) * inv_x)
        out[l] = curr
        prev2 = prev1
        prev1 = curr


cdef void lniknu_row_c(double x, int lmax, double* lni_out, double* lnk_out) noexcept nogil:
    """
    Berechnet ln(i_l(x)) und ln(k_l(x)) für l = 0 .. lmax für ein einzelnes x.
    Nutzt Taylor-Entwicklung für x < 1e-3 und Lentz-Kettenbruch + Rückwärtsrekursion.
    """
    cdef double x2 = x * x
    cdef double inv_x = 1.0 / x
    cdef double f, curr_lni
    cdef int l

    # 1. ln(k_l(x)) berechnen
    lnknu_row_c(x, lmax, lnk_out)

    # 2. Startwerte ln(i_0) und ln(i_1)
    if x < 1e-3:
        lni_out[0] = x2 / 6.0 - (x2 * x2) / 180.0 + (x2 * x2 * x2) / 2835.0
        if lmax >= 1:
            lni_out[1] = -log(3.0) + log(x) + 0.1 * x2 - (x2 * x2) / 700.0
    else:
        lni_out[0] = -log(2.0 * x) + log(-expm1(-2.0 * x)) + x
        if lmax >= 1:
            lni_out[1] = -log(2.0 * x2) + x + log(exp(-2.0 * x) * (x + 1.0) + x - 1.0)

    if lmax <= 1:
        return

    # 3. Einziger Kettenbruch-Aufruf bei l = lmax: f = i_{lmax}(x) / i_{lmax+1}(x)
    f = calc_fnu_lentz(x, <double>lmax + 0.5)

    # Rückwärtsrekursion der Verhältnisse f_l = i_l / i_{l+1} für l = lmax-1 .. 1
    # Wir speichern ln(f_l) vorübergehend in lni_out[l + 1]
    for l in range(lmax - 1, 0, -1):
        f = <double>(2 * l + 1) * inv_x + 1.0 / f
        lni_out[l + 1] = log(f)

    # Vorwärts-Aufsummieren: ln(i_l) = ln(i_{l-1}) - ln(f_{l-1})
    curr_lni = lni_out[1]
    for l in range(2, lmax + 1):
        curr_lni -= lni_out[l]
        lni_out[l] = curr_lni


def lnknu(double[::1] x, int lmax):
    cdef int nx = x.shape[0]
    cdef np.ndarray[np.float64_t, ndim=2] lnk = np.empty((nx, lmax + 1), dtype=np.float64)
    cdef double[:, ::1] lnk_v = lnk
    cdef int i

    for i in prange(nx, nogil=True):
        lnknu_row_c(x[i], lmax, &lnk_v[i, 0])
    return lnk


def lniknu(double[::1] x, int lmax):
    cdef int nx = x.shape[0]
    cdef np.ndarray[np.float64_t, ndim=2] lni = np.empty((nx, lmax + 1), dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=2] lnk = np.empty((nx, lmax + 1), dtype=np.float64)
    cdef double[:, ::1] lni_v = lni
    cdef double[:, ::1] lnk_v = lnk
    cdef int i

    for i in prange(nx, nogil=True):
        lniknu_row_c(x[i], lmax, &lni_v[i, 0], &lnk_v[i, 0])
    return lni, lnk


def fnu(double[::1] x, double nu):
    cdef int nx = x.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] res = np.empty(nx, dtype=np.float64)
    cdef double[::1] res_v = res
    cdef int i

    for i in prange(nx, nogil=True):
        res_v[i] = calc_fnu_lentz(x[i], nu)
    return res
