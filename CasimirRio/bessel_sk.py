import numpy as np
import cython_bessel as _cb

def lnknu(x, lmax):
    if not isinstance(lmax, (int, np.integer)):
        raise TypeError('lmax must be an integer')
    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    return _cb.lnknu(x_arr, int(lmax))

def lniknu(x, lmax):
    if not isinstance(lmax, (int, np.integer)):
        raise TypeError('lmax must be an integer')
    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    return _cb.lniknu(x_arr, int(lmax))

def fnu(x, nu):
    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    return _cb.fnu(x_arr, float(nu))

def mie_bessels(kr, lmin, lmax):
    if lmin > lmax:
        raise ValueError(f"lmin should be less or equal lmax, found: lmin={lmin}, lmax={lmax}")
    lninu, lnknu_arr = lniknu(kr, lmax)
    return lninu[:, lmin:], lnknu_arr[:, lmin:]

def trans_bessels(kr, lmax, ext_flag):
    if ext_flag:
        return lnknu(kr, lmax)
    return lniknu(kr, lmax)[0]

def i_fraction(x, nu):
    nu_arr = np.asarray(nu, dtype=np.float64)
    return np.array([fnu(x, float(val)) for val in nu_arr])
