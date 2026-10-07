"""Small statistical helpers shared by the analyses."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .models import boxcox

BOXCOX_P = np.round(np.arange(-1.5, 2.51, 0.05), 2)


def glm(d, f, sexadj=True, offset=None):
    """Poisson GLM of n on f(t), with a sex intercept when both sexes are present."""
    X = pd.DataFrame({"c": 1.0}, index=d.index)
    if sexadj and d.sex.nunique() > 1:
        X["M"] = (d.sex == "M") * 1.0
    X["x"] = f(d.t)
    off = np.log(d.PY) if offset is None else offset
    return sm.GLM(d.n, X, family=sm.families.Poisson(), offset=off).fit()


def pow_vs_exp(A, lo, hi, sx, profile=True, offset_col=None):
    """Power law (log n linear in log age) vs exponential (linear in age) on classes lo <= class < hi.
    log10 LR > 0 favours the exponential."""
    d = A[(A.lo >= lo) & (A.lo < hi) & A.sex.isin(list(sx))]
    off = None if offset_col is None else np.log(d.PY * d[offset_col])
    mp, me = glm(d, np.log, offset=off), glm(d, lambda t: t, offset=off)
    out = dict(ages=f"{lo}-{hi - 1}", sex=sx, cases=int(d.n.sum()),
               slope_k_minus_1=mp.params.x, slope_lo=mp.conf_int().loc["x", 0], slope_hi=mp.conf_int().loc["x", 1],
               b=me.params.x, b_lo=me.conf_int().loc["x", 0], b_hi=me.conf_int().loc["x", 1],
               doubling_years=np.log(2) / me.params.x,
               log10_LR_exp_vs_power=(me.llf - mp.llf) / np.log(10))
    if profile:
        ll = np.array([glm(d, boxcox(p), offset=off).llf for p in BOXCOX_P])
        ok = BOXCOX_P[ll >= ll.max() - 1.92]
        out.update(boxcox_p=BOXCOX_P[ll.argmax()], boxcox_p_lo=ok.min(), boxcox_p_hi=ok.max())
    return out


def fmt_ci(est, lo, hi, nd=2):
    return f"{est:.{nd}f} ({lo:.{nd}f} to {hi:.{nd}f})"
