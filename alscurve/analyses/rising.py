"""Rising limb: power law versus exponential on the young and middle age range, with sensitivity
analyses (windows, subsets, curvature, leave-one-class-out, Poisson bootstrap, placement of the
class limits, single years of age)."""
import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ..figures import BG, INK, SEX_COL, SEX_LAB, logx, subplots
from ..models import boxcox
from ..stats import glm, pow_vs_exp

log = logging.getLogger("alscurve")


def _pois(d, cols):
    X = pd.DataFrame({"c": 1.0, **cols}, index=d.index)
    if d.sex.nunique() > 1:
        X["M"] = (d.sex == "M") * 1.0
    return sm.GLM(d.n, X, family=sm.families.Poisson(), offset=np.log(d.PY)).fit()


def _window(C):
    lo, hi = C.an["rising_window"]
    return lo, hi + 1


def run(C, R, S):
    A = C.table()
    lo, hi = _window(C)
    D = C.cases

    # main comparison on several windows, by sex
    rows = [pow_vs_exp(A, a, b + 1, sx) for a, b in C.an["rising_windows"] for sx in ["MF", "M", "F"]]
    R.add("rising", "power_vs_exponential", pd.DataFrame(rows),
          "Power law versus exponential by age window and sex (positive log10 LR favours the exponential)")

    # subsets
    sens = {"main analysis": (D, "age", C.years)}
    if C.has["age_dx"]:
        sens["age at diagnosis"] = (D, "age_dx", C.years)
    if C.an["el_escorial_restricted"] and C.has["el_escorial"]:
        sens["El Escorial " + "/".join(C.an["el_escorial_restricted"])] = (D[D.el_escorial.isin(C.an["el_escorial_restricted"])], "age", C.years)
    if C.has["familial"] or C.has["gene"]:
        sens["without familial cases and carriers"] = (D[(D.familial != "yes") & ~C.carriers()], "age", C.years)
    for y in C.an["sensitivity_decades"] or []:
        sens[f"{y[0]}-{y[1]}"] = (D, "age", tuple(y))
    rows = []
    for k, (d, ac, yr) in sens.items():
        At = C.table(d, yr, ac)
        for sx in ["MF", "M", "F"]:
            rows.append(dict(analysis=k, **pow_vs_exp(At, lo, hi, sx, profile=False)))
    R.add("rising", "sensitivity_subsets", pd.DataFrame(rows), f"Power law versus exponential, {lo}-{hi - 1} years, by subset")

    # curvature: quadratic term in log age (log-log) and in age (semi-log)
    rows = []
    for u in C.an["curvature_upper_limits"]:
        d = A[(A.lo >= lo) & (A.lo < u + 1)]
        m = _pois(d, {"x": np.log(d.t), "x2": np.log(d.t) ** 2})
        me = _pois(d, {"t": d.t, "t2": d.t ** 2})
        rows.append(dict(window=f"{lo}-{u}", cases=int(d.n.sum()), coef_log_age_squared=m.params.x2,
                         ci_lo=m.conf_int().loc["x2", 0], ci_hi=m.conf_int().loc["x2", 1], p_log_age_squared=m.pvalues.x2,
                         coef_age_squared_semilog=me.params.t2, p_age_squared_semilog=me.pvalues.t2))
    R.add("rising", "curvature", pd.DataFrame(rows), "Curvature of the rising limb: quadratic terms (log-log and semi-log)")

    # leave one class out
    def summ(r, lab):
        return dict(excluded=lab, cases=r["cases"], slope_k_minus_1=r["slope_k_minus_1"],
                    log10_LR_exp_vs_power=r["log10_LR_exp_vs_power"], boxcox_p=r["boxcox_p"],
                    boxcox_p_lo=r["boxcox_p_lo"], boxcox_p_hi=r["boxcox_p_hi"])
    rows = [summ(pow_vs_exp(A, lo, hi, "MF"), "none")]
    for c in range(lo, hi, 5):
        rows.append(summ(pow_vs_exp(A[A.lo != c], lo, hi, "MF"), f"{c}-{c + 4}"))
    rows.append(summ(pow_vs_exp(A[~A.lo.isin([lo, lo + 5])], lo, hi, "MF"), f"{lo}-{lo + 9} (both)"))
    R.add("rising", "leave_one_class_out", pd.DataFrame(rows), f"Leave-one-class-out, {lo}-{hi - 1} years, both sexes")
    d0 = A[(A.lo >= lo) & (A.lo < hi)]
    R.add("rising", "cases_by_class", d0.pivot(index="lo", columns="sex", values="n").reset_index(), "Cases per class in the rising-limb window")

    # parametric Poisson bootstrap
    B = _poisson_boot(d0, S["n_bootstrap_poisson"], S["seed"])
    R.add("rising", "poisson_bootstrap", _boot_summary(B), f"Parametric Poisson bootstrap ({S['n_bootstrap_poisson']} samples), {lo}-{hi - 1} years")

    # placement of class limits and single years (needs the single-year population)
    if C.has["single_year_population"]:
        _phases(C, R, S)
        A1 = C.single_year_table()
        d = A1[(A1.age >= lo) & (A1.age < hi)].copy()
        d["t"] = d.age + 0.5
        rows = []
        for sx in ["MF", "M", "F"]:
            s = d[d.sex.isin(list(sx))]
            mp, me = glm(s, np.log), glm(s, lambda t: t)
            rows.append(dict(sex=sx, cases=int(s.n.sum()), slope_k_minus_1=mp.params.x, b=me.params.x,
                             log10_LR_exp_vs_power=(me.llf - mp.llf) / np.log(10)))
        R.add("rising", "single_years", pd.DataFrame(rows), f"Power law versus exponential on single years of age, {lo}-{hi - 1}")
    _figure(C, R, A, lo, hi)


def _poisson_boot(d0, nboot, seed):
    rng = np.random.default_rng(seed)
    ps = np.round(np.arange(-1.5, 2.51, 0.1), 2)
    bs = []
    for _ in range(nboot):
        d = d0.copy()
        d["n"] = rng.poisson(d0.n.values)
        mp, me = _pois(d, {"x": np.log(d.t)}), _pois(d, {"x": d.t})
        ll = [_pois(d, {"x": boxcox(p)(d.t)}).llf for p in ps]
        bs.append(dict(slope_k_minus_1=mp.params.x, log10_LR=(me.llf - mp.llf) / np.log(10), boxcox_p=ps[int(np.argmax(ll))]))
    return pd.DataFrame(bs)


def _boot_summary(B):
    T = pd.DataFrame({"statistic": B.columns, "ci95_lo": B.quantile(.025).values, "median": B.median().values,
                      "ci95_hi": B.quantile(.975).values})
    T.loc[len(T)] = ["share of samples favouring the exponential", np.nan, (B.log10_LR > 0).mean(), np.nan]
    return T


def _phases(C, R, S):
    """Five-year classes starting at lo, lo+1, ..., lo+4 with exact person-years by single year of age."""
    lo0, hi0 = _window(C)
    A1 = C.single_year_table()
    ps = np.round(np.arange(-1.5, 2.51, 0.05), 2)

    def classes(s, lo_min, hi_max, tmode):
        d = A1[(A1.age >= lo_min) & (A1.age < hi_max)].copy()
        d["lo"] = (d.age - s) // 5 * 5 + s
        d = d[(d.lo >= lo_min) & (d.lo + 5 <= hi_max)]
        d["am"] = (d.age + 0.5) * d.PY
        g = d.groupby(["sex", "lo"]).agg(n=("n", "sum"), PY=("PY", "sum"), am=("am", "sum")).reset_index()
        g["t"] = g.lo + 2.5 if tmode == "midpoint" else g.am / g.PY
        return g

    def compare(d):
        mp, me = _pois(d, {"x": np.log(d.t)}), _pois(d, {"x": d.t})
        ll = np.array([_pois(d, {"x": boxcox(p)(d.t)}).llf for p in ps])
        ok = ps[ll >= ll.max() - 1.92]
        return dict(cases=int(d.n.sum()), classes=d.lo.nunique(), slope_k_minus_1=mp.params.x,
                    slope_lo=mp.conf_int().loc["x", 0], slope_hi=mp.conf_int().loc["x", 1], b=me.params.x,
                    log10_LR_exp_vs_power=(me.llf - mp.llf) / np.log(10), boxcox_p=ps[ll.argmax()], boxcox_p_lo=ok.min(), boxcox_p_hi=ok.max())

    rows = []
    for win in ["A", "B"]:
        for tmode in ["midpoint", "person-year weighted mean age"]:
            for s in range(5):
                lo_min, hi_max = (lo0 + s, hi0 + s) if win == "A" else (lo0 + s, hi0)
                g = classes(s, lo_min, hi_max, tmode)
                for sx in ["MF", "M", "F"]:
                    rows.append(dict(window=win, class_age=tmode, first_class=f"{lo0 + s}-{lo0 + s + 4}",
                                     range=f"{g.lo.min()}-{g.lo.max() + 4}", sex=sx, **compare(g[g.sex.isin(list(sx))])))
    R.add("rising", "class_limit_phases", pd.DataFrame(rows),
          "Power law versus exponential by phase of the class limits. Window A: same number of classes shifted; window B: classes within the main window")
    rows = []
    for s in range(5):
        g = classes(s, lo0 + s, hi0 + s, "midpoint")
        rng = np.random.default_rng(S["seed"] + s)
        pb = np.round(np.arange(-1.5, 2.51, 0.1), 2)
        bs = []
        for _ in range(S["n_bootstrap_poisson"]):
            d = g.copy()
            d["n"] = rng.poisson(g.n.values)
            mp, me = _pois(d, {"x": np.log(d.t)}), _pois(d, {"x": d.t})
            ll = [_pois(d, {"x": boxcox(p)(d.t)}).llf for p in pb]
            bs.append(dict(slope_k_minus_1=mp.params.x, log10_LR=(me.llf - mp.llf) / np.log(10), boxcox_p=pb[int(np.argmax(ll))]))
        T = _boot_summary(pd.DataFrame(bs))
        T.insert(0, "first_class", f"{lo0 + s}-{lo0 + s + 4}")
        rows.append(T)
    R.add("rising", "class_limit_phases_bootstrap", pd.concat(rows), "Poisson bootstrap by phase of the class limits (window A, midpoint)")


def _figure(C, R, A, lo, hi):
    fig, ax = subplots()
    tt = np.linspace(lo, hi + 2, 100)
    for a in ax[0]:
        a.axvspan(lo, hi, color="#f0efec", zorder=0)
        a.set_yscale("log")
    for sx in "MF":
        d = A[(A.sex == sx) & (A.lo >= lo) & (A.lo < 90) & (A.n > 0)]
        f = d[d.lo < hi]
        for a in ax[0]:
            a.plot(d.t, d.n / d.PY * 1e5, "o", ms=6, color=SEX_COL[sx], mec=BG, mew=1.5, zorder=3, label=SEX_LAB[sx])
        for g, ls in [(np.log, "-"), (lambda t: t, "--")]:
            m = sm.GLM(f.n, sm.add_constant(g(f.t)), family=sm.families.Poisson(), offset=np.log(f.PY)).fit()
            for a in ax[0]:
                a.plot(tt, np.exp(m.params.iloc[0] + m.params.iloc[1] * g(tt)) * 1e5, ls, lw=2, color=SEX_COL[sx])
    logx(ax[0, 0])
    ax[0, 0].set_title("Log-log scale (power law = straight line)", fontsize=10, loc="left")
    ax[0, 1].set_title("Semi-log scale (exponential = straight line)", fontsize=10, loc="left")
    ax[0, 0].set_ylabel("Incidence per 100,000 person-years", color=INK, fontsize=9)
    for a in ax[0]:
        a.set_xlabel("Age at onset", color=INK, fontsize=9)
    ax[0, 1].legend(frameon=False, fontsize=8, loc="lower right", title=f"lines: power (—) and exponential (--), {lo}-{hi - 1}", title_fontsize=7)
    R.savefig(fig, "rising_limb_power_vs_exponential")
