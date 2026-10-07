"""Comparisons between cohorts (run when two or more cohorts are enabled): characteristics side by
side, summary of the main estimates, common Box-Cox exponent, joint susceptible-fraction fits on
the years the cohorts share."""
import itertools
import logging

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2

from ..figures import BG, COHORT_COL, INK, SEX_LAB, subplots
from ..models import SFG, describe_sf, fit_nl, hazard, joint_fit, nll

log = logging.getLogger("alscurve")


def run(cohorts, results, R):
    names = [c.name for c in cohorts]
    T = None
    for c in cohorts:
        t = results[c.name].get("descriptive", "table1_characteristics")
        T = t if T is None else T.merge(t, on="characteristic", how="outer", sort=False)
    R.add("comparison", "table1_characteristics", T, "Characteristics of the patients by cohort")

    rows = []
    for c in cohorts:
        r = results[c.name]
        F = r.get("wholecurve", "models")
        fl = r.get("flexible", "alternative_specifications")
        pv = r.get("rising", "power_vs_exponential")
        lo, hi = c.an["rising_window"]
        for sx in "MF":
            g = F[(F.sex == sx) & (F.model == SFG)].iloc[0]
            w = F[(F.sex == sx) & (F.model == "SF-Weibull")].iloc[0]
            row = dict(cohort=c.name, years=f"{c.years[0]}-{c.years[1]}", sex=sx, pi_one_in=g.pi_one_in, b=g.shape_value,
                       median_age_susceptible=g.median_age_susceptible, dAIC_SFW_minus_SFG=w.AIC - g.AIC)
            if fl is not None:
                f = fl[fl.sex == sx].iloc[0]
                row.update(boxcox_p=f.boxcox_p, pi_one_in_spline=f.pi_one_in_spline, pi_one_in_PVF=f.pi_one_in_PVF)
            p = pv[(pv.sex == sx) & (pv.ages == f"{lo}-{hi}")]
            if len(p):
                row[f"log10_LR_exp_vs_power_{lo}_{hi}"] = p.iloc[0].log10_LR_exp_vs_power
            rows.append(row)
    R.add("comparison", "summary", pd.DataFrame(rows), "Main estimates by cohort")

    # common Box-Cox exponent
    prof = {(c.name, sx): results[c.name].obj["boxcox_profiles"][sx] for c in cohorts if "boxcox_profiles" in results[c.name].obj for sx in "MF"}
    if len(prof) > 2:
        rows = []
        tests = [(f"{n}: men vs women", [(n, "M"), (n, "F")]) for n in names] + [("all cohorts and sexes", list(prof))]
        for lab, keys in tests:
            keys = [k for k in keys if k in prof]
            Ssum = sum(prof[k] for k in keys).dropna()
            sep = sum(prof[k].min() for k in keys)
            lr = 2 * (Ssum.min() - sep)
            ok = Ssum.index[Ssum <= Ssum.min() + 1.92]
            rows.append(dict(comparison=lab, common_p=Ssum.idxmin(), ci_lo=ok.min(), ci_hi=ok.max(), LR=lr, df=len(keys) - 1,
                             p_heterogeneity=chi2.sf(lr, len(keys) - 1)))
        R.add("comparison", "boxcox_common_p", pd.DataFrame(rows), "Common Box-Cox exponent across cohorts and sexes")

    # joint fits on shared years
    rows, curves = [], {}
    for a, b in itertools.combinations(cohorts, 2):
        y0, y1 = max(a.years[0], b.years[0]), min(a.years[1], b.years[1])
        if y0 > y1:
            continue
        for c in (a, b):
            A = c.table(years=(y0, y1))
            rows.append(dict(pair=f"{a.name} vs {b.name}", years=f"{y0}-{y1}", cohort=c.name, sex="all", test="crude incidence per 100,000",
                             value=A.n.sum() / A.PY.sum() * 1e5))
            for sx in "MF":
                s = A[A.sex == sx]
                rows.append(dict(pair=f"{a.name} vs {b.name}", years=f"{y0}-{y1}", cohort=c.name, sex=sx, test="crude incidence per 100,000",
                                 value=s.n.sum() / s.PY.sum() * 1e5))
        for sx in "MF":
            da, db = a.ds(years=(y0, y1), sex=sx), b.ds(years=(y0, y1), sex=sx)
            fa = fit_nl(SFG, *da, starts=25)
            fb = fit_nl(SFG, *db, starts=25)
            curves[(a.name, b.name, sx)] = (da, db, fa.x, fb.x)
            sep = fa.fun + fb.fun
            for share, t, df in [([1], "common b", 1), ([1, 0], "common b and level (only pi differs)", 2)]:
                jr, pars = joint_fit(SFG, [da, db], share, [fa.x, fb.x], starts=30)
                lr = 2 * (jr.fun - sep)
                rows.append(dict(pair=f"{a.name} vs {b.name}", years=f"{y0}-{y1}", cohort="", sex=sx, test=t, LR=lr, p=chi2.sf(lr, df),
                                 pi_one_in_first=1 / expit(pars[0][2]), pi_one_in_second=1 / expit(pars[1][2]),
                                 ratio_pi_first_second=expit(pars[0][2]) / expit(pars[1][2]),
                                 shift_years_second_earlier=(pars[1][0] - pars[0][0]) / pars[0][1]))
        _figure(R, a, b, y0, y1, curves)
    if rows:
        R.add("comparison", "joint_fits_shared_years", pd.DataFrame(rows), "Cohorts compared on the years they share: crude incidence and joint SF-Gompertz fits")


def _figure(R, a, b, y0, y1, curves):
    fig, ax = subplots()
    tt = np.arange(15, 95, 0.5)
    for j, sx in enumerate("MF"):
        x = ax[0, j]
        x.set_yscale("log")
        da, db, fa, fb = curves[(a.name, b.name, sx)]
        for (lo, n, E), th, nm, col in [(da, fa, a.name, COHORT_COL[0]), (db, fb, b.name, COHORT_COL[1])]:
            k = n > 0
            x.plot(lo[k] + 2.5, n[k] / E[k] * 1e5, "o", color=col, mec=BG, ms=5, label=nm)
            x.plot(tt, hazard(SFG, th, tt) * 1e5, color=col, lw=2)
        x.set_ylim(0.01, 30)
        x.set_title(f"{SEX_LAB[sx]}, {y0}-{y1}", fontsize=10, loc="left")
        x.set_xlabel("Age at onset", color=INK, fontsize=9)
    ax[0, 0].set_ylabel("Incidence per 100,000 person-years", color=INK, fontsize=9)
    ax[0, 1].legend(frameon=False, fontsize=8, loc="lower center")
    R.savefig(fig, f"{a.name}_vs_{b.name}_{y0}_{y1}")
