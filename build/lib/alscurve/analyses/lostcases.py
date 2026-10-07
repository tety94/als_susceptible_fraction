"""Cases 'lost' after the peak of the incidence curve.

The susceptible-fraction (SF) model has a population hazard that peaks and then declines, whereas Gompertz
and Weibull hazards rise for ever. If cases were missed at old ages, the observed decline could be an
artefact and an ever-rising hazard would be the right description. This step estimates how many cases
would have to be missing:

1. SF-Gompertz is fitted to the whole curve and its peak age is found (by sex).
2. Gompertz and Weibull (two parameters) are fitted to the rising limb only, i.e. to the five-year classes
   that end before the peak, and extrapolated beyond it.
3. N = integral after the peak of (extrapolated hazard - SF hazard) x person-years, i.e. the sum over the
   classes after the peak of expected cases under the extrapolated curve minus under the SF curve.
   A Poisson bootstrap (refitting everything, peak included) gives an interval.
4. Threshold in AIC: a fraction f of the gap is added to the observed counts after the peak and the models are
   refitted on the whole curve. f* is the smallest f at which Gompertz (or Weibull) has a lower AIC than SF-Gompertz,
   and N_AIC = f* x N is the number of lost cases from which the ever-rising model is preferred.

Run for every cohort and, when two or more cohorts are run together, for the pooled cases and person-years.
"""
import logging
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..figures import BG, INK, SEX_COL, SEX_LAB, subplots
from ..models import SFG, START_SF, expected, fit_nl, hazard, nll

log = logging.getLogger("alscurve")
RISING = ["Gompertz", "Weibull"]
RISING_COL = {"Gompertz": "#d1495b", "Weibull": "#1baf7a"}
GRID = np.arange(20, 100.001, 0.05)


def _opts(an):
    o = dict(pre_peak_from=None, offsets=[-10, -5, 0], aic_steps=20)
    o.update(an.get("lostcases") or {})
    if o["pre_peak_from"] is None:
        o["pre_peak_from"] = an["rising_window"][0]
    return o


def peak_age(th):
    """Age at which the population hazard of SF-Gompertz is highest; None if it still rises at the end."""
    h = hazard(SFG, th, GRID)
    i = int(np.nanargmax(h))
    return None if i >= len(GRID) - 20 else float(GRID[i])


def _pre_mask(lo, peak, pre_from, offset):
    return (lo >= pre_from) & (lo + 5 <= peak + offset + 1e-9)


def _weights(lo, peak):
    """Share of each five-year class that lies after the peak."""
    return np.clip((lo + 5 - np.maximum(lo, peak)) / 5, 0, 1)


def _extrapolate(model, lo, n, E, peak, pre_from, offset, th_sf, starts, seed=0):
    """Fit `model` on the classes before the peak; return parameters or None if too few classes."""
    k = _pre_mask(lo, peak, pre_from, offset)
    if k.sum() < 3 or n[k].sum() < 10:
        return None
    return fit_nl(model, lo[k], n[k], E[k], starts=starts, seed=seed).x


def _lost_one(args):
    """One bootstrap replicate: refit SF, peak, rising models and the lost-case integral."""
    lo, n, E, th0, pre_from, seed, starts = args
    nb = np.random.default_rng(seed).poisson(n).astype(float)
    try:
        th = fit_nl(SFG, lo, nb, E, x0=th0, starts=starts, seed=seed).x
        peak = peak_age(th)
        if peak is None:
            return dict(peak=np.nan, **{m: np.nan for m in RISING})
        w = _weights(lo, peak)
        mu_sf = expected(SFG, th, lo, E)
        out = dict(peak=peak)
        for m in RISING:
            x = _extrapolate(m, lo, nb, E, peak, pre_from, 0, th, starts, seed)
            out[m] = np.nan if x is None else float((w * (expected(m, x, lo, E) - mu_sf)).sum())
        return out
    except Exception:
        return dict(peak=np.nan, **{m: np.nan for m in RISING})


def _aic_curve(lo, n, E, peak, th_sf, ext, steps, starts):
    """dAIC (model - SF-Gompertz) when a fraction f of the gap is added to the counts after the peak."""
    w = _weights(lo, peak)
    mu_sf = expected(SFG, th_sf, lo, E)
    rows = {m: [] for m in ext}
    fs = np.linspace(0, 1, steps + 1)
    for f in fs:
        fits = {}
        for m, x in ext.items():
            add = f * w * np.clip(expected(m, x, lo, E) - mu_sf, 0, None)
            nf = n + add
            r_sf = fit_nl(SFG, lo, nf, E, x0=th_sf, starts=starts)
            r_m = fit_nl(m, lo, nf, E, x0=x, starts=starts)
            rows[m].append(dict(f=f, added_cases=float(add.sum()), AIC_SF=2 * r_sf.fun + 6, AIC_model=2 * r_m.fun + 4))
    out = {}
    for m, r in rows.items():
        T = pd.DataFrame(r)
        T["dAIC_model_minus_SF"] = T.AIC_model - T.AIC_SF
        out[m] = T
    return out


def _threshold(T):
    """Smallest f with dAIC < 0 (linear interpolation between grid points)."""
    d, f = T.dAIC_model_minus_SF.values, T.f.values
    if d[0] <= 0:
        return 0.0
    for i in range(1, len(d)):
        if d[i] <= 0:
            return float(f[i - 1] + (f[i] - f[i - 1]) * d[i - 1] / (d[i - 1] - d[i]))
    return np.nan


def analyse(dsx, R, S, an, section, label):
    """dsx: {'M': (lo, n, E), 'F': ...}. Writes tables and figures to R."""
    o = _opts(an)
    st, nboot, workers = S["starts"], S.get("n_bootstrap_lostcases", 200), S["workers"]
    summ, byc, aic_rows, sens, FIG = [], [], [], [], {}
    for sx in "MF":
        lo, n, E = dsx[sx]
        if n.sum() < 50:
            log.info("  %s %s: fewer than 50 cases, skipped", label, sx)
            continue
        th = fit_nl(SFG, lo, n, E, x0=START_SF[SFG], starts=st).x
        peak = peak_age(th)
        if peak is None:
            log.info("  %s %s: SF-Gompertz has no peak before the end of the age range, nothing to estimate", label, sx)
            summ.append(dict(sex=sx, model="-", note="no peak: the SF hazard is still rising at the oldest ages"))
            continue
        w = _weights(lo, peak)
        mu_sf = expected(SFG, th, lo, E)
        post_obs = float((w * n).sum())
        ext = {}
        for m in RISING:
            x = _extrapolate(m, lo, n, E, peak, o["pre_peak_from"], 0, th, st)
            if x is not None:
                ext[m] = x
        if not ext:
            log.info("  %s %s: too few classes before the peak", label, sx)
            continue
        jobs = [(lo, n, E, th, o["pre_peak_from"], 1000 + b, max(4, st // 3)) for b in range(nboot)]
        if workers > 1 and nboot > 1:
            with ProcessPoolExecutor(workers) as ex:
                B = pd.DataFrame(list(ex.map(_lost_one, jobs, chunksize=4)))
        else:
            B = pd.DataFrame([_lost_one(j) for j in jobs])
        curves = _aic_curve(lo, n, E, peak, th, ext, o["aic_steps"], max(4, st // 3))
        for m, x in ext.items():
            mu_ext = expected(m, x, lo, E)
            N = float((w * (mu_ext - mu_sf)).sum())
            exp_ext = float((w * mu_ext).sum())
            f_star = _threshold(curves[m])
            b = B[m].dropna()
            k = _pre_mask(lo, peak, o["pre_peak_from"], 0)
            summ.append(dict(sex=sx, model=m, peak_age=peak, pre_peak_window=f"{int(lo[k].min())}-{int(lo[k].max()) + 4}",
                             cases_pre_peak_window=int(n[k].sum()), observed_post_peak=post_obs,
                             expected_post_peak_SF=float((w * mu_sf).sum()), expected_post_peak_extrapolated=exp_ext,
                             N_lost=N, N_lost_ci_lo=b.quantile(.025) if len(b) else np.nan,
                             N_lost_ci_hi=b.quantile(.975) if len(b) else np.nan, bootstrap_samples=len(b),
                             pct_of_post_peak_cases_lost=100 * N / exp_ext if exp_ext else np.nan,
                             implied_completeness_pct=100 * (1 - N / exp_ext) if exp_ext else np.nan,
                             f_AIC=f_star, N_AIC=f_star * N if np.isfinite(f_star) else np.nan,
                             note="" if np.isfinite(f_star) else "AIC threshold not reached with f <= 1"))
            for i, l in enumerate(lo):
                byc.append(dict(sex=sx, model=m, age_class=f"{int(l)}-{int(l) + 4}", person_years=E[i], observed=n[i],
                                expected_SF=mu_sf[i], expected_extrapolated=mu_ext[i], lost=mu_ext[i] - mu_sf[i],
                                share_after_peak=w[i], implied_completeness_pct=100 * mu_sf[i] / mu_ext[i] if mu_ext[i] else np.nan,
                                fitted_on_rising_limb=bool(_pre_mask(lo, peak, o["pre_peak_from"], 0)[i])))
            aic_rows.append(curves[m].assign(sex=sx, model=m))
            # sensitivity to the end of the rising-limb window
            for off in o["offsets"]:
                xs = _extrapolate(m, lo, n, E, peak, o["pre_peak_from"], off, th, st)
                if xs is None:
                    continue
                ks = _pre_mask(lo, peak, o["pre_peak_from"], off)
                Ns = float((w * (expected(m, xs, lo, E) - mu_sf)).sum())
                sens.append(dict(sex=sx, model=m, window_end_relative_to_peak=off,
                                 pre_peak_window=f"{int(lo[ks].min())}-{int(lo[ks].max()) + 4}", N_lost=Ns))
        FIG[sx] = dict(lo=lo, n=n, E=E, th=th, peak=peak, ext=ext, w=w)
        log.info("  %s %s: peak at %.1f; lost cases %s", label, sx, peak,
                 ", ".join(f"{r['model']} {r['N_lost']:.0f}" for r in summ if r["sex"] == sx and "N_lost" in r))
    if not FIG:
        return
    R.add(section, "summary", pd.DataFrame(summ),
          f"{label}: cases lost after the peak (integral of extrapolated Gompertz/Weibull minus SF-Gompertz), bootstrap interval and AIC threshold")
    R.add(section, "by_age_class", pd.DataFrame(byc), f"{label}: observed and expected cases by age class under SF and extrapolated models")
    R.add(section, "aic_threshold", pd.concat(aic_rows), f"{label}: AIC of Gompertz/Weibull and SF-Gompertz when a fraction f of the gap is added after the peak")
    if sens:
        R.add(section, "sensitivity_window", pd.DataFrame(sens), f"{label}: lost cases by end of the rising-limb window (relative to the peak)")
    _figures(R, section, label, FIG, pd.concat(aic_rows), pd.DataFrame(summ))


def _figures(R, section, label, FIG, AIC, SUMM):
    tt = np.arange(20, 95.01, 0.25)
    sexes = [s for s in "MF" if s in FIG]
    fig, ax = subplots(1, len(sexes), 5.8 * len(sexes), 4.6)
    for a, sx in zip(ax[0], sexes):
        F = FIG[sx]
        a.set_yscale("log")
        k = F["n"] > 0
        a.plot(F["lo"][k] + 2.5, F["n"][k] / F["E"][k] * 1e5, "o", ms=6, color="#333", mec=BG, mew=1.4, zorder=4, label="observed")
        hs = hazard(SFG, F["th"], tt) * 1e5
        a.plot(tt, hs, color=SEX_COL[sx], lw=2.4, label="SF-Gompertz")
        after = tt >= F["peak"]
        for m, x in F["ext"].items():
            he = hazard(m, x, tt) * 1e5
            a.plot(tt, he, "--", color=RISING_COL[m], lw=1.8, label=f"{m} (rising limb)")
            a.fill_between(tt[after], hs[after], he[after], color=RISING_COL[m], alpha=.15, lw=0)
        a.axvline(F["peak"], color=INK, lw=.8, ls=":")
        txt = "\n".join(f"{r.model}: N = {r.N_lost:,.0f} ({r.N_lost_ci_lo:,.0f} to {r.N_lost_ci_hi:,.0f})"
                        for _, r in SUMM[(SUMM.sex == sx) & SUMM.model.isin(RISING)].iterrows())
        a.text(.03, .97, txt, transform=a.transAxes, va="top", fontsize=8, color=INK)
        top = max([30.0] + [1.3 * hazard(m, x, np.array([tt[-1]]))[0] * 1e5 for m, x in F["ext"].items()])
        a.set_ylim(0.01, top)
        a.set_xlabel("Age at onset", color=INK, fontsize=9)
        a.set_title(f"{label}, {SEX_LAB[sx]}: peak at {F['peak']:.0f}", fontsize=10, loc="left")
    ax[0, 0].set_ylabel("Incidence per 100,000 person-years", color=INK, fontsize=9)
    ax[0, -1].legend(frameon=False, fontsize=7, loc="lower center")
    R.savefig(fig, f"{section}_curves")

    fig, ax = subplots(1, len(sexes), 5.2 * len(sexes), 4.0)
    for a, sx in zip(ax[0], sexes):
        for m in RISING:
            T = AIC[(AIC.sex == sx) & (AIC.model == m)]
            if len(T):
                a.plot(T.f * 100, T.dAIC_model_minus_SF, color=RISING_COL[m], lw=2, label=m)
        a.axhline(0, color=INK, lw=1)
        a.set_xlabel("Share of the gap added after the peak (%)", color=INK, fontsize=9)
        a.set_title(f"{label}, {SEX_LAB[sx]}", fontsize=10, loc="left")
    ax[0, 0].set_ylabel("AIC(model) - AIC(SF-Gompertz)", color=INK, fontsize=9)
    ax[0, -1].legend(frameon=False, fontsize=8)
    R.savefig(fig, f"{section}_aic_threshold")


def run(C, R, S):
    dsx = {sx: C.ds(sex=sx) for sx in "MF"}
    analyse(dsx, R, S, C.an, "lostcases", C.name)


def run_global(cohorts, results, R, S):
    """Pooled cases and person-years of all cohorts (age classes common to all), plus the sum of the cohort estimates."""
    dsx = {}
    for sx in "MF":
        parts = [pd.DataFrame({"n": d[1], "E": d[2]}, index=d[0]) for d in (c.ds(sex=sx) for c in cohorts)]
        idx = sorted(set.intersection(*[set(p.index) for p in parts]))
        tot = sum(p.reindex(idx).fillna(0) for p in parts)
        dsx[sx] = (np.array(idx, float), tot.n.values, tot.E.values)
    an = cohorts[0].an
    analyse(dsx, R, S, an, "lostcases_global", "All cohorts pooled (" + " + ".join(c.name for c in cohorts) + ")")
    rows = [results[c.name].get("lostcases", "summary").assign(cohort=c.name) for c in cohorts if results[c.name].get("lostcases", "summary") is not None]
    if rows:
        T = pd.concat(rows)
        T = T[T.model.isin(RISING)] if "model" in T else T
        tot = (T.groupby(["sex", "model"], as_index=False).agg(N_lost=("N_lost", "sum"), N_AIC=("N_AIC", "sum"),
                                                               observed_post_peak=("observed_post_peak", "sum"))
               .assign(cohort="sum of cohorts"))
        R.add("lostcases_global", "sum_of_cohorts", pd.concat([T[["cohort", "sex", "model", "peak_age", "N_lost", "N_lost_ci_lo", "N_lost_ci_hi",
                                                                   "N_AIC", "observed_post_peak"]], tot]),
              "Lost cases by cohort and their sum (cohorts treated as independent; use the pooled estimate for the interval)")
