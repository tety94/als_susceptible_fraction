"""Flexible hazards within the susceptible fraction: Box-Cox family (profile of p), monotone
I-spline, compound Poisson (PVF) frailty with a point mass at zero, and the local acceleration
d log h / d age with a parametric bootstrap band."""
import logging
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from ..figures import INK, SEX_COL, SEX_LAB, subplots
from ..models import DT, SFG, SFW, TG, ISpline, fit_boxcox, h_boxcox, multistart, nll_pvf

log = logging.getLogger("alscurve")


def boxcox_profile(ds, g, w, grid):
    """Profile likelihood of p, continued from p = 1 (Gompertz start) downwards and from p = 0 (Weibull start) upwards."""
    PS = np.round(np.arange(grid[0], grid[1] + 1e-9, grid[2]), 3)
    ll, xs = {}, {}
    for direction, start, x0 in [(-1, 1.0, g), (1, 0.0, w)]:
        x = np.array(x0, float)
        order = sorted([q for q in PS if (q <= start if direction < 0 else q >= start)], reverse=direction < 0)
        for q in order:
            r = fit_boxcox(q, x, ds)
            x = r.x
            if q not in ll or r.fun < ll[q]:
                ll[q], xs[q] = r.fun, r.x
    return pd.Series(ll).sort_index(), xs


def fit_pvf(ds, g):
    a, b, lp = g
    best = None
    for nu0 in [-50, -10, -3, -1, -0.3]:
        pi0 = expit(lp)
        th0 = -nu0 * (-np.log(1 - pi0))
        r = multistart(nll_pvf, [a + np.log(1 / pi0), b, np.log(th0), nu0], ds, [0.5, 0.01, 0.5, abs(nu0) * 0.3], starts=6)
        if best is None or r.fun < best.fun:
            best = r
    return best


def _boot_one(args):
    knots, x0, lo, n, E, seed = args
    sp = ISpline(knots)
    nb = np.random.default_rng(seed).poisson(n).astype(float)
    r = minimize(sp.nll, x0, args=(lo, nb, E), method="Powell", options=dict(maxiter=20000, xtol=1e-6, ftol=1e-10))
    h, pi = sp.h(r.x)
    return np.gradient(np.log(h), DT), 1 / pi


def run(C, R, S):
    fits = R.obj["fits"]
    sp = ISpline(C.an["spline_knots"])
    rows, prof, curves = [], {}, {}
    for sx in "MF":
        ds = R.obj["ds_sex"][sx]
        g, w = fits[(sx, SFG)], fits[(sx, SFW)]
        nll_g = _nll_sf(SFG, g, ds)
        nll_w = _nll_sf(SFW, w, ds)
        L, xs = boxcox_profile(ds, g, w, C.an["boxcox_grid"])
        prof[sx] = L
        pbest = L.idxmin()
        ok = L.index[L <= L.min() + 1.92]
        s = multistart(sp.nll, sp.start_from_gompertz(g), ds, np.r_[0.5, [0.7] * sp.nb, 0.5])
        hs, pis = sp.h(s.x)
        pv = fit_pvf(ds, g)
        nu, th_ = pv.x[3], np.exp(pv.x[2])
        p0 = np.exp(th_ / nu) if nu < 0 else 0.0
        aic_g = 2 * nll_g + 6
        rows.append(dict(sex=sx, cases=int(ds[1].sum()),
                         pi_one_in_SF_Gompertz=1 / expit(g[2]), pi_one_in_SF_Weibull=1 / expit(w[2]),
                         pi_one_in_BoxCox=1 / expit(xs[pbest][2]), pi_one_in_spline=1 / pis,
                         pi_one_in_PVF=(1 / (1 - p0)) if p0 > 0 else np.inf,
                         boxcox_p=pbest, boxcox_p_lo=ok.min(), boxcox_p_hi=ok.max(),
                         dAIC_SFW=2 * nll_w + 6 - aic_g, dAIC_BoxCox=2 * (L.min() - L[1.0]) + 2,
                         dAIC_spline=2 * s.fun + 2 * (sp.nb + 2) - aic_g, dAIC_PVF=2 * pv.fun + 8 - aic_g,
                         PVF_nu=nu, PVF_cv_among_susceptible=1 / np.sqrt(-nu) if nu < 0 else np.nan))
        curves[sx] = dict(spline=s.x, boxcox=(pbest, xs[pbest]), pvf=pv.x)
        log.info("  flexible hazards, %s: Box-Cox p %.2f, pi 1 in %.0f", sx, pbest, 1 / expit(xs[pbest][2]))
    R.add("flexible", "alternative_specifications", pd.DataFrame(rows),
          "Susceptible fraction under alternative specifications of the hazard; dAIC relative to SF-Gompertz (Box-Cox counts p as a parameter)")
    P = pd.DataFrame({sx: L - L.min() for sx, L in prof.items()})
    P.index.name = "p"
    R.add("flexible", "boxcox_profile", P.reset_index(), "Box-Cox profile: increase in negative log-likelihood from the minimum")
    # common p for men and women
    Ssum = prof["M"] + prof["F"]
    lr = 2 * (Ssum.min() - prof["M"].min() - prof["F"].min())
    ok = Ssum.index[Ssum <= Ssum.min() + 1.92]
    from scipy.stats import chi2
    R.add("flexible", "boxcox_common_p", pd.DataFrame([dict(comparison="men vs women", common_p=Ssum.idxmin(), ci_lo=ok.min(), ci_hi=ok.max(),
                                                            LR=lr, df=1, p_heterogeneity=chi2.sf(lr, 1))]), "Common Box-Cox exponent for men and women")
    R.obj["boxcox_profiles"] = prof
    R.obj["flex_curves"] = curves
    _dlogh(C, R, S, sp, curves)


def _nll_sf(model, th, ds):
    from ..models import nll
    return nll(th, model, *ds)


def _dlogh(C, R, S, sp, curves):
    nboot = S["n_bootstrap_hazard"]
    fits = R.obj["fits"]
    out = {}
    workers = S["workers"]
    for sx in "MF":
        lo, n, E = R.obj["ds_sex"][sx]
        jobs = [(sp.knots, curves[sx]["spline"], lo, n, E, s) for s in range(nboot)]
        if workers > 1:
            with ProcessPoolExecutor(workers) as ex:
                res = list(ex.map(_boot_one, jobs, chunksize=4))
        else:
            res = [_boot_one(j) for j in jobs]
        Dl = np.array([r[0] for r in res])
        pis = np.array([r[1] for r in res])
        hS, piS = sp.h(curves[sx]["spline"])
        p, xb = curves[sx]["boxcox"]
        hb, _ = h_boxcox(xb, p)
        out[sx] = dict(spline=np.gradient(np.log(hS), DT), lo=np.percentile(Dl, 2.5, 0), hi=np.percentile(Dl, 97.5, 0),
                       boxcox=np.gradient(np.log(hb), DT), b=fits[(sx, SFG)][1], m=fits[(sx, SFW)][1], pi_ci=np.percentile(pis, [2.5, 97.5]))
    ages = np.arange(25, 91, 5)
    idx = ((ages - DT / 2) / DT).astype(int)
    rows = []
    for sx in "MF":
        o = out[sx]
        for a, i in zip(ages, idx):
            rows.append(dict(sex=sx, age=a, dlogh_spline=o["spline"][i], ci95_lo=o["lo"][i], ci95_hi=o["hi"][i],
                             dlogh_boxcox=o["boxcox"][i], b_gompertz=o["b"], weibull_k_minus_1_over_age=o["m"] / a))
        rows.append(dict(sex=sx, age=np.nan, dlogh_spline=np.nan, ci95_lo=o["pi_ci"][0], ci95_hi=o["pi_ci"][1],
                         dlogh_boxcox=np.nan, b_gompertz=np.nan, weibull_k_minus_1_over_age=np.nan))
    T = pd.DataFrame(rows)
    T["note"] = np.where(T.age.isna(), "bootstrap 95% interval of pi (1 in)", "")
    R.add("flexible", "local_acceleration", T, f"Local acceleration d log h / d age within the susceptible fraction; spline band from {nboot} parametric bootstrap samples")
    fig, ax = subplots()
    k = (TG >= 25) & (TG <= 85)
    for j, sx in enumerate("MF"):
        a = ax[0, j]
        o = out[sx]
        a.fill_between(TG[k], o["lo"][k], o["hi"][k], color=SEX_COL[sx], alpha=.18, lw=0)
        a.plot(TG[k], o["spline"][k], color=SEX_COL[sx], lw=2.2, label="monotone spline")
        a.axhline(o["b"], color=INK, lw=1.4, label="Gompertz (b)")
        a.plot(TG[k], o["m"] / TG[k], "--", color=INK, lw=1.4, label="Weibull ((k-1)/age)")
        a.plot(TG[k], o["boxcox"][k], ":", color=INK, lw=1.6, label=f"Box-Cox (p = {curves[sx]['boxcox'][0]:.2f})")
        for kn in sp.knots:
            a.axvline(kn, color="#bbb", lw=.8)
        a.set_ylim(0, 0.35)
        a.set_xlabel("Age", color=INK, fontsize=9)
        a.set_title(SEX_LAB[sx], fontsize=10, loc="left")
    ax[0, 0].set_ylabel("d log h / d age (per year)", color=INK, fontsize=9)
    ax[0, 1].legend(frameon=False, fontsize=7)
    R.savefig(fig, "local_acceleration")
