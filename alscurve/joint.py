"""Joint distribution of the susceptible fraction pi and of the hazard parameters, for every cohort and sex.

    python -m alscurve.joint --output output_newcohorts
    python -m alscurve.joint --output output_newcohorts --workers 4 --boot 400 --grid 31
    python -m alscurve.joint --output output_newcohorts --quick

Like the overview, it needs no case data: cases and person-years by sex and five-year class are read from
<cohort>/tables/descriptive__incidence_by_age_sex.csv and the models are refitted from them.

Models (each fitted to each cohort x sex):
    SF-Gompertz    theta = (log a, b, logit pi)         h = a exp(b t)
    SF-Weibull     theta = (log c, m, logit pi)         h = c t^m, shape k = m + 1
    Box-Cox        theta = (alpha, beta, logit pi)      log h = alpha + beta (t^p - 1)/p, at the cohort's own p
                                                        and at the pooled p ("common")

Two pairs are studied for every model: (pi, shape) = (pi, b | k | beta) and (pi, level) = (pi, log a | log c | alpha).

Three views of the joint distribution, so that they can be compared:
    1. Wald: numerical Hessian of the Poisson negative log-likelihood -> covariance and correlation of theta.
    2. Two-dimensional profile likelihood: on a grid of (logit pi, parameter) the remaining parameter is
       re-optimised; contours at Delta nll = chi2(2)/2 (50%, 90%, 95%). This is the honest joint region:
       it is not an ellipse when the likelihood is skewed (typical for pi).
    3. Parametric Poisson bootstrap: n* ~ Poisson(mu_hat), refit, store (pi*, parameter*).

Outputs (output/joint/):
    tables/joint__summary.csv           one row per cohort x sex x model x pair
    tables/joint__wald_covariance.csv   covariance and correlation of the three parameters
    tables/joint__bootstrap_pairs.csv   the bootstrap draws
    figures/joint_<model>_<pair>.png/.svg           cohorts x sex grid: profile contours, bootstrap cloud, Wald ellipse
    figures/joint_overlay_<model>_<pair>.png/.svg   95% regions of all cohorts together, men and women
"""
import argparse
import json
import logging
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2

from .figures import BG, INK, SEX_COL, SEX_LAB, plt, style
from .models import SFG, SFW, expected, expected_grid, fit_boxcox, fit_nl, h_boxcox, nll, nll_boxcox, pop_from_h
from .overview import MARKERS, PALETTE, Store

log = logging.getLogger("alscurve")

LEVELS = {"50%": chi2.ppf(0.50, 2) / 2, "90%": chi2.ppf(0.90, 2) / 2, "95%": chi2.ppf(0.95, 2) / 2}
LP_BOUNDS = (-25.0, 9.0)           # logit(pi) range explored; the upper end is pi ~ 1 (no susceptible fraction)
LP_UNBOUNDED = 12.0                # a bootstrap fit with logit pi above this is "pi not identified"
PAIRS = {"pi_shape": 1, "pi_level": 0}
MODEL_KEYS = ["SF-Gompertz", "SF-Weibull", "BoxCox_own", "BoxCox_common"]


# ----------------------------------------------------------------------------- one model on one data set
class Spec:
    """Negative log-likelihood, expected counts and refit function of one model on one data set."""

    def __init__(self, key, ds, x, p=None):
        self.key, self.ds, self.x, self.p = key, ds, np.array(x, float), p
        lo, n, E = ds
        if key in (SFG, SFW):
            self.f = lambda th: nll(th, key, lo, n, E)
            self.mu = lambda th: expected(key, th, lo, E)
            self.refit = lambda nb, x0: fit_nl(key, lo, nb, E, x0=x0, starts=1).x
            self.labels = ("log a", "b", "logit pi") if key == SFG else ("log c", "m", "logit pi")
            self.shape_name, self.shape_off = ("b", 0.0) if key == SFG else ("k = m + 1", 1.0)
            self.level_name = "log a" if key == SFG else "log c"
        else:
            self.f = lambda th: nll_boxcox(th, p, lo, n, E)
            self.mu = self._mu_bc
            self.refit = lambda nb, x0: fit_boxcox(p, x0, (lo, nb, E), starts=1).x
            self.labels = ("alpha", "beta", "logit pi")
            self.shape_name, self.shape_off = (f"beta (p = {p:g})", 0.0)
            self.level_name = "alpha"

    def _mu_bc(self, th):
        lo, n, E = self.ds
        h, pi = h_boxcox(th, self.p)
        return expected_grid(pop_from_h(h, pi), lo, E)

    def xval(self, th, idx):
        """Value plotted on the horizontal axis for parameter idx (shape is shifted for Weibull: k = m + 1)."""
        return th[..., idx] + (self.shape_off if idx == 1 else 0.0)


def _fit_start(key, ds, stored, p, starts=6):
    """MLE from the parameters stored by the package (SF models) or by continuation from p = 1 (Box-Cox)."""
    if key in (SFG, SFW):
        return fit_nl(key, *ds, x0=stored[key], starts=starts).x
    g = stored[SFG]
    x = np.array([g[0] + g[1], g[1], g[2]], float)      # Box-Cox at p = 1: alpha = log a + b, beta = b
    q = 1.0
    n_steps = max(1, int(np.ceil(abs(p - 1.0) / 0.1)))
    for q in np.linspace(1.0, p, n_steps + 1)[1:] if p != 1.0 else [1.0]:
        x = fit_boxcox(round(float(q), 4), x, ds, starts=3).x
    return fit_boxcox(p, x, ds, starts=starts).x


# ----------------------------------------------------------------------------- Wald, profile, bootstrap
def num_hessian(f, x, rel=1e-3):
    x = np.array(x, float)
    k = len(x)
    h = rel * np.maximum(np.abs(x), 0.1)
    H = np.empty((k, k))
    f0 = f(x)
    for i in range(k):
        for j in range(i, k):
            if i == j:
                e = np.zeros(k)
                e[i] = h[i]
                H[i, i] = (f(x + e) - 2 * f0 + f(x - e)) / h[i] ** 2
            else:
                ei, ej = np.zeros(k), np.zeros(k)
                ei[i], ej[j] = h[i], h[j]
                H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    return H


def wald(f, x):
    """Inverse of the numerical Hessian; steps 1e-3, 1e-4, 1e-2 (relative) are tried until it is positive definite."""
    H = None
    for rel in (1e-3, 1e-4, 1e-2):
        H = num_hessian(f, x, rel)
        H = (H + H.T) / 2
        try:
            if np.all(np.linalg.eigvalsh(H) > 0):
                return np.linalg.inv(H), H
        except np.linalg.LinAlgError:
            pass
    return np.full((len(x), len(x)), np.nan), H


def _min1d(g, x0):
    r = minimize(lambda z: g(z[0]), [x0], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9, maxiter=400, maxfev=400))
    return r.fun, float(r.x[0])


def profile_grid(f, xh, i, j, k, xs, ys, fmin):
    """Delta nll on the grid xs (parameter i) x ys (parameter j = logit pi), parameter k re-optimised."""
    D = np.full((len(ys), len(xs)), np.nan)
    row_start = xh[k]
    for r, yv in enumerate(ys):
        cur = row_start
        order = range(len(xs)) if r % 2 == 0 else range(len(xs) - 1, -1, -1)
        for c in order:
            def g(z, xv=xs[c], yv=yv):
                th = np.array(xh, float)
                th[i], th[j], th[k] = xv, yv, z
                return f(th)
            val, z = _min1d(g, cur)
            if val - fmin > 15:                          # warm start went astray: retry from the MLE
                v2, z2 = _min1d(g, xh[k])
                if v2 < val:
                    val, z = v2, z2
            cur = z
            D[r, c] = val - fmin
            if c == order[0]:
                row_start = z
    return D


def bootstrap(spec, nboot, seed):
    mu = spec.mu(spec.x)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(nboot):
        nb = rng.poisson(mu).astype(float)
        try:
            th = spec.refit(nb, spec.x)
        except Exception:
            continue
        if np.all(np.isfinite(th)):
            out.append(th)
    return np.array(out).reshape(-1, len(spec.x))


def _axis(xh, se, half, lo=None, hi=None, n=25):
    a, b = xh - half * se, xh + half * se
    if lo is not None:
        a = max(a, lo)
    if hi is not None:
        b = min(b, hi)
    return np.linspace(a, b, n)


def _task(args):
    cohort, sex, key, p, ds, stored, nboot, ngrid, seed = args
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")
    sp = Spec(key if key in (SFG, SFW) else "BoxCox", ds, np.zeros(3), p)
    sp.x = _fit_start(sp.key if sp.key in (SFG, SFW) else "BoxCox", ds, stored, p)
    fmin = sp.f(sp.x)
    cov, H = wald(sp.f, sp.x)
    boot = bootstrap(sp, nboot, seed)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    wald_ok = bool(np.all(np.isfinite(se)) and np.all(se > 0))
    if not wald_ok:                                    # Hessian not positive definite: window from the bootstrap spread
        ok = boot[boot[:, 2] < LP_UNBOUNDED] if len(boot) else boot
        se = np.nanstd(ok, axis=0) if len(ok) > 10 else np.array([1.0, 0.3, 2.0])
        se = np.where(np.isfinite(se) & (se > 0), se, 1.0)
        se[2] = max(se[2], 0.05)
    res = dict(cohort=cohort, sex=sex, model=MODEL_KEYS[[SFG, SFW, "BoxCox_own", "BoxCox_common"].index(key)],
               p=p, x=sp.x, nll=fmin, cov=cov, se=se, labels=sp.labels, shape_name=sp.shape_name, level_name=sp.level_name,
               shape_off=sp.shape_off, wald_ok=wald_ok, pairs={})
    lp_axis = _axis(sp.x[2], se[2], 6.0, *LP_BOUNDS, n=ngrid)
    for pair, i in PAIRS.items():
        xs = _axis(sp.x[i], se[i], 6.0, n=ngrid)
        D = profile_grid(sp.f, sp.x, i, 2, 1 - i, xs, lp_axis, fmin)
        res["pairs"][pair] = dict(xs=xs, lp=lp_axis, D=D)
    res["boot"] = boot
    return res


# ----------------------------------------------------------------------------- tables
def _region(D, xs, lp, level):
    m = D <= level
    if not m.any():
        return dict(x_lo=np.nan, x_hi=np.nan, one_in_lo=np.nan, one_in_hi=np.nan, open=True)
    rr, cc = np.where(m)
    edge = bool(m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any())
    return dict(x_lo=xs[cc.min()], x_hi=xs[cc.max()], one_in_lo=1 / expit(lp[rr.max()]), one_in_hi=1 / expit(lp[rr.min()]), open=edge)


def summarise(R):
    rows, cov_rows, boot_rows = [], [], []
    for (c, sx, mk), r in R.items():
        cov, se = r["cov"], r["se"]
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd) if np.all(np.isfinite(sd)) else np.full((3, 3), np.nan)
        for a in range(3):
            for b in range(a, 3):
                cov_rows.append(dict(cohort=c, sex=sx, model=mk, p=r["p"], param_i=r["labels"][a], param_j=r["labels"][b],
                                     covariance=cov[a, b], correlation=corr[a, b]))
        B = r["boot"]
        ok = B[B[:, 2] < LP_UNBOUNDED] if len(B) else B
        for j, th in enumerate(B):
            boot_rows.append(dict(cohort=c, sex=sx, model=mk, p=r["p"], rep=j, theta0=th[0], theta1=th[1], logit_pi=th[2],
                                  pi_one_in=1 / expit(th[2]), shape=th[1] + r["shape_off"]))
        for pair, i in PAIRS.items():
            g = r["pairs"][pair]
            reg = {lab: _region(g["D"], g["xs"], g["lp"], lv) for lab, lv in LEVELS.items()}
            row = dict(cohort=c, sex=sx, model=mk, p=r["p"], pair=pair,
                       parameter=r["shape_name"] if i == 1 else r["level_name"],
                       estimate=r["x"][i] + (r["shape_off"] if i == 1 else 0.0), pi_one_in=1 / expit(r["x"][2]), nll=r["nll"],
                       wald_ok=r["wald_ok"], wald_corr_logit_pi=corr[i, 2],
                       boot_corr_logit_pi=np.corrcoef(ok[:, i], ok[:, 2])[0, 1] if len(ok) > 5 else np.nan,
                       boot_n=len(B), boot_frac_pi_unidentified=float((B[:, 2] >= LP_UNBOUNDED).mean()) if len(B) else np.nan,
                       profile_found_lower_nll=bool(np.nanmin(g["D"]) < -1e-3))
            for lab, d in reg.items():
                row.update({f"{lab}_x_lo": d["x_lo"] + (r["shape_off"] if i == 1 else 0.0), f"{lab}_x_hi": d["x_hi"] + (r["shape_off"] if i == 1 else 0.0),
                            f"{lab}_pi_one_in_lo": d["one_in_lo"], f"{lab}_pi_one_in_hi": d["one_in_hi"], f"{lab}_region_open": d["open"]})
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(cov_rows), pd.DataFrame(boot_rows)


# ----------------------------------------------------------------------------- figures
def _save(fig, figdir, name):
    for fmt in ("png", "svg"):
        fig.savefig(os.path.join(figdir, f"{name}.{fmt}"), dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    log.info("  figure %s", name)


def _xlabel(r, i):
    return r["shape_name"] if i == 1 else r["level_name"]


def _ellipse(r, i, level=LEVELS["95%"] * 2, m=200):
    cov = r["cov"][np.ix_([i, 2], [i, 2])]
    if not np.all(np.isfinite(cov)):
        return None
    w, v = np.linalg.eigh(cov)
    if np.any(w <= 0):
        return None
    t = np.linspace(0, 2 * np.pi, m)
    pts = (v * np.sqrt(w * level)) @ np.vstack([np.cos(t), np.sin(t)])
    return r["x"][i] + pts[0], r["x"][2] + pts[1]


def fig_grid(R, names, model, pair, figdir):
    i = PAIRS[pair]
    fig, ax = plt.subplots(2, len(names), figsize=(3.1 * len(names) + 0.6, 6.4), facecolor=BG, squeeze=False)
    for rr, sx in enumerate("MF"):
        for cc, c in enumerate(names):
            a = ax[rr, cc]
            style(a)
            r = R.get((c, sx, model))
            if r is None:
                a.axis("off")
                continue
            g = r["pairs"][pair]
            off = r["shape_off"] if i == 1 else 0.0
            X, Y = np.meshgrid(g["xs"] + off, 1 / expit(g["lp"]))
            a.contourf(X, Y, g["D"], levels=[0, LEVELS["50%"], LEVELS["95%"]], colors=[SEX_COL[sx], SEX_COL[sx]], alpha=0.0)
            a.contourf(X, Y, g["D"], levels=[0, LEVELS["95%"]], colors=[SEX_COL[sx]], alpha=0.12)
            a.contour(X, Y, g["D"], levels=[LEVELS["50%"], LEVELS["95%"]], colors=[SEX_COL[sx]], linewidths=[1.0, 1.8])
            B = r["boot"]
            if len(B):
                a.scatter(B[:, i] + off, 1 / expit(B[:, 2]), s=3, color=INK, alpha=0.25, lw=0, zorder=1)
            el = _ellipse(r, i)
            if el is not None:
                a.plot(el[0] + off, 1 / expit(el[1]), "--", color=INK, lw=1.0)
            a.plot(r["x"][i] + off, 1 / expit(r["x"][2]), "o", color=SEX_COL[sx], mec=BG, ms=6, zorder=5)
            a.set_yscale("log")
            yy = 1 / expit(g["lp"])
            a.set_xlim(g["xs"].min() + off, g["xs"].max() + off)
            a.set_ylim(yy.min() * 0.97, yy.max() * 1.03)
            if rr == 0:
                a.set_title(c if c not in SHORT else SHORT[c], fontsize=9, loc="left", color=INK)
            if rr == 1:
                a.set_xlabel(_xlabel(r, i), fontsize=8, color=INK)
            if cc == 0:
                a.set_ylabel(f"{SEX_LAB[sx]}: pi (1 in N)", fontsize=8, color=INK)
    fig.suptitle(f"{model}: joint region of pi and {'the shape' if i == 1 else 'the level'} parameter. "
                 "Solid: profile 50% / 95% region; dashed: Wald 95% ellipse; dots: Poisson bootstrap", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, figdir, f"joint_{model}_{pair}")


def fig_overlay(R, names, model, pair, figdir):
    i = PAIRS[pair]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6), facecolor=BG, squeeze=False)
    for cc, sx in enumerate("MF"):
        a = ax[0, cc]
        style(a)
        for k, c in enumerate(names):
            r = R.get((c, sx, model))
            if r is None:
                continue
            g = r["pairs"][pair]
            off = r["shape_off"] if i == 1 else 0.0
            col = PALETTE[k % len(PALETTE)]
            X, Y = np.meshgrid(g["xs"] + off, 1 / expit(g["lp"]))
            a.contour(X, Y, g["D"], levels=[LEVELS["95%"]], colors=[col], linewidths=1.8)
            a.plot(r["x"][i] + off, 1 / expit(r["x"][2]), MARKERS[k % len(MARKERS)], color=col, mec=BG, ms=7)
        a.set_yscale("log")
        a.set_xlabel(_xlabel(r, i), fontsize=9, color=INK)
        a.set_ylabel("pi (1 in N)", fontsize=9, color=INK)
        a.set_title(f"{SEX_LAB[sx]}: profile 95% joint regions", fontsize=9, loc="left", color=INK)
    from matplotlib.lines import Line2D
    ax[0, 1].legend(handles=[Line2D([], [], color=PALETTE[k % len(PALETTE)], marker=MARKERS[k % len(MARKERS)], lw=1.8, ms=5, mec=BG,
                                    label=SHORT.get(c, c)) for k, c in enumerate(names)], frameon=False, fontsize=7)
    fig.suptitle(f"{model}", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, figdir, f"joint_overlay_{model}_{pair}")


from .overview import SHORT  # noqa: E402


# ----------------------------------------------------------------------------- driver
def _p_common(S):
    com = S.table("comparison", "comparison__boxcox_common_p")
    if com is not None and (com.comparison == "all cohorts and sexes").any():
        return float(com[com.comparison == "all cohorts and sexes"].common_p.iloc[0])
    return 0.35


def run(output, out=None, age_range=(15, 94), age_ranges=None, workers=0, nboot=200, ngrid=25, force=False, quick=False, seed=2026):
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")
    if quick:
        nboot, ngrid = 30, 15
    out = out or os.path.join(output, "joint")
    figdir, tabdir = os.path.join(out, "figures"), os.path.join(out, "tables")
    os.makedirs(figdir, exist_ok=True)
    os.makedirs(tabdir, exist_ok=True)
    S = Store(output, tuple(age_range), age_ranges)
    if not S.names:
        log.warning("joint: no cohort with the tables needed in %s", output)
        return None
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    p_common = _p_common(S)
    log.info("joint: cohorts %s; %d bootstrap samples, %dx%d profile grid, pooled p = %.2f", ", ".join(S.names), nboot, ngrid, ngrid, p_common)
    cache = os.path.join(tabdir, "joint_cache.pkl")
    tag = dict(names=S.names, nboot=nboot, ngrid=ngrid, p_common=p_common, seed=seed)
    R = None
    if os.path.exists(cache) and not force:
        try:
            with open(cache, "rb") as f:
                t, R = pickle.load(f)
            if t != tag:
                R = None
        except Exception:
            R = None
        if R is not None:
            log.info("joint: loaded from cache (use --force to recompute)")
    if R is None:
        tasks = []
        for ci, c in enumerate(S.names):
            alt = S.table(c, "flexible__alternative_specifications")
            for si, sx in enumerate("MF"):
                ds = S.ds(c, sx)
                stored = {m: S.params(c, sx, m)[0] for m in (SFG, SFW)}
                p_own = float(alt[alt.sex == sx].boxcox_p.iloc[0]) if alt is not None else 0.5
                for mi, (key, p) in enumerate([(SFG, None), (SFW, None), ("BoxCox_own", round(p_own, 3) + 0.0), ("BoxCox_common", round(p_common, 3) + 0.0)]):
                    tasks.append((c, sx, key, p, ds, stored, nboot, ngrid, [seed, ci, si, mi]))
        log.info("joint: %d tasks (cohort x sex x model) ...", len(tasks))
        if workers > 1:
            with ProcessPoolExecutor(workers) as ex:
                res = list(ex.map(_task, tasks, chunksize=1))
        else:
            res = [_task(t) for t in tasks]
        R = {(r["cohort"], r["sex"], r["model"]): r for r in res}
        with open(cache, "wb") as f:
            pickle.dump((tag, R), f)
    A, Cv, Bt = summarise(R)
    A.to_csv(os.path.join(tabdir, "joint__summary.csv"), index=False)
    Cv.to_csv(os.path.join(tabdir, "joint__wald_covariance.csv"), index=False)
    Bt.to_csv(os.path.join(tabdir, "joint__bootstrap_pairs.csv"), index=False)
    for model in MODEL_KEYS:
        for pair in PAIRS:
            fig_grid(R, S.names, model, pair, figdir)
            fig_overlay(R, S.names, model, pair, figdir)
    opn = A[A["95%_region_open"]] if "95%_region_open" in A else A.iloc[0:0]
    if len(opn):
        log.warning("joint: %d profile regions at 95%% touch the edge of the grid (pi poorly identified; see joint__summary.csv)", len(opn))
    log.info("joint: done; tables in %s, figures in %s", tabdir, figdir)
    return R


def main(argv=None):
    ap = argparse.ArgumentParser(prog="alscurve.joint", description="Joint distribution of pi and the hazard parameters")
    ap.add_argument("--output", required=True, help="output folder of the analysis (contains one folder per cohort)")
    ap.add_argument("--out", default=None, help="default: <output>/joint")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--boot", type=int, default=200, help="parametric bootstrap samples per fit")
    ap.add_argument("--grid", type=int, default=25, help="profile grid points per axis")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    run(a.output, a.out, workers=a.workers, nboot=a.boot, ngrid=a.grid, force=a.force, quick=a.quick)


if __name__ == "__main__":
    main()
