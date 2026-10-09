"""Cross-cohort overview figures, built only from the tables in the output folder.

    python -m alscurve.overview --output output_newcohorts
    python -m alscurve.overview --output output_newcohorts --out output_newcohorts/overview --workers 4

Nothing needs the raw case files: cases and person-years by sex and five-year class are in
<cohort>/tables/descriptive__incidence_by_age_sex.csv, so the susceptible-fraction and Box-Cox models are
refitted from them (the refit is checked against the log-likelihood stored in wholecurve__models.csv and
against flexible__boxcox_profile.csv). That gives what the tables do not store: the Box-Cox coefficient beta
and the profile-likelihood intervals of beta, b and pi.

Box-Cox: log h = alpha + beta (t^p - 1) / p within the susceptible fraction (p = 0 Weibull, p = 1 Gompertz).
beta has a different meaning for each p (at p = 1 it is the Gompertz b, at p = 0 it is k - 1), so betas are
comparable across cohorts only at the same p: they are reported at the pooled p and at each cohort's own p.
"""
import argparse
import json
import logging
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit

from .figures import BG, GRID, INK, SEX_COL, SEX_LAB, plt, style
from .models import SFG, SFW, TG, fit_boxcox, fit_nl, hazard, nll, nll_boxcox, pop_from_h, boxcox

log = logging.getLogger("alscurve")

PALETTE = ["#1B2A3A", "#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#8c564b"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
SHORT = {"TURIN_PIEMONTE_VALLE_DAOSTA": "Turin", "SHEFFIELD_YORKSHIRE_HUMBER": "Sheffield",
         "TOURS_CENTRE_VAL_DE_LOIRE": "Tours", "TRINITY_IRELAND": "Trinity", "BELLVITGE_CATALONIA": "Bellvitge",
         "UTRECHT_NETHERLANDS": "Utrecht", "PARALS": "PARALS", "ERRALS": "ERRALS"}
AGES = np.arange(15, 95, 0.5)


# ----------------------------------------------------------------------------- loading
class Store:
    NEEDED = ("descriptive__incidence_by_age_sex", "wholecurve__models", "flexible__alternative_specifications")

    def __init__(self, out, age_range=(15, 94), age_ranges=None):
        self.out = out
        self.age_range = age_range
        self.age_ranges = age_ranges or {}
        names = sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d, "tables")) and d not in ("comparison", "overview"))
        skipped = [d for d in names if not all(os.path.exists(os.path.join(out, d, "tables", f"{t}.csv")) for t in self.NEEDED)]
        if skipped:
            log.warning("overview: skipped (rising/wholecurve/flexible tables missing): %s", ", ".join(skipped))
        names = [d for d in names if d not in skipped]
        s = self.table("comparison", "comparison__summary")
        if s is not None:
            order = [c for c in s.cohort.unique() if c in names]
            names = order + [c for c in names if c not in order]
        self.names = names
        self.years = {}
        if s is not None:
            self.years = s.drop_duplicates("cohort").set_index("cohort").years.to_dict()
        self.col = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(names)}
        self.mk = {c: MARKERS[i % len(MARKERS)] for i, c in enumerate(names)}

    def label(self, c, years=False):
        s = SHORT.get(c, c.replace("_", " ").title())
        return f"{s} {self.years[c]}" if years and c in self.years else s

    def table(self, coh, name):
        p = os.path.join(self.out, coh, "tables", f"{name}.csv")
        return pd.read_csv(p) if os.path.exists(p) else None

    def ds(self, coh, sx):
        d = self.table(coh, "descriptive__incidence_by_age_sex")
        lo_min, hi = self.age_ranges.get(coh, self.age_range)
        k = (d.age_class_from >= lo_min) & (d.age_class_from <= hi - 4)
        return d.age_class_from[k].values.astype(float), d[f"n_{sx}"][k].values.astype(float), d[f"PY_{sx}"][k].values.astype(float)

    def params(self, coh, sx, model):
        M = self.table(coh, "wholecurve__models")
        r = M[(M.sex == sx) & (M.model == model)]
        return np.array(json.loads(r.parameters.iloc[0]), float), float(r.logL.iloc[0])


# ----------------------------------------------------------------------------- profile likelihood
def profile_ci(fun, xhat, i, step, cut=1.92):
    """Profile-likelihood interval of parameter i for a negative log-likelihood fun(x)."""
    xhat = np.array(xhat, float)
    free = [j for j in range(len(xhat)) if j != i]
    f0 = fun(xhat)

    def prof(v, x0):
        def g(z):
            x = xhat.copy()
            x[i] = v
            x[free] = z
            return fun(x)
        r = minimize(g, x0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000, maxfev=4000))
        return r.fun, r.x

    out = []
    for sgn in (-1, 1):
        x0, d, inside, bound = xhat[free], step, xhat[i], None
        for _ in range(30):
            v = xhat[i] + sgn * d
            val, xz = prof(v, x0)
            if val - f0 > cut:
                bound = v
                break
            x0, inside = xz, v
            d *= 1.6
        if bound is None:
            out.append(np.nan)
            continue
        a, b = (inside, bound) if sgn > 0 else (bound, inside)
        try:
            out.append(brentq(lambda t: prof(t, x0)[0] - f0 - cut, a, b, xtol=1e-5))
        except ValueError:
            out.append(np.nan)
    return out[0], out[1]


# ----------------------------------------------------------------------------- refit of one cohort x sex
def _task(args):
    coh, sx, ds, g, w, p_hat, p_common, p_grid = args
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")
    res = dict(cohort=coh, sex=sx)
    # SF-Gompertz refit and profile intervals of b and logit(pi)
    fg = fit_nl(SFG, *ds, x0=g, starts=6)
    f = lambda x: nll(x, SFG, *ds)
    res["sfg"] = dict(x=fg.x, logL=-fg.fun, b_ci=profile_ci(f, fg.x, 1, 0.01), lpi_ci=profile_ci(f, fg.x, 2, 0.3))
    # Box-Cox continued from p = 1 (downwards) and from p = 0 (upwards)
    grid = sorted(set(np.round(p_grid, 3)) | {round(p_hat, 3), round(p_common, 3)})
    xs = {}
    for direction, start, x0 in [(-1, 1.0, g), (1, 0.0, w)]:
        x = np.array(x0, float)
        order = [q for q in grid if (q <= start if direction < 0 else q >= start)]
        order = sorted(order, reverse=direction < 0)
        for q in order:
            r = fit_boxcox(q, x, ds, starts=3)
            if r.fun >= 1e11 and xs:       # continuation failed: restart from the nearest p already solved
                for q2 in sorted((k for k in xs if xs[k][1] < 1e11), key=lambda k: abs(k - q)):
                    r2 = fit_boxcox(q, xs[q2][0], ds, starts=3)
                    if r2.fun < r.fun:
                        r = r2
                    if r.fun < 1e11:
                        break
            x = r.x if r.fun < 1e11 else x
            if q not in xs or r.fun < xs[q][1]:
                xs[q] = (r.x, r.fun)
    res["bc_path"] = {q: (v[0], v[1]) for q, v in xs.items()}
    fmin = min(v[1] for v in xs.values())
    res["bc_min"] = fmin
    for tag, p in [("own", p_hat), ("common", p_common)]:
        p = round(p, 3) + 0.0
        r = fit_boxcox(p, xs[p][0], ds, starts=8)
        fb = lambda th, p=p: nll_boxcox(th, p, *ds)
        ci = profile_ci(fb, r.x, 1, max(0.03, 0.1 * abs(r.x[1])))
        res[f"bc_{tag}"] = dict(p=p, x=r.x, nll=r.fun, beta_ci=ci)
    return res


def refit(S, workers):
    tasks = []
    com = S.table("comparison", "comparison__boxcox_common_p")
    p_common = 0.35
    if com is not None and (com.comparison == "all cohorts and sexes").any():
        p_common = float(com[com.comparison == "all cohorts and sexes"].common_p.iloc[0])
    for c in S.names:
        alt = S.table(c, "flexible__alternative_specifications")
        for sx in "MF":
            g, _ = S.params(c, sx, SFG)
            w, _ = S.params(c, sx, SFW)
            p_hat = float(alt[alt.sex == sx].boxcox_p.iloc[0]) if alt is not None else 0.5
            tasks.append((c, sx, S.ds(c, sx), g, w, p_hat, p_common, np.arange(-0.3, 1.31, 0.1)))
    log.info("refitting %d cohort x sex fits (SF-Gompertz, Box-Cox) ...", len(tasks))
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_task, tasks))
    else:
        res = [_task(t) for t in tasks]
    return {(r["cohort"], r["sex"]): r for r in res}, p_common


def check_refit(S, R):
    """Refit against what the package stored: SF-Gompertz logL and Box-Cox profile."""
    bad = []
    for (c, sx), r in R.items():
        _, ll = S.params(c, sx, SFG)
        if abs(r["sfg"]["logL"] - ll) > 1e-3:
            bad.append(f"{c} {sx}: SF-Gompertz logL {r['sfg']['logL']:.4f} vs stored {ll:.4f}")
        P = S.table(c, "flexible__boxcox_profile")
        if P is not None:
            P = P.set_index("p")[sx]
            prof = pd.Series({q: v[1] for q, v in r["bc_path"].items()})
            prof = prof - prof.min()
            common = [q for q in prof.index if q in P.index.round(3)]
            if common:
                d = np.abs(prof[common].values - P.round(6).reindex(common).values)
                d = d[np.isfinite(d)]
                if len(d) and d.max() > 0.05:
                    bad.append(f"{c} {sx}: Box-Cox profile differs from the stored one by {d.max():.3f}")
    if bad:
        log.warning("refit does not match the stored results (the tables may come from another age range or configuration):\n  %s", "\n  ".join(bad))
    else:
        log.info("refit matches the stored results for all cohorts and sexes")


def summary_tables(S, R, p_common, tabdir):
    rows, rows2 = [], []
    for c in S.names:
        alt = S.table(c, "flexible__alternative_specifications")
        for sx in "MF":
            r = R[(c, sx)]
            for tag in ("own", "common"):
                b = r[f"bc_{tag}"]
                lo, hi = b["beta_ci"]
                a = alt[alt.sex == sx].iloc[0] if alt is not None else None
                rows.append(dict(cohort=c, sex=sx, reference_p=tag, p=b["p"],
                                 p_ci_lo=a.boxcox_p_lo if (a is not None and tag == "own") else np.nan,
                                 p_ci_hi=a.boxcox_p_hi if (a is not None and tag == "own") else np.nan,
                                 alpha=b["x"][0], beta=b["x"][1], beta_ci_lo=lo, beta_ci_hi=hi,
                                 pi_one_in=1 / expit(b["x"][2]), nll=b["nll"]))
            s = r["sfg"]
            rows2.append(dict(cohort=c, sex=sx, logL=s["logL"], b=s["x"][1], b_ci_lo=s["b_ci"][0], b_ci_hi=s["b_ci"][1],
                              pi_one_in=1 / expit(s["x"][2]), pi_one_in_ci_lo=1 / expit(s["lpi_ci"][1]), pi_one_in_ci_hi=1 / expit(s["lpi_ci"][0]),
                              doubling_years=np.log(2) / s["x"][1]))
    A, B = pd.DataFrame(rows), pd.DataFrame(rows2)
    A.to_csv(os.path.join(tabdir, "overview__boxcox_beta.csv"), index=False)
    B.to_csv(os.path.join(tabdir, "overview__sf_gompertz_profile_ci.csv"), index=False)
    return A, B


# ----------------------------------------------------------------------------- plotting helpers
def save(fig, figdir, name):
    for fmt in ("png", "svg"):
        fig.savefig(os.path.join(figdir, f"{name}.{fmt}"), dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    log.info("  figure %s", name)


def fig_axes(nrow, ncol, w, h, **kw):
    fig, ax = plt.subplots(nrow, ncol, figsize=(w, h), facecolor=BG, squeeze=False, **kw)
    for a in ax.flat:
        style(a)
    return fig, ax


def cohort_legend(ax, S, years=True, **kw):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=S.col[c], marker=S.mk[c], lw=2, ms=5, mec=BG, label=S.label(c, years)) for c in S.names]
    ax.legend(handles=h, frameon=False, fontsize=8, **kw)


def ypos(i, sx):
    return -i + (0.17 if sx == "M" else -0.17)


def forest_axes(ax, S, title="", labels=True):
    ax.set_yticks([-i for i in range(len(S.names))])
    if labels:
        ax.set_yticklabels([S.label(c) for c in S.names], fontsize=9, color=INK)
    else:                      # with shared y axes an empty label list would blank the other panels too
        ax.tick_params(labelleft=False)
    ax.set_ylim(-len(S.names) + 0.45, 0.6)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, fontsize=10, loc="left", color=INK)


def one_sex_forest(ax, S, sx, vals, lo=None, hi=None, ms=7):
    """One row per cohort for a single sex: vals/lo/hi are dicts keyed by (cohort, sex)."""
    for i, c in enumerate(S.names):
        v = vals.get((c, sx))
        if v is None or not np.isfinite(v):
            continue
        if lo is not None and np.isfinite(lo.get((c, sx), np.nan)) and np.isfinite(hi.get((c, sx), np.nan)):
            ax.plot([lo[(c, sx)], hi[(c, sx)]], [-i, -i], color=SEX_COL[sx], lw=2, solid_capstyle="butt")
        ax.plot(v, -i, "o" if sx == "M" else "s", color=SEX_COL[sx], ms=ms, mec=BG, zorder=3)


def unify_x(axes):
    lo = min(a.get_xlim()[0] for a in axes)
    hi = max(a.get_xlim()[1] for a in axes)
    for a in axes:
        a.set_xlim(lo, hi)


def sex_forest(ax, S, vals, lo=None, hi=None, ms=6):
    """vals[(cohort, sex)] -> estimate; lo/hi optional dicts with the interval."""
    for i, c in enumerate(S.names):
        for sx in "MF":
            v = vals.get((c, sx))
            if v is None or not np.isfinite(v):
                continue
            y = ypos(i, sx)
            if lo is not None and np.isfinite(lo.get((c, sx), np.nan)) and np.isfinite(hi.get((c, sx), np.nan)):
                ax.plot([lo[(c, sx)], hi[(c, sx)]], [y, y], color=SEX_COL[sx], lw=1.8, solid_capstyle="butt")
            ax.plot(v, y, "o" if sx == "M" else "s", color=SEX_COL[sx], ms=ms, mec=BG, zorder=3)


def sex_legend(ax, **kw):
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=SEX_COL[s], marker="o" if s == "M" else "s", lw=1.8, label=SEX_LAB[s]) for s in "MF"],
              frameon=False, fontsize=8, **kw)


def label_xy(ax, x=None, y=None):
    if x:
        ax.set_xlabel(x, color=INK, fontsize=9)
    if y:
        ax.set_ylabel(y, color=INK, fontsize=9)


# ----------------------------------------------------------------------------- figures
def fig_incidence_by_sex(S, R, figdir):
    fig, ax = fig_axes(1, 2, 11, 4.8, sharey=True)
    for j, sx in enumerate("MF"):
        a = ax[0, j]
        a.set_yscale("log")
        for c in S.names:
            lo, n, E = S.ds(c, sx)
            k = n > 0
            a.plot(lo[k] + 2.5, n[k] / E[k] * 1e5, S.mk[c], color=S.col[c], mec=BG, ms=5, alpha=.85)
            a.plot(AGES, hazard(SFG, R[(c, sx)]["sfg"]["x"], AGES) * 1e5, color=S.col[c], lw=1.8)
        a.set_title(f"{SEX_LAB[sx]}: observed and SF-Gompertz", fontsize=10, loc="left", color=INK)
        label_xy(a, "Age at onset")
    ax[0, 0].set_ylabel("Incidence per 100,000 person-years", color=INK, fontsize=9)
    ax[0, 0].set_ylim(0.01, 30)
    cohort_legend(ax[0, 0], S, loc="lower right")
    save(fig, figdir, "01_incidence_all_cohorts")


def fig_incidence_grid_by_sex(S, R, figdir):
    n = len(S.names)
    fig, ax = fig_axes(2, n, 3.3 * n, 6.6, sharex=True, sharey=True)
    for j, c in enumerate(S.names):
        for i, sx in enumerate("MF"):
            a = ax[i, j]
            a.set_yscale("log")
            lo, nn, E = S.ds(c, sx)
            k = nn > 0
            a.plot(lo[k] + 2.5, nn[k] / E[k] * 1e5, S.mk[c], color=S.col[c], mec=BG, ms=5)
            a.plot(AGES, hazard(SFG, R[(c, sx)]["sfg"]["x"], AGES) * 1e5, color=S.col[c], lw=2, label="SF-Gompertz")
            b = R[(c, sx)]["bc_own"]
            h = np.exp(b["x"][0] + b["x"][1] * boxcox(b["p"])(TG))
            a.plot(AGES, np.interp(AGES, TG, pop_from_h(h, expit(b["x"][2]))) * 1e5, ":", color=S.col[c], lw=2, label=f"Box-Cox (p={b['p']:.2f})")
            a.set_ylim(0.01, 30)
            if i == 0:
                a.set_title(S.label(c, True), fontsize=9, loc="left", color=INK)
            if i == 1:
                label_xy(a, "Age at onset")
            if j == 0:
                label_xy(a, y=f"{SEX_LAB[sx]}: incidence per 100,000 py")
            a.legend(frameon=False, fontsize=6.5, loc="lower right")
    save(fig, figdir, "02_incidence_by_cohort_grid")


def fig_shape(S, R, figdir):
    fig, ax = fig_axes(1, 2, 11, 4.6, sharey=True)
    tt = np.arange(30, 95, 0.25)
    for j, sx in enumerate("MF"):
        a = ax[0, j]
        for c in S.names:
            h = hazard(SFG, R[(c, sx)]["sfg"]["x"], tt)
            a.plot(tt, h / h.max(), color=S.col[c], lw=2)
            a.plot(tt[h.argmax()], 1, S.mk[c], color=S.col[c], mec=BG, ms=7)
        a.set_title(f"{SEX_LAB[sx]}: SF-Gompertz hazard relative to its peak (marker = peak age)", fontsize=9, loc="left", color=INK)
        label_xy(a, "Age at onset")
    ax[0, 0].set_ylabel("h(t) / max h", color=INK, fontsize=9)
    cohort_legend(ax[0, 0], S, loc="upper left")
    save(fig, figdir, "03_shape_normalised_curves")


def fig_cumrisk(S, figdir):
    fig, ax = fig_axes(1, 2, 11, 4.6, sharey=True)
    for j, sx in enumerate("MF"):
        a = ax[0, j]
        for c in S.names:
            T = S.table(c, "wholecurve__cumulative_risk")
            if T is not None:
                a.plot(T.age, T[f"cumulative_risk_pct_{sx}"], color=S.col[c], lw=2, marker=S.mk[c], ms=4, mec=BG)
        a.set_title(f"{SEX_LAB[sx]}: cumulative risk", fontsize=10, loc="left", color=INK)
        label_xy(a, "Age")
    ax[0, 0].set_ylabel("Cumulative risk (%)", color=INK, fontsize=9)
    cohort_legend(ax[0, 0], S, loc="upper left")
    save(fig, figdir, "04_cumulative_risk")


def fig_p_forest_by_sex(S, figdir):
    com = S.table("comparison", "comparison__boxcox_common_p")
    fig, ax = fig_axes(1, 3, 15, 4.8, sharex=True, sharey=True)
    pooled = None
    if com is not None and (com.comparison == "all cohorts and sexes").any():
        pooled = com[com.comparison == "all cohorts and sexes"].iloc[0]
    for j, ttl in enumerate(["Men", "Women", "Men + women (common p within cohort)"]):
        a = ax[0, j]
        for i, c in enumerate(S.names):
            if j < 2:
                sx = "MF"[j]
                alt = S.table(c, "flexible__alternative_specifications")
                r = alt[alt.sex == sx].iloc[0]
                est, lo, hi, col, mk = r.boxcox_p, r.boxcox_p_lo, r.boxcox_p_hi, SEX_COL[sx], "o" if sx == "M" else "s"
            else:
                q = com[com.comparison.str.startswith(c + ":")] if com is not None else []
                if not len(q):
                    continue
                q = q.iloc[0]
                est, lo, hi, col, mk = q.common_p, q.ci_lo, q.ci_hi, INK, "D"
            a.plot([lo, hi], [-i, -i], color=col, lw=2, solid_capstyle="butt")
            a.plot(est, -i, mk, color=col, ms=7, mec=BG, zorder=3)
        if pooled is not None:
            a.axvspan(pooled.ci_lo, pooled.ci_hi, color="#999", alpha=.18, lw=0)
            a.axvline(pooled.common_p, color="#555", lw=1.2)
        for v in (0, 1):
            a.axvline(v, color=INK, lw=1, ls="--")
        forest_axes(a, S, ttl, labels=(j == 0))
        label_xy(a, "Box-Cox exponent p (profile likelihood 95% interval)")
    ax[0, 0].text(0, 0.62, "Weibull", fontsize=8, color=INK, ha="center", va="bottom")
    ax[0, 0].text(1, 0.62, "Gompertz", fontsize=8, color=INK, ha="center", va="bottom")
    if pooled is not None:
        ax[0, 2].text(0.98, 0.02, f"grey band: all cohorts and sexes, p = {pooled.common_p:.2f} ({pooled.ci_lo:.2f} to {pooled.ci_hi:.2f})",
                      transform=ax[0, 2].transAxes, fontsize=7.5, color=INK, ha="right", va="bottom")
    save(fig, figdir, "05_boxcox_p_forest")


def fig_profiles(S, figdir):
    fig, ax = fig_axes(1, 3, 15, 4.8, sharey=True)
    tot = None
    for c in S.names:
        P = S.table(c, "flexible__boxcox_profile")
        if P is None:
            continue
        P = P.set_index("p")
        for j, sx in enumerate("MF"):
            ax[0, j].plot(P.index, P[sx], color=S.col[c], lw=2)
        Sx = P.M + P.F
        ax[0, 2].plot(P.index, Sx - Sx.min(), color=S.col[c], lw=2)
        tot = Sx if tot is None else tot.add(Sx, fill_value=np.nan)
    if tot is not None:
        t = (tot - tot.min()).dropna()
        ax[0, 2].plot(t.index, t.values, color="k", lw=3, label="all cohorts and sexes")
        ax[0, 2].legend(frameon=False, fontsize=8, loc="upper right")
    for j, ttl in enumerate(["Men", "Women", "Men + women (common p), by cohort and pooled"]):
        a = ax[0, j]
        a.axhline(1.92, color=INK, lw=1, ls="--")
        a.axvline(0, color="#aaa", lw=.8)
        a.axvline(1, color="#aaa", lw=.8)
        a.set_ylim(0, 8)
        a.set_title(ttl, fontsize=10, loc="left", color=INK)
        label_xy(a, "p  (0 = Weibull, 1 = Gompertz)")
    ax[0, 0].set_ylabel("Increase in -log L from the minimum", color=INK, fontsize=9)
    ax[0, 0].text(ax[0, 0].get_xlim()[1], 1.92, "95%", fontsize=8, color=INK, ha="right", va="bottom")
    cohort_legend(ax[0, 0], S, loc="upper center", years=False)
    save(fig, figdir, "06_boxcox_profiles")


def fig_beta_by_sex(S, R, A, p_common, figdir):
    fig, ax = fig_axes(3, 2, 12, 13.5)
    rows = [("common", f"beta at the pooled exponent p = {p_common:.2f}"), ("own", "beta at each cohort's own p (p in the label)")]
    for r_, (tag, ttl) in enumerate(rows):
        T = A[A.reference_p == tag]
        v = {(r.cohort, r.sex): r.beta for r in T.itertuples()}
        lo = {(r.cohort, r.sex): r.beta_ci_lo for r in T.itertuples()}
        hi = {(r.cohort, r.sex): r.beta_ci_hi for r in T.itertuples()}
        for j, sx in enumerate("MF"):
            a = ax[r_, j]
            one_sex_forest(a, S, sx, v, lo, hi)
            forest_axes(a, S, f"{SEX_LAB[sx]}: {ttl}", labels=(j == 0))
            label_xy(a, "beta (profile likelihood 95% interval, p fixed)")
            if tag == "own":
                for i, c in enumerate(S.names):
                    p = T[(T.cohort == c) & (T.sex == sx)].p.iloc[0]
                    a.annotate(f"p={p:.2f}", (v[(c, sx)], -i), xytext=(0, 8), textcoords="offset points", fontsize=7, color=INK, ha="center")
        if tag == "common":
            unify_x([ax[r_, 0], ax[r_, 1]])
    for j, sx in enumerate("MF"):
        a = ax[2, j]
        for c in S.names:
            path = R[(c, sx)]["bc_path"]
            ps = sorted(path)
            a.plot(ps, [path[q][0][1] for q in ps], color=S.col[c], lw=2)
            pb = R[(c, sx)]["bc_own"]
            a.plot(pb["p"], pb["x"][1], S.mk[c], color=S.col[c], mec=BG, ms=8, zorder=3)
        a.axvline(p_common, color=INK, lw=1, ls="--")
        a.set_title(f"{SEX_LAB[sx]}: beta as a function of p (marker = best p)", fontsize=10, loc="left", color=INK)
        label_xy(a, "p  (0 = Weibull, 1 = Gompertz)", "beta" if j == 0 else None)
    unify_x([ax[2, 0], ax[2, 1]])
    lim = (min(a.get_ylim()[0] for a in ax[2]), max(a.get_ylim()[1] for a in ax[2]))
    for a in ax[2]:
        a.set_ylim(lim)
    cohort_legend(ax[2, 0], S, loc="upper right", years=False)
    fig.tight_layout()
    save(fig, figdir, "07_boxcox_beta")


def fig_local_acc_by_sex(S, figdir):
    fig, ax = fig_axes(1, 2, 12, 4.8, sharey=True)
    for j, sx in enumerate("MF"):
        a = ax[0, j]
        for c in S.names:
            T = S.table(c, "flexible__local_acceleration")
            T = T[(T.sex == sx) & T.age.notna()]
            a.fill_between(T.age, T.ci95_lo, T.ci95_hi, color=S.col[c], alpha=.10, lw=0)
            a.plot(T.age, T.dlogh_spline, color=S.col[c], lw=2, marker=S.mk[c], ms=4, mec=BG)
        a.set_title(f"{SEX_LAB[sx]}: d log h / d age (monotone spline, bootstrap 95% band)", fontsize=9, loc="left", color=INK)
        label_xy(a, "Age")
        a.set_ylim(0, 0.35)
    ax[0, 0].set_ylabel("d log h / d age (per year)", color=INK, fontsize=9)
    cohort_legend(ax[0, 0], S, loc="upper right", years=False)
    save(fig, figdir, "08_local_acceleration_overlay")
    n = len(S.names)
    fig, ax = fig_axes(2, n, 3.3 * n, 6.4, sharex=True, sharey=True)
    for j, c in enumerate(S.names):
        T = S.table(c, "flexible__local_acceleration")
        for i, sx in enumerate("MF"):
            a = ax[i, j]
            q = T[(T.sex == sx) & T.age.notna()]
            a.fill_between(q.age, q.ci95_lo, q.ci95_hi, color=S.col[c], alpha=.18, lw=0)
            a.plot(q.age, q.dlogh_spline, color=S.col[c], lw=2, label="spline")
            a.plot(q.age, q.dlogh_boxcox, ":", color=S.col[c], lw=1.8, label="Box-Cox")
            a.axhline(q.b_gompertz.iloc[0], color=INK, lw=.9, ls="--", label="Gompertz b")
            a.set_ylim(0, 0.35)
            if i == 0:
                a.set_title(S.label(c, True), fontsize=9, loc="left", color=INK)
            if i == 1:
                label_xy(a, "Age")
            if j == 0:
                label_xy(a, y=f"{SEX_LAB[sx]}: d log h / d age")
    ax[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
    save(fig, figdir, "09_local_acceleration_by_cohort")


def fig_sf_forest_by_sex(S, B, figdir):
    fig, ax = fig_axes(2, 4, 16, 9, sharex="col", sharey=True)
    key = lambda col: {(r.cohort, r.sex): getattr(r, col) for r in B.itertuples()}
    med = {}
    for c in S.names:
        M = S.table(c, "wholecurve__models")
        for sx in "MF":
            med[(c, sx)] = M[(M.sex == sx) & (M.model == SFG)].iloc[0].median_age_susceptible
    dt = key("doubling_years")
    dlo = {(r.cohort, r.sex): np.log(2) / r.b_ci_hi for r in B.itertuples()}
    dhi = {(r.cohort, r.sex): np.log(2) / r.b_ci_lo for r in B.itertuples()}
    cols = [("pi", key("pi_one_in"), key("pi_one_in_ci_lo"), key("pi_one_in_ci_hi"), "Susceptible fraction pi, 1 in ..."),
            ("b", key("b"), key("b_ci_lo"), key("b_ci_hi"), "Gompertz b (per year)"),
            ("doubling time", dt, dlo, dhi, "Doubling time of the hazard (years)"),
            ("median age (susceptible)", med, None, None, "Median age at onset, susceptible people")]
    for k, (t, v, lo, hi, xl) in enumerate(cols):
        for i, sx in enumerate("MF"):
            a = ax[i, k]
            one_sex_forest(a, S, sx, v, lo, hi)
            if k == 0:
                a.set_xscale("log")
            forest_axes(a, S, f"{SEX_LAB[sx]}: {t}", labels=(k == 0))
            if i == 1:
                label_xy(a, xl)
    save(fig, figdir, "10_sf_gompertz_parameters_forest")


def row_labels(S):
    return [(c, sx) for c in S.names for sx in "MF"], [f"{S.label(c)} {sx}" for c in S.names for sx in "MF"]


def heat(a, M, rows, cols, fmt="{:.1f}", vmax=None, cmap="RdBu_r"):
    vm = vmax or np.nanmax(np.abs(M))
    im = a.imshow(M, cmap=cmap, vmin=-vm, vmax=vm, aspect="auto")
    a.set_xticks(range(len(cols)))
    a.set_xticklabels(cols, fontsize=8, color=INK, rotation=30, ha="right")
    a.set_yticks(range(len(rows)))
    a.set_yticklabels(rows, fontsize=8, color=INK)
    a.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                a.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7.5, color="k" if abs(M[i, j]) < vm * 0.6 else "w")
    for s in a.spines.values():
        s.set_visible(False)
    return im


def fig_daic_by_sex(S, figdir):
    cols = [("dAIC_SFW", "SF-Weibull"), ("dAIC_BoxCox", "Box-Cox"), ("dAIC_spline", "monotone spline"), ("dAIC_PVF", "PVF frailty")]
    Ms = {}
    for sx in "MF":
        M = np.full((len(S.names), len(cols)), np.nan)
        for i, c in enumerate(S.names):
            alt = S.table(c, "flexible__alternative_specifications")
            r = alt[alt.sex == sx].iloc[0]
            for j, (k, _) in enumerate(cols):
                M[i, j] = r[k]
        Ms[sx] = M
    vm = max(np.nanmax(np.abs(Ms["M"])), np.nanmax(np.abs(Ms["F"])))
    fig, ax = fig_axes(1, 2, 12, 4.8, sharey=True)
    for j, sx in enumerate("MF"):
        im = heat(ax[0, j], Ms[sx], [S.label(c) for c in S.names], [c[1] for c in cols], vmax=vm)
        ax[0, j].set_title(f"{SEX_LAB[sx]}: AIC difference vs SF-Gompertz\n(negative: better than SF-Gompertz)", fontsize=10, loc="left", color=INK)
    fig.colorbar(im, ax=ax[0, :].tolist(), fraction=.03, pad=.03)
    save(fig, figdir, "11_dAIC_alternative_specifications")


def fig_rising_by_sex(S, figdir):
    wins = ["20-59", "25-59", "20-64", "20-69", "20-74", "40-59"]
    L = {sx: np.full((len(S.names), len(wins)), np.nan) for sx in "MF"}
    sl, slo, shi = {}, {}, {}
    for i, c in enumerate(S.names):
        T = S.table(c, "rising__power_vs_exponential")
        for sx in "MF":
            for j, w in enumerate(wins):
                q = T[(T.ages == w) & (T.sex == sx)]
                if len(q):
                    L[sx][i, j] = q.log10_LR_exp_vs_power.iloc[0]
                    if w == "20-59":
                        sl[(c, sx)], slo[(c, sx)], shi[(c, sx)] = q.slope_k_minus_1.iloc[0], q.slope_lo.iloc[0], q.slope_hi.iloc[0]
    fig, ax = fig_axes(2, 2, 13, 9.5)
    for j, sx in enumerate("MF"):
        one_sex_forest(ax[0, j], S, sx, sl, slo, shi)
        forest_axes(ax[0, j], S, f"{SEX_LAB[sx]}: rising limb 20-59, log-log slope (k - 1)", labels=(j == 0))
        label_xy(ax[0, j], "Slope of log incidence on log age (95% CI)")
    unify_x([ax[0, 0], ax[0, 1]])
    vm = max(np.nanmax(np.abs(L["M"])), np.nanmax(np.abs(L["F"])))
    for j, sx in enumerate("MF"):
        im = heat(ax[1, j], L[sx], [S.label(c) for c in S.names], wins, fmt="{:.1f}", vmax=vm)
        ax[1, j].set_title(f"{SEX_LAB[sx]}: log10 likelihood ratio, exponential vs power law\n(positive favours exponential), by age window", fontsize=9, loc="left", color=INK)
    fig.colorbar(im, ax=ax[1, :].tolist(), fraction=.03, pad=.03)
    fig.subplots_adjust(hspace=.5)
    save(fig, figdir, "12_rising_limb_overview")


def fig_lost_by_sex(S, figdir):
    fig, ax = fig_axes(2, 2, 12, 9, sharex="row")
    for r_, model in enumerate(["Gompertz", "Weibull"]):
        v, lo, hi = {}, {}, {}
        for c in S.names:
            T = S.table(c, "lostcases__summary")
            if T is None:
                continue
            for sx in "MF":
                q = T[(T.sex == sx) & (T.model == model)]
                if len(q):
                    v[(c, sx)], lo[(c, sx)], hi[(c, sx)] = q.N_lost.iloc[0], q.N_lost_ci_lo.iloc[0], q.N_lost_ci_hi.iloc[0]
        for j, sx in enumerate("MF"):
            a = ax[r_, j]
            one_sex_forest(a, S, sx, v, lo, hi)
            forest_axes(a, S, f"{SEX_LAB[sx]}: {model} extrapolation, N lost after the peak", labels=(j == 0))
            if r_ == 1:
                label_xy(a, "Cases lost after the peak (Poisson bootstrap 95% CI)")
    save(fig, figdir, "13_lost_cases_overview")
    fig, ax = fig_axes(1, 2, 12, 5, sharex=True, sharey=True)
    for j, sx in enumerate("MF"):
        a = ax[0, j]
        for i, c in enumerate(S.names):
            T = S.table(c, "lostcases__summary")
            for model, mk in [("Gompertz", "o"), ("Weibull", "^")]:
                q = T[(T.sex == sx) & (T.model == model)]
                if len(q):
                    a.plot(q.implied_completeness_pct.iloc[0], -i, mk, color=SEX_COL[sx], mec=BG, ms=8)
        forest_axes(a, S, f"{SEX_LAB[sx]}: implied completeness (circle: Gompertz, triangle: Weibull)", labels=(j == 0))
        label_xy(a, "% of expected post-peak cases observed")
    save(fig, figdir, "14_implied_completeness")


def fig_c9(S, figdir):
    v, lo, hi = {}, {}, {}
    for i, c in enumerate(S.names):
        T = S.table(c, "genotype__c9_bootstrap")
        if T is None:
            continue
        q = T[(T.model == SFG) & T.statistic.str.contains("shift")]
        if len(q):
            v[i], lo[i], hi[i] = q.estimate.iloc[0], q.ci_lo.iloc[0], q.ci_hi.iloc[0]
    if not v:
        return
    fig, ax = fig_axes(1, 1, 7, 4.6)
    a = ax[0, 0]
    for i in v:
        a.plot([lo[i], hi[i]], [-i, -i], color=S.col[S.names[i]], lw=2)
        a.plot(v[i], -i, "o", color=S.col[S.names[i]], ms=7, mec=BG, zorder=3)
    a.axvline(0, color=INK, lw=1, ls="--")
    forest_axes(a, S, "C9orf72 versus WT: shift in years (SF-Gompertz, common b), bootstrap 95% CI")
    label_xy(a, "Shift in years, as stored in genotype__c9_bootstrap.csv")
    save(fig, figdir, "15_c9orf72_shift")


# ----------------------------------------------------------------------------- figures with both sexes in the same plot
def fig_incidence(S, R, figdir):
    fig, ax = fig_axes(1, 3, 15, 4.8, sharey=True)
    for j, sx in enumerate("MF"):
        a = ax[0, j]
        a.set_yscale("log")
        for c in S.names:
            lo, n, E = S.ds(c, sx)
            k = n > 0
            a.plot(lo[k] + 2.5, n[k] / E[k] * 1e5, S.mk[c], color=S.col[c], mec=BG, ms=5, alpha=.85)
            a.plot(AGES, hazard(SFG, R[(c, sx)]["sfg"]["x"], AGES) * 1e5, color=S.col[c], lw=1.8)
        a.set_title(f"{SEX_LAB[sx]}: observed and SF-Gompertz", fontsize=10, loc="left", color=INK)
        label_xy(a, "Age at onset")
    a = ax[0, 2]
    a.set_yscale("log")
    for c in S.names:
        for sx, ls in [("M", "-"), ("F", "--")]:
            a.plot(AGES, hazard(SFG, R[(c, sx)]["sfg"]["x"], AGES) * 1e5, ls, color=S.col[c], lw=1.8)
    a.set_title("Fitted curves, men (solid) and women (dashed)", fontsize=10, loc="left", color=INK)
    label_xy(a, "Age at onset")
    ax[0, 0].set_ylabel("Incidence per 100,000 person-years", color=INK, fontsize=9)
    ax[0, 0].set_ylim(0.01, 30)
    cohort_legend(ax[0, 0], S, loc="lower right")
    save(fig, figdir, "01_incidence_all_cohorts")


def fig_incidence_grid(S, R, figdir):
    n = len(S.names)
    nc = 3
    nr = int(np.ceil(n / nc))
    fig, ax = fig_axes(nr, nc, 4.6 * nc, 3.7 * nr, sharex=True, sharey=True)
    for i, c in enumerate(S.names):
        a = ax[i // nc, i % nc]
        a.set_yscale("log")
        for sx in "MF":
            lo, nn, E = S.ds(c, sx)
            k = nn > 0
            a.plot(lo[k] + 2.5, nn[k] / E[k] * 1e5, "o", color=SEX_COL[sx], mec=BG, ms=5)
            a.plot(AGES, hazard(SFG, R[(c, sx)]["sfg"]["x"], AGES) * 1e5, color=SEX_COL[sx], lw=2, label=f"{SEX_LAB[sx]} SF-Gompertz")
            b = R[(c, sx)]["bc_own"]
            h = np.exp(b["x"][0] + b["x"][1] * boxcox(b["p"])(TG))
            hp = pop_from_h(h, expit(b["x"][2]))
            a.plot(AGES, np.interp(AGES, TG, hp) * 1e5, ":", color=SEX_COL[sx], lw=2, label=f"{SEX_LAB[sx]} Box-Cox")
        a.set_ylim(0.01, 30)
        a.set_title(S.label(c, True), fontsize=10, loc="left", color=INK)
        if i // nc == nr - 1:
            label_xy(a, "Age at onset")
        if i % nc == 0:
            label_xy(a, y="Incidence per 100,000 py")
    ax[0, 0].legend(frameon=False, fontsize=7, loc="lower right")
    for j in range(n, nr * nc):
        ax[j // nc, j % nc].set_visible(False)
    save(fig, figdir, "02_incidence_by_cohort_grid")


def fig_p_forest(S, figdir):
    com = S.table("comparison", "comparison__boxcox_common_p")
    fig, ax = fig_axes(1, 1, 8.5, 6.2)
    a = ax[0, 0]
    rows = []
    for c in S.names:
        alt = S.table(c, "flexible__alternative_specifications")
        for sx in "MF":
            r = alt[alt.sex == sx].iloc[0]
            rows.append((c, sx, r.boxcox_p, r.boxcox_p_lo, r.boxcox_p_hi))
    y, labs, ticks = 0, [], []
    for c in S.names:
        for sx in "MF":
            r = [x for x in rows if x[0] == c and x[1] == sx][0]
            a.plot([r[3], r[4]], [y, y], color=SEX_COL[sx], lw=2)
            a.plot(r[2], y, "o" if sx == "M" else "s", color=SEX_COL[sx], ms=7, mec=BG, zorder=3)
            ticks.append(y)
            labs.append(f"{S.label(c)}  {SEX_LAB[sx]}")
            y -= 1
        if com is not None:
            q = com[com.comparison.str.startswith(c + ":")]
            if len(q):
                q = q.iloc[0]
                a.plot([q.ci_lo, q.ci_hi], [y, y], color=INK, lw=2)
                a.plot(q.common_p, y, "D", color=INK, ms=7, mec=BG, zorder=3)
                ticks.append(y)
                labs.append(f"{S.label(c)}  men + women")
                y -= 1
        y -= 0.5
    if com is not None and (com.comparison == "all cohorts and sexes").any():
        q = com[com.comparison == "all cohorts and sexes"].iloc[0]
        a.axvspan(q.ci_lo, q.ci_hi, color="#999", alpha=.18, lw=0)
        a.axvline(q.common_p, color="#555", lw=1.2)
        a.text(q.common_p, 0.9, f"all cohorts and sexes: p = {q.common_p:.2f} ({q.ci_lo:.2f} to {q.ci_hi:.2f})", fontsize=8, color=INK, ha="center", va="bottom")
    for v, t in [(0, "Weibull"), (1, "Gompertz")]:
        a.axvline(v, color=INK, lw=1, ls="--")
        a.text(v, y + 0.2, t, fontsize=8, color=INK, ha="center", va="top")
    a.set_yticks(ticks)
    a.set_yticklabels(labs, fontsize=8, color=INK)
    a.grid(axis="y", visible=False)
    a.set_ylim(y - 0.8, 1.6)
    label_xy(a, "Box-Cox exponent p (profile likelihood 95% interval)")
    a.set_title("Box-Cox exponent by cohort and sex", fontsize=10, loc="left", color=INK)
    save(fig, figdir, "05_boxcox_p_forest")


def fig_beta(S, R, A, p_common, figdir):
    fig, ax = fig_axes(2, 2, 12.5, 9)
    for k, (tag, ttl) in enumerate([("common", f"beta at the pooled exponent p = {p_common:.2f}"), ("own", "beta at each cohort's own p")]):
        a = ax[0, k]
        T = A[A.reference_p == tag]
        v = {(r.cohort, r.sex): r.beta for r in T.itertuples()}
        lo = {(r.cohort, r.sex): r.beta_ci_lo for r in T.itertuples()}
        hi = {(r.cohort, r.sex): r.beta_ci_hi for r in T.itertuples()}
        sex_forest(a, S, v, lo, hi)
        forest_axes(a, S, ttl)
        label_xy(a, "beta (profile likelihood 95% interval, p fixed)")
        if tag == "own":
            for i, c in enumerate(S.names):
                for sx in "MF":
                    p = T[(T.cohort == c) & (T.sex == sx)].p.iloc[0]
                    a.text(a.get_xlim()[1], ypos(i, sx), f" p={p:.2f}", fontsize=6.5, color=SEX_COL[sx], va="center", clip_on=False)
    sex_legend(ax[0, 0], loc="lower right")
    for j, sx in enumerate("MF"):
        a = ax[1, j]
        for c in S.names:
            path = R[(c, sx)]["bc_path"]
            ps = sorted(path)
            a.plot(ps, [path[q][0][1] for q in ps], color=S.col[c], lw=2)
            pb = R[(c, sx)]["bc_own"]
            a.plot(pb["p"], pb["x"][1], S.mk[c], color=S.col[c], mec=BG, ms=8, zorder=3)
        a.axvline(p_common, color=INK, lw=1, ls="--")
        a.set_title(f"{SEX_LAB[sx]}: beta as a function of p (marker = best p)", fontsize=10, loc="left", color=INK)
        label_xy(a, "p  (0 = Weibull, 1 = Gompertz)", "beta" if j == 0 else None)
    cohort_legend(ax[1, 0], S, loc="upper right", years=False)
    fig.tight_layout()
    save(fig, figdir, "07_boxcox_beta")


def fig_local_acc(S, figdir):
    fig, ax = fig_axes(1, 2, 12, 4.8, sharey=True)
    for j, sx in enumerate("MF"):
        a = ax[0, j]
        for c in S.names:
            T = S.table(c, "flexible__local_acceleration")
            T = T[(T.sex == sx) & T.age.notna()]
            a.fill_between(T.age, T.ci95_lo, T.ci95_hi, color=S.col[c], alpha=.10, lw=0)
            a.plot(T.age, T.dlogh_spline, color=S.col[c], lw=2, marker=S.mk[c], ms=4, mec=BG)
        a.set_title(f"{SEX_LAB[sx]}: d log h / d age (monotone spline, bootstrap 95% band)", fontsize=9, loc="left", color=INK)
        label_xy(a, "Age")
        a.set_ylim(0, 0.35)
    ax[0, 0].set_ylabel("d log h / d age (per year)", color=INK, fontsize=9)
    cohort_legend(ax[0, 0], S, loc="upper right", years=False)
    save(fig, figdir, "08_local_acceleration_overlay")
    nc = 3
    nr = int(np.ceil(len(S.names) / nc))
    fig, ax = fig_axes(nr, nc, 4.6 * nc, 3.5 * nr, sharex=True, sharey=True)
    for i, c in enumerate(S.names):
        a = ax[i // nc, i % nc]
        T = S.table(c, "flexible__local_acceleration")
        for sx in "MF":
            q = T[(T.sex == sx) & T.age.notna()]
            a.fill_between(q.age, q.ci95_lo, q.ci95_hi, color=SEX_COL[sx], alpha=.18, lw=0)
            a.plot(q.age, q.dlogh_spline, color=SEX_COL[sx], lw=2, label=SEX_LAB[sx])
            a.plot(q.age, q.dlogh_boxcox, ":", color=SEX_COL[sx], lw=1.6)
            a.axhline(q.b_gompertz.iloc[0], color=SEX_COL[sx], lw=.8, ls="--")
        a.set_ylim(0, 0.35)
        a.set_title(S.label(c, True), fontsize=10, loc="left", color=INK)
        if i // nc == nr - 1:
            label_xy(a, "Age")
        if i % nc == 0:
            label_xy(a, y="d log h / d age")
    ax[0, 0].legend(frameon=False, fontsize=7, title="solid: spline, dotted: Box-Cox, dashed: Gompertz b", title_fontsize=6.5)
    for j in range(len(S.names), nr * nc):
        ax[j // nc, j % nc].set_visible(False)
    save(fig, figdir, "09_local_acceleration_by_cohort")


def fig_sf_forest(S, B, figdir):
    fig, ax = fig_axes(1, 4, 16, 5.2, sharey=True)
    key = lambda col: {(r.cohort, r.sex): getattr(r, col) for r in B.itertuples()}
    med = {}
    for c in S.names:
        M = S.table(c, "wholecurve__models")
        for sx in "MF":
            r = M[(M.sex == sx) & (M.model == SFG)].iloc[0]
            med[(c, sx)] = r.median_age_susceptible
    sex_forest(ax[0, 0], S, key("pi_one_in"), key("pi_one_in_ci_lo"), key("pi_one_in_ci_hi"))
    ax[0, 0].set_xscale("log")
    label_xy(ax[0, 0], "Susceptible fraction pi, 1 in ...")
    sex_forest(ax[0, 1], S, key("b"), key("b_ci_lo"), key("b_ci_hi"))
    label_xy(ax[0, 1], "Gompertz b (per year)")
    sex_forest(ax[0, 2], S, key("doubling_years"), {(r.cohort, r.sex): np.log(2) / r.b_ci_hi for r in B.itertuples()},
               {(r.cohort, r.sex): np.log(2) / r.b_ci_lo for r in B.itertuples()})
    label_xy(ax[0, 2], "Doubling time of the hazard (years)")
    sex_forest(ax[0, 3], S, med)
    label_xy(ax[0, 3], "Median age at onset among susceptible people")
    for k, t in enumerate(["pi", "b", "doubling time", "median age (susceptible)"]):
        forest_axes(ax[0, k], S, f"SF-Gompertz: {t}", labels=(k == 0))
    sex_legend(ax[0, 0], loc="lower right")
    save(fig, figdir, "10_sf_gompertz_parameters_forest")


def fig_daic(S, figdir):
    keys, rows = row_labels(S)
    cols = [("dAIC_SFW", "SF-Weibull"), ("dAIC_BoxCox", "Box-Cox"), ("dAIC_spline", "monotone spline"), ("dAIC_PVF", "PVF frailty")]
    M = np.full((len(keys), len(cols)), np.nan)
    for i, (c, sx) in enumerate(keys):
        alt = S.table(c, "flexible__alternative_specifications")
        r = alt[alt.sex == sx].iloc[0]
        for j, (k, _) in enumerate(cols):
            M[i, j] = r[k]
    fig, ax = fig_axes(1, 1, 6.5, 7)
    im = heat(ax[0, 0], M, rows, [c[1] for c in cols])
    ax[0, 0].set_title("AIC difference relative to SF-Gompertz\n(negative: better than SF-Gompertz)", fontsize=10, loc="left", color=INK)
    fig.colorbar(im, ax=ax[0, 0], fraction=.04, pad=.03)
    save(fig, figdir, "11_dAIC_alternative_specifications")


def fig_rising(S, figdir):
    wins = ["20-59", "25-59", "20-64", "20-69", "20-74", "40-59"]
    keys, rows = row_labels(S)
    L = np.full((len(keys), len(wins)), np.nan)
    sl, slo, shi = {}, {}, {}
    for i, (c, sx) in enumerate(keys):
        T = S.table(c, "rising__power_vs_exponential")
        for j, w in enumerate(wins):
            q = T[(T.ages == w) & (T.sex == sx)]
            if len(q):
                L[i, j] = q.log10_LR_exp_vs_power.iloc[0]
                if w == "20-59":
                    sl[(c, sx)], slo[(c, sx)], shi[(c, sx)] = q.slope_k_minus_1.iloc[0], q.slope_lo.iloc[0], q.slope_hi.iloc[0]
    fig, ax = fig_axes(1, 2, 14, 7, gridspec_kw=dict(width_ratios=[1, 1.15]))
    sex_forest(ax[0, 0], S, sl, slo, shi)
    forest_axes(ax[0, 0], S, "Rising limb 20-59: log-log slope (k - 1)")
    label_xy(ax[0, 0], "Slope of log incidence on log age (95% CI)")
    sex_legend(ax[0, 0], loc="lower right")
    im = heat(ax[0, 1], L, rows, wins, fmt="{:.1f}")
    ax[0, 1].set_title("log10 likelihood ratio, exponential vs power law\n(positive favours exponential), by age window", fontsize=10, loc="left", color=INK)
    fig.colorbar(im, ax=ax[0, 1], fraction=.04, pad=.03)
    save(fig, figdir, "12_rising_limb_overview")


def fig_lost(S, figdir):
    fig, ax = fig_axes(1, 2, 13, 5.6, sharey=True)
    for j, model in enumerate(["Gompertz", "Weibull"]):
        a = ax[0, j]
        v, lo, hi = {}, {}, {}
        for c in S.names:
            T = S.table(c, "lostcases__summary")
            if T is None:
                continue
            for sx in "MF":
                q = T[(T.sex == sx) & (T.model == model)]
                if len(q):
                    v[(c, sx)], lo[(c, sx)], hi[(c, sx)] = q.N_lost.iloc[0], q.N_lost_ci_lo.iloc[0], q.N_lost_ci_hi.iloc[0]
        sex_forest(a, S, v, lo, hi)
        forest_axes(a, S, f"{model} extrapolated from the rising limb: N lost after the peak", labels=(j == 0))
        label_xy(a, "Cases lost after the peak (Poisson bootstrap 95% CI)")
    sex_legend(ax[0, 0], loc="lower right")
    save(fig, figdir, "13_lost_cases_overview")
    fig, ax = fig_axes(1, 1, 7, 5.6)
    a = ax[0, 0]
    for i, c in enumerate(S.names):
        T = S.table(c, "lostcases__summary")
        for sx in "MF":
            for model, mk in [("Gompertz", "o"), ("Weibull", "^")]:
                q = T[(T.sex == sx) & (T.model == model)]
                if len(q):
                    a.plot(q.implied_completeness_pct.iloc[0], ypos(i, sx), mk, color=SEX_COL[sx], mec=BG, ms=7)
    forest_axes(a, S, "Implied completeness after the peak (circle: Gompertz, triangle: Weibull)")
    label_xy(a, "% of expected post-peak cases observed")
    sex_legend(a, loc="lower right")
    save(fig, figdir, "14_implied_completeness")


# ----------------------------------------------------------------------------- Word tables for the paper
def _num(x, nd):
    t = f"{x:.{nd}f}"
    return t.lstrip("-") if float(t) == 0 else t      # no "-0.00"


def _fmt(x, nd=2):
    return "—" if x is None or pd.isna(x) else _num(x, nd)


def _ci(est, lo, hi, nd=2, one_in=False):
    """'est (lo–hi)'; one_in formats as thousands-separated integers."""
    f = (lambda x: f"{x:,.0f}") if one_in else (lambda x: _num(x, nd))
    if est is None or pd.isna(est):
        return "—"
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
        return f(est)
    return f"{f(est)} ({f(lo)}–{f(hi)})"


def overview_document(S, R, A, B, p_common, out):
    """paper-ready tables with all cohorts, men and women in separate rows, as one Word file."""
    from .paper_tables import Doc, fmt_p

    SX = {"M": "Men", "F": "Women"}
    d = Doc("All cohorts: paper-ready tables by cohort and sex")
    coh_lab = {c: S.label(c, True) for c in S.names}

    def rows_for(fn):
        out_rows = []
        for c in S.names:
            for k, sx in enumerate("MF"):
                r = fn(c, sx)
                if r is None:
                    continue
                out_rows.append({"Cohort": coh_lab[c] if k == 0 else "", "Sex": SX[sx], **r})
        return pd.DataFrame(out_rows)

    def cols(df):
        return [(c, c, None) for c in df.columns]

    alt = {c: S.table(c, "flexible__alternative_specifications") for c in S.names}
    mod = {c: S.table(c, "wholecurve__models") for c in S.names}
    A_ = A.set_index(["cohort", "sex", "reference_p"])
    B_ = B.set_index(["cohort", "sex"])

    # Table 1: characteristics
    T1 = S.table("comparison", "comparison__table1_characteristics")
    if T1 is not None:
        T1 = T1.rename(columns={c: S.label(c, True) for c in S.names}).rename(columns={"characteristic": ""})
        d.table(T1, cols(T1), "Characteristics of the patients by cohort.", "main")

    # Table 2: SF-Gompertz
    def t2(c, sx):
        a = alt[c][alt[c].sex == sx].iloc[0]
        m = mod[c][(mod[c].sex == sx) & (mod[c].model == SFG)].iloc[0]
        b = B_.loc[(c, sx)]
        return {"Cases, n": f"{int(a.cases):,}",
                "Susceptible fraction, 1 in N (95% CI)": _ci(b.pi_one_in, b.pi_one_in_ci_lo, b.pi_one_in_ci_hi, one_in=True),
                "Gompertz b, per year (95% CI)": _ci(b.b, b.b_ci_lo, b.b_ci_hi, 3),
                "Doubling time, years (95% CI)": _ci(np.log(2) / b.b, np.log(2) / b.b_ci_hi, np.log(2) / b.b_ci_lo, 1),
                "Median age, susceptible people": _fmt(m.median_age_susceptible, 1),
                "AIC": _fmt(m.AIC, 1)}
    T2 = rows_for(t2)
    d.table(T2, cols(T2), "Susceptible-fraction Gompertz model fitted to the whole incidence curve, by cohort and sex. 95% confidence intervals from the profile likelihood.", "main")

    # Table 3: Box-Cox
    def t3(c, sx):
        a = alt[c][alt[c].sex == sx].iloc[0]
        o, k = A_.loc[(c, sx, "own")], A_.loc[(c, sx, "common")]
        return {"p (95% CI)": _ci(a.boxcox_p, a.boxcox_p_lo, a.boxcox_p_hi, 2),
                "beta at own p (95% CI)": _ci(o.beta, o.beta_ci_lo, o.beta_ci_hi, 2),
                f"beta at pooled p = {p_common:.2f} (95% CI)": _ci(k.beta, k.beta_ci_lo, k.beta_ci_hi, 2),
                "alpha at own p": _fmt(o.alpha, 2),
                "Susceptible fraction, 1 in N": f"{a.pi_one_in_BoxCox:,.0f}",
                "AIC difference vs SF-Gompertz": _fmt(a.dAIC_BoxCox, 1)}
    T3 = rows_for(t3)
    d.table(T3, cols(T3), "Box-Cox hazard, log h = alpha + beta (t^p - 1)/p, within the susceptible fraction (p = 0 Weibull, p = 1 Gompertz). "
            "beta has a different meaning for each p, so betas are comparable across cohorts at the pooled p. Profile-likelihood 95% intervals; "
            "beta intervals are conditional on p.", "main",
            note="p: Box-Cox exponent from the profile likelihood on the grid of the analysis.")

    # Table 4: alternative specifications
    def t4(c, sx):
        a = alt[c][alt[c].sex == sx].iloc[0]
        return {"1 in N, SF-Gompertz": f"{a.pi_one_in_SF_Gompertz:,.0f}", "SF-Weibull": f"{a.pi_one_in_SF_Weibull:,.0f}",
                "Box-Cox": f"{a.pi_one_in_BoxCox:,.0f}", "Spline": f"{a.pi_one_in_spline:,.0f}", "PVF frailty": f"{a.pi_one_in_PVF:,.0f}",
                "dAIC SF-Weibull": _fmt(a.dAIC_SFW, 1), "dAIC Box-Cox": _fmt(a.dAIC_BoxCox, 1),
                "dAIC spline": _fmt(a.dAIC_spline, 1), "dAIC PVF": _fmt(a.dAIC_PVF, 1)}
    T4 = rows_for(t4)
    d.table(T4, cols(T4), "Susceptible fraction (1 in N) and AIC difference relative to SF-Gompertz under alternative specifications of the hazard "
            "(negative AIC difference: better than SF-Gompertz).", "main")

    # Table 5: cumulative risk
    def t5(c, sx):
        T = S.table(c, "wholecurve__cumulative_risk")
        if T is None:
            return None
        r = {}
        for age in (60, 70, 75, 80, 85):
            q = T[T.age == age]
            if len(q):
                r[f"By age {age}, %"] = _fmt(q[f"cumulative_risk_pct_{sx}"].iloc[0], 2)
        return r
    T5 = rows_for(t5)
    d.table(T5, cols(T5), "Cumulative risk of ALS (%) by age, from the SF-Gompertz curve, by cohort and sex.", "main")

    # S1: common p
    T = S.table("comparison", "comparison__boxcox_common_p")
    if T is not None:
        T = T.copy()
        for c in S.names:
            T["comparison"] = T["comparison"].str.replace(c, S.label(c), regex=False)
        T6 = pd.DataFrame({"Comparison": T.comparison, "Common p (95% CI)": [_ci(a, b_, c_, 2) for a, b_, c_ in zip(T.common_p, T.ci_lo, T.ci_hi)],
                           "LR": [_fmt(x, 2) for x in T.LR], "df": T.df, "p, heterogeneity": [fmt_p(x) for x in T.p_heterogeneity]})
        d.table(T6, cols(T6), "Common Box-Cox exponent: men versus women within each cohort, and all cohorts and sexes.")

    # S2: rising limb
    wins = ["20-59", "25-59", "20-64", "20-69", "20-74", "40-59"]
    rr = []
    for c in S.names:
        T = S.table(c, "rising__power_vs_exponential")
        for w in wins:
            for k, sx in enumerate("MF"):
                q = T[(T.ages == w) & (T.sex == sx)]
                if len(q):
                    q = q.iloc[0]
                    rr.append({"Cohort": coh_lab[c] if (w == wins[0] and k == 0) else "", "Ages": w, "Sex": SX[sx], "Cases, n": f"{int(q.cases):,}",
                               "Log-log slope k-1 (95% CI)": _ci(q.slope_k_minus_1, q.slope_lo, q.slope_hi, 2),
                               "Gompertz b (95% CI)": _ci(q.b, q.b_lo, q.b_hi, 3), "Doubling time, years": _fmt(q.doubling_years, 1),
                               "log10 LR, exponential vs power": _fmt(q.log10_LR_exp_vs_power, 2)})
    if rr:
        T7 = pd.DataFrame(rr)
        d.table(T7, cols(T7), "Rising limb of the incidence curve: power-law slope and exponential (Gompertz) rate by age window "
                "(positive log10 likelihood ratio favours the exponential).", note="Intervals as computed by the rising-limb analysis.")

    # S3: lost cases
    rr = []
    for c in S.names:
        T = S.table(c, "lostcases__summary")
        if T is None:
            continue
        first = True
        for sx in "MF":
            for model in ("Gompertz", "Weibull"):
                q = T[(T.sex == sx) & (T.model == model)]
                if len(q):
                    q = q.iloc[0]
                    rr.append({"Cohort": coh_lab[c] if first else "", "Sex": SX[sx], "Model": model, "Peak age": _fmt(q.peak_age, 1),
                               "Observed after peak, n": f"{q.observed_post_peak:,.0f}", "Expected after peak, extrapolated": f"{q.expected_post_peak_extrapolated:,.0f}",
                               "Cases lost (95% CI)": _ci(q.N_lost, q.N_lost_ci_lo, q.N_lost_ci_hi, one_in=True),
                               "Implied completeness, %": _fmt(q.implied_completeness_pct, 1)})
                    first = False
    if rr:
        T8 = pd.DataFrame(rr)
        d.table(T8, cols(T8), "Cases lost after the peak of the incidence curve, estimated by extrapolating the rising limb (Poisson bootstrap intervals).")

    # S4: local acceleration
    def t9(c, sx):
        T = S.table(c, "flexible__local_acceleration")
        if T is None:
            return None
        r = {}
        for age in (40, 60, 80):
            q = T[(T.sex == sx) & (T.age == age)]
            if len(q):
                q = q.iloc[0]
                r[f"Age {age}: spline (95% band)"] = _ci(q.dlogh_spline, q.ci95_lo, q.ci95_hi, 3)
                r[f"Age {age}: Box-Cox"] = _fmt(q.dlogh_boxcox, 3)
        q = T[T.sex == sx]
        if len(q):
            r["Gompertz b"] = _fmt(q.b_gompertz.iloc[0], 3)
        return r
    T9 = rows_for(t9)
    if len(T9):
        d.table(T9, cols(T9), "Local acceleration of the hazard, d log h / d age (per year), from a monotone spline (bootstrap 95% band) and the Box-Cox model.")

    # S5: observed incidence per age class, one table per sex
    for sx in "MF":
        base = None
        for c in S.names:
            T = S.table(c, "descriptive__incidence_by_age_sex")
            lo_min, hi = S.age_ranges.get(c, S.age_range)
            T = T[(T.age_class_from >= lo_min) & (T.age_class_from <= hi - 4)]
            v = T.set_index("age_class")[f"incidence_per_100k_{sx}"].map(lambda x: f"{x:.2f}" if x < 1 else f"{x:.1f}")
            base = pd.DataFrame({"Age class": v.index, coh_lab[c]: v.values}) if base is None else base.merge(
                pd.DataFrame({"Age class": v.index, coh_lab[c]: v.values}), on="Age class", how="outer")
        if base is not None:
            d.table(base, cols(base), f"Observed incidence per 100,000 person-years by age class, {SX[sx].lower()}.")

    # S6: C9orf72
    rr = []
    for c in S.names:
        T = S.table(c, "genotype__c9_bootstrap")
        if T is None:
            continue
        for k, q in enumerate(T.itertuples()):
            rr.append({"Cohort": coh_lab[c] if k == 0 else "", "Model": q.model, "Statistic": q.statistic, "Estimate (bootstrap 95% CI)": _ci(q.estimate, q.ci_lo, q.ci_hi, 2)})
    if rr:
        T10 = pd.DataFrame(rr)
        d.table(T10, cols(T10), "C9orf72 carriers versus wild type: shift of the incidence curve (bootstrap intervals).")

    path = os.path.join(out, "overview_paper_tables.docx")
    d.save(path)
    return path


# ----------------------------------------------------------------------------- entry points
def _inputs_mtime(S):
    files = [os.path.join(S.out, "comparison", "tables", "comparison__boxcox_common_p.csv")]
    for c in S.names:
        files += [os.path.join(S.out, c, "tables", f"{t}.csv") for t in Store.NEEDED]
    return max((os.path.getmtime(f) for f in files if os.path.exists(f)), default=0)


def run(output, out=None, age_range=(15, 94), age_ranges=None, workers=0, force=False):
    """Build every cross-cohort figure and table from the tables in `output`.
    age_ranges: optional {cohort name: (lo, hi)} (the age_range of each cohort in the config)."""
    import pickle
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")
    out = out or os.path.join(output, "overview")
    figdir, tabdir = os.path.join(out, "figures"), os.path.join(out, "tables")
    os.makedirs(figdir, exist_ok=True)
    os.makedirs(tabdir, exist_ok=True)
    S = Store(output, tuple(age_range), age_ranges)
    if len(S.names) == 0:
        log.warning("overview: no cohort with the tables needed in %s", output)
        return None
    log.info("overview: cohorts %s", ", ".join(S.names))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    cache = os.path.join(tabdir, "refit_cache.pkl")
    R = None
    if os.path.exists(cache) and not force and os.path.getmtime(cache) >= _inputs_mtime(S):
        try:
            with open(cache, "rb") as f:
                R, p_common, names = pickle.load(f)
            if names != S.names:
                R = None
        except Exception:
            R = None
        if R is not None:
            log.info("overview: refit loaded from cache (use --force overview to recompute)")
    if R is None:
        R, p_common = refit(S, workers)
        with open(cache, "wb") as f:
            pickle.dump((R, p_common, S.names), f)
    check_refit(S, R)
    A, B = summary_tables(S, R, p_common, tabdir)
    figdir_sex = os.path.join(out, "figures_by_sex")
    os.makedirs(figdir_sex, exist_ok=True)
    both = [("03", lambda d: fig_shape(S, R, d)), ("04", lambda d: fig_cumrisk(S, d)), ("06", lambda d: fig_profiles(S, d)), ("15", lambda d: fig_c9(S, d))]
    together = [("01", lambda d: fig_incidence(S, R, d)), ("02", lambda d: fig_incidence_grid(S, R, d)),
                ("05", lambda d: fig_p_forest(S, d)), ("07", lambda d: fig_beta(S, R, A, p_common, d)),
                ("08-09", lambda d: fig_local_acc(S, d)), ("10", lambda d: fig_sf_forest(S, B, d)), ("11", lambda d: fig_daic(S, d)),
                ("12", lambda d: fig_rising(S, d)), ("13-14", lambda d: fig_lost(S, d))]
    by_sex = [("01", lambda d: fig_incidence_by_sex(S, R, d)), ("02", lambda d: fig_incidence_grid_by_sex(S, R, d)),
              ("05", lambda d: fig_p_forest_by_sex(S, d)), ("07", lambda d: fig_beta_by_sex(S, R, A, p_common, d)),
              ("08-09", lambda d: fig_local_acc_by_sex(S, d)), ("10", lambda d: fig_sf_forest_by_sex(S, B, d)), ("11", lambda d: fig_daic_by_sex(S, d)),
              ("12", lambda d: fig_rising_by_sex(S, d)), ("13-14", lambda d: fig_lost_by_sex(S, d))]
    for folder, steps in [(figdir, together + both), (figdir_sex, by_sex + both)]:
        log.info("overview: figures in %s", folder)
        for tag, f in sorted(steps, key=lambda t: t[0]):
            try:
                f(folder)
            except Exception as e:      # one missing table must not stop the other figures
                plt.close("all")
                log.warning("overview: figure %s not made (%s: %s)", tag, type(e).__name__, e)
    try:
        overview_document(S, R, A, B, p_common, out)
    except Exception as e:
        log.warning("overview: Word tables not written (%s: %s)", type(e).__name__, e)
    log.info("overview: done, %s", out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="alscurve.overview", description="Figures that put all cohorts together, from the output tables")
    ap.add_argument("--output", default="output", help="output folder of alscurve (contains one folder per cohort)")
    ap.add_argument("--out", default=None, help="where to write (default: <output>/overview)")
    ap.add_argument("--age-range", nargs=2, type=int, default=[15, 94], help="age range used for the fits (default 15 94)")
    ap.add_argument("--workers", type=int, default=0, help="parallel processes for the refits (0 = CPUs minus one)")
    ap.add_argument("--force", action="store_true", help="refit even if the cache is up to date")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    run(a.output, a.out, tuple(a.age_range), None, a.workers, a.force)


if __name__ == "__main__":
    main()
