"""Stratified Box-Cox analysis, all cohorts together. Built only from the tables written by the `strata` step
(<cohort>/tables/strata__*.csv): no case data needed.

    python -m alscurve.strata_overview --output output_newcohorts

For each stratification (site of onset, genetics, ...), sex scope and scope (whole curve / rising limb):

  * common Box-Cox exponent of a stratum across cohorts: sum of the cohort profile curves (each cohort keeps its own
    alpha, beta and pi; only p is shared), with a likelihood-ratio test of heterogeneity between cohorts and of p = 1 / p = 0
  * test of equal p between strata, with p pooled over cohorts within each stratum (only cohorts that have both strata)

Output: <output>/strata_overview/{tables,figures} and strata_overview_results.xlsx
    figures/<stratification>/<sex>/single/     one panel per image: profile_<scope>_<stratum> (cohort profiles + pooled one),
                                               incidence_<stratum> (each cohort + pooled), forest_<scope> (subgroups on y, p on x)
    figures/<stratification>/<sex>/combined/   profiles_<scope>, incidence: the strata of that sex side by side
    figures/<stratification>/all_sexes/        forest_<scope> (all sexes), forest_by_cohort_<scope> (same estimates, cohorts on y)
"""
import argparse
import itertools
import logging
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .analyses.strata import SEX_NAME, STRAT_TITLE, _fmt_p, draw_forest, independent, stratum_colour
from .figures import BG, INK, plt, style
from .overview import MARKERS, PALETTE, SHORT

log = logging.getLogger("alscurve")
KEYS = ["stratification", "stratum", "sex", "scope"]


def _label(c):
    return SHORT.get(c, c.replace("_", " ").title())


def _load(out, cohorts=None):
    names = sorted(d for d in os.listdir(out) if os.path.exists(os.path.join(out, d, "tables", "strata__boxcox_profiles.csv"))
                   and d not in ("comparison", "overview", "joint", "strata_overview"))
    if cohorts:
        names = [c for c in names if c in cohorts]
    T = {}
    for k in ["boxcox_whole_curve", "boxcox_rising_limb", "boxcox_profiles", "incidence"]:
        T[k] = pd.concat([pd.read_csv(os.path.join(out, c, "tables", f"strata__{k}.csv")) for c in names
                          if os.path.exists(os.path.join(out, c, "tables", f"strata__{k}.csv"))], ignore_index=True)
    return names, T


def _profile(P, cohorts, strat, st, sx, scope):
    """{cohort: Series of the increase in -log L by p}."""
    d = P[(P.stratification == strat) & (P.stratum == st) & (P.sex == sx) & (P.scope == scope) & P.cohort.isin(cohorts)]
    return {c: g.set_index("p").delta_nll.sort_index() for c, g in d.groupby("cohort")}


def _sum(profiles):
    return sum(profiles.values()).dropna()


def _est(S):
    ok = S.index[S <= S.min() + 1.92]
    at = lambda q: float(S.iloc[int(np.argmin(np.abs(S.index.values - q)))])
    return dict(common_p=float(S.idxmin()), ci_lo=float(ok.min()), ci_hi=float(ok.max()),
                P_value_vs_Gompertz_p1=float(chi2.sf(2 * (at(1.0) - S.min()), 1)),
                P_value_vs_Weibull_p0=float(chi2.sf(2 * (at(0.0) - S.min()), 1)))


def common_p_tables(names, T):
    P = T["boxcox_profiles"]
    rows, pooled = [], {}
    for keys, g in P.groupby(KEYS):
        strat, st, sx, scope = keys
        pr = _profile(P, names, *keys)
        S = _sum(pr)
        e = _est(S)
        k = len(pr)
        # heterogeneity: each cohort's profile is already an increase over its own minimum, so LR = 2 * min of the sum
        lr = 2 * float(S.min())
        rows.append(dict(stratification=strat, stratum=st, sex=sx, scope=scope, n_cohorts=k, cohorts=" / ".join(_label(c) for c in pr),
                         **e, LR_heterogeneity_between_cohorts=lr if k > 1 else np.nan, df=k - 1,
                         P_value_heterogeneity_between_cohorts=float(chi2.sf(lr, k - 1)) if k > 1 else np.nan))
        pooled[keys] = S
    return pd.DataFrame(rows), pooled


def strata_difference(names, T):
    P = T["boxcox_profiles"]
    rows = []
    for (strat, sx, scope), g in P.groupby(["stratification", "sex", "scope"]):
        sts = independent(dict.fromkeys(g.stratum))
        groups = [(list(c), f"{c[0]} vs {c[1]}") for c in itertools.combinations(sts, 2)]
        if len(sts) > 2:
            groups.append((sts, "all strata"))
        for sel, lab in groups:
            prs = {s: _profile(P, names, strat, s, sx, scope) for s in sel}
            common = set.intersection(*[set(p) for p in prs.values()])
            if not common:
                continue
            Ss = {s: _sum({c: prs[s][c] for c in common}) for s in sel}
            Tt = sum(Ss.values())
            lr = 2 * (float(Tt.min()) - sum(float(v.min()) for v in Ss.values()))
            e = dict(p_by_stratum="; ".join(f"{s} {float(Ss[s].idxmin()):.2f}" for s in sel))
            rows.append(dict(stratification=strat, sex=sx, scope=scope, comparison=lab, cohorts=" / ".join(_label(c) for c in sorted(common)),
                             n_cohorts=len(common), **e, common_p=float(Tt.idxmin()), LR=lr, df=len(sel) - 1,
                             P_value_equal_p_between_strata=float(chi2.sf(lr, len(sel) - 1))))
    return pd.DataFrame(rows)


def forest_data(names, T, common):
    rows = []
    for scope, W in [("whole_curve", T["boxcox_whole_curve"])]:
        for r in W.itertuples():
            rows.append(dict(cohort=r.cohort, stratification=r.stratification, stratum=r.stratum, sex=r.sex, scope=scope,
                             cases=r.cases, p=r.boxcox_p, ci_lo=r.ci_lo, ci_hi=r.ci_hi, P_value_vs_Gompertz_p1=r.P_value_vs_Gompertz_p1,
                             P_value_vs_Weibull_p0=r.P_value_vs_Weibull_p0))
    for r in T["boxcox_rising_limb"].itertuples():
        rows.append(dict(cohort=r.cohort, stratification=r.stratification, stratum=r.stratum, sex=r.sex, scope=f"rising_{r.window}",
                         cases=r.cases, p=r.boxcox_p, ci_lo=r.ci_lo, ci_hi=r.ci_hi, P_value_vs_Gompertz_p1=r.P_value_vs_Gompertz_p1,
                         P_value_vs_Weibull_p0=r.P_value_vs_Weibull_p0))
    for r in common.itertuples():
        rows.append(dict(cohort="ALL COHORTS (common p)", stratification=r.stratification, stratum=r.stratum, sex=r.sex, scope=r.scope,
                         cases=np.nan, p=r.common_p, ci_lo=r.ci_lo, ci_hi=r.ci_hi, P_value_vs_Gompertz_p1=r.P_value_vs_Gompertz_p1,
                         P_value_vs_Weibull_p0=r.P_value_vs_Weibull_p0))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ figures
def _save(fig, figdir, folder, name):
    d = os.path.join(figdir, *folder.split("/"))
    os.makedirs(d, exist_ok=True)
    for f in ["png", "svg"]:
        fig.savefig(os.path.join(d, f"{name}.{f}"), dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def _fig(nrow, ncol, w, h):
    fig, ax = plt.subplots(nrow, ncol, figsize=(w, h), facecolor=BG, squeeze=False)
    for a in ax.flat:
        style(a)
    return fig, ax


def _title(a, text, ctx=None, colour=None):
    a.set_title((ctx + "\n" if ctx else "") + text, fontsize=8.5, loc="left", color=colour or "black")


def prof_panel(names, T, common, pooled, col, strat, st, sx, scope):
    P = T["boxcox_profiles"]

    def draw(a, ctx=None):
        for c, D in _profile(P, names, strat, st, sx, scope).items():
            a.plot(D.index, D.values, color=col[c], lw=1.4, label=_label(c))
        S = pooled[(strat, st, sx, scope)]
        a.plot(S.index, S.values, color="#111", lw=2.6, label="all cohorts (common p)")
        a.axhline(1.92, color=INK, lw=1, ls="--")
        a.axvline(0, color="#999", lw=.8)
        a.axvline(1, color="#999", lw=.8)
        a.set_ylim(0, 12)
        r = common[(common.stratification == strat) & (common.stratum == st) & (common.sex == sx) & (common.scope == scope)].iloc[0]
        ph = "" if np.isnan(r.P_value_heterogeneity_between_cohorts) else f"\nheterogeneity between cohorts P = {_fmt_p(r.P_value_heterogeneity_between_cohorts)}"
        _title(a, f"{st}: common p = {r.common_p:.2f} ({r.ci_lo:.2f} to {r.ci_hi:.2f})\nP(p=1) {_fmt_p(r.P_value_vs_Gompertz_p1)}, "
                  f"P(p=0) {_fmt_p(r.P_value_vs_Weibull_p0)}{ph}", ctx, stratum_colour(st))
        a.set_xlabel("Box-Cox exponent p", color=INK, fontsize=8)
        a.set_ylabel("Increase in -log L over the minimum", color=INK, fontsize=8)
        a.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=min(len(names) + 1, 4))
    return draw


def inc_panel(names, T, col, mk, strat, st, sx):
    d = T["incidence"]
    d = d[(d.stratification == strat) & (d.stratum == st) & (d.sex == sx)]

    def draw(a, ctx=None):
        a.set_yscale("log")
        for c in names:
            x = d[d.cohort == c]
            k = x.n > 0
            if k.any():
                a.plot(x.age_class_from[k] + 2.5, x.n[k] / x.E[k] * 1e5, marker=mk[c], color=col[c], ms=4, lw=1, alpha=.8, label=f"{_label(c)} (n = {int(x.n.sum())})")
        pl = d.groupby("age_class_from")[["n", "E"]].sum()
        k = pl.n > 0
        a.plot(pl.index[k] + 2.5, pl.n[k] / pl.E[k] * 1e5, "-", color="#111", lw=2.6, label=f"all cohorts (n = {int(pl.n.sum())})")
        a.set_ylim(0.003, 10)
        _title(a, st, ctx, stratum_colour(st))
        a.set_xlabel("Age at onset", color=INK, fontsize=8)
        a.set_ylabel("Incidence per 100,000 person-years", color=INK, fontsize=8)
        a.legend(frameon=False, fontsize=6.5, loc="upper left")
    return draw


def forest_panel(names, F, diff, col, mk, xlim, strat, sx, scope):
    g = F[(F.stratification == strat) & (F.scope == scope) & (F.sex == sx)]
    order = list(dict.fromkeys(F[(F.stratification == strat) & (F.scope == scope)].stratum))

    def draw(a, ctx=None, legend=True):
        ent = {}
        for st in order:
            d = g[g.stratum == st]
            es = [dict(p=r.p, lo=r.ci_lo, hi=r.ci_hi, col=col[r.cohort], mk=mk[r.cohort]) for r in d.itertuples() if r.cohort in col]
            es += [dict(p=r.p, lo=r.ci_lo, hi=r.ci_hi, col="#111", pooled=True) for r in d.itertuples() if r.cohort.startswith("ALL")]
            ent[st] = es
        draw_forest(a, order, ent, xlim, annotate=False)
        t = diff[(diff.stratification == strat) & (diff.sex == sx) & (diff.scope == scope)] if len(diff) else diff
        if len(t) > 1:
            t = t[t.comparison == "all strata"]
        _title(a, SEX_NAME[sx] + (f"   |   p equal across strata (cohorts pooled): P = {_fmt_p(t.iloc[0].P_value_equal_p_between_strata)}" if len(t) == 1 else ""), ctx)
        if legend:
            h = [plt.Line2D([], [], color=col[c], marker=mk[c], lw=1.6, ms=6, label=_label(c)) for c in names]
            h.append(plt.Line2D([], [], color="#111", marker="D", lw=2.8, ms=8, label="all cohorts (common p)"))
            a.legend(handles=h, frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    return draw, len(order)


def forest_by_cohort_figure(names, F, strat, scope, figdir, col):
    """Same estimates with the cohorts on y (one block per stratum)."""
    g = F[(F.stratification == strat) & (F.scope == scope)]
    sexes = [x for x in ["MF", "M", "F"] if x in set(g.sex)]
    sts = list(dict.fromkeys(g.stratum))
    n_rows = sum(len(g[(g.stratum == st) & (g.sex == sexes[0])]) + 1 for st in sts)
    fig, ax = _fig(1, len(sexes), 5.4 * len(sexes), max(3.2, 0.4 * n_rows + 1))
    for a, sx in zip(ax[0], sexes):
        y, ticks, labs = 0, [], []
        for i, st in enumerate(sts):
            d = g[(g.stratum == st) & (g.sex == sx)]
            d = pd.concat([d[~d.cohort.str.startswith("ALL")], d[d.cohort.str.startswith("ALL")]])
            for r in d.itertuples():
                pooled = r.cohort.startswith("ALL")
                c = stratum_colour(st, i)
                a.plot([r.ci_lo, r.ci_hi], [-y, -y], color="#111" if pooled else c, lw=2.4 if pooled else 1.5)
                a.plot([r.p], [-y], "D" if pooled else "o", color="#111" if pooled else c, ms=8 if pooled else 6, mec=BG)
                ticks.append(-y)
                labs.append(f"{st}: " + ("all cohorts" if pooled else _label(r.cohort)))
                y += 1
            y += 0.6
        a.set_yticks(ticks)
        a.set_yticklabels(labs, fontsize=7.5)
        a.axvline(0, color="#999", lw=.8)
        a.axvline(1, color="#999", lw=.8)
        a.set_xlabel("Box-Cox exponent p (95% interval)", color=INK, fontsize=8)
        a.set_title(SEX_NAME[sx], fontsize=9, loc="left")
    fig.suptitle(f"{STRAT_TITLE.get(strat, strat)} - {scope.replace('_', ' ')}", fontsize=10, color=INK, x=0.01, ha="left")
    _save(fig, figdir, f"{strat}/all_sexes", f"forest_by_cohort_{scope}")


def figures_all(names, T, common, pooled, diff, F, figdir, col, mk, xlim):
    """<figdir>/<stratification>/<sex>/single/    one panel per image (one stratum, or one forest)
       <figdir>/<stratification>/<sex>/combined/  the strata of that sex side by side
       <figdir>/<stratification>/all_sexes/       forest plots of all sexes together"""
    P = T["boxcox_profiles"]
    for (strat, sx, scope), g in P.groupby(["stratification", "sex", "scope"]):
        sts = independent_order(g)
        ctx = f"{STRAT_TITLE.get(strat, strat)} - {SEX_NAME[sx]} - {scope.replace('_', ' ')}"
        for st in sts:
            fig, ax = _fig(1, 1, 6.2, 4.6)
            prof_panel(names, T, common, pooled, col, strat, st, sx, scope)(ax[0, 0], ctx)
            _save(fig, figdir, f"{strat}/{sx}/single", f"profile_{scope}_{st}")
        fig, ax = _fig(1, len(sts), 5.2 * len(sts), 4.6)
        for a, st in zip(ax[0], sts):
            prof_panel(names, T, common, pooled, col, strat, st, sx, scope)(a)
        fig.suptitle(ctx, fontsize=10, color=INK, x=0.01, y=1.16, ha="left")
        _save(fig, figdir, f"{strat}/{sx}/combined", f"profiles_{scope}")
    for (strat, scope), g in F.groupby(["stratification", "scope"]):
        sexes = [x for x in ["MF", "M", "F"] if x in set(g.sex)]
        for sx in sexes:
            draw, n = forest_panel(names, F, diff, col, mk, xlim, strat, sx, scope)
            fig, ax = _fig(1, 1, 7.4, 1.8 + 0.9 * n)
            draw(ax[0, 0], f"{STRAT_TITLE.get(strat, strat)} - {scope.replace('_', ' ')}")
            _save(fig, figdir, f"{strat}/{sx}/single", f"forest_{scope}")
        draw0, n = forest_panel(names, F, diff, col, mk, xlim, strat, sexes[0], scope)
        fig, ax = _fig(1, len(sexes), 6.2 * len(sexes), 1.8 + 1.5 * n)
        for a, sx in zip(ax[0], sexes):
            forest_panel(names, F, diff, col, mk, xlim, strat, sx, scope)[0](a, legend=(sx == sexes[-1]))
        fig.suptitle(f"{STRAT_TITLE.get(strat, strat)} - {scope.replace('_', ' ')}", fontsize=10, color=INK, x=0.01, y=1.04, ha="left")
        _save(fig, figdir, f"{strat}/all_sexes", f"forest_{scope}")
        forest_by_cohort_figure(names, F, strat, scope, figdir, col)
    I = T["incidence"]
    for (strat, sx), g in I.groupby(["stratification", "sex"]):
        sts = list(dict.fromkeys(g.stratum))
        ctx = f"{STRAT_TITLE.get(strat, strat)} - {SEX_NAME[sx]}"
        for st in sts:
            fig, ax = _fig(1, 1, 5.6, 4.4)
            inc_panel(names, T, col, mk, strat, st, sx)(ax[0, 0], ctx)
            _save(fig, figdir, f"{strat}/{sx}/single", f"incidence_{st}")
        fig, ax = _fig(1, len(sts), 5.0 * len(sts), 4.4)
        for a, st in zip(ax[0], sts):
            inc_panel(names, T, col, mk, strat, st, sx)(a)
        fig.suptitle(ctx, fontsize=10, color=INK, x=0.01, ha="left")
        _save(fig, figdir, f"{strat}/{sx}/combined", "incidence")


def independent_order(g):
    return list(dict.fromkeys(g.stratum))


def run(output, cohorts=None, xlim=(-0.5, 1.5)):
    names, T = _load(output, cohorts)
    if not names or T["boxcox_profiles"].empty:
        log.info("strata overview: no strata tables found in %s (run the 'strata' step first)", output)
        return
    out = os.path.join(output, "strata_overview")
    tabdir, figdir = os.path.join(out, "tables"), os.path.join(out, "figures")
    os.makedirs(tabdir, exist_ok=True)
    os.makedirs(figdir, exist_ok=True)
    col = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(names)}
    mk = {c: MARKERS[i % len(MARKERS)] for i, c in enumerate(names)}
    common, pooled = common_p_tables(names, T)
    diff = strata_difference(names, T)
    F = forest_data(names, T, common)
    tables = {"common_p_by_stratum": common, "equal_p_between_strata": diff, "forest_data_all_cohorts": F}
    for k, v in tables.items():
        v.to_csv(os.path.join(tabdir, f"strata_overview__{k}.csv"), index=False)
    with pd.ExcelWriter(os.path.join(out, "strata_overview_results.xlsx")) as w:
        for k, v in tables.items():
            v.to_excel(w, sheet_name=k[:31], index=False)
    figures_all(names, T, common, pooled, diff, F, figdir, col, mk, xlim)
    log.info("strata overview: %d cohorts, tables and figures in %s", len(names), out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(a.output)


if __name__ == "__main__":
    main()
