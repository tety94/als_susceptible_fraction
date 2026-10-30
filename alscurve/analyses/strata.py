"""Box-Cox exponent by stratum (site of onset, genetics, optionally phenotype), one cohort at a time.

For every stratification, every stratum and every sex scope ("MF" = both sexes, "M", "F") it estimates

  * whole curve  : susceptible-fraction model with Box-Cox hazard, log h = alpha + beta (t^p - 1)/p,
                   profile likelihood of p  ->  p-hat, 95% interval (drop of 1.92 in the log-likelihood),
                   likelihood-ratio P values for p = 1 (Gompertz) and p = 0 (Weibull)
  * rising limb  : Poisson regression of the counts on (t^p - 1)/p over the rising window (sex-adjusted when both
                   sexes are present), same quantities

and tests whether p is the same across the strata of one stratification (sum of the profile curves = common p).

Tables (all in <cohort>/tables, one row per stratum x sex scope, with a `cohort` column)
    strata__boxcox_whole_curve      p-hat, interval, P values, pi, alpha, beta
    strata__boxcox_rising_limb      same for the rising window(s)
    strata__boxcox_heterogeneity    common p across the strata of one stratification, LR test
    strata__boxcox_profiles         the profile curves (long format): needed by the cross-cohort figures
    strata__incidence               cases and effective person-years by age class (long format)
Figures, <cohort>/figures/strata/<stratification>/ (first single panels, then the same panels combined):
    <sex>/single/    incidence, profile_whole_curve, profile_rising_<w>, forest_whole_curve, forest_rising_<w>   (one panel per image)
    <sex>/combined/  overview: incidence | whole-curve profile | rising-limb profile
    all_sexes/       forest: subgroups on y, Box-Cox p (95% interval) on x; rows whole curve / rising limb, columns sex

Configuration (cohort.analyses.strata, all optional):
    min_cases: 80  min_cases_rising: 40  sexes: [MF, M, F]  site: true  site_fine: true  genetics: true
    phenotype: false  genes: [WT, C9orf72, SOD1, TARDBP, FUS]  carriers_pooled: true  starts: 10
    rising_windows: null (default: the cohort's rising_window)  forest_xlim: [-0.5, 1.5] (x range of the subgroup forest plots)
"""
import logging
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2

from ..config import PHENOTYPES
from ..data import CARRIER_GENES
from ..figures import BG, GRID, INK, subplots
from ..models import SFG, SFW, START_SF, TG, boxcox, fit_nl, h_boxcox, pop_from_h
from ..stats import BOXCOX_P, glm
from .flexible import boxcox_profile
from .genotype import GenoData, _coverage

log = logging.getLogger("alscurve")

DEFAULTS = dict(min_cases=80, min_cases_rising=40, sexes=["MF", "M", "F"], site=True, site_fine=True, genetics=True,
                phenotype=False, genes=["WT", "C9orf72", "SOD1", "TARDBP", "FUS"], carriers_pooled=True, starts=10,
                rising_windows=None, forest_xlim=[-0.5, 1.5])
SEX_NAME = {"MF": "Both sexes", "M": "Men", "F": "Women"}
STRAT_TITLE = {"site_of_onset": "Site of onset (bulbar / spinal / respiratory)", "site_of_onset_fine": "Site of onset (bulbar / upper limb / lower limb)",
               "genetics": "Genetics", "phenotype": "Clinical phenotype"}
STRATUM_COL = {"bulbar": "#d1495b", "spinal": "#2a78d6", "respiratory": "#5d576b", "upper_limb": "#1baf7a", "lower_limb": "#edae49",
               "WT": "#1baf7a", "C9orf72": "#4a3aa7", "SOD1": "#c2410c", "TARDBP": "#a16207", "FUS": "#888888", "carriers": "#7b5ea7",
               "Classic": "#2a78d6", "Bulbar": "#d1495b", "UMN-predominant": "#7b5ea7", "Flail arm": "#1baf7a", "Flail leg": "#edae49",
               "Respiratory": "#5d576b"}
FALLBACK = ["#1B2A3A", "#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#8c564b"]


def stratum_colour(name, i=0):
    return STRATUM_COL.get(name, FALLBACK[i % len(FALLBACK)])


KEYC = ["cohort", "stratification", "stratum", "sex"]


def _df(rows, cols):
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def cfg_of(C):
    return {**DEFAULTS, **(C.an.get("strata") or {})}


# ------------------------------------------------------------------------------------------ small helpers
def _at(D, q):
    """Value of the profile D (Series indexed by p) at the grid point nearest to q."""
    return float(D.iloc[int(np.argmin(np.abs(D.index.values.astype(float) - q)))])


def summarise_profile(L):
    """L: negative log-likelihood by p. Returns p-hat, interval, LR P values for p = 1 and p = 0, and the profile (increase over the minimum)."""
    L = pd.Series(L).sort_index()
    L = L[L < 1e11]                      # grid points where the numerical fit failed (nll = 1e12) are dropped
    D = L - L.min()
    ok = D.index[D <= 1.92]
    out = dict(boxcox_p=float(D.idxmin()), ci_lo=float(ok.min()), ci_hi=float(ok.max()),
               LR_vs_gompertz=2 * _at(D, 1.0), P_value_vs_Gompertz_p1=float(chi2.sf(2 * _at(D, 1.0), 1)),
               LR_vs_weibull=2 * _at(D, 0.0), P_value_vs_Weibull_p0=float(chi2.sf(2 * _at(D, 0.0), 1)))
    return out, D


# ------------------------------------------------------------------------------------------ stratifications
class Spec:
    """One stratification: name, strata (name -> boolean mask over `base`) and how to build the data sets."""

    def __init__(self, name, base, masks, geno=False, GD=None, years=None):
        self.name, self.base, self.masks, self.geno, self.GD, self.years = name, base, masks, geno, GD, years


def build_specs(C, cfg):
    specs = []
    D = C.cases
    if cfg["site"] and D.onset_group.notna().any():
        B = D[D.onset_group.notna()]
        masks = {g: B.onset_group == g for g in ["bulbar", "spinal", "respiratory"] if (B.onset_group == g).any()}
        if len(masks) >= 2:
            specs.append(Spec("site_of_onset", B, masks))
    if cfg["site_fine"] and C.has["site"] and {"upper_limb", "lower_limb"} <= set(D.site.dropna()):
        B = D[D.site.isin(["bulbar", "upper_limb", "lower_limb"])]
        specs.append(Spec("site_of_onset_fine", B, {g: B.site == g for g in ["bulbar", "upper_limb", "lower_limb"]}))
    if cfg["phenotype"] and C.has["phenotype"]:
        B = D[D.phenotype.notna()]
        specs.append(Spec("phenotype", B, {p: B.phenotype == p for p in PHENOTYPES if (B.phenotype == p).any()}))
    if cfg["genetics"] and C.has["genotype"]:
        yrs = tuple(C.an["genotype_years"] or C.years)
        GD = GenoData(C, yrs, C.an["genotype_testing_correction"])
        G = GD.G
        masks = {g: G.gene == g for g in cfg["genes"] if (G.gene == g).any()}
        if cfg["carriers_pooled"]:
            masks["carriers"] = G.gene.isin(CARRIER_GENES)
        specs.append(Spec("genetics", G, masks, geno=True, GD=GD, years=yrs))
    return specs


def make_ds(C, spec, stratum, sx):
    """(lo, n, E) of one stratum and sex scope. Genetics: exposure = person-years x testing coverage (as in the genotype step)."""
    m = spec.masks[stratum]
    sex = None if sx == "MF" else sx
    if not spec.geno:
        return C.ds(spec.base[m], sex=sex)
    GD = spec.GD
    PP = C.pop5[C.pop5.year.between(*spec.years)]
    if sex:
        PP = PP[PP.sex == sex]
    PY = PP.groupby("lo").PY.sum().reindex(GD.PY.index).fillna(0)
    sel = spec.base[m]
    if sex:
        sel = sel[sel.sex == sex]
    n = sel.groupby("lo").size().reindex(GD.PY.index, fill_value=0).values.astype(float)
    return GD.lo, n, PY.values * GD.cov


def make_table(C, spec, stratum):
    """Cases and person-years by sex and class (for the rising-limb regression); `cov` = testing coverage (1 outside genetics)."""
    if not spec.geno:
        A = C.table(spec.base[spec.masks[stratum]])
        A["cov"] = 1.0
        return A
    yrs = spec.years
    A = C.table(spec.base, yrs).drop(columns="n")
    n = spec.base[spec.masks[stratum]].groupby(["sex", "lo"]).size().rename("n")
    A = A.merge(n, on=["sex", "lo"], how="left").fillna({"n": 0})
    A["cov"] = A.lo.map(pd.Series(_coverage(spec.base, sorted(A.lo.unique())), index=sorted(A.lo.unique())))
    return A


# ------------------------------------------------------------------------------------------ estimation
def whole_curve(ds, lp0, starts, grid):
    g = fit_nl(SFG, *ds, x0=[START_SF[SFG][0], START_SF[SFG][1], lp0], starts=starts)
    w = fit_nl(SFW, *ds, x0=[START_SF[SFW][0], START_SF[SFW][1], lp0], starts=starts)
    L, xs = boxcox_profile(ds, g.x, w.x, grid)
    summ, D = summarise_profile(L)
    x = xs[float(D.idxmin())]
    summ.update(pi_one_in_BoxCox=float(1 / expit(x[2])), boxcox_alpha=float(x[0]), boxcox_beta=float(x[1]), logit_pi=float(x[2]),
                pi_one_in_SF_Gompertz=float(1 / expit(g.x[2])), b_SF_Gompertz=float(g.x[1]))
    return summ, D


def _whole_job(args):
    ds, lp0, starts, grid = args
    return whole_curve(ds, lp0, starts, grid)


def rising_limb(A, lo, hi, sx):
    d = A[(A.lo >= lo) & (A.lo < hi)]
    if sx != "MF":
        d = d[d.sex == sx]
    off = np.log(d.PY * d["cov"])
    ll = pd.Series({p: glm(d, boxcox(p), offset=off).llf for p in BOXCOX_P})
    summ, D = summarise_profile(-ll)
    mp, me = glm(d, np.log, offset=off), glm(d, lambda t: t, offset=off)
    summ.update(cases=int(d.n.sum()), slope_k_minus_1=float(mp.params.x), b_exponential=float(me.params.x),
                log10_LR_exp_vs_power=float((me.llf - mp.llf) / np.log(10)))
    return summ, D


def independent(strata):
    """The pooled 'carriers' stratum overlaps with the single genes: it is left out of between-strata tests when a gene is also present."""
    strata = list(strata)
    return [k for k in strata if not (k == "carriers" and any(g in strata for g in CARRIER_GENES))]


def heterogeneity(profiles):
    """profiles: {stratum: Delta profile}. Common p across strata: sum of the profiles."""
    profiles = {k: profiles[k] for k in independent(profiles)}
    keys = list(profiles)
    S = sum(profiles[k] for k in keys).dropna()
    ok = S.index[S <= S.min() + 1.92]
    lr = 2 * float(S.min())
    return dict(n_strata=len(keys), strata=" / ".join(keys), common_p=float(S.idxmin()), ci_lo=float(ok.min()), ci_hi=float(ok.max()),
                LR=lr, df=len(keys) - 1, P_value_heterogeneity=float(chi2.sf(lr, len(keys) - 1)))


# ------------------------------------------------------------------------------------------ run
def run(C, R, S):
    cfg = cfg_of(C)
    starts = int(cfg["starts"])
    specs = build_specs(C, cfg)
    if not specs:
        log.info("  strata: no stratification available (site of onset or genetics)")
        return
    lo, hi = C.an["rising_window"]
    windows = [tuple(w) for w in (cfg["rising_windows"] or [[lo, hi]])]
    grid = C.an["boxcox_grid"]
    whole, rise, het, prof, inc, skipped = [], [], [], [], [], []
    # 1) the whole-curve profiles are the slow part (one fit per grid point): all of them run in parallel
    jobs, keys = [], []
    for spec in specs:
        n_all = sum(int(m.sum()) for k, m in spec.masks.items() if k != "carriers")
        for sx in cfg["sexes"]:
            for st in spec.masks:
                ds = make_ds(C, spec, st, sx)
                if ds[1].sum() >= cfg["min_cases"]:
                    jobs.append((ds, -7 + np.log(max(ds[1].sum() / max(n_all, 1), 1e-3)), starts, grid))
                    keys.append((spec.name, st, sx))
    workers = S.get("workers") or 1
    log.info("  strata: %d whole-curve profiles on %d worker(s)", len(jobs), workers)
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
            out = list(ex.map(_whole_job, jobs))
    else:
        out = [_whole_job(j) for j in jobs]
    fitted = dict(zip(keys, out))
    # 2) tables
    for spec in specs:
        for sx in cfg["sexes"]:
            wprof, rprof = {}, {w: {} for w in windows}
            for st in spec.masks:
                ds = make_ds(C, spec, st, sx)
                n = int(ds[1].sum())
                base = dict(cohort=C.name, stratification=spec.name, stratum=st, sex=sx)
                for lo_, n_, E_ in zip(*ds):
                    inc.append(dict(base, age_class_from=lo_, n=n_, E=E_))
                if (spec.name, st, sx) in fitted:
                    summ, D = fitted[(spec.name, st, sx)]
                    whole.append(dict(base, cases=n, **summ))
                    wprof[st] = D
                    prof += [dict(base, scope="whole_curve", p=p, delta_nll=v) for p, v in D.items()]
                    log.info("  strata %s | %s | %s: p-hat %.2f (%.2f to %.2f), P(p=1) %s", spec.name, st, sx, summ["boxcox_p"], summ["ci_lo"], summ["ci_hi"], _fmt_p(summ["P_value_vs_Gompertz_p1"]))
                else:
                    skipped.append(dict(base, cases=n, reason=f"fewer than {cfg['min_cases']} cases: whole-curve fit not attempted"))
                A = make_table(C, spec, st)
                for w in windows:
                    k = A[(A.lo >= w[0]) & (A.lo < w[1] + 1) & (A.sex.isin(list(sx)))]
                    if k.n.sum() < cfg["min_cases_rising"]:
                        skipped.append(dict(base, cases=int(k.n.sum()), reason=f"rising limb {w[0]}-{w[1]}: fewer than {cfg['min_cases_rising']} cases"))
                        continue
                    summ, D = rising_limb(A, w[0], w[1] + 1, sx)
                    rise.append(dict(base, window=f"{w[0]}-{w[1]}", **summ))
                    rprof[w][st] = D
                    prof += [dict(base, scope=f"rising_{w[0]}-{w[1]}", p=p, delta_nll=v) for p, v in D.items()]
            if len(independent(wprof)) >= 2:
                het.append(dict(cohort=C.name, stratification=spec.name, sex=sx, scope="whole_curve", **heterogeneity(wprof)))
            for w, pr in rprof.items():
                if len(independent(pr)) >= 2:
                    het.append(dict(cohort=C.name, stratification=spec.name, sex=sx, scope=f"rising_{w[0]}-{w[1]}", **heterogeneity(pr)))
    cols_note = "p-hat = Box-Cox exponent (0 = Weibull/power law, 1 = Gompertz/exponential); P_value_vs_* = likelihood-ratio test of p = 1 / p = 0"
    R.add("strata", "boxcox_whole_curve", _df(whole, KEYC + ["cases", "boxcox_p", "ci_lo", "ci_hi"]), "Box-Cox exponent by stratum, whole curve (susceptible fraction + Box-Cox hazard); " + cols_note)
    R.add("strata", "boxcox_rising_limb", _df(rise, KEYC + ["window", "cases", "boxcox_p", "ci_lo", "ci_hi"]), "Box-Cox exponent by stratum, rising limb (Poisson regression); " + cols_note)
    R.add("strata", "boxcox_heterogeneity", _df(het, ["cohort", "stratification", "sex", "scope", "P_value_heterogeneity"]), "Is the Box-Cox exponent the same across the strata of one stratification? (sum of the profile curves)")
    R.add("strata", "boxcox_profiles", _df(prof, KEYC + ["scope", "p", "delta_nll"]), "Profile curves (increase in negative log-likelihood over the minimum) by p")
    R.add("strata", "incidence", _df(inc, KEYC + ["age_class_from", "n", "E"]), "Cases (n) and effective person-years (E; person-years x testing coverage for genetics) by age class")
    if skipped:
        R.add("strata", "skipped", pd.DataFrame(skipped), "Strata not analysed because of too few cases")
    figures(C.name, R, R.tables["strata__boxcox_whole_curve"][0], R.tables["strata__boxcox_rising_limb"][0], R.tables["strata__boxcox_heterogeneity"][0],
            R.tables["strata__boxcox_profiles"][0], R.tables["strata__incidence"][0], windows[0], cfg["forest_xlim"])


# ------------------------------------------------------------------------------------------ figures
def curve(row):
    """Fitted incidence per 100,000 (Box-Cox, susceptible fraction) of one row of the whole-curve table."""
    th = np.array([row.boxcox_alpha, row.boxcox_beta, row.logit_pi])
    h, pi = h_boxcox(th, row.boxcox_p)
    return TG, pop_from_h(h, pi) * 1e5


def _fmt_p(x):
    return "<0.001" if x < 0.001 else f"{x:.3f}" if x < 0.1 else f"{x:.2f}"


def title(a, text, ctx=None):
    a.set_title((ctx + "\n" if ctx else "") + text, fontsize=9, loc="left")


def draw_profiles(a, prof, scope, sx, strat, order):
    for i, st in enumerate(order):
        P = prof[(prof.stratification == strat) & (prof.stratum == st) & (prof.sex == sx) & (prof.scope == scope)]
        if not len(P):
            continue
        col = stratum_colour(st, i)
        a.plot(P.p, P.delta_nll, color=col, lw=2)
        b = P.loc[P.delta_nll.idxmin()]
        a.plot([b.p], [0], "o", color=col, ms=6, mec=BG)
    a.axhline(1.92, color=INK, lw=1, ls="--")
    a.axvline(0, color="#999", lw=.8)
    a.axvline(1, color="#999", lw=.8)
    a.set_ylim(0, 10)
    a.set_xlabel("Box-Cox exponent p  (0 = Weibull, 1 = Gompertz)", color=INK, fontsize=8)


def draw_forest(a, order, entries, xlim, annotate=False):
    """Subgroups on y, p-hat with its interval on x. entries: {stratum: [dict(p, lo, hi, col, mk, pooled)]}; several entries per
    stratum (cohorts) are stacked within the row. Intervals beyond xlim are clipped and marked with an arrowhead."""
    n = len(order)
    for j, st in enumerate(order):
        y0 = n - 1 - j
        es = entries.get(st, [])
        if not es:
            a.text(np.mean(xlim), y0, "not analysed (too few cases)", ha="center", va="center", fontsize=7.5, color="#888")
            continue
        offs = np.linspace(0.27, -0.27, len(es)) if len(es) > 1 else [0.0]
        for e, off in zip(es, offs):
            y, pooled = y0 + off, e.get("pooled", False)
            lo, hi = max(e["lo"], xlim[0]), min(e["hi"], xlim[1])
            a.plot([lo, hi], [y, y], color=e["col"], lw=2.8 if pooled else 1.6, solid_capstyle="butt", zorder=2)
            if e["lo"] < xlim[0]:
                a.plot([xlim[0]], [y], "<", color=e["col"], ms=5, zorder=3)
            if e["hi"] > xlim[1]:
                a.plot([xlim[1]], [y], ">", color=e["col"], ms=5, zorder=3)
            a.plot([min(max(e["p"], xlim[0]), xlim[1])], [y], marker="D" if pooled else e.get("mk", "o"), color=e["col"], ms=9 if pooled else 6, mec=BG, zorder=4)
            if annotate:
                a.text(1.02, y, f"{e['p']:.2f} ({e['lo']:.2f} to {e['hi']:.2f})", transform=a.get_yaxis_transform(), fontsize=7, va="center", color=INK)
    a.set_yticks(range(n))
    a.set_yticklabels(order[::-1], fontsize=8.5)
    a.set_ylim(-0.6, n - 0.4)
    a.set_xlim(*xlim)
    a.axvline(0, color="#999", lw=.8, zorder=1)
    a.axvline(1, color="#999", lw=.8, zorder=1)
    a.set_xlabel("Box-Cox exponent p (95% interval)   0 = Weibull, 1 = Gompertz", color=INK, fontsize=8)


class Panels:
    """The panels of one cohort. Each panel is a function a -> None, so the same drawing is used for the single image
    and for the combined one."""

    def __init__(self, cohort, whole, rise, het, prof, inc, window, xlim):
        self.cohort, self.whole, self.rise, self.het, self.prof, self.inc, self.xlim = cohort, whole, rise, het, prof, inc, xlim
        self.wl = f"{window[0]}-{window[1]}"
        self.scope_r = f"rising_{self.wl}"

    def order(self, strat):
        return list(dict.fromkeys(self.inc[self.inc.stratification == strat].stratum))

    def sexes(self, strat):
        have = set(self.inc[self.inc.stratification == strat].sex)
        return [x for x in ["MF", "M", "F"] if x in have]

    def table(self, scope, strat, sx):
        T = self.whole if scope == "whole_curve" else self.rise
        if not len(T):
            return T
        T = T[(T.stratification == strat) & (T.sex == sx)]
        return T if scope == "whole_curve" else T[T.window == self.wl]

    def incidence(self, strat, sx):
        order, Ws = self.order(strat), self.table("whole_curve", strat, sx)

        def draw(a, ctx=None):
            a.set_yscale("log")
            for i, st in enumerate(order):
                I = self.inc[(self.inc.stratification == strat) & (self.inc.stratum == st) & (self.inc.sex == sx)]
                col = stratum_colour(st, i)
                k = I.n > 0
                a.plot(I.age_class_from[k] + 2.5, I.n[k] / I.E[k] * 1e5, "o", color=col, ms=4, mec=BG, zorder=3)
                r = Ws[Ws.stratum == st] if len(Ws) else Ws
                if len(r):
                    x, y = curve(r.iloc[0])
                    m = (x >= 15) & (x <= 95)
                    a.plot(x[m], y[m], color=col, lw=1.8, label=f"{st} (n = {int(I.n.sum())})")
                else:
                    a.plot([], [], "o", color=col, ms=4, label=f"{st} (n = {int(I.n.sum())}, not fitted)")
            a.set_ylim(0.003, 10)
            a.set_xlabel("Age at onset", color=INK, fontsize=8)
            a.set_ylabel("Incidence per 100,000 person-years" + (" (corrected for testing)" if strat == "genetics" else ""), color=INK, fontsize=8)
            title(a, "Incidence and Box-Cox susceptible-fraction curve", ctx)
            a.legend(frameon=False, fontsize=7, loc="upper left")
        return draw

    def profile(self, strat, sx, scope):
        order, T = self.order(strat), self.table(scope, strat, sx)
        lab = "Whole curve" if scope == "whole_curve" else f"Rising limb {self.wl}"

        def draw(a, ctx=None):
            draw_profiles(a, self.prof, scope, sx, strat, order)
            a.set_ylabel("Increase in -log L over the minimum", color=INK, fontsize=8)
            h = self.het[(self.het.stratification == strat) & (self.het.sex == sx) & (self.het.scope == scope)] if len(self.het) else self.het
            title(a, lab + (f"   |   p equal across strata: P = {_fmt_p(h.iloc[0].P_value_heterogeneity)}" if len(h) else ""), ctx)
            for i, st in enumerate(order):
                r = T[T.stratum == st] if len(T) else T
                if len(r):
                    r = r.iloc[0]
                    a.plot([], [], color=stratum_colour(st, i), lw=2,
                           label=f"{st}:  p = {r.boxcox_p:.2f} ({r.ci_lo:.2f} to {r.ci_hi:.2f});  P(p=1) {_fmt_p(r.P_value_vs_Gompertz_p1)},  P(p=0) {_fmt_p(r.P_value_vs_Weibull_p0)}")
            a.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.17))
        return draw

    def forest(self, strat, sx, scope):
        order, T = self.order(strat), self.table(scope, strat, sx)
        lab = "Whole curve" if scope == "whole_curve" else f"Rising limb {self.wl}"

        def draw(a, ctx=None):
            ent = {st: [dict(p=x.boxcox_p, lo=x.ci_lo, hi=x.ci_hi, col=stratum_colour(st, i))] for i, st in enumerate(order)
                   for x in (T[T.stratum == st].itertuples() if len(T) else [])}
            draw_forest(a, order, ent, self.xlim, annotate=True)
            h = self.het[(self.het.stratification == strat) & (self.het.sex == sx) & (self.het.scope == scope)] if len(self.het) else self.het
            title(a, f"{lab} - {SEX_NAME[sx]}" + (f"   |   p equal across strata: P = {_fmt_p(h.iloc[0].P_value_heterogeneity)}" if len(h) else ""), ctx)
        return draw


def figures(cohort, R, whole, rise, het, prof, inc, window, xlim=(-0.5, 1.5)):
    """Folder layout: figures/strata/<stratification>/<sex>/single/*      one panel per image
                      figures/strata/<stratification>/<sex>/combined/*    the panels of that sex together
                      figures/strata/<stratification>/all_sexes/*         forest plots of all sexes together"""
    if inc.empty:
        return
    P = Panels(cohort, whole, rise, het, prof, inc, window, xlim)
    for strat in list(dict.fromkeys(inc.stratification)):
        base, n = f"strata/{strat}", len(P.order(strat))
        for sx in P.sexes(strat):
            ctx = f"{cohort} - {STRAT_TITLE.get(strat, strat)} - {SEX_NAME[sx]}"
            singles = [("incidence", P.incidence(strat, sx), whole is not None and len(P.table("whole_curve", strat, sx)) > 0),
                       ("profile_whole_curve", P.profile(strat, sx, "whole_curve"), len(P.table("whole_curve", strat, sx)) > 0),
                       (f"profile_rising_{P.wl}", P.profile(strat, sx, P.scope_r), len(P.table(P.scope_r, strat, sx)) > 0),
                       ("forest_whole_curve", P.forest(strat, sx, "whole_curve"), len(P.table("whole_curve", strat, sx)) > 0),
                       (f"forest_rising_{P.wl}", P.forest(strat, sx, P.scope_r), len(P.table(P.scope_r, strat, sx)) > 0)]
            for name, draw, ok in singles:
                if not ok:
                    continue
                fig, ax = subplots(1, 1, 6.4, 4.4 if name.startswith("profile") or name == "incidence" else 1.8 + 0.7 * n)
                draw(ax[0, 0], ctx)
                if name.startswith("forest"):
                    fig.tight_layout(rect=(0, 0, 0.9, 1))
                R.savefig(fig, name, folder=f"{base}/{sx}/single")
            if len(P.table("whole_curve", strat, sx)):
                fig, ax = subplots(1, 3, 17, 4.6)
                P.incidence(strat, sx)(ax[0, 0])
                P.profile(strat, sx, "whole_curve")(ax[0, 1])
                P.profile(strat, sx, P.scope_r)(ax[0, 2])
                fig.suptitle(ctx, fontsize=10, color=INK, x=0.01, ha="left")
                R.savefig(fig, "overview", folder=f"{base}/{sx}/combined")
        sexes = P.sexes(strat)
        fig, ax = subplots(2, len(sexes), 6.2 * len(sexes), 2 * (0.7 * n + 0.8) + 0.6)
        for c, sx in enumerate(sexes):
            P.forest(strat, sx, "whole_curve")(ax[0, c])
            P.forest(strat, sx, P.scope_r)(ax[1, c])
        fig.suptitle(f"{cohort} - {STRAT_TITLE.get(strat, strat)}", fontsize=10, color=INK, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 0.97, 0.96))
        R.savefig(fig, "forest", folder=f"{base}/all_sexes")
