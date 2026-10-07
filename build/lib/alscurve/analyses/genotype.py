"""Genotype: testing coverage, genotype-specific incidence corrected for coverage, susceptible-
fraction models by genotype, C9orf72 versus WT (common shape, shift, bootstrap), inverse
probability weighting for testing, replication of the 2018 log-log method, case-only analyses of
rarer genes and common modifiers, and case-only interaction of exposures with C9orf72."""
import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

from ..data import CARRIER_GENES
from ..figures import BG, GENE_COL, INK, logx, subplots
from ..models import SFG, SFW, START_SF, describe_sf, fit_nl, hazard, joint_fit, nll
from ..stats import glm

log = logging.getLogger("alscurve")
GENES = ["WT", "C9orf72", "SOD1", "TARDBP", "FUS"]


def _coverage(G, index, tested_mask=None):
    tot = G.groupby("lo").size().reindex(index, fill_value=0)
    te = G[G.gene != "not_tested" if tested_mask is None else tested_mask].groupby("lo").size().reindex(index, fill_value=0)
    cov = np.where(tot > 0, te / np.maximum(tot, 1), 1.0)
    return np.where(cov == 0, 1e-3, cov)


class GenoData:
    """Counts by genotype and age class with person-years x testing coverage as exposure."""

    def __init__(self, C, years, correct=True, D=None):
        self.C, self.years = C, years
        lo_min, hi = C.an["age_range"]
        D = C.cases if D is None else D
        self.G = D[D.year.between(*years)].copy()
        PY = C.pop5[C.pop5.year.between(*years)].groupby("lo").PY.sum()
        self.PY = PY[(PY.index >= lo_min) & (PY.index <= hi - 4)]
        self.lo = self.PY.index.values.astype(float)
        self.G = self.G[self.G.lo.isin(self.PY.index)]
        self.cov = _coverage(self.G, self.PY.index) if correct else np.ones(len(self.lo))
        self.E = self.PY.values * self.cov

    def ds(self, gene, G=None):
        G = self.G if G is None else G
        n = G[G.gene == gene].groupby("lo").size().reindex(self.PY.index, fill_value=0).values.astype(float)
        return self.lo, n, self.E

    def resample(self, rng):
        S = self.G.iloc[rng.integers(0, len(self.G), len(self.G))]
        cov = _coverage(S, self.PY.index)
        E = self.PY.values * cov
        return {g: (self.lo, S[S.gene == g].groupby("lo").size().reindex(self.PY.index, fill_value=0).values.astype(float), E) for g in ["WT", "C9orf72"]}


def run(C, R, S):
    yrs = tuple(C.an["genotype_years"] or C.years)
    D = C.cases
    G = D[D.year.between(*yrs)].copy()
    G["tested"] = G.gene != "not_tested"
    cov = G.groupby("lo").agg(cases=("tested", "size"), tested=("tested", "sum")).reset_index()
    cov["share_tested"] = cov.tested / cov.cases
    R.add("genotype", "testing_coverage", cov, f"Genetic testing coverage by age class, {yrs[0]}-{yrs[1]}")
    if C.has["familial"]:
        G["age_group"] = pd.cut(G.age, [0, 50, 60, 70, 80, 120], right=False).astype(str)
        R.add("genotype", "testing_coverage_familial", G.groupby(["age_group", "familial"]).tested.agg(share_tested="mean", cases="size").reset_index(),
              "Testing coverage by age and familial status")
    GD = GenoData(C, yrs, C.an["genotype_testing_correction"])
    R.add("genotype", "counts", G.gene.value_counts().rename_axis("gene").reset_index(name="n"), f"Genotype counts, {yrs[0]}-{yrs[1]}")

    # straight lines by genotype (power vs exponential) with offset = PY x coverage
    rows = []
    A = C.table(G, yrs)
    covs = pd.Series(_coverage(G, sorted(A.lo.unique())), index=sorted(A.lo.unique()))
    for g in GENES:
        n = G[G.gene == g].groupby(["sex", "lo"]).size().rename("n2")
        d = A.drop(columns="n").merge(n, on=["sex", "lo"], how="left").fillna({"n2": 0}).rename(columns={"n2": "n"})
        d["cov"] = d.lo.map(covs)
        for lo, hi in [(20, 60), (20, 75)]:
            s = d[(d.lo >= lo) & (d.lo < hi)]
            if s.n.sum() < 10:
                continue
            off = np.log(s.PY * s["cov"])
            mp, me = glm(s, np.log, offset=off), glm(s, lambda t: t, offset=off)
            rows.append(dict(gene=g, ages=f"{lo}-{hi - 1}", cases=int(s.n.sum()), slope_k_minus_1=mp.params.x, slope_lo=mp.conf_int().loc["x", 0],
                             slope_hi=mp.conf_int().loc["x", 1], b=me.params.x, b_lo=me.conf_int().loc["x", 0], b_hi=me.conf_int().loc["x", 1],
                             log10_LR_exp_vs_power=(me.llf - mp.llf) / np.log(10)))
    R.add("genotype", "power_vs_exponential", pd.DataFrame(rows), "Power law versus exponential by genotype (offset = person-years x testing coverage)")

    # SF models by genotype
    rows, gfit = [], {}
    for g in GENES:
        ds = GD.ds(g)
        if ds[1].sum() < 15:
            continue
        r = {}
        for m in [SFG, SFW]:
            x0 = START_SF[m] if g == "WT" else [START_SF[m][0], START_SF[m][1], -8]
            r[m] = fit_nl(m, *ds, x0=x0, starts=40)
            gfit[(g, m)] = r[m].x
            rows.append(dict(gene=g, model=m, cases=int(ds[1].sum()), AIC=2 * r[m].fun + 6, **describe_sf(m, r[m].x)))
        rows[-1]["dAIC_SFW_minus_SFG"] = 2 * (r[SFW].fun - r[SFG].fun)
    R.add("genotype", "sf_models", pd.DataFrame(rows), "SF models by genotype (incidence corrected for testing coverage)")
    if ("C9orf72", SFG) not in gfit or ("WT", SFG) not in gfit:
        _case_only(C, R, S, G, yrs)
        return
    dW, dC = GD.ds("WT"), GD.ds("C9orf72")
    rows = []
    for m in [SFG, SFW]:
        sep = nll(gfit[("WT", m)], m, *dW) + nll(gfit[("C9orf72", m)], m, *dC)
        r, (pw, pc) = joint_fit(m, [dW, dC], [1], [gfit[("WT", m)], gfit[("C9orf72", m)]])
        lr = 2 * (r.fun - sep)
        extra = dict(shift_years_earlier=(pc[0] - pw[0]) / pw[1]) if m == SFG else dict(age_scale_C9_vs_WT=np.exp(-(pc[0] - pw[0]) / (pw[1] + 1)))
        rows.append(dict(model=m, test="C9orf72 vs WT, common shape", LR=lr, p=chi2.sf(lr, 1), common_shape=pw[1] if m == SFG else pw[1] + 1,
                         level_ratio=np.exp(pc[0] - pw[0]), pi_one_in_WT=1 / expit(pw[2]), pi_one_in_C9=1 / expit(pc[2]), **extra))
        R.obj[("c9_joint", m)] = (pw, pc)
    R.add("genotype", "c9_vs_wt", pd.DataFrame(rows), "C9orf72 versus WT: common-shape test and shift")
    log.info("  genotype models fitted")

    _bootstrap(C, R, S, GD)
    if C.an["ipw"] and C.has["early_death"] and C.has["referral_centre"]:
        _ipw(C, R, S)
    if C.an["replication_2018"]:
        _replication_2018(C, R)
    _case_only(C, R, S, G, yrs)
    _figure(C, R, GD)


def _bootstrap(C, R, S, GD):
    nboot = S["n_bootstrap_genotype"]
    rows = []
    for m, x0 in [(SFG, [-10, 0.11, -6]), (SFW, [-28, 6.4, -6])]:
        pw, pc = R.obj[("c9_joint", m)]
        stat = (lambda a, c: (c[0] - a[0]) / a[1]) if m == SFG else (lambda a, c: (1 - np.exp(-(c[0] - a[0]) / (a[1] + 1))) * 100)
        est = stat(pw, pc)
        rng = np.random.default_rng(S["seed"])
        v, sh, kw, kc = [], [], [], []
        for _ in range(nboot):
            dsb = GD.resample(rng)
            _, (bw, bc) = joint_fit(m, [dsb["WT"], dsb["C9orf72"]], [1], [pw, pc], starts=3)
            v.append(stat(bw, bc))
            sh.append(bw[1])
            if m == SFW:
                kw.append(fit_nl(m, *dsb["WT"], x0=pw, starts=3).x[1] + 1)
                kc.append(fit_nl(m, *dsb["C9orf72"], x0=pc, starts=3).x[1] + 1)
        row = dict(model=m, statistic="shift, years earlier" if m == SFG else "age compression, %", estimate=est,
                   ci_lo=np.percentile(v, 2.5), ci_hi=np.percentile(v, 97.5), common_shape=pw[1],
                   shape_ci_lo=np.percentile(sh, 2.5), shape_ci_hi=np.percentile(sh, 97.5))
        if kw:
            row.update(k_WT_ci=f"{np.percentile(kw, 2.5):.2f}-{np.percentile(kw, 97.5):.2f}", k_C9_ci=f"{np.percentile(kc, 2.5):.2f}-{np.percentile(kc, 97.5):.2f}")
        rows.append(row)
        log.info("  bootstrap %s: %.2f (%.2f-%.2f)", m, est, row["ci_lo"], row["ci_hi"])
    R.add("genotype", "c9_bootstrap", pd.DataFrame(rows), f"Non-parametric bootstrap ({nboot} samples) of the C9orf72 effect")


def _ipw(C, R, S):
    cfg = C.an["ipw"]
    yrs = tuple(cfg.get("years", C.years))
    X = C.cases[C.cases.year.between(*yrs)].dropna(subset=["early_death"]).copy()
    X["tested"] = (X.gene != "not_tested") * 1
    X["age_group"] = pd.cut(X.age, [0, 60, 70, 75, 80, 120], right=False).astype(str)
    X["bulb"] = X.bulbar.fillna(0)
    X["recent"] = (X.year >= cfg.get("period_split", (yrs[0] + yrs[1]) // 2)) * 1
    X["centre"] = X.referral_centre.fillna("missing").astype(str)
    f = "tested ~ age_group + sex + bulb + early_death + centre + recent"
    m = smf.logit(f, data=X).fit(disp=0)
    R.add("genotype", "ipw_testing_model", pd.DataFrame({"term": m.params.index, "OR": np.exp(m.params.values), "p": m.pvalues.values}),
          "Logistic model of being tested (inverse probability weights)")
    X["w"] = 1 / m.predict(X)
    GD = GenoData(C, yrs, True, D=X)
    rows = []
    for meth in ["coverage by age", "IPW"]:
        if meth == "IPW":
            ds = {g: (GD.lo, X[X.gene == g].groupby("lo").w.sum().reindex(GD.PY.index, fill_value=0).values, GD.PY.values) for g in ["WT", "C9orf72", "SOD1"]}
        else:
            ds = {g: GD.ds(g) for g in ["WT", "C9orf72", "SOD1"]}
        fr = fit_nl(SFG, *ds["WT"], x0=[-10, 0.105, -7], starts=30)
        for g in ["C9orf72", "SOD1"]:
            if ds[g][1].sum() < 10:
                continue
            fg = fit_nl(SFG, *ds[g], x0=[-10, 0.11, -8], starts=30)
            jr, (p0, p1) = joint_fit(SFG, [ds["WT"], ds[g]], [1], [fr.x, fg.x], starts=30)
            lr = 2 * (jr.fun - fr.fun - fg.fun)
            rows.append(dict(method=meth, gene=g, weighted_cases=ds[g][1].sum(), b=fg.x[1], b_WT=fr.x[1], p_common_shape=chi2.sf(lr, 1),
                             shift_years_earlier=(p1[0] - p0[0]) / p0[1]))
    R.add("genotype", "ipw_comparison", pd.DataFrame(rows), f"Coverage correction versus inverse probability weighting, {yrs[0]}-{yrs[1]}")


def _replication_2018(C, R):
    """Ordinary least squares of log incidence on log age, five-year classes, total population as denominator."""
    cfg = C.an["replication_2018"]
    yrs = tuple(cfg.get("years", [2007, 2015]))
    a0, a1 = cfg.get("ages", [35, 74])
    rows = []
    for label, years, (lo_, hi_) in [("exact replication", yrs, (a0, a1 + 1)), (f"same method, {yrs[0]}-{C.years[1]}", (yrs[0], C.years[1]), (a0, a1 + 1)),
                                     (f"same method, {yrs[0]}-{C.years[1]}, classes 40-64", (yrs[0], C.years[1]), (40, 65))]:
        G = C.cases[C.cases.year.between(*years)]
        PY = C.pop5[C.pop5.year.between(*years)].groupby("lo").PY.sum()
        for g, sel in [("all tested", G.gene != "not_tested"), ("all cases", G.gene.notna()), ("C9orf72", G.gene == "C9orf72"),
                       ("SOD1", G.gene == "SOD1"), ("TARDBP", G.gene == "TARDBP")]:
            n = G[sel].groupby("lo").size().reindex(PY.index, fill_value=0)
            m = (PY.index >= lo_) & (PY.index < hi_) & (n.values > 0)
            if m.sum() < 3:
                continue
            x = np.log(PY.index[m] + 2.5)
            y = np.log(n.values[m] / PY.values[m] * 1e5)
            r = sm.OLS(y, sm.add_constant(x)).fit()
            ci = r.conf_int()[1]
            rows.append(dict(analysis=label, group=g, cases=int(n.values[(PY.index >= lo_) & (PY.index < hi_)].sum()), classes_used=int(m.sum()),
                             slope=r.params[1], ci_lo=ci[0], ci_hi=ci[1], R2=r.rsquared))
    R.add("genotype", "replication_2018", pd.DataFrame(rows), "Log-log slopes with the 2018 method (OLS on five-year classes, total population)")
    # figure
    G = C.cases[C.cases.year.between(*yrs)]
    PY = C.pop5[C.pop5.year.between(*yrs)].groupby("lo").PY.sum()
    PY = PY[(PY.index >= 15) & (PY.index <= 90)]
    fig, ax = subplots(1, 1, 6.5, 4.5)
    a = ax[0, 0]
    a.set_yscale("log")
    tt = np.arange(30, 95, 0.5)
    for g, col in [("all tested", "#1B2A3A"), ("C9orf72", GENE_COL["C9orf72"])]:
        sel = G.gene != "not_tested" if g == "all tested" else G.gene == g
        n = G[sel].groupby("lo").size().reindex(PY.index, fill_value=0)
        k = n.values > 0
        a.plot(PY.index[k] + 2.5, n.values[k] / PY.values[k] * 1e5, "o", color=col, mec=BG, ms=5)
        m = (PY.index >= a0) & (PY.index <= a1) & k
        r = sm.OLS(np.log(n.values[m] / PY.values[m] * 1e5), sm.add_constant(np.log(PY.index[m] + 2.5))).fit()
        x = np.linspace(a0, a1 + 1, 50)
        a.plot(x, np.exp(r.params[0] + r.params[1] * np.log(x)), "--", color=col, lw=1.6, label=f"{g}: log-log slope {r.params[1]:.2f}")
        th = fit_nl(SFG, PY.index.values.astype(float), n.values.astype(float), PY.values, x0=[-10, 0.11, -7 if g != "C9orf72" else -9], starts=20).x
        a.plot(tt, hazard(SFG, th, tt) * 1e5, color=col, lw=2)
    logx(a, (30, 40, 50, 60, 70, 80, 90))
    a.set_xlabel("Age at onset", color=INK, fontsize=9)
    a.set_ylabel("Incidence per 100,000 person-years (total population)", color=INK, fontsize=9)
    a.set_title(f"{yrs[0]}-{yrs[1]}: log-log lines ({a0}-{a1}) and SF-Gompertz", fontsize=10, loc="left")
    a.legend(frameon=False, fontsize=7, loc="lower right")
    R.savefig(fig, "replication_2018")


def _cond(s, spec):
    if "in" in spec:
        return s.isin(spec["in"])
    if "ge" in spec:
        return s >= spec["ge"]
    if "lt" in spec:
        return s < spec["lt"]
    if "between" in spec:
        return s.between(*spec["between"])
    raise ValueError(f"unknown condition {spec}")


def _case_only_row(S, g1, g0, name, yrs):
    X = S[g1 | g0].assign(g=lambda x: g1.loc[x.index].astype(int), M=lambda x: (x.sex == "M") * 1)
    ols = smf.ols("age ~ g + M", data=X).fit()
    a1, a0 = S[g1].age, S[g0].age
    ci = ols.conf_int().loc["g"]
    return dict(comparison=name, years=f"{yrs[0]}-{yrs[1]}", n_exposed=len(a1), n_reference=len(a0), median_age_exposed=a1.median(),
                median_age_reference=a0.median(), difference_years=ols.params.g, ci_lo=ci[0], ci_hi=ci[1],
                years_earlier=-ols.params.g, years_earlier_ci=f"{-ci[1]:.1f} to {-ci[0]:.1f}", p=ols.pvalues.g)


def _sf_shape(C, Sx, g1, g0, my):
    """SF-Gompertz for exposed and reference groups; exposure = person-years x share typed (exposed or reference)."""
    PY = C.pop5[C.pop5.year.between(*my)].groupby("lo").PY.sum()
    lo_min, hi = C.an["age_range"]
    PY = PY[(PY.index >= lo_min) & (PY.index <= hi - 4)]
    cov = _coverage(Sx, PY.index, tested_mask=(g1 | g0))
    lo, E = PY.index.values.astype(float), PY.values * cov
    n1 = Sx[g1].groupby("lo").size().reindex(PY.index, fill_value=0).values.astype(float)
    n0 = Sx[g0].groupby("lo").size().reindex(PY.index, fill_value=0).values.astype(float)
    if n1.sum() < 10:
        return {}
    f0 = fit_nl(SFG, lo, n0, E, x0=[-10, 0.11, -6], starts=30).x
    f1 = fit_nl(SFG, lo, n1, E, x0=[-10, 0.11, -8], starts=30).x
    sep = nll(f0, SFG, lo, n0, E) + nll(f1, SFG, lo, n1, E)
    r, (p0, p1) = joint_fit(SFG, [(lo, n0, E), (lo, n1, E)], [1], [f0, f1], starts=40)
    lr = 2 * (r.fun - sep)
    return dict(b_reference=f0[1], b_exposed=f1[1], LR_shape=lr, p_shape=chi2.sf(lr, 1), shift_years_earlier=(p1[0] - p0[0]) / p0[1])


def _case_only(C, R, S, G, yrs):
    rows = []
    Sx = C.cases[C.cases.year.between(*yrs)]
    for g in ["C9orf72", "SOD1", "TARDBP", "FUS"]:
        g1, g0 = Sx.gene == g, Sx.gene == "WT"
        if g1.sum() >= 5:
            row = _case_only_row(Sx, g1, g0, f"{g} vs WT", yrs)
            if g != "C9orf72":
                row.update(_sf_shape(C, Sx, g1, g0, yrs))
            rows.append(row)
    for mod in C.an["modifiers"] or []:
        var = mod["variable"]
        if not C.has.get(var):
            continue
        my = tuple(mod.get("years", yrs))
        Sm = C.cases[C.cases.year.between(*my)]
        nonmut = ~Sm.gene.isin(CARRIER_GENES)
        g1 = _cond(Sm[var], mod["exposed"]) & nonmut
        g0 = _cond(Sm[var], mod["reference"]) & nonmut
        row = _case_only_row(Sm, g1, g0, mod["name"], my)
        row.update(_sf_shape(C, Sm, g1, g0, my))
        rows.append(row)
    if rows:
        T = pd.DataFrame(rows)
        k = T.comparison != "C9orf72 vs WT"
        T["p_holm"] = np.nan
        if k.any():
            T.loc[k, "p_holm"] = multipletests(T.p[k], method="holm")[1]
        R.add("genotype", "case_only", T, "Case-only differences in age at onset (adjusted for sex) and SF-Gompertz models with common shape")
    _exposures(C, R)


def _exposures(C, R):
    cfg = C.an["exposures"]
    if not cfg or not C.has["gene"]:
        return
    yrs = tuple(cfg.get("years", C.an["genotype_years"] or C.years))
    T = C.cases[C.cases.year.between(*yrs) & C.cases.gene.isin(["C9orf72", "WT"])].copy()
    T["C9"] = (T.gene == "C9orf72") * 1
    T["age10"] = (T.age - 65) / 10
    T["M"] = (T.sex == "M") * 1
    vars_ = {}
    if C.has["smoking"]:
        T["ever_smoking"] = T.smoking.isin(["former", "current"]).astype(float).where(T.smoking.notna())
        T["current_smoking"] = (T.smoking == "current").astype(float).where(T.smoking.notna())
        vars_.update(ever_smoking="exposure", current_smoking="exposure")
    if C.has["hypertension"]:
        vars_["hypertension"] = "negative control"
    rows = []
    for v, role in vars_.items():
        s = T.dropna(subset=[v])
        for adj in ["", "+ age10 + I(age10**2) + M + year"]:
            mm = smf.logit(f"C9 ~ {v} {adj}", data=s).fit(disp=0)
            ci = mm.conf_int().loc[v]
            rows.append(dict(variable=v, role=role, adjustment="age, sex, year" if adj else "none", n=len(s), C9=int(s.C9.sum()),
                             exposed_C9=int(s[s.C9 == 1][v].sum()), OR=np.exp(mm.params[v]), ci_lo=np.exp(ci[0]), ci_hi=np.exp(ci[1]), p=mm.pvalues[v]))
    if rows:
        R.add("genotype", "exposure_c9_interaction", pd.DataFrame(rows), f"Case-only association between exposures and C9orf72 (C9orf72 vs WT), {yrs[0]}-{yrs[1]}")


def _figure(C, R, GD):
    fig, ax = subplots(1, 1, 6.5, 4.5)
    a = ax[0, 0]
    a.set_yscale("log")
    tt = np.arange(15, 95, 0.5)
    pw, pc = R.obj[("c9_joint", SFG)]
    for g, p in [("WT", pw), ("C9orf72", pc)]:
        lo, n, E = GD.ds(g)
        k = n > 0
        a.plot(lo[k] + 2.5, n[k] / E[k] * 1e5, "o", ms=6, color=GENE_COL[g], mec=BG, mew=1.5, zorder=3, label=g)
        a.plot(tt, hazard(SFG, p, tt) * 1e5, "-", lw=2, color=GENE_COL[g])
    a.set_ylim(0.003, 30)
    a.set_xlabel("Age at onset", color=INK, fontsize=9)
    a.set_ylabel("Incidence per 100,000 person-years (corrected for testing)", color=INK, fontsize=9)
    a.set_title(f"By genotype, {GD.years[0]}-{GD.years[1]}: SF-Gompertz with common b", fontsize=10, loc="left")
    a.legend(frameon=False, fontsize=8, loc="lower center")
    R.savefig(fig, "incidence_by_genotype")
