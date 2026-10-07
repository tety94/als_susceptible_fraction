"""Clinical phenotype (or site of onset when phenotype is not recorded): susceptible-fraction
models by group, shape and timing relative to the reference group, sex within bulbar onset,
limb of onset within the classic phenotype, decomposition of the aggregate curve as a mixture
of phenotype-specific curves, and leave-one-phenotype-out."""
import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import chi2

from ..config import PHENOTYPES
from ..figures import BG, INK, PHEN_COL, SEX_COL, SEX_LAB, subplots
from ..models import SFG, SFW, START_SF, describe_sf, expected, fit_nl, joint_fit, nll, poisson_ll
from ..stats import pow_vs_exp

log = logging.getLogger("alscurve")


def compare(C, D, col, cats, ref, sex=None, label="", starts=40, min_cases=20):
    """SF-Gompertz and SF-Weibull by group; common-shape test and shift relative to ref."""
    def ds(sel):
        return C.ds(D[sel], sex=sex)
    dref = ds(D[col] == ref)
    fref = fit_nl(SFG, *dref, x0=START_SF[SFG], starts=starts).x
    rows = []
    for ct in cats:
        sel = D[col] == ct
        d = ds(sel)
        if d[1].sum() < min_cases:
            continue
        fg = fit_nl(SFG, *d, x0=START_SF[SFG], starts=starts)
        fw = fit_nl(SFW, *d, x0=START_SF[SFW], starts=starts)
        dg, dw = describe_sf(SFG, fg.x), describe_sf(SFW, fw.x)
        s = D[sel] if not sex else D[sel & (D.sex == sex)]
        lo = d[0]
        k = (lo >= 20) & (lo < 75)
        r = sm.GLM(d[1][k], sm.add_constant(np.log(lo[k] + 2.5)), family=sm.families.Poisson(), offset=np.log(d[2][k])).fit()
        row = dict(analysis=label, group=ct, n=int(d[1].sum()), men_pct=100 * (D[sel].sex == "M").mean(),
                   median_age_at_onset=s.age.median(), pi_one_in=dg["pi_one_in"], b=fg.x[1],
                   median_age_susceptible=dg["median_age_susceptible"], weibull_k=dw["shape_value"],
                   dAIC_SFW_minus_SFG=2 * (fw.fun - fg.fun), loglog_slope_20_74=r.params[1],
                   slope_ci=f"{r.conf_int()[1, 0]:.2f}-{r.conf_int()[1, 1]:.2f}")
        if ct != ref:
            sep = nll(fref, SFG, *dref) + fg.fun
            jr, (p0, p1) = joint_fit(SFG, [dref, d], [1], [fref, fg.x], starts=starts)
            lr = 2 * (jr.fun - sep)
            row.update(reference=ref, LR_common_shape=lr, p_common_shape=chi2.sf(lr, 1), shift_years_earlier=(p1[0] - p0[0]) / p0[1])
        rows.append(row)
    return pd.DataFrame(rows)


def run(C, R, S):
    D = C.cases
    if C.has["phenotype"]:
        col, cats, ref = "phenotype", [p for p in PHENOTYPES if (D.phenotype == p).any()], "Classic"
        excluded = D[D.phenotype.isna()]
        R.add("phenotype", "excluded", pd.DataFrame([dict(cases_without_phenotype_class=len(excluded))]), "Cases without a phenotype class")
        D = D[D.phenotype.notna()]
    elif D.onset_group.notna().any():
        col, cats, ref = "onset_group", [g for g in ["spinal", "bulbar", "respiratory"] if (D.onset_group == g).any()], "spinal"
        D = D[D.onset_group.notna()]
    else:
        return
    T = compare(C, D, col, cats, ref, label="both sexes")
    R.add("phenotype", "by_group", T, f"SF models by {col.replace('_', ' ')}, both sexes")
    T2 = pd.concat([compare(C, D, col, cats, ref, sex=sx, label=SEX_LAB[sx]) for sx in "MF"])
    R.add("phenotype", "by_group_and_sex", T2, f"SF models by {col.replace('_', ' ')} and sex")
    log.info("  phenotype models fitted")

    bul = "Bulbar" if col == "phenotype" else "bulbar"
    dsM, dsF = C.ds(D[D[col] == bul], sex="M"), C.ds(D[D[col] == bul], sex="F")
    fM = fit_nl(SFG, *dsM, x0=[-10, 0.12, -7], starts=40)
    fF = fit_nl(SFG, *dsF, x0=[-10, 0.12, -7], starts=40)
    rows = []
    for share, lab, df in [([1], "common shape", 1), ([0, 1], "only pi differs", 2)]:
        jr, pars = joint_fit(SFG, [dsM, dsF], share, [fM.x, fF.x], starts=40)
        lr = 2 * (jr.fun - fM.fun - fF.fun)
        rows.append(dict(group=bul, test=lab, LR=lr, df=df, p=chi2.sf(lr, df), b_M=fM.x[1], b_F=fF.x[1],
                         pi_one_in_M=1 / expit(pars[0][2]), pi_one_in_F=1 / expit(pars[1][2])))
    R.add("phenotype", "bulbar_men_vs_women", pd.DataFrame(rows), "Bulbar onset: men versus women")
    _curves_fig(R, "bulbar_men_vs_women", [(f"{bul} onset", [(SEX_LAB["M"], dsM, fM.x, SEX_COL["M"]), (SEX_LAB["F"], dsF, fF.x, SEX_COL["F"])])])

    if col == "phenotype" and C.has["site"] and {"upper_limb", "lower_limb"} <= set(D.site.dropna()):
        D2 = D.copy()
        D2["limb"] = np.select([(D2.phenotype == "Classic") & (D2.site == "upper_limb"), (D2.phenotype == "Classic") & (D2.site == "lower_limb"),
                                (D2.phenotype == "UMN-predominant") & (D2.site == "upper_limb"), (D2.phenotype == "UMN-predominant") & (D2.site == "lower_limb")],
                               ["Classic, upper limb", "Classic, lower limb", "UMN, upper limb", "UMN, lower limb"], default="")
        T3 = pd.concat([compare(C, D2, "limb", ["Classic, lower limb", "Classic, upper limb"], "Classic, lower limb", label="classic, both sexes")]
                       + [compare(C, D2, "limb", ["Classic, lower limb", "Classic, upper limb"], "Classic, lower limb", sex=sx, label=f"classic, {SEX_LAB[sx]}") for sx in "MF"]
                       + [compare(C, D2, "limb", ["UMN, lower limb", "UMN, upper limb"], "UMN, lower limb", label="UMN-predominant, both sexes")])
        R.add("phenotype", "limb_of_onset", T3, "Upper- versus lower-limb onset within the classic and UMN-predominant phenotypes")
        panels = []
        for ttl, a_, b_ in [("Classic phenotype", "Classic, lower limb", "Classic, upper limb"), ("UMN-predominant phenotype", "UMN, lower limb", "UMN, upper limb")]:
            cur = []
            for lab, col_ in [(a_, "#2a78d6"), (b_, "#d1495b")]:
                d_ = C.ds(D2[D2.limb == lab])
                if d_[1].sum() >= 20:
                    cur.append((lab.split(", ")[1], d_, fit_nl(SFG, *d_, x0=START_SF[SFG], starts=20).x, col_))
            if cur:
                panels.append((ttl, cur))
        _curves_fig(R, "limb_of_onset", panels)

    if col == "phenotype":
        _mixture(C, R, D, cats)
        _leave_one_out(C, R, D, cats)
    _figure(C, R, D, col, cats)
    _figure_by_sex(C, R, D, col, cats)


def _mixture(C, R, D, cats):
    rows, comp, FIT = [], [], {}
    for sx in "MF":
        lo, _, E = C.ds(D, sex=sx)
        N = {ph: C.ds(D[D.phenotype == ph], sex=sx)[1] for ph in cats}
        agg = sum(N.values())
        fa = fit_nl(SFG, lo, agg, E, x0=[-10, 0.105, -5.7], starts=30)
        fw = fit_nl(SFW, lo, agg, E, x0=[-28, 6, -5.7], starts=30)
        ma, mw = expected(SFG, fa.x, lo, E), expected(SFW, fw.x, lo, E)
        share = {ph: N[ph].sum() / agg.sum() for ph in cats}
        ll_prop = sum(poisson_ll(N[ph], ma * share[ph]) for ph in cats)
        fits = {ph: fit_nl(SFG, lo, N[ph], E, x0=[-10, 0.105, -7], starts=30) for ph in cats}
        jr, _ = joint_fit(SFG, [(lo, N[ph], E) for ph in cats], [1], [fits[ph].x for ph in cats], starts=40)
        ll_mix = -sum(fits[ph].fun for ph in cats)
        np_ = len(cats)
        for lab, ll, k in [("single curve, constant composition with age", ll_prop, 3 + np_ - 1),
                           ("common shape, own level and pi", -jr.fun, 1 + 2 * np_),
                           ("own curve per phenotype (mixture)", ll_mix, 3 * np_)]:
            rows.append(dict(sex=sx, model=lab, n_par=k, logL=ll, AIC=-2 * ll + 2 * k))
        mm = sum(expected(SFG, fits[ph].x, lo, E) for ph in cats)
        mb = expected(SFG, fits["Bulbar"].x, lo, E) if "Bulbar" in fits else np.zeros(len(lo))
        for i, l in enumerate(lo):
            comp.append(dict(sex=sx, age_class=f"{int(l)}-{int(l) + 4}", observed=agg[i], expected_mixture=mm[i],
                             expected_single_SFG=ma[i], expected_single_SFW=mw[i],
                             bulbar_share_observed=N["Bulbar"][i] / agg[i] if ("Bulbar" in N and agg[i]) else np.nan,
                             bulbar_share_mixture=mb[i] / mm[i]))
        rows.append(dict(sex=sx, model="Pearson chi2 on the aggregate: mixture / single SFG / single SFW",
                         logL=np.nan, AIC=np.nan,
                         note=f"{((agg - mm) ** 2 / mm).sum():.1f} / {((agg - ma) ** 2 / ma).sum():.1f} / {((agg - mw) ** 2 / mw).sum():.1f} ({len(lo)} classes)"))
        FIT[sx] = dict(lo=lo, E=E, N=N, agg=agg, fits={ph: fits[ph].x for ph in cats}, single=fa.x)
    T = pd.DataFrame(rows)
    T["dAIC"] = T.groupby("sex").AIC.transform(lambda x: x - x.min())
    R.add("phenotype", "mixture_models", T, "Phenotype x age table: single curve, common shape, mixture of phenotype-specific curves")
    R.add("phenotype", "mixture_reconstruction", pd.DataFrame(comp), "Observed and expected cases on the aggregate curve")
    R.obj["mixture"] = FIT
    # figure: decomposition
    fig, ax = subplots(1, 3, 15, 4.4)
    tt = np.arange(15, 95, 0.5)
    from ..models import hazard
    for j, sx in enumerate("MF"):
        a = ax[0, j]
        a.set_yscale("log")
        F = FIT[sx]
        k = F["agg"] > 0
        a.plot(F["lo"][k] + 2.5, F["agg"][k] / F["E"][k] * 1e5, "o", color="#333", ms=5, mec=BG, zorder=4)
        tot = 0
        for ph in cats:
            h = hazard(SFG, F["fits"][ph], tt) * 1e5
            tot = tot + h
            a.plot(tt, h, color=PHEN_COL[ph], lw=1.4, label=ph)
        a.plot(tt, tot, color="#111", lw=2.2, label="sum")
        a.plot(tt, hazard(SFG, F["single"], tt) * 1e5, "--", color="#999", lw=2, label="single curve")
        a.set_ylim(0.005, 30)
        a.set_title(SEX_LAB[sx], fontsize=10, loc="left")
        a.set_xlabel("Age at onset", color=INK, fontsize=9)
    ax[0, 0].set_ylabel("Incidence per 100,000 person-years", color=INK, fontsize=9)
    ax[0, 1].legend(frameon=False, fontsize=7, loc="lower center", ncol=2)
    a = ax[0, 2]
    F = FIT["M"]
    FF = FIT["F"]
    mu = {ph: expected(SFG, F["fits"][ph], F["lo"], F["E"]) + expected(SFG, FF["fits"][ph], FF["lo"], FF["E"]) for ph in cats}
    tot = sum(mu.values())
    obs = {ph: F["N"][ph] + FF["N"][ph] for ph in cats}
    ot = sum(obs.values())
    for ph in cats:
        a.plot(F["lo"] + 2.5, mu[ph] / tot, color=PHEN_COL[ph], lw=2)
        k = ot >= 5
        a.plot(F["lo"][k] + 2.5, obs[ph][k] / ot[k], "o", color=PHEN_COL[ph], ms=4)
    a.set_title("Share of each phenotype by age", fontsize=10, loc="left")
    a.set_xlabel("Age at onset", color=INK, fontsize=9)
    R.savefig(fig, "phenotype_mixture")


def _leave_one_out(C, R, D, cats):
    lo, hi = C.an["rising_window"]
    subsets = {"all phenotypes": cats}
    for ph in cats:
        subsets[f"without {ph}"] = [p for p in cats if p != ph]
    spinal = [p for p in cats if p not in ("Bulbar", "Respiratory")]
    subsets["spinal only (without bulbar and respiratory)"] = spinal
    for ph in ["Bulbar", "Classic"]:
        if ph in cats:
            subsets[f"{ph} only"] = [ph]
    rows = []
    for lab, ph in subsets.items():
        d = D[D.phenotype.isin(ph)]
        A = C.table(d)
        pe = pow_vs_exp(A, lo, hi + 1, "MF")
        pe2 = pow_vs_exp(A, 20, 75, "MF", profile=False)
        row = dict(subset=lab, cases=len(d), cases_rising_window=pe["cases"], log10_LR_exp_vs_power=pe["log10_LR_exp_vs_power"],
                   boxcox_p=pe["boxcox_p"], boxcox_ci=f"{pe['boxcox_p_lo']:.2f}-{pe['boxcox_p_hi']:.2f}",
                   loglog_slope_20_74=pe2["slope_k_minus_1"])
        for sx in "MF":
            ds = C.ds(d, sex=sx)
            g = fit_nl(SFG, *ds, x0=[-10, 0.105, -6], starts=25)
            w = fit_nl(SFW, *ds, x0=[-28, 6, -6], starts=25)
            dg = describe_sf(SFG, g.x)
            row.update({f"b_{sx}": g.x[1], f"pi_one_in_{sx}": dg["pi_one_in"], f"median_age_susceptible_{sx}": dg["median_age_susceptible"],
                        f"dAIC_SFW_minus_SFG_{sx}": 2 * (w.fun - g.fun)})
        rows.append(row)
    T = R.add("phenotype", "leave_one_phenotype_out", pd.DataFrame(rows),
              f"Leave-one-phenotype-out: rising limb {lo}-{hi} (positive log10 LR favours the exponential) and whole-curve models")
    _loo_fig(R, T)


def _figure(C, R, D, col, cats):
    fig, ax = subplots(1, 1, 6.5, 4.5)
    a = ax[0, 0]
    a.set_yscale("log")
    tt = np.arange(15, 95, 0.5)
    from ..models import hazard
    for ct in cats:
        ds = C.ds(D[D[col] == ct])
        if ds[1].sum() < 20:
            continue
        th = fit_nl(SFG, *ds, x0=START_SF[SFG], starts=20).x
        k = ds[1] > 0
        a.plot(ds[0][k] + 2.5, ds[1][k] / ds[2][k] * 1e5, "o", color=PHEN_COL.get(ct, "#555"), ms=4, mec=BG)
        a.plot(tt, hazard(SFG, th, tt) * 1e5, color=PHEN_COL.get(ct, "#555"), lw=1.8, label=ct)
    a.set_ylim(0.003, 10)
    a.set_xlabel("Age at onset", color=INK, fontsize=9)
    a.set_ylabel("Incidence per 100,000 person-years", color=INK, fontsize=9)
    a.legend(frameon=False, fontsize=7, loc="upper left")
    R.savefig(fig, f"incidence_by_{col}")


def _curves_fig(R, name, panels):
    """panels: list of (title, [(label, ds, theta, colour), ...]); incidence points and SF-Gompertz curves."""
    from ..models import hazard
    fig, ax = subplots(1, len(panels), 5.6 * len(panels), 4.4)
    tt = np.arange(15, 95, 0.5)
    for a, (title, curves) in zip(ax[0], panels):
        a.set_yscale("log")
        for lab, ds, th, col in curves:
            k = ds[1] > 0
            a.plot(ds[0][k] + 2.5, ds[1][k] / ds[2][k] * 1e5, "o", color=col, ms=5, mec=BG, zorder=3)
            a.plot(tt, hazard(SFG, th, tt) * 1e5, color=col, lw=2, label=f"{lab} (n = {int(ds[1].sum())})")
        a.set_ylim(0.003, 10)
        a.set_xlabel("Age at onset", color=INK, fontsize=9)
        a.set_title(title, fontsize=10, loc="left")
        a.legend(frameon=False, fontsize=8, loc="upper left")
    ax[0, 0].set_ylabel("Incidence per 100,000 person-years", color=INK, fontsize=9)
    R.savefig(fig, name)


def _loo_fig(R, T):
    fig, ax = subplots(1, 2, 12, max(3.5, 0.34 * len(T) + 1.2))
    y = np.arange(len(T))[::-1]
    a = ax[0, 0]
    a.barh(y, T.log10_LR_exp_vs_power, color="#2a78d6")
    a.axvline(0, color=INK, lw=1)
    a.set_yticks(y)
    a.set_yticklabels(T.subset, fontsize=8)
    a.set_xlabel("log10 LR, exponential vs power law (rising limb)", color=INK, fontsize=9)
    a = ax[0, 1]
    for off, sx in [(-0.2, "M"), (0.2, "F")]:
        a.barh(y + off, T[f"dAIC_SFW_minus_SFG_{sx}"], height=0.38, color=SEX_COL[sx], label=SEX_LAB[sx])
    a.axvline(0, color=INK, lw=1)
    a.set_yticks(y)
    a.set_yticklabels([])
    a.set_xlabel("AIC(SF-Weibull) - AIC(SF-Gompertz)", color=INK, fontsize=9)
    a.legend(frameon=False, fontsize=8)
    R.savefig(fig, "leave_one_phenotype_out")


def _figure_by_sex(C, R, D, col, cats):
    """One panel per group, men and women with their own SF-Gompertz curve."""
    from ..models import hazard
    cats = [c for c in cats if C.ds(D[D[col] == c])[1].sum() >= 20]
    if not cats:
        return
    ncol = min(3, len(cats))
    nrow = -(-len(cats) // ncol)
    fig, ax = subplots(nrow, ncol, 5.2 * ncol, 4.1 * nrow)
    tt = np.arange(15, 95, 0.5)
    for a, ct in zip(ax.flat, cats):
        a.set_yscale("log")
        for sx in "MF":
            ds = C.ds(D[D[col] == ct], sex=sx)
            if ds[1].sum() < 10:
                continue
            th = fit_nl(SFG, *ds, x0=START_SF[SFG], starts=20).x
            k = ds[1] > 0
            a.plot(ds[0][k] + 2.5, ds[1][k] / ds[2][k] * 1e5, "o", color=SEX_COL[sx], ms=4, mec=BG, zorder=3)
            a.plot(tt, hazard(SFG, th, tt) * 1e5, color=SEX_COL[sx], lw=1.8, label=f"{SEX_LAB[sx]} (n = {int(ds[1].sum())})")
        a.set_ylim(0.003, 10)
        a.set_title(ct, fontsize=10, loc="left")
        a.set_xlabel("Age at onset", color=INK, fontsize=9)
        a.legend(frameon=False, fontsize=7, loc="upper left")
    for a in ax.flat[len(cats):]:
        a.set_visible(False)
    for a in ax[:, 0]:
        a.set_ylabel("Incidence per 100,000 person-years", color=INK, fontsize=9)
    R.savefig(fig, f"incidence_by_{col}_and_sex")
