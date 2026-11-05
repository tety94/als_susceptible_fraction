"""Whole age range: nine model classes by sex, sex tests, cumulative risk (net and with death as
competing event), share of pi expressed by age, under-ascertainment, periods, familial cases,
single-year denominators, birth cohort."""
import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import chi2

from ..figures import BG, INK, SEX_COL, SEX_LAB, subplots
from ..models import (MODELS, SFG, SFW, SHG, SHW, SharedFrailty, cif_competing, cif_sfm, cum_mortality, cumulative_hazard_sf,
                      describe_sf, fit_nl, fit_sfm, hazard, hazard_sfm, joint_fit, nll, onset_density, sat_ll)

log = logging.getLogger("alscurve")
EXTENDED = [SFG, SFW, "Gompertz + gamma frailty", "Weibull + gamma frailty", "Beta"]


def fit_models(ds, models, starts, x0=None):
    out = {}
    for m in models:
        out[m] = fit_nl(m, *ds, x0=None if x0 is None else x0.get(m), starts=starts)
    return out


def _mu_fun(mort, sx):
    """All-cause mortality per person-year for sex sx. mort = {"M": (ages, mu), "F": (ages, mu)}."""
    a_, mu_ = mort[sx]
    a_, mu_ = np.asarray(a_, float), np.asarray(mu_, float)
    return lambda t: np.interp(t, a_, mu_)


def run(C, R, S):
    st = S["starts"]
    fits, rows = {}, []
    dsx = {sx: C.ds(sex=sx) for sx in "MF"}
    for sx in "MF":
        ds = dsx[sx]
        for m in MODELS:
            r = fit_nl(m, *ds, starts=st)
            fits[(sx, m)] = r.x
            k = len(MODELS[m])
            row = dict(sex=sx, model=m, n_par=k, logL=-r.fun, AIC=2 * r.fun + 2 * k,
                       deviance=2 * (r.fun + sat_ll(ds[1])), df=len(ds[1]) - k, parameters=np.round(r.x, 5).tolist())
            if m in (SFG, SFW):
                row.update(describe_sf(m, r.x))
            rows.append(row)
    F = pd.DataFrame(rows)
    F["dAIC"] = F.groupby("sex").AIC.transform(lambda x: x - x.min())
    F["dAIC_vs_SF_Gompertz"] = F.AIC - F.sex.map(F[F.model == SFG].set_index("sex").AIC)
    R.add("wholecurve", "models", F.sort_values(["sex", "AIC"]), "Models of incidence over the whole age range, by sex")
    R.obj["fits"] = fits
    R.obj["ds_sex"] = dsx
    log.info("  whole-curve models fitted")

    # sex: common shape; only pi differs
    rows = []
    for m in [SFG, SFW]:
        sep = nll(fits[("M", m)], m, *dsx["M"]) + nll(fits[("F", m)], m, *dsx["F"])
        for share, lab, df in [([1], "common shape", 1), ([0, 1], "only pi differs", 2)]:
            r, pars = joint_fit(m, [dsx["M"], dsx["F"]], share, [fits[("M", m)], fits[("F", m)]])
            lr = 2 * (r.fun - sep)
            rows.append(dict(model=m, test=lab, LR=lr, df=df, p=chi2.sf(lr, df), pi_one_in_M=1 / expit(pars[0][2]),
                             pi_one_in_F=1 / expit(pars[1][2]), ratio_pi_M_F=expit(pars[0][2]) / expit(pars[1][2]), shape=pars[0][1]))
    R.add("wholecurve", "sex_tests", pd.DataFrame(rows), "Men versus women: common shape, and common shape and level (only pi differs)")

    # share of pi expressed by age and cumulative risk
    rows = []
    for sx in "MF":
        for m in [SFG, SFW]:
            th = fits[(sx, m)]
            row = dict(sex=sx, model=m, pi_one_in=1 / expit(th[2]))
            for age in [70, 80, 85, 90, 95, 100]:
                row[f"share_of_pi_expressed_by_{age}"] = 1 - np.exp(-cumulative_hazard_sf(m, th, age))
            rows.append(row)
    R.add("wholecurve", "share_of_pi_expressed", pd.DataFrame(rows), "Share of the susceptible fraction expressed by age")
    ages = np.arange(30, 100, 5)
    cum = pd.DataFrame({"age": ages})
    for sx in "MF":
        th = fits[(sx, SFG)]
        cum[f"cumulative_risk_pct_{sx}"] = 100 * expit(th[2]) * (1 - np.exp(-cumulative_hazard_sf(SFG, th, ages)))

    # death from other causes as competing event (post-estimation: parameters are unchanged)
    mort = C.an.get("mortality")
    desc = "Cumulative risk (%) by age, SF-Gompertz model (net: no competing deaths)"
    if mort:
        for sx in "MF":
            th = fits[(sx, SFG)]
            cif, net = cif_competing(SFG, th, _mu_fun(mort, sx), ages)
            cum[f"cumulative_risk_competing_pct_{sx}"] = 100 * cif
            cum[f"net_check_pct_{sx}"] = 100 * net
            cum[f"share_of_pi_realized_{sx}"] = cif / expit(th[2])
            gap = np.abs(100 * net - cum[f"cumulative_risk_pct_{sx}"]).max()
            if gap > 0.01:
                log.warning("  net risk check (sex %s): max difference %.4f percentage points", sx, gap)
        note = C.an.get("mortality_note", "life table")
        desc += f"; competing = death from all causes as competing event ({note})"
        mu_ages = np.arange(30, 100)
        R.add("wholecurve", "mortality_used",
              pd.DataFrame({"age": mu_ages, **{f"mu_per_1000_{sx}": 1000 * _mu_fun(mort, sx)(mu_ages + 0.5) for sx in "MF"}}),
              f"All-cause mortality per 1000 person-years used as competing event: {note}")
        log.info("  cumulative risk with competing event done")
    else:
        log.info("  no mortality table: cumulative risk is net only (no competing event)")
    ref = C.an["reference_cumulative_risk"]
    if ref:
        rr = pd.DataFrame({"age": ref["ages"], "reference_pct_M": ref["M"], "reference_pct_F": ref["F"]})
        cum = cum.merge(rr, on="age", how="left")
    R.add("wholecurve", "cumulative_risk", cum, desc + (f"; reference: {ref['source']}" if ref else ""))

    # under-ascertainment at older ages
    rows = []
    for sn, sc in {"base": {}, **C.an["under_ascertainment"]}.items():
        for sx in "MF":
            lo, n, E = dsx[sx]
            if sc == "truncate":
                k = lo < 80
                lo, n, E = lo[k], n[k], E[k]
                c = np.ones(len(lo))
            else:
                c = np.array([sc.get(int(x), 1.0) for x in lo])
            for m in EXTENDED:
                r = fit_nl(m, lo, n, E * c, x0=fits[(sx, m)], starts=max(5, st // 2))
                row = dict(scenario=sn, sex=sx, model=m, AIC=2 * r.fun + 6)
                if m in (SFG, SFW):
                    row.update(describe_sf(m, r.x))
                rows.append(row)
    T = pd.DataFrame(rows)
    T["dAIC"] = T.groupby(["scenario", "sex"]).AIC.transform(lambda x: x - x.min())
    R.add("wholecurve", "under_ascertainment", T, "Whole-curve models under assumed under-ascertainment at older ages (completeness 75-79/80-84/85+)")
    log.info("  under-ascertainment done")
    if mort and C.an.get("shared_frailty_mortality", True):
        try:
            _shared_frailty(C, R, S, fits, F, dsx, mort)
        except Exception:
            log.exception("  shared-frailty model with mortality failed; the other results are not affected")
    if mort:
        try:
            _susceptible_mortality(C, R, S, fits, dsx, mort)
        except Exception:       # a sensitivity analysis must not stop the rest of the step
            log.exception("  susceptible-mortality sensitivity failed; the other results are not affected")

    _subsets(C, R, S, fits)
    _cohort_period(C, R)
    _figure(C, R, fits)


def _shared_frailty(C, R, S, fits, F, dsx, mort):
    """Alternative to the susceptible fraction with death as competing event: a gamma frailty shared between ALS and
    all-cause mortality (mortality taken from the life table, not estimated). Same Poisson likelihood on the cases and
    three parameters, so AIC is directly comparable with the models of the `models` table."""
    st = max(8, S["starts"] // 2)
    rows, fitted = [], {}
    for sx in "MF":
        SF = SharedFrailty(_mu_fun(mort, sx))
        ds = dsx[sx]
        d = F[F.sex == sx]
        for m in (SHG, SHW):
            r = SF.fit(m, *ds, starts=st)
            fitted[(sx, m)] = (r.x, SF)
            aic = 2 * r.fun + 6
            same_baseline = "Gompertz + gamma frailty" if m == SHG else "Weibull + gamma frailty"
            cif = 100 * SF.cif(m, r.x, np.array([85.0, 95.0]))
            rows.append(dict(sex=sx, model=m, n_par=3, logL=-r.fun, AIC=aic, deviance=2 * (r.fun + sat_ll(ds[1])), df=len(ds[1]) - 3,
                             dAIC_vs_SF_Gompertz=aic - d[d.model == SFG].AIC.iloc[0],
                             dAIC_vs_same_baseline_gamma_frailty=aic - d[d.model == same_baseline].AIC.iloc[0],
                             best_existing_model=d.loc[d.AIC.idxmin(), "model"], dAIC_vs_best_existing=aic - d.AIC.min(),
                             frailty_variance=float(np.exp(r.x[2])), shape_value=r.x[1] if m == SHG else r.x[1] + 1,
                             cumulative_risk_85_pct=cif[0], cumulative_risk_95_pct=cif[1], parameters=np.round(r.x, 5).tolist()))
    R.add("wholecurve", "shared_frailty_mortality", pd.DataFrame(rows),
          "Gamma frailty shared between ALS and all-cause mortality (competing event, mortality from the life table) versus the existing models")
    log.info("  shared-frailty model with mortality done")

    A = R.obj["rates"]
    tt = np.arange(15, 95, 0.5)
    fig, ax = subplots(1, 2, 10.4, 4.3)
    for j, sx in enumerate("MF"):
        a = ax[0, j]
        a.set_yscale("log")
        d = A[(A.sex == sx) & (A.n > 0) & (A.lo <= 90)]
        a.plot(d.t, d.n / d.PY * 1e5, "o", ms=6, color="#888888", mec=BG, mew=1.5, zorder=3, label="observed")
        a.plot(tt, hazard(SFG, fits[(sx, SFG)], tt) * 1e5, lw=2.2, color=SEX_COL[sx], label=SFG)
        th, SF = fitted[(sx, SHG)]
        a.plot(tt, SF.hazard(SHG, th, tt) * 1e5, "--", lw=2, color="#7b5ea7", label=SHG)
        a.plot(tt, hazard("Gompertz + gamma frailty", fits[(sx, "Gompertz + gamma frailty")], tt) * 1e5, ":", lw=2, color="#1baf7a",
               label="Gompertz + gamma frailty (ALS only)")
        a.set_ylim(0.01, 30)
        a.set_xlabel("Age at onset", color=INK, fontsize=9)
        if j == 0:
            a.set_ylabel("Incidence per 100,000 person-years", color=INK, fontsize=9)
        a.set_title(SEX_LAB[sx], fontsize=10, loc="left")
        a.legend(frameon=False, fontsize=7, loc="lower center")
    fig.suptitle("Susceptible fraction versus a frailty shared with all-cause mortality", fontsize=10, x=0.01, ha="left")
    R.savefig(fig, "shared_frailty_mortality")


def _susceptible_mortality(C, R, S, fits, dsx, mort):
    """Sensitivity: susceptible people die at RR times the mortality of the others (RR = 1: independence).
    SF-Gompertz is refitted with RR fixed; table and figure show what changes (pi, b, AIC, curve, lifetime risk)."""
    rrs = sorted(set(float(x) for x in (C.an.get("susceptible_mortality_rr") or [])) - {1.0})
    if not rrs:
        return
    st = max(5, S["starts"] // 2)
    rows, fitted = [], {}
    for sx in "MF":
        Mf = cum_mortality(_mu_fun(mort, sx))
        ds, x = dsx[sx], fits[(sx, SFG)]
        entries = [(1.0, x, nll(x, SFG, *ds))]                  # independence = the base fit
        for rr in rrs:                                           # each fit starts from the previous solution
            r = fit_sfm(SFG, *ds, Mf, rr, x0=x, starts=st)
            x = r.x
            entries.append((rr, r.x, r.fun))
        for rr, th, f in entries:
            dg = describe_sf(SFG, th)
            cif = 100 * cif_sfm(SFG, th, Mf, rr, [85.0, 95.0])
            inc = 1e5 * hazard_sfm(SFG, th, np.array([70.0, 80.0, 90.0]), Mf, rr)
            rows.append(dict(sex=sx, rr_mortality_susceptible=rr, logL=-f, AIC=2 * f + 6, pi_one_in=dg["pi_one_in"], b=dg["shape_value"],
                             doubling_years=dg["doubling_years"], median_age_susceptible=dg["median_age_susceptible"],
                             cumulative_risk_85_pct=cif[0], cumulative_risk_95_pct=cif[1],
                             incidence_70_per_1e5=inc[0], incidence_80_per_1e5=inc[1], incidence_90_per_1e5=inc[2]))
            fitted[(sx, rr)] = (th, Mf)
    T = pd.DataFrame(rows)
    T["dAIC_vs_independent"] = T.AIC - T.groupby("sex").AIC.transform("first")
    R.add("wholecurve", "susceptible_mortality", T,
          "SF-Gompertz refitted with susceptible people dying at RR times the mortality of the others (RR fixed; RR = 1 is the base model)")
    log.info("  susceptible-mortality sensitivity done")

    A = R.obj["rates"]
    tt = np.arange(15, 95, 0.5)
    styles = [("-", 2.4, 1.0), ("--", 1.8, 0.9), ("-.", 1.8, 0.8), (":", 2.0, 0.8), ((0, (5, 1)), 1.6, 0.7)]
    fig, ax = subplots(1, 2, 10.4, 4.3)
    for j, sx in enumerate("MF"):
        a = ax[0, j]
        a.set_yscale("log")
        d = A[(A.sex == sx) & (A.n > 0) & (A.lo <= 90)]
        a.plot(d.t, d.n / d.PY * 1e5, "o", ms=6, color=SEX_COL[sx], mec=BG, mew=1.5, zorder=3, label="observed")
        for k, rr in enumerate([1.0] + rrs):
            th, Mf = fitted[(sx, rr)]
            ls, lw, al = styles[min(k, len(styles) - 1)]
            a.plot(tt, hazard_sfm(SFG, th, tt, Mf, rr) * 1e5, ls=ls, lw=lw, alpha=al, color=SEX_COL[sx],
                   label="RR = 1 (independent)" if rr == 1 else f"RR = {rr:g}")
        a.set_ylim(0.01, 30)
        a.set_xlabel("Age at onset", color=INK, fontsize=9)
        if j == 0:
            a.set_ylabel("Incidence per 100,000 person-years", color=INK, fontsize=9)
        a.set_title(f"{SEX_LAB[sx]}: SF-Gompertz, susceptible people dying at RR x the mortality of the others", fontsize=9, loc="left")
        a.legend(frameon=False, fontsize=7, loc="lower center")
    R.savefig(fig, "susceptible_mortality")


def _subsets(C, R, S, fits):
    """Periods of diagnosis, familial cases and carriers, single-year denominators."""
    st = S["starts"]
    D = C.cases
    sets = []
    for p in C.an["periods"] or []:
        sets.append((f"{p[0]}-{p[1]}", D, tuple(p), None))
    if C.has["familial"] or C.has["gene"]:
        fam, car = D.familial == "yes", C.carriers()
        sets.append(("without familial cases and carriers", D[~(fam | car)], C.years, None))
        if C.has["familial"]:
            sets.append(("familial only", D[fam], C.years, None))
            sets.append(("familial without known mutation", D[fam & ~car], C.years, None))
    rows, keep = [], {}
    for lab, d, yrs, pop in sets:
        for sx in "MF":
            ds = C.ds(d, yrs, sx, pop=pop)
            fr = fit_models(ds, EXTENDED, st, x0={m: fits[(sx, m)] for m in EXTENDED})
            aic = {m: 2 * r.fun + 6 for m, r in fr.items()}
            keep[(lab, sx)] = (fr[SFG].x, ds)
            dg = describe_sf(SFG, fr[SFG].x)
            rows.append(dict(subset=lab, sex=sx, cases=int(ds[1].sum()), best_model=min(aic, key=aic.get),
                             dAIC_SFW_minus_SFG=aic[SFW] - aic[SFG],
                             dAIC_frailty_minus_SFG=min(aic["Gompertz + gamma frailty"], aic["Weibull + gamma frailty"]) - aic[SFG],
                             dAIC_beta_minus_SFG=aic["Beta"] - aic[SFG], pi_one_in=dg["pi_one_in"], b=dg["shape_value"],
                             median_age_susceptible=dg["median_age_susceptible"]))
    if C.has["single_year_population"]:
        A1 = C.single_year_table()
        lo_min, hi = C.an["age_range"]
        A1 = A1[(A1.age >= lo_min) & (A1.age <= hi)]
        for sx in "MF":
            d = A1[A1.sex == sx]
            ds = (d.age.values.astype(float), d.n.values.astype(float), d.PY.values)
            fr = {m: fit_nl(m, *ds, x0=fits[(sx, m)], starts=st, width=1) for m in EXTENDED}
            aic = {m: 2 * r.fun + 6 for m, r in fr.items()}
            dg = describe_sf(SFG, fr[SFG].x)
            rows.append(dict(subset="single years of age", sex=sx, cases=int(ds[1].sum()), best_model=min(aic, key=aic.get),
                             dAIC_SFW_minus_SFG=aic[SFW] - aic[SFG],
                             dAIC_frailty_minus_SFG=min(aic["Gompertz + gamma frailty"], aic["Weibull + gamma frailty"]) - aic[SFG],
                             dAIC_beta_minus_SFG=aic["Beta"] - aic[SFG], pi_one_in=dg["pi_one_in"], b=dg["shape_value"],
                             median_age_susceptible=dg["median_age_susceptible"]))
    if not rows:
        return
    R.add("wholecurve", "robustness_subsets", pd.DataFrame(rows), "Whole-curve models by period, familial status and denominators")

    rows = []

    def jt(la, lb, label):
        for sx in "MF":
            if (la, sx) not in keep or (lb, sx) not in keep:
                return
            (xa, da), (xb, db) = keep[(la, sx)], keep[(lb, sx)]
            sep = nll(xa, SFG, *da) + nll(xb, SFG, *db)
            for share, t, df in [([1], "common b", 1), ([1, 0], "common b and level (only pi differs)", 2)]:
                jr, pars = joint_fit(SFG, [da, db], share, [xa, xb], starts=30)
                lr = 2 * (jr.fun - sep)
                rows.append(dict(comparison=label, sex=sx, test=t, LR=lr, p=chi2.sf(lr, df), common_b=pars[0][1],
                                 pi_one_in_A=1 / expit(pars[0][2]), pi_one_in_B=1 / expit(pars[1][2]),
                                 shift_years_B_earlier=(pars[1][0] - pars[0][0]) / pars[0][1]))
    per = C.an["periods"] or []
    if len(per) == 2:
        jt(f"{per[0][0]}-{per[0][1]}", f"{per[1][0]}-{per[1][1]}", "periods (A first, B second)")
    jt("without familial cases and carriers", "familial only", "sporadic non-carriers (A) vs familial (B)")
    jt("without familial cases and carriers", "familial without known mutation", "sporadic non-carriers (A) vs familial without known mutation (B)")
    if rows:
        R.add("wholecurve", "subset_tests", pd.DataFrame(rows), "Joint SF-Gompertz fits: common b; common b and level")

    # period x exclusion of familial cases and carriers
    if len(per) == 2 and (C.has["familial"] or C.has["gene"]):
        fam, car = D.familial == "yes", C.carriers()
        rows = []
        for p in per:
            for lab, d in [("all", D), ("without familial cases and carriers", D[~(fam | car)])]:
                for sx in "MF":
                    ds = C.ds(d, tuple(p), sx)
                    g = fit_nl(SFG, *ds, x0=fits[(sx, SFG)], starts=st)
                    w = fit_nl(SFW, *ds, x0=fits[(sx, SFW)], starts=st)
                    dg = describe_sf(SFG, g.x)
                    rows.append(dict(period=f"{p[0]}-{p[1]}", cases_included=lab, sex=sx, cases=int(ds[1].sum()),
                                     pi_one_in=dg["pi_one_in"], b=g.x[1], median_age_susceptible=dg["median_age_susceptible"],
                                     dAIC_SFW_minus_SFG=2 * (w.fun - g.fun)))
        R.add("wholecurve", "period_by_familial", pd.DataFrame(rows), "Periods of diagnosis with and without familial cases and carriers")


def _cohort_period(C, R):
    """Poisson models on the age x year table: drift, period effects and birth cohort (level and slope)."""
    T = C.table(by_year=True)
    lo_min = C.an["rising_window"][0]
    T = T[(T.lo >= lo_min) & (T.lo <= 90)].copy()
    T["cohort"] = T.year - T.t
    T["per"] = ((T.year - C.years[0]) // 5) * 5 + C.years[0]
    X = pd.get_dummies("A" + T.lo.astype(str) + T.sex, drop_first=True, dtype=float)
    md = sm.GLM(T.n, sm.add_constant(X.assign(year10=(T.year - T.year.mean()) / 10)), family=sm.families.Poisson(), offset=np.log(T.PY)).fit()
    rows = [dict(term="drift per decade (RR)", estimate=np.exp(md.params.year10), ci_lo=np.exp(md.conf_int().loc["year10", 0]),
                 ci_hi=np.exp(md.conf_int().loc["year10", 1]), p=md.pvalues.year10)]
    if T.per.nunique() > 1:
        Xp = sm.add_constant(X.join(pd.get_dummies("P" + T.per.astype(str), drop_first=True, dtype=float)))
        mp = sm.GLM(T.n, Xp, family=sm.families.Poisson(), offset=np.log(T.PY)).fit()
        for k in mp.params.index:
            if k.startswith("P"):
                rows.append(dict(term=f"period {k[1:]} vs {C.years[0]} (RR)", estimate=np.exp(mp.params[k]), ci_lo=np.exp(mp.conf_int().loc[k, 0]),
                                 ci_hi=np.exp(mp.conf_int().loc[k, 1]), p=mp.pvalues[k]))
    for hi in [70, 90]:
        s = T[T.lo < hi].copy()
        s["cz"] = (s.cohort - 1945) / 10
        s["tc"] = (s.t - 60) / 10
        X2 = pd.DataFrame({"c": 1.0, "M": (s.sex == "M") * 1.0, "tc": s.tc, "tc2": s.tc ** 2, "tc3": s.tc ** 3, "cz": s.cz, "tc_cz": s.tc * s.cz})
        r = sm.GLM(s.n, X2, family=sm.families.Poisson(), offset=np.log(s.PY)).fit()
        for k, lab in [("cz", "birth cohort (level at 60 years, per decade)"), ("tc_cz", "age x birth cohort")]:
            rows.append(dict(term=f"{lo_min}-{hi - 1}: {lab} [log coefficient]", estimate=r.params[k], ci_lo=r.conf_int().loc[k, 0],
                             ci_hi=r.conf_int().loc[k, 1], p=r.pvalues[k]))
    R.add("wholecurve", "cohort_period", pd.DataFrame(rows), "Birth cohort and period: Poisson models on the age x year table")


def _figure(C, R, fits):
    A = R.obj["rates"]
    fig, ax = subplots()
    tt = np.arange(15, 95, 0.5)
    a = ax[0, 0]
    a.set_yscale("log")
    for sx in "MF":
        d = A[(A.sex == sx) & (A.n > 0) & (A.lo <= 90)]
        a.plot(d.t, d.n / d.PY * 1e5, "o", ms=6, color=SEX_COL[sx], mec=BG, mew=1.5, zorder=3, label=SEX_LAB[sx])
        for m, ls in [(SFG, "-"), (SFW, "--")]:
            a.plot(tt, hazard(m, fits[(sx, m)], tt) * 1e5, ls, lw=2, color=SEX_COL[sx])
    a.set_ylim(0.01, 30)
    a.set_xlabel("Age at onset", color=INK, fontsize=9)
    a.set_ylabel("Incidence per 100,000 person-years", color=INK, fontsize=9)
    a.set_title(f"{C.name} {C.years[0]}-{C.years[1]}: SF-Gompertz (—) and SF-Weibull (--)", fontsize=10, loc="left")
    a.legend(frameon=False, fontsize=8, loc="lower center")
    # model comparison in men
    a = ax[0, 1]
    a.set_yscale("log")
    d = A[(A.sex == "M") & (A.n > 0) & (A.lo <= 90)]
    a.plot(d.t, d.n / d.PY * 1e5, "o", ms=6, color="#888", mec=BG, mew=1.5, zorder=3, label="observed, men")
    for m, col in [("Gompertz", "#999999"), ("Gompertz + gamma frailty", "#7b5ea7"), ("Beta", "#1baf7a"), (SFG, SEX_COL["M"])]:
        a.plot(tt, hazard(m, fits[("M", m)], tt) * 1e5, lw=2, color=col, label=m)
    a.set_ylim(0.01, 60)
    a.set_xlabel("Age at onset", color=INK, fontsize=9)
    a.set_title("Model classes, men", fontsize=10, loc="left")
    a.legend(frameon=False, fontsize=7, loc="lower center")
    R.savefig(fig, "whole_curve_models")

    cum = R.get("wholecurve", "cumulative_risk")
    mort = C.an.get("mortality")
    fig, ax = subplots(1, 1, 6.2, 4.3)
    a = ax[0, 0]
    ages = np.arange(30, 96, 0.5)
    for sx in "MF":
        th = fits[(sx, SFG)]
        pi = expit(th[2])
        a.plot(ages, 100 * pi * (1 - np.exp(-cumulative_hazard_sf(SFG, th, ages))), lw=2.2, color=SEX_COL[sx], label=f"{SEX_LAB[sx]}: pi = 1 in {1 / pi:.0f}")
        a.axhline(100 * pi, ls=":", color=SEX_COL[sx])
        if mort:
            cif, _ = cif_competing(SFG, th, _mu_fun(mort, sx), ages)
            a.plot(ages, 100 * cif, "--", lw=1.8, color=SEX_COL[sx])
        if f"reference_pct_{sx}" in cum:
            a.plot(cum.age, cum[f"reference_pct_{sx}"], "o", color=SEX_COL[sx], mec=BG, mew=1.2)
    a.set_xlabel("Age (years)", color=INK, fontsize=9)
    a.set_ylabel("Cumulative risk of ALS (%)", color=INK, fontsize=9)
    a.set_title("Net (—) and with death as competing event (--)" if mort else "Cumulative risk (net)", fontsize=10, loc="left")
    if mort:
        a.plot([], [], "-", lw=2.2, color="#555555", label="net (no competing deaths)")
        a.plot([], [], "--", lw=1.8, color="#555555", label="with death as competing event")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    R.savefig(fig, "cumulative_risk")

    if mort:   # where in life the onsets fall: the incidence curve itself is unchanged by competing deaths, the cohort of survivors is not
        fig, ax = subplots(1, 1, 6.2, 4.3)
        a = ax[0, 0]
        ag = np.arange(15, 95.01, 0.25)
        for sx in "MF":
            net, comp = onset_density(SFG, fits[(sx, SFG)], _mu_fun(mort, sx), ag)
            a.plot(ag, 1e5 * net, lw=2.2, color=SEX_COL[sx], label=SEX_LAB[sx])
            a.plot(ag, 1e5 * comp, "--", lw=1.8, color=SEX_COL[sx])
        a.plot([], [], "-", lw=2.2, color="#555555", label="net (no competing deaths)")
        a.plot([], [], "--", lw=1.8, color="#555555", label="with death as competing event")
        a.set_xlabel("Age at onset", color=INK, fontsize=9)
        a.set_ylabel("ALS onsets per 100,000 born, per year of age", color=INK, fontsize=9)
        a.set_title("Age distribution of onset, net (—) and with competing deaths (--)", fontsize=10, loc="left")
        a.legend(frameon=False, fontsize=8, loc="upper left")
        R.savefig(fig, "onset_age_distribution")