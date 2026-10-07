"""Simulations (optional, --simulations): identifiability of the model classes and power of AIC to
identify the hazard within the susceptible fraction by number of cases. Generating models are fitted
to men of the cohort; samples are Poisson draws with the same person-years by age."""
import logging
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import expit

from ..models import MODELS, SFG, SFW, START_SF, describe_sf, expected, fit_nl

log = logging.getLogger("alscurve")
EXT = [SFG, SFW, "Gompertz + gamma frailty", "Weibull + gamma frailty", "Beta"]


def _mu(truth, lo, E):
    if isinstance(truth, list):
        return sum(expected(SFG, th, lo, E) for th in truth)
    m, th = truth
    return expected(m, th, lo, E)


def _ident_one(args):
    T, sc, size, scale, rep, lo, E0 = args
    E = E0 * scale
    n = np.random.default_rng(1000 * rep + zlib.crc32(f"{sc}|{size}".encode()) % 997).poisson(_mu(T[sc], lo, E)).astype(float)
    aic, out = {}, dict(scenario=sc, size=size, rep=rep, cases=n.sum())
    for m in MODELS:
        x0 = T["SF-Gompertz"][1] if m == SFG else T["SF-Weibull"][1] if m == SFW else None
        r = fit_nl(m, lo, n, E, x0=x0, starts=5, seed=rep)
        aic[m] = 2 * r.fun + 2 * len(MODELS[m])
        if m == SFG:
            dg = describe_sf(SFG, r.x)
            out.update(pi_SFG=1 / dg["pi_one_in"], b_SFG=r.x[1])
    out["best"] = min(aic, key=aic.get)
    out["dAIC_SFW_minus_SFG"] = aic[SFW] - aic[SFG]
    return out


def _power_one(args):
    T, sc, N, rep, lo, E0 = args
    m, th = T[sc]
    E = E0 * N / expected(m, th, lo, E0).sum()
    n = np.random.default_rng(rep * 7919 + N + (1 if sc == "SF-Weibull" else 0)).poisson(expected(m, th, lo, E)).astype(float)
    aic = {}
    for mm in EXT:
        x0 = T["SF-Gompertz"][1] if mm == SFG else T["SF-Weibull"][1] if mm == SFW else None
        aic[mm] = 2 * fit_nl(mm, lo, n, E, x0=x0, starts=5, seed=rep).fun + 6
    best = min(aic, key=aic.get)
    return dict(true=sc, N=N, rep=rep, cases=n.sum(), best=best, correct=best == m, chooses_SF=best in (SFG, SFW),
                dAIC_SFW_minus_SFG=aic[SFW] - aic[SFG])


def _map(f, jobs, workers):
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            return list(ex.map(f, jobs, chunksize=10))
    return [f(j) for j in jobs]


def run(C, R, S):
    nrep, workers = S["n_simulations"], S["workers"]
    D = C.cases[C.cases.sex == "M"]
    lo, n, E0 = C.ds(sex="M")
    T = {}
    for key, m in [("SF-Gompertz", SFG), ("SF-Weibull", SFW), ("Beta", "Beta"), ("Gompertz + gamma frailty", "Gompertz + gamma frailty"),
                   ("Weibull + gamma frailty", "Weibull + gamma frailty")]:
        T[key] = (m, fit_nl(m, lo, n, E0, starts=S["starts"]).x)
    if C.has["phenotype"]:
        phs = [p for p in D.phenotype.dropna().unique()]
        T["phenotype mixture"] = [fit_nl(SFG, *C.ds(D[D.phenotype == p], sex="M"), x0=START_SF[SFG], starts=30).x for p in phs]
    own = int(n.sum())
    sizes = {"own size": 1.0}
    for k in C.an.get("simulation_case_counts") or []:
        sizes[f"{k} cases"] = k / own
    log.info("  simulations: %d scenarios x %d sizes x %d replicates", len(T), len(sizes), nrep)
    jobs = [(T, sc, sz, scale, r, lo, E0) for sc in T for sz, scale in sizes.items() for r in range(nrep)]
    Sm = pd.DataFrame(_map(_ident_one, jobs, workers))
    pi_true = {"SF-Gompertz": expit(T["SF-Gompertz"][1][2]), "SF-Weibull": expit(T["SF-Weibull"][1][2])}
    if "phenotype mixture" in T:
        pi_true["phenotype mixture"] = sum(expit(th[2]) for th in T["phenotype mixture"])
    Sm["rel_bias_pi"] = [r.pi_SFG / pi_true[r.scenario] - 1 if r.scenario in pi_true else np.nan for r in Sm.itertuples()]
    tab = pd.crosstab([Sm.scenario, Sm["size"]], Sm.best, normalize="index").reset_index()
    summ = Sm.groupby(["scenario", "size"]).agg(cases=("cases", "mean"), rel_bias_pi=("rel_bias_pi", "mean"), sd_rel_pi=("rel_bias_pi", "std"),
                                                b=("b_SFG", "mean"), sd_b=("b_SFG", "std"), dAIC_SFW_minus_SFG_median=("dAIC_SFW_minus_SFG", "median")).reset_index()
    R.add("simulation", "identifiability_model_selected", tab, f"Model selected by AIC ({nrep} samples per scenario, generating models fitted to men)")
    R.add("simulation", "identifiability_summary", summ, "Bias of pi and b under each generating model")
    jobs = [(T, sc, N, r, lo, E0) for sc in ["SF-Gompertz", "SF-Weibull"] for N in [250, 500, 1000, 2000, 4000] for r in range(nrep)]
    P = pd.DataFrame(_map(_power_one, jobs, workers))
    t = P.groupby(["true", "N"]).agg(cases=("cases", "mean"), AIC_selects_true=("correct", "mean"), selects_SF=("chooses_SF", "mean"),
                                     dAIC_median=("dAIC_SFW_minus_SFG", "median"), dAIC_p10=("dAIC_SFW_minus_SFG", lambda x: x.quantile(.1)),
                                     dAIC_p90=("dAIC_SFW_minus_SFG", lambda x: x.quantile(.9))).reset_index()
    R.add("simulation", "power_by_cases", t, "Power of AIC to identify the hazard within the susceptible fraction by number of cases (one sex)")
