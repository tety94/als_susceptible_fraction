"""Reading cases and population data, applying the column and value mappings of the config,
and building the age-specific tables used by all analyses.

Internal variable names (after mapping):
    sex (M/F), year (of diagnosis), age (at onset), age_dx, otd_months, el_escorial,
    phenotype (Classic, Bulbar, UMN-predominant, Flail arm, Flail leg, Respiratory or missing),
    site (bulbar, upper_limb, lower_limb, spinal, respiratory, other or missing),
    onset_group (bulbar, spinal, respiratory or missing), familial (yes, no, unknown),
    gene (C9orf72, SOD1, TARDBP, FUS, WT, other, not_tested), smoking (never, former, current),
    hypertension (0/1), early_death (0/1), referral_centre, unc13a, atxn1, atxn2, lo (five-year class).

All-cause mortality (competing event for the cumulative risk) is read from the optional `mortality`
section of the cohort config, see load_mortality; the result is C.an["mortality"].
"""
import logging

import numpy as np
import pandas as pd

from .config import GENES, PHENOTYPES, SITES

log = logging.getLogger("alscurve")
CARRIER_GENES = ["C9orf72", "SOD1", "TARDBP", "FUS"]

# ISTAT "Decessi e tassi specifici di mortalità per classi di età" (regional file); everything can be overridden in the config
MORTALITY_DEFAULTS = dict(
    columns=dict(year="Anno", sex="Sesso", age="Classi di età", deaths="Decessi", rate="Tasso di mortalità (per mille abitanti)"),
    sex_values={"Maschi": "M", "Femmine": "F"},
    exclude_years=[2020, 2021],      # Covid-19 excess mortality
    years=None,                      # [first, last] to restrict the years used; default: all in the file
    fit_from=60, fit_to=94,          # Gompertz smoothing of the five-year rates over these ages
    separator=",", encoding="utf-8-sig",
)


def _norm(x):
    if pd.isna(x):
        return None
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    return str(x).strip().upper()


def _map_values(series, mapping, allowed=None, default=None, missing=None, label=""):
    """Map raw values to canonical ones. Keys are matched case-insensitively after stripping."""
    m = {_norm(k): v for k, v in (mapping or {}).items()}
    out, unmapped = [], {}
    for v in series:
        k = _norm(v)
        if k is None or k == "":
            out.append(missing)
        elif k in m:
            out.append(m[k])
        else:
            unmapped[k] = unmapped.get(k, 0) + 1
            out.append(default)
    if unmapped:
        log.info("  %s: values not in the mapping (set to %s): %s", label, default, dict(sorted(unmapped.items())))
    out = pd.Series(out, index=series.index, dtype=object)
    if allowed is not None:
        bad = set(out.dropna()) - set(allowed)
        if bad:
            raise ValueError(f"{label}: mapping produces values outside {allowed}: {sorted(bad)}")
    return out


def five_year(age):
    return (np.floor(age) // 5 * 5).clip(upper=100).astype(int)


def load_mortality(mc, label=""):
    """All-cause mortality by sex and age from a table of deaths and rates per 1000 by five-year class.

    mc: dict with `file` and optional overrides of MORTALITY_DEFAULTS (columns, sex_values, exclude_years,
    years, fit_from, fit_to, separator, encoding). Steps:
      1. mean over the years of the rate in each sex x class (years in `exclude_years` left out),
      2. above `fit_from`, a Gompertz line is fitted to log(rate) at the class midpoints (weights sqrt(deaths)),
         which removes the steps of the five-year classes; below, the class rates are interpolated,
      3. mu is per person-year (rate / 1000).
    Returns ({"M": (ages, mu), "F": (ages, mu)}, note)."""
    mc = {**MORTALITY_DEFAULTS, **mc, "columns": {**MORTALITY_DEFAULTS["columns"], **mc.get("columns", {})}}
    c, path = mc["columns"], mc["file"]
    try:
        with open(path, encoding=mc["encoding"]) as fh:
            skip = next(i for i, line in enumerate(fh) if c["year"] in line and c["rate"] in line)     # title lines above the header
    except FileNotFoundError:
        raise ValueError(f"{label}: mortality file not found: {path}")
    except StopIteration:
        raise ValueError(f"{label}: header with columns '{c['year']}' and '{c['rate']}' not found in {path}")
    T = pd.read_csv(path, sep=mc["separator"], skiprows=skip, encoding=mc["encoding"])
    missing = [v for v in c.values() if v not in T.columns]
    if missing:
        raise ValueError(f"{label}: columns not found in {path}: {missing}")
    sm = {_norm(k): v for k, v in mc["sex_values"].items()}
    D = pd.DataFrame({"year": pd.to_numeric(T[c["year"]], errors="coerce"),
                      "sex": T[c["sex"]].map(lambda x: sm.get(_norm(x))),
                      "lo": T[c["age"]].astype(str).str.extract(r"^\s*(\d+)")[0].astype(float),        # '0-4' -> 0, '95 e più' -> 95, 'Totale' -> dropped
                      "deaths": pd.to_numeric(T[c["deaths"]], errors="coerce"),
                      "rate": pd.to_numeric(T[c["rate"]].astype(str).str.replace(",", ".", regex=False), errors="coerce")})
    D = D.dropna(subset=["year", "sex", "lo", "rate"])
    if mc["years"]:
        D = D[D.year.between(*mc["years"])]
    all_years = sorted(D.year.astype(int).unique())
    D = D[~D.year.isin(mc["exclude_years"] or [])]
    used = sorted(D.year.astype(int).unique())
    if not used:
        raise ValueError(f"{label}: no mortality years left in {path}")
    M = D.groupby(["sex", "lo"]).agg(rate=("rate", "mean"), deaths=("deaths", "mean")).reset_index()
    out, slopes = {}, {}
    for sx in "MF":
        m = M[M.sex == sx].sort_values("lo")
        if m.empty:
            raise ValueError(f"{label}: no mortality rows for sex {sx} in {path}")
        mid, mu = m.lo.values + 2.5, m.rate.values / 1000
        k = ((m.lo >= mc["fit_from"]) & (m.lo + 4 <= mc["fit_to"]) & (mu > 0)).values
        if k.sum() < 3:
            raise ValueError(f"{label}: fewer than 3 age classes between {mc['fit_from']} and {mc['fit_to']} for the Gompertz smoothing")
        slope, icpt = np.polyfit(mid[k], np.log(mu[k]), 1, w=np.sqrt(m.deaths.values[k]))
        fine = np.arange(mc["fit_from"] + 2.5, 110.5, 1.0)
        ages = np.r_[mid[m.lo.values < mc["fit_from"]], fine]
        vals = np.r_[mu[m.lo.values < mc["fit_from"]], np.exp(icpt + slope * fine)]
        out[sx], slopes[sx] = (ages, vals), slope
    ex = sorted(set(all_years) - set(used))
    note = (f"all-cause mortality, mean of {used[0]}-{used[-1]}" + (f" excluding {', '.join(map(str, ex))}" if ex else "")
            + f", Gompertz-smoothed above {mc['fit_from']} years")
    at80 = {sx: 1000 * float(np.interp(80.5, *out[sx])) for sx in "MF"}
    log.info("%s: %s (per 1000 at 80: men %.1f, women %.1f; Gompertz slope per year: men %.3f, women %.3f)",
             label, note, at80["M"], at80["F"], slopes["M"], slopes["F"])
    return out, note


class Cohort:
    """Cases and population of one cohort, with what each analysis needs."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.name = cfg["name"]
        self.years = tuple(cfg["years"])
        self.an = dict(cfg["analyses"])          # a copy: derived entries (mortality) are added below
        self.cases_all = self._read_cases()
        self.cases = self._select(self.cases_all)
        self.pop1, self.pop5 = self._read_population()
        self.has = {v: self.cases[v].notna().any() for v in
                    ["phenotype", "site", "familial", "gene", "smoking", "hypertension", "early_death",
                     "referral_centre", "unc13a", "atxn1", "atxn2", "age_dx", "otd_months", "el_escorial"]}
        self.has["single_year_population"] = self.pop1 is not None
        self.has["genotype"] = self.has["gene"] and (self.cases.gene != "not_tested").any()
        self.an["mortality"] = self._read_mortality()

    # ------------------------------------------------------------------ mortality (competing event)
    def _read_mortality(self):
        mc = self.cfg.get("mortality")
        if not mc:
            log.info("%s: no `mortality` section in the config: cumulative risk only net, no competing event", self.name)
            return None
        mort, note = load_mortality({"file": mc} if isinstance(mc, str) else dict(mc), self.name)
        self.an["mortality_note"] = note
        return mort

    # ------------------------------------------------------------------ cases
    def _read_cases(self):
        cs = self.cfg["cases"]
        f = cs["file"]
        if f.lower().endswith((".xlsx", ".xls")):
            T = pd.read_excel(f, sheet_name=cs["sheet"] or 0)
        else:
            T = pd.read_csv(f, sep=cs.get("separator", ","))
        col, val = cs["columns"], cs["values"]
        missing = [c for c in col.values() if c and c not in T.columns]
        if missing:
            raise ValueError(f"{self.name}: columns not found in {f}: {missing}")
        get = lambda k: T[col[k]] if col[k] else pd.Series(np.nan, index=T.index)
        num = lambda k: pd.to_numeric(get(k), errors="coerce")
        D = pd.DataFrame(index=T.index)
        D["id"] = get("id") if col["id"] else T.index + 1
        D["sex"] = _map_values(get("sex"), val.get("sex", {"M": "M", "F": "F"}), ["M", "F"], label="sex")
        if col["diagnosis_year"]:
            D["year"] = num("diagnosis_year")
        else:
            D["year"] = pd.to_datetime(get("diagnosis_date"), errors="coerce", dayfirst=cs.get("dayfirst", False)).dt.year
        D["age"] = num("age_at_onset")
        D["age_dx"] = num("age_at_diagnosis")
        D["otd_months"] = num("onset_to_diagnosis_months")
        D["el_escorial"] = get("el_escorial").astype(object).where(get("el_escorial").notna())
        D["phenotype"] = _map_values(get("phenotype"), val.get("phenotype"), PHENOTYPES, label="phenotype") if col["phenotype"] else np.nan
        if col["site_of_onset"]:
            D["site"] = _map_values(get("site_of_onset"), val.get("site_of_onset"), SITES, default="other", label="site_of_onset")
        elif col["phenotype"]:
            D["site"] = D.phenotype.map({"Bulbar": "bulbar", "Respiratory": "respiratory"}).where(D.phenotype.notna())
            D.loc[D.phenotype.notna() & D.site.isna(), "site"] = "spinal"
        else:
            D["site"] = np.nan
        D["onset_group"] = D.site.map({"bulbar": "bulbar", "respiratory": "respiratory", "upper_limb": "spinal",
                                       "lower_limb": "spinal", "spinal": "spinal"})
        # bulbar onset: clinical phenotype when available, otherwise site of onset
        if col["phenotype"]:
            D["bulbar"] = (D.phenotype == "Bulbar").astype(float).where(D.phenotype.notna())
        else:
            D["bulbar"] = (D.site == "bulbar").astype(float).where(D.site.notna() & (D.site != "other"))
        if col["familial"]:
            D["familial"] = _map_values(get("familial"), val.get("familial", {"Y": "yes", "N": "no"}), ["yes", "no", "unknown"],
                                        default="unknown", missing="unknown", label="familial")
        else:
            D["familial"] = np.nan
        if col["gene"]:
            D["gene"] = _map_values(get("gene"), val.get("gene"), GENES, default="other", missing="not_tested", label="gene")
        else:
            D["gene"] = np.nan
        D["smoking"] = _map_values(get("smoking"), val.get("smoking"), ["never", "former", "current"], label="smoking") if col["smoking"] else np.nan
        for k in ["hypertension", "early_death"]:
            if col[k] and val.get(k):
                D[k] = _map_values(get(k), val[k], [0, 1], label=k).astype(float)
            else:
                D[k] = num(k)
        D["referral_centre"] = get("referral_centre").astype(object).where(get("referral_centre").notna())
        D["unc13a"] = get("unc13a").astype(object).where(get("unc13a").notna())
        D["atxn1"], D["atxn2"] = num("atxn1"), num("atxn2")
        return D

    def _select(self, D):
        n0 = len(D)
        D = D[D.age.notna() & D.year.between(*self.years) & D.sex.notna()].copy()
        mx = self.cfg["cases"].get("exclude_age_at_onset_from")
        if mx is not None:
            D = D[D.age < mx]
        D["year"] = D.year.astype(int)
        D["lo"] = five_year(D.age)
        log.info("%s: %d rows read, %d cases with age at onset, sex and diagnosis in %d-%d", self.name, n0, len(D), *self.years)
        return D

    # ------------------------------------------------------------- population
    def _read_pop_file(self, path):
        pc = self.cfg["population"]
        P = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
        c = pc["columns"]
        P = pd.DataFrame({"sex": _map_values(P[c["sex"]], pc["sex_values"], ["M", "F"], label="population sex"),
                          "age": pd.to_numeric(P[c["age"]], errors="coerce").astype(int),
                          "year": pd.to_numeric(P[c["year"]], errors="coerce").astype(int),
                          "pop": pd.to_numeric(P[c["population"]], errors="coerce")})
        P = P[P.sex.notna()].groupby(["sex", "age", "year"], as_index=False)["pop"].sum()
        return P

    @staticmethod
    def _person_years(P, key):
        """Person-years in year t = mean of the population on 1 January of t and t+1
        (population on 1 January of t for the last year available)."""
        P = P.sort_values(["sex", key, "year"]).copy()
        nxt = P.groupby(["sex", key])["pop"].shift(-1)
        nxt_year = P.groupby(["sex", key])["year"].shift(-1)
        P["PY"] = np.where(nxt.notna() & (nxt_year == P.year + 1), (P["pop"] + nxt) / 2, P["pop"])
        return P

    def _read_population(self):
        pc = self.cfg["population"]
        P1 = P5 = None
        if pc["single_year"]:
            P1 = self._person_years(self._read_pop_file(pc["single_year"]), "age")
        if pc["five_year"]:
            P5 = self._read_pop_file(pc["five_year"]).rename(columns={"age": "lo"})
            P5["lo"] = P5.lo.clip(upper=100)
            P5 = P5.groupby(["sex", "lo", "year"], as_index=False)["pop"].sum()
            P5 = self._person_years(P5, "lo")
        else:
            A = P1.copy()
            A["lo"] = A.age.clip(upper=100) // 5 * 5
            P5 = A.groupby(["sex", "lo", "year"], as_index=False).PY.sum()
        P5 = P5[["sex", "lo", "year", "PY"]]
        miss = [y for y in range(self.years[0], self.years[1] + 1) if y not in set(P5.year)]
        if miss:
            raise ValueError(f"{self.name}: population missing for years {miss}")
        return (P1[["sex", "age", "year", "PY"]] if P1 is not None else None), P5

    # ------------------------------------------------------------------ tables
    def table(self, D=None, years=None, agecol="age", by_year=False, pop=None):
        """Cases and person-years by sex and five-year class (and year if by_year)."""
        D = self.cases if D is None else D
        years = years or self.years
        P = self.pop5 if pop is None else pop
        D = D[D[agecol].notna() & D.year.between(*years)].copy()
        D["lo"] = five_year(D[agecol])
        keys = ["sex", "lo", "year"] if by_year else ["sex", "lo"]
        C = D.groupby(keys).size().rename("n").reset_index()
        PP = P[P.year.between(*years)]
        if not by_year:
            PP = PP.groupby(["sex", "lo"]).PY.sum().reset_index()
        A = PP.merge(C, on=keys, how="left").fillna({"n": 0})
        A["t"] = A.lo + 2.5
        return A

    def ds(self, D=None, years=None, sex=None, age_range=None, weights=None, coverage=None, pop=None):
        """Arrays (lo, n, E) for the whole-curve models over the configured age range.
        sex: 'M', 'F' or None (both). weights: column of D summed instead of counting.
        coverage: array multiplying person-years (testing coverage)."""
        D = self.cases if D is None else D
        years = years or self.years
        lo_min, hi = age_range or self.an["age_range"]
        P = self.pop5 if pop is None else pop
        PP = P[P.year.between(*years)]
        if sex:
            PP = PP[PP.sex == sex]
        PY = PP.groupby("lo").PY.sum()
        PY = PY[(PY.index >= lo_min) & (PY.index <= hi - 4)]
        S = D[D.year.between(*years)]
        if sex:
            S = S[S.sex == sex]
        if weights:
            n = S.groupby("lo")[weights].sum().reindex(PY.index, fill_value=0).values.astype(float)
        else:
            n = S.groupby("lo").size().reindex(PY.index, fill_value=0).values.astype(float)
        E = PY.values * (1 if coverage is None else coverage)
        return PY.index.values.astype(float), n, E

    def single_year_table(self, D=None, years=None):
        """Cases and person-years by sex and single year of age (needs the single-year population)."""
        D = self.cases if D is None else D
        years = years or self.years
        PYa = self.pop1[self.pop1.year.between(*years)].groupby(["sex", "age"]).PY.sum().reset_index()
        S = D[D.year.between(*years)].copy()
        S["a"] = np.floor(S.age).astype(int)
        C = S.groupby(["sex", "a"]).size().rename("n").reset_index().rename(columns={"a": "age"})
        return PYa.merge(C, on=["sex", "age"], how="left").fillna({"n": 0})

    def carriers(self, D=None):
        D = self.cases if D is None else D
        return D.gene.isin(CARRIER_GENES) if self.has["gene"] else pd.Series(False, index=D.index)