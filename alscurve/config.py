"""Configuration: reads config.yaml, fills defaults and checks paths and column mappings."""
import copy
import os

import yaml

# Canonical variable names used inside the package. The cohort config maps each of them to a column
# of the cases file (or to null when the variable is not available).
CANONICAL = [
    "id", "sex", "diagnosis_year", "diagnosis_date", "age_at_onset", "age_at_diagnosis",
    "onset_to_diagnosis_months", "el_escorial", "phenotype", "site_of_onset", "familial", "gene",
    "smoking", "hypertension", "early_death", "referral_centre", "unc13a", "atxn1", "atxn2",
]

PHENOTYPES = ["Classic", "Bulbar", "UMN-predominant", "Flail arm", "Flail leg", "Respiratory"]
SITES = ["bulbar", "upper_limb", "lower_limb", "spinal", "respiratory", "other"]
GENES = ["C9orf72", "SOD1", "TARDBP", "FUS", "WT", "other", "not_tested"]

DEFAULT_SETTINGS = {
    "seed": 2026,
    "starts": 25,                 # multi-start Nelder-Mead runs per model fit
    "n_bootstrap_genotype": 400,  # non-parametric bootstrap of the C9orf72 shift
    "n_bootstrap_poisson": 500,   # parametric Poisson bootstrap of the rising limb
    "n_bootstrap_hazard": 200,    # parametric bootstrap of the spline hazard (d log h / d age)
    "n_simulations": 200,         # replicates per scenario (only with --simulations)
    "n_bootstrap_lostcases": 200, # bootstrap of the number of cases lost after the peak
    "figure_formats": ["png", "svg"],
    "dpi": 200,
    "workers": 0,                 # 0 = number of CPUs minus one
}

DEFAULT_ANALYSES = {
    "age_range": [15, 94],                         # whole-curve models (five-year classes 15-19 ... 90-94)
    "rising_window": [20, 59],                     # main rising-limb window
    "rising_windows": [[20, 59], [25, 59], [20, 64], [20, 69], [20, 74], [40, 59]],
    "curvature_upper_limits": [49, 54, 59, 64, 69, 74, 79, 84, 89],
    "periods": None,                               # e.g. [[1995, 2014], [2015, 2024]]
    "sensitivity_decades": None,                   # e.g. [[1995, 2004], [2005, 2014], [2015, 2024]]
    "el_escorial_restricted": None,                # e.g. [DEF, PRO, PRL]
    "under_ascertainment": {
        "mild 95/90/80": {75: 0.95, 80: 0.90, 85: 0.80, 90: 0.80},
        "moderate 90/80/65": {75: 0.90, 80: 0.80, 85: 0.65, 90: 0.65},
        "strong 80/65/50": {75: 0.80, 80: 0.65, 85: 0.50, 90: 0.50},
        "truncated at 79": "truncate",
    },
    "lostcases": {"pre_peak_from": None, "offsets": [-10, -5, 0], "aic_steps": 20},  # pre_peak_from: default = start of rising_window
    "boxcox_grid": [-0.4, 1.6, 0.05],
    "spline_knots": [45, 60, 75],
    "genotype_years": None,                        # default: cohort years
    "genotype_testing_correction": True,
    "ipw": None,                                   # {years: [2009, 2024], period_split: 2017}
    "replication_2018": None,                      # {years: [2007, 2015], ages: [35, 74]}
    "strata": {},                                  # stratified Box-Cox analysis, see analyses/strata.py (all keys optional)
    "modifiers": [],
    "exposures": None,                             # {years: [2007, 2024]}
    "reference_cumulative_risk": None,             # {source: ..., ages: [...], M: [...], F: [...]} in percent
    "shared_frailty_mortality": True,              # alternative model: gamma frailty shared between ALS and all-cause mortality (needs `mortality`)
    "susceptible_mortality_rr": [1.5, 2, 3],       # sensitivity: susceptible people die at RR x the mortality of the others (needs `mortality`); [] = off
}


class ConfigError(ValueError):
    pass


def _resolve(path, base):
    if path is None:
        return None
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))


def _mortality(m, name, base):
    """All-cause mortality (competing event of the cumulative risk): a path or a dict with `file` and the
    optional keys of data.MORTALITY_DEFAULTS. Returns None when absent or switched off."""
    if not m:
        return None
    m = {"file": m} if isinstance(m, str) else copy.deepcopy(m)
    if not m.get("file"):
        raise ConfigError(f"{name}: mortality.file is required")
    m["file"] = _resolve(m["file"], base)
    return m


def load_config(path, check_files=True):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(path))
    out = {"base_dir": base,
           "output_dir": _resolve(cfg.get("output_dir", "output"), base),
           "settings": {**DEFAULT_SETTINGS, **(cfg.get("settings") or {})},
           "cohorts": []}
    default_mortality = cfg.get("mortality")          # top level: applies to every cohort without its own `mortality`
    names = set()
    for c in cfg.get("cohorts") or []:
        c = copy.deepcopy(c)
        if "name" not in c:
            raise ConfigError("every cohort needs a name")
        if c["name"] in names:
            raise ConfigError(f"duplicate cohort name {c['name']}")
        names.add(c["name"])
        c.setdefault("enabled", True)
        c.setdefault("description", c["name"])
        if "years" not in c:
            raise ConfigError(f"{c['name']}: 'years' is required, e.g. [1995, 2024]")
        cs = c.setdefault("cases", {})
        cs["file"] = _resolve(cs.get("file"), base)
        cs.setdefault("sheet", None)
        cols = cs.setdefault("columns", {})
        unknown = set(cols) - set(CANONICAL)
        if unknown:
            raise ConfigError(f"{c['name']}: unknown variables in cases.columns: {sorted(unknown)}")
        for k in CANONICAL:
            cols.setdefault(k, None)
        for k in ["sex", "age_at_onset"]:
            if not cols[k]:
                raise ConfigError(f"{c['name']}: cases.columns.{k} is required")
        if not (cols["diagnosis_year"] or cols["diagnosis_date"]):
            raise ConfigError(f"{c['name']}: map diagnosis_year or diagnosis_date")
        cs.setdefault("values", {})
        pop = c.setdefault("population", {})
        pop["single_year"] = _resolve(pop.get("single_year"), base)
        pop["five_year"] = _resolve(pop.get("five_year"), base)
        pop.setdefault("columns", {"sex": "sex", "age": "age", "year": "year", "population": "population"})
        pop.setdefault("sex_values", {"M": "M", "F": "F"})
        if not (pop["single_year"] or pop["five_year"]):
            raise ConfigError(f"{c['name']}: population.single_year or population.five_year is required")
        c["mortality"] = _mortality(c["mortality"] if "mortality" in c else default_mortality, c["name"], base)   # `mortality: null` in a cohort switches it off
        an = copy.deepcopy(DEFAULT_ANALYSES)
        an.update(c.get("analyses") or {})
        c["analyses"] = an
        if c["enabled"] and check_files:
            for p in [cs["file"], pop["single_year"], pop["five_year"], c["mortality"]["file"] if c["mortality"] else None]:
                if p and not os.path.exists(p):
                    raise ConfigError(f"{c['name']}: file not found: {p}")
        out["cohorts"].append(c)
    if not out["cohorts"]:
        raise ConfigError("no cohorts defined")
    return out