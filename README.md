# alscurve

Age-incidence analysis of ALS with susceptible-fraction models. This package reproduces the analyses
of the paper "GOMPERTZ PARALS" (PARALS 1995-2024, replication in ERRALS 2009-2019) and can run them
on any population-based register described in a configuration file.

## Installation

Python 3.9 or later.

```
pip install -r requirements.txt
```

or, to install it as a package with the `alscurve` command:

```
pip install .
```

## Running

```
python -m alscurve --config config.yaml
```

This runs every analysis in the paper for every cohort enabled in `config.yaml`. With two or more cohorts
enabled, it also runs the comparisons between cohorts. On a laptop a full PARALS run takes about
25-40 minutes, mostly bootstraps.

Options:

| option | effect |
|---|---|
| `--cohort NAME` | run only this cohort (repeatable); also runs a cohort disabled in the config |
| `--simulations` | also run the simulation studies (identifiability and power of AIC; slow, about 1 hour) |
| `--quick` | few bootstrap samples and starts, to check a new configuration in a few minutes |
| `--skip STEP` | skip a step: `rising`, `wholecurve`, `flexible`, `phenotype`, `genotype`, `lostcases` |
| `--only STEP` | run only this step (repeatable); steps already computed are loaded from the output folder |
| `--force [STEP ...]` | recompute even if results are already in the output folder: everything, or only the steps listed |

### Results already computed

For every cohort and step, the program looks in `output/<cohort>/` for the tables and for `cache/<step>.pkl`.
If they are there, the step is loaded instead of recomputed, so adding a cohort or one step does not repeat the
others. Nothing else is checked: **if you change the data or the configuration, use `--force`** (all steps) or
`--force rising wholecurve` (some). Recomputing `wholecurve` also recomputes `flexible`, which needs its fits.
Results obtained with `--quick` are never reused by a full run. The comparisons between cohorts are always recomputed.

## Configuration

Everything that depends on the cohort is in `config.yaml`, with comments. For each cohort you give:

- `name`, `years` of diagnosis;
- `cases`: the file (CSV or Excel, with `sheet`), the **column mapping** from the package variables to
  the columns of the file (`null` when a variable is not available) and the **value mapping** of the
  categorical columns (sex, phenotype, site of onset, familial status, gene, smoking);
- `population`: resident population on 1 January by sex, age and year, from ISTAT or another
  statistical office, in long format (one row per sex, age and year). The single-year file is needed for
  the class-limit and single-year sensitivity analyses; the five-year file is optional (if missing,
  single years are aggregated). The column names are mapped as for the cases;
- `analyses`: age range, windows, periods, genotype years, inverse probability weighting, modifiers
  and other options.

Analyses run according to the variables mapped. For example ERRALS has no clinical phenotype, so
bulbar onset is taken from the site of onset and phenotype-specific analyses are replaced by bulbar
versus spinal onset; without genetic data the genotype step is skipped.

### Package variables

| variable | content |
|---|---|
| `sex` | M/F after mapping (required) |
| `diagnosis_year` or `diagnosis_date` | year of diagnosis, or a date from which it is taken (required) |
| `age_at_onset` | age at onset in years (required) |
| `age_at_diagnosis`, `onset_to_diagnosis_months`, `el_escorial` | descriptive and sensitivity analyses |
| `phenotype` | mapped to Classic, Bulbar, UMN-predominant, Flail arm, Flail leg, Respiratory; other codes are excluded from phenotype analyses |
| `site_of_onset` | mapped to bulbar, upper_limb, lower_limb, spinal, respiratory, other |
| `familial` | mapped to yes, no, unknown |
| `gene` | mapped to C9orf72, SOD1, TARDBP, FUS, WT, other; empty = not tested |
| `smoking` | never, former, current |
| `hypertension` | 0/1 (negative control for the smoking x C9orf72 analysis) |
| `early_death`, `referral_centre` | death within two years of onset (0/1) and referral centre, used to weight for genetic testing |
| `unc13a`, `atxn1`, `atxn2` | modifier genotypes; the comparisons are defined under `analyses.modifiers` |

### Population files

```
sex,age,year,population
M,0,1995,17025
...
```

Person-years in year t are the mean of the population on 1 January of t and t+1 (the population on
1 January of t for the last year).

## Output

```
output/
  run.log
  PARALS/
    PARALS_results.xlsx          all tables, one sheet each, with an index sheet
    PARALS_paper_tables.docx     paper-ready tables (main and supplementary)
    tables/*.csv                 every table as CSV
    figures/*.png, *.svg         every figure in PNG and SVG
  ERRALS/ ...
  comparison/                    when two or more cohorts are enabled
    comparison_results.xlsx, comparison_paper_tables.docx, tables/, figures/
```

Table names are `<step>__<table>`. Steps:

| step | content |
|---|---|
| `descriptive` | characteristics of the patients (Table 1), cases and incidence by age and sex |
| `rising` | power law versus exponential by window and sex; subsets; curvature; leave-one-class-out; Poisson bootstrap; placement of class limits; single years of age |
| `wholecurve` | nine model classes by sex; sex tests; share of π expressed and cumulative risk; under-ascertainment; periods, familial cases, single years of age; birth cohort and period |
| `flexible` | Box-Cox, monotone spline and compound Poisson frailty; Box-Cox profile and common exponent; local acceleration d log h / d age with bootstrap band |
| `phenotype` | models by phenotype (or site of onset), by sex; bulbar onset in men and women; limb of onset; mixture decomposition; leave-one-phenotype-out. Figures: `incidence_by_<group>`, `incidence_by_<group>_and_sex` (one panel per group, men and women), `bulbar_men_vs_women`, `limb_of_onset`, `phenotype_mixture`, `leave_one_phenotype_out` |
| `genotype` | testing coverage; models by genotype; C9orf72 versus WT with bootstrap; inverse probability weighting; 2018 method; case-only genes and modifiers; smoking x C9orf72 |
| `lostcases` | cases that would have to be missing after the peak for Gompertz/Weibull to replace the susceptible-fraction model (see below) |
| `simulation` | identifiability of model classes; power of AIC by number of cases (only with `--simulations`) |
| `comparison` | characteristics side by side; main estimates; common Box-Cox exponent; joint fits on shared years |

## Methods in brief

- Cases and person-years by sex and five-year age class; Poisson likelihood with log person-years
  offset; the hazard is averaged over each class with the trapezoid rule (11 nodes).
- Susceptible-fraction (SF) model: h_pop(t) = π h(t) S(t) / (1 − π + π S(t)), S = exp(−H), with a
  Gompertz hazard h = a exp(bt) or a Weibull hazard h = c t^(k−1); π on the logit scale.
- Nine whole-curve models: Weibull, Gompertz, each with a Makeham term and with gamma frailty, beta,
  SF-Weibull, SF-Gompertz. Multi-start Nelder-Mead maximisation.
- Flexible hazards within the susceptible fraction, integrated on a 0.02-year grid:
  Box-Cox log h = α + β (t^p − 1)/p (p = 0 Weibull, p = 1 Gompertz, p profiled); monotone I-spline
  (knots 45, 60, 75); compound Poisson (PVF) frailty with a point mass at zero.
- Rising limb: Poisson GLM with sex intercept, log n linear in log age (power law, slope k − 1) or in
  age (exponential, rate b); log10 likelihood ratio, positive values favour the exponential.
- Joint fits with shared parameters (common shape; common shape and level, so that only π differs)
  and likelihood-ratio tests. Shift in years between curves with common b = Δ log a / b.
- Genotype-specific incidence: offset = person-years x share of cases tested in the age class;
  sensitivity with inverse probability weights for testing (age, sex, bulbar onset, death within two
  years, referral centre, period).

## Cases lost after the peak (`lostcases`)

The SF hazard peaks and then declines; Gompertz and Weibull rise for ever. For each sex: the peak of SF-Gompertz is
found; Gompertz and Weibull are fitted to the rising limb only (classes ending before the peak, from
`analyses.lostcases.pre_peak_from`, default the start of `rising_window`) and extrapolated; **N** is the sum, over the
classes after the peak, of expected cases under the extrapolated curve minus under SF-Gompertz (with a Poisson
bootstrap interval, `n_bootstrap_lostcases`). `f_AIC` is the share of that gap which, added to the observed counts
after the peak, makes the extrapolated model have a lower AIC than SF-Gompertz on the whole curve, and
`N_AIC = f_AIC x N`. N measures the distance between the two curves: it is a number of lost cases only if the decline
at old ages is due to under-ascertainment. Tables: `lostcases__summary`, `__by_age_class`, `__aic_threshold`,
`__sensitivity_window`; figures `lostcases_curves` and `lostcases_aic_threshold`. With two or more cohorts the same is
run on the pooled cases and person-years in `comparison/` (`lostcases_global__*`), with the sum of the cohort estimates.

## Data shipped with the package

`data/PARALS/` holds the pseudonymised PARALS data: one row per case with no names, dates or
register identifiers, ages truncated to one decimal, and the ISTAT population. Because ages are
truncated, medians of age at onset may differ by 0.1 years from those computed on the register. The
gene column was derived from the register fields with the hierarchy C9orf72 > SOD1 > TARDBP > FUS
(excluding variants of uncertain significance) > WT > other. ERRALS is configured in `config.yaml`
but its data are not included.

## Reference values (PARALS 1995-2024, full run)

| quantity | value |
|---|---|
| patients; person-years | 4,208; 132.9 million |
| crude incidence (all / men / women) | 3.17 / 3.61 / 2.75 per 100,000 |
| rising limb 20-59: slope; log10 LR | 4.67; 0.76 |
| rising limb 20-74: slope; log10 LR | 4.51; −14.07 |
| SF-Gompertz π men / women; b | 1 in 291 / 1 in 425; 0.106 / 0.105 |
| Box-Cox exponent men / women | 0.70 / 0.50 |
| C9orf72 shift (bootstrap 95% CI) | 9.6 years (7.8-11.3; the paper reports 7.8-11.4, bootstrap intervals vary in the last digit) |
