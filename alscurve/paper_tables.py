"""Word document with paper-ready tables (main and supplementary) built from the results."""
import logging
import os

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

log = logging.getLogger("alscurve")


def fmt_p(p):
    if pd.isna(p):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def ptxt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def shift_txt(x):
    return f"{abs(x):.1f} years {'earlier' if x >= 0 else 'later'}"


def fmt_one_in(x):
    if pd.isna(x):
        return "—"
    if np.isinf(x):
        return "∞"
    return f"{x:,.0f}"


def f1(x):
    return "—" if pd.isna(x) else f"{x:.1f}"


def f2(x):
    return "—" if pd.isna(x) else f"{x:.2f}"


def f3(x):
    return "—" if pd.isna(x) else f"{x:.3f}"


def fint(x):
    return "—" if pd.isna(x) else f"{int(round(x)):,}"


def auto(x):
    if isinstance(x, (float, np.floating)):
        if pd.isna(x):
            return "—"
        return f"{x:.3f}" if abs(x) < 1 else f"{x:.2f}"
    return "" if x is None else str(x)


class Doc:
    def __init__(self, title):
        self.d = Document()
        st = self.d.styles["Normal"]
        st.font.name = "Arial"
        st.font.size = Pt(9)
        sec = self.d.sections[0]
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = sec.page_height, sec.page_width
        for m in ["left_margin", "right_margin", "top_margin", "bottom_margin"]:
            setattr(sec, m, Cm(1.8))
        self.d.add_heading(title, level=1)
        self.n = {"main": 0, "supp": 0}

    def heading(self, text):
        self.d.add_heading(text, level=2)

    def table(self, df, cols, caption, kind="supp", note=None):
        """cols: list of (column, header, formatter)."""
        if df is None or len(df) == 0:
            return
        cols = [c for c in cols if c[0] in df.columns]
        self.n[kind] += 1
        label = f"Table {self.n[kind]}" if kind == "main" else f"Table S{self.n[kind]}"
        p = self.d.add_paragraph()
        r = p.add_run(f"{label}. ")
        r.bold = True
        p.add_run(caption)
        t = self.d.add_table(rows=1, cols=len(cols))
        t.style = "Table Grid"
        for i, (_, h, _) in enumerate(cols):
            c = t.rows[0].cells[i]
            c.text = h
            c.paragraphs[0].runs[0].bold = True
            _shade(c, "E8E6E1")
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for i, (c, _, f) in enumerate(cols):
                cells[i].text = (f or auto)(row[c])
        for row in t.rows:
            for c in row.cells:
                for pp in c.paragraphs:
                    pp.paragraph_format.space_after = Pt(0)
                    for rr in pp.runs:
                        rr.font.size = Pt(8)
        if note:
            q = self.d.add_paragraph(note)
            q.runs[0].italic = True
            q.runs[0].font.size = Pt(8)
        self.d.add_paragraph()

    def save(self, path):
        self.d.save(path)
        log.info("  %s written", path)


def _shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcol)
    tcPr.append(shd)


SEX = {"M": "Men", "F": "Women", "MF": "Both"}


def _sex(x):
    return SEX.get(x, x)


def models_table(R):
    F = R.get("wholecurve", "models")
    fl = R.get("flexible", "alternative_specifications")
    rows = []
    groups = [("Homogeneous Weibull or Gompertz, with or without Makeham term", ["Weibull", "Gompertz", "Gompertz-Makeham", "Weibull-Makeham"]),
              ("Weibull or Gompertz with gamma frailty", ["Weibull + gamma frailty", "Gompertz + gamma frailty"]),
              ("Beta", ["Beta"]), ("Susceptible fraction, Gompertz hazard", ["SF-Gompertz"]), ("Susceptible fraction, Weibull hazard", ["SF-Weibull"])]
    for lab, ms in groups:
        row = {"model": lab}
        for sx in "MF":
            v = F[(F.sex == sx) & F.model.isin(ms)].dAIC_vs_SF_Gompertz
            row[sx] = f"{v.min():.1f}" if len(v) == 1 or abs(v.max() - v.min()) < 0.05 else f"{v.min():.0f}-{v.max():.0f}"
        pis = []
        for sx in "MF":
            g = F[(F.sex == sx) & F.model.isin(ms) & F.model.str.startswith("SF")]
            pis.append(fmt_one_in(g.pi_one_in.iloc[0]) if len(g) else "—")
        row["pi"] = " / ".join(pis) if pis[0] != "—" else "—"
        rows.append(row)
    if fl is not None:
        for lab, d, p in [("Susceptible fraction, Box-Cox hazard", "dAIC_BoxCox", "pi_one_in_BoxCox"),
                          ("Susceptible fraction, monotone spline hazard", "dAIC_spline", "pi_one_in_spline"),
                          ("Compound Poisson frailty (point mass at zero)", "dAIC_PVF", "pi_one_in_PVF")]:
            row = {"model": lab}
            for sx in "MF":
                row[sx] = f1(fl[fl.sex == sx][d].iloc[0])
            row["pi"] = " / ".join(fmt_one_in(fl[fl.sex == sx][p].iloc[0]) for sx in "MF")
            rows.append(row)
    return pd.DataFrame(rows)


def components_table(C, R):
    rows = []
    st = R.get("wholecurve", "sex_tests")
    if st is not None:
        s = st[(st.model == "SF-Gompertz")].set_index("test")
        rows.append(dict(factor="Sex", component="Susceptible fraction",
                         result=f"Common shape {ptxt(s.loc['common shape', 'p'])}; only π differs {ptxt(s.loc['only pi differs', 'p'])}; "
                                f"ratio men/women {s.loc['only pi differs', 'ratio_pi_M_F']:.2f}"))
    ph = R.get("phenotype", "by_group")
    if ph is not None:
        for _, r in ph[ph.reference.notna()].iterrows() if "reference" in ph else []:
            rows.append(dict(factor=r.group, component="vs " + r.reference,
                             result=f"b {r.b:.3f}; common shape {ptxt(r.p_common_shape)}; π 1 in {fmt_one_in(r.pi_one_in)}; "
                                    f"median age among susceptible {r.median_age_susceptible:.1f}; with common b {shift_txt(r.shift_years_earlier)}"))
    c9 = R.get("genotype", "c9_vs_wt")
    bt = R.get("genotype", "c9_bootstrap")
    if c9 is not None:
        g = c9[c9.model == "SF-Gompertz"].iloc[0]
        ci = ""
        if bt is not None:
            b = bt[bt.model == "SF-Gompertz"].iloc[0]
            ci = f" ({b.ci_lo:.1f}-{b.ci_hi:.1f})"
        rows.append(dict(factor="C9orf72", component="Timing",
                         result=f"Common shape {ptxt(g.p)}; {shift_txt(g.shift_years_earlier)}{ci}"))
    co = R.get("genotype", "case_only")
    if co is not None:
        for _, r in co.iterrows():
            rows.append(dict(factor=r.comparison + " (case-only)", component="Age at onset",
                             result=f"onset {shift_txt(r.years_earlier)} (95% CI of years earlier {r.years_earlier_ci}); n = {r.n_exposed}"))
    sub = R.get("wholecurve", "subset_tests")
    if sub is not None:
        for _, r in sub[sub.test == "common b"].iterrows():
            rows.append(dict(factor=r.comparison, component=_sex(r.sex),
                             result=f"common b {ptxt(r.p)}; B {shift_txt(r.shift_years_B_earlier)}"))
    return pd.DataFrame(rows)


def cohort_document(C, R, outdir):
    d = Doc(f"{C.name} {C.years[0]}-{C.years[1]}: paper-ready tables")
    d.heading("Main tables")
    d.table(R.get("descriptive", "table1_characteristics"), [("characteristic", "", None), (C.name, f"{C.name} {C.years[0]}-{C.years[1]}", None)],
            "Characteristics of the patients.", "main")
    mt = models_table(R)
    d.table(mt, [("model", "Model", None), ("M", "ΔAIC, men", None), ("F", "ΔAIC, women", None), ("pi", "π, men / women (1 in)", None)],
            f"Models of incidence over {C.an['age_range'][0]}-{C.an['age_range'][1]} years. ΔAIC relative to the susceptible-fraction Gompertz model "
            "(negative values: better fit). π for the compound Poisson frailty is 1 minus its point mass at zero.", "main")
    d.table(components_table(C, R), [("factor", "Factor", None), ("component", "Component / comparison", None), ("result", "Result", None)],
            "Which component of the curve each factor modifies (SF-Gompertz models unless stated).", "main")

    d.heading("Supplementary tables")
    inc = R.get("descriptive", "incidence_by_age_sex")
    d.table(inc, [("age_class", "Age", None), ("n_M", "Cases, men", fint), ("incidence_per_100k_M", "Incidence, men", f2),
                  ("n_F", "Cases, women", fint), ("incidence_per_100k_F", "Incidence, women", f2)],
            "Cases and incidence per 100,000 person-years by age at onset and sex.")
    pv = R.get("rising", "power_vs_exponential")
    cols = [("ages", "Ages", None), ("sex", "Sex", _sex), ("cases", "Cases", fint), ("slope_k_minus_1", "Log-log slope (k−1)", f2),
            ("slope_lo", "95% CI lo", f2), ("slope_hi", "95% CI hi", f2), ("b", "Exponential rate b", f3),
            ("log10_LR_exp_vs_power", "log10 LR exp vs power", f2), ("boxcox_p", "Box-Cox p", f2), ("boxcox_p_lo", "lo", f2), ("boxcox_p_hi", "hi", f2)]
    d.table(pv, cols, "Power law versus exponential by age window. Positive log10 LR favours the exponential.")
    d.table(R.get("rising", "sensitivity_subsets"), [("analysis", "Analysis", None)] + cols[1:8],
            "Power law versus exponential in the main window, by subset.")
    loo = R.get("rising", "leave_one_class_out")
    d.table(loo, [("excluded", "Class excluded", None), ("cases", "Cases", fint), ("slope_k_minus_1", "Log-log slope", f2),
                  ("log10_LR_exp_vs_power", "log10 LR", f2), ("boxcox_p", "Box-Cox p", f2), ("boxcox_p_lo", "lo", f2), ("boxcox_p_hi", "hi", f2)],
            "Leave-one-class-out analysis of the rising limb, both sexes.")
    d.table(R.get("rising", "poisson_bootstrap"), [("statistic", "Statistic", None), ("ci95_lo", "2.5%", f2), ("median", "Median", f2), ("ci95_hi", "97.5%", f2)],
            "Parametric Poisson bootstrap of the rising limb.")
    ph = R.get("rising", "class_limit_phases")
    if ph is not None:
        ph = ph[(ph.sex == "MF") & (ph.class_age == "midpoint")]
        d.table(ph, [("window", "Window", None), ("first_class", "First class", None), ("range", "Range", None), ("cases", "Cases", fint),
                     ("slope_k_minus_1", "Log-log slope", f2), ("log10_LR_exp_vs_power", "log10 LR", f2), ("boxcox_p", "Box-Cox p", f2)],
                "Power law versus exponential by phase of the class limits (person-years by single year of age). "
                "Window A: same number of classes shifted; window B: classes inside the main window.")
    F = R.get("wholecurve", "models")
    d.table(F, [("sex", "Sex", _sex), ("model", "Model", None), ("n_par", "Parameters", None), ("AIC", "AIC", f1), ("dAIC", "ΔAIC", f1),
                ("deviance", "Deviance", f1), ("df", "df", None), ("pi_one_in", "π (1 in)", fmt_one_in), ("shape_value", "b or k", f3),
                ("median_age_susceptible", "Median age among susceptible", f1)],
            "Models of incidence over the whole age range, by sex; ΔAIC from the best of the nine models.")
    fl = R.get("flexible", "alternative_specifications")
    d.table(fl, [("sex", "Sex", _sex), ("pi_one_in_SF_Gompertz", "π SF-Gompertz", fmt_one_in), ("pi_one_in_SF_Weibull", "π SF-Weibull", fmt_one_in),
                 ("pi_one_in_BoxCox", "π Box-Cox", fmt_one_in), ("pi_one_in_spline", "π spline", fmt_one_in), ("pi_one_in_PVF", "π PVF", fmt_one_in),
                 ("boxcox_p", "Box-Cox p", f2), ("boxcox_p_lo", "lo", f2), ("boxcox_p_hi", "hi", f2), ("PVF_nu", "PVF ν", f2)],
            "Susceptible fraction (1 in) under alternative specifications of the hazard.")
    ua = R.get("wholecurve", "under_ascertainment")
    if ua is not None:
        u = ua[ua.model.str.startswith("SF")].copy()
        d.table(u, [("scenario", "Scenario", None), ("sex", "Sex", _sex), ("model", "Model", None), ("pi_one_in", "π (1 in)", fmt_one_in),
                    ("shape_value", "b or k", f3), ("dAIC", "ΔAIC from best of five", f1)],
                "Sensitivity of the whole-curve models to under-ascertainment at older ages.")
    d.table(R.get("wholecurve", "robustness_subsets"), [("subset", "Subset", None), ("sex", "Sex", _sex), ("cases", "Cases", fint), ("best_model", "Best model", None),
                                                         ("dAIC_SFW_minus_SFG", "ΔAIC SF-W − SF-G", f1), ("pi_one_in", "π (1 in)", fmt_one_in), ("b", "b", f3),
                                                         ("median_age_susceptible", "Median age among susceptible", f1)],
            "Whole-curve models by period of diagnosis, familial status and denominators.")
    d.table(R.get("wholecurve", "subset_tests"), [("comparison", "Comparison", None), ("sex", "Sex", _sex), ("test", "Test", None), ("LR", "LR", f2), ("p", "p", fmt_p),
                                                   ("common_b", "Common b", f3), ("shift_years_B_earlier", "B earlier, years", f1)],
            "Joint SF-Gompertz fits between subsets.")
    d.table(R.get("wholecurve", "cohort_period"), [("term", "Term", None), ("estimate", "Estimate", f3), ("ci_lo", "95% CI lo", f3), ("ci_hi", "95% CI hi", f3), ("p", "p", fmt_p)],
            "Birth cohort and period effects.")
    pcols = [("group", "Group", None), ("n", "n", fint), ("men_pct", "Men %", f1), ("median_age_at_onset", "Median age", f1), ("pi_one_in", "π (1 in)", fmt_one_in),
             ("b", "b", f3), ("median_age_susceptible", "Median age among susceptible", f1), ("weibull_k", "Weibull k", f2),
             ("dAIC_SFW_minus_SFG", "ΔAIC W−G", f1), ("p_common_shape", "p common shape", fmt_p), ("shift_years_earlier", "Shift, years earlier", f1)]
    d.table(R.get("phenotype", "by_group"), pcols, "SF models by clinical phenotype (or site of onset), both sexes.")
    d.table(R.get("phenotype", "by_group_and_sex"), [("analysis", "Sex", None)] + pcols, "SF models by clinical phenotype (or site of onset) and sex.")
    d.table(R.get("phenotype", "limb_of_onset"), [("analysis", "Analysis", None)] + pcols, "Upper- versus lower-limb onset.")
    d.table(R.get("phenotype", "mixture_models"), [("sex", "Sex", _sex), ("model", "Model", None), ("n_par", "Parameters", None), ("logL", "logL", f1),
                                                    ("AIC", "AIC", f1), ("dAIC", "ΔAIC", f1), ("note", "Pearson χ²", None)],
            "Decomposition of the aggregate curve into phenotype-specific curves.")
    d.table(R.get("phenotype", "leave_one_phenotype_out"), [("subset", "Subset", None), ("cases", "Cases", fint), ("log10_LR_exp_vs_power", "log10 LR (rising limb)", f2),
                                                             ("boxcox_p", "Box-Cox p", f2), ("loglog_slope_20_74", "Slope 20-74", f2), ("b_M", "b men", f3),
                                                             ("pi_one_in_M", "π men", fmt_one_in), ("b_F", "b women", f3), ("pi_one_in_F", "π women", fmt_one_in)],
            "Leave-one-phenotype-out analysis.")
    d.table(R.get("genotype", "sf_models"), [("gene", "Genotype", None), ("model", "Model", None), ("cases", "Cases", fint), ("pi_one_in", "π (1 in)", fmt_one_in),
                                              ("shape_value", "b or k", f3), ("median_age_susceptible", "Median age among susceptible", f1)],
            "SF models by genotype, incidence corrected for testing coverage.")
    d.table(R.get("genotype", "c9_vs_wt"), [("model", "Model", None), ("LR", "LR common shape", f2), ("p", "p", fmt_p), ("common_shape", "Common b or k", f3),
                                             ("shift_years_earlier", "Shift, years earlier", f1), ("age_scale_C9_vs_WT", "Age scale", f3)],
            "C9orf72 versus WT patients.")
    d.table(R.get("genotype", "c9_bootstrap"), [("model", "Model", None), ("statistic", "Statistic", None), ("estimate", "Estimate", f2), ("ci_lo", "95% CI lo", f2),
                                                 ("ci_hi", "95% CI hi", f2), ("k_WT_ci", "k WT, 95% CI", None), ("k_C9_ci", "k C9orf72, 95% CI", None)],
            "Bootstrap of the C9orf72 effect.")
    d.table(R.get("genotype", "ipw_comparison"), [("method", "Method", None), ("gene", "Genotype", None), ("weighted_cases", "Cases (weighted)", f1),
                                                   ("b", "b", f3), ("b_WT", "b WT", f3), ("p_common_shape", "p common shape", fmt_p), ("shift_years_earlier", "Shift, years", f1)],
            "Correction for testing coverage versus inverse probability weighting.")
    d.table(R.get("genotype", "replication_2018"), [("analysis", "Analysis", None), ("group", "Group", None), ("cases", "Cases", fint), ("slope", "Slope (k−1)", f2),
                                                     ("ci_lo", "95% CI lo", f2), ("ci_hi", "95% CI hi", f2), ("R2", "R²", f3)],
            "Log-log slopes with the 2018 method.")
    d.table(R.get("genotype", "case_only"), [("comparison", "Comparison", None), ("years", "Years", None), ("n_exposed", "n exposed", fint), ("n_reference", "n reference", fint),
                                              ("difference_years", "Difference in age at onset", f1), ("ci_lo", "95% CI lo", f1), ("ci_hi", "95% CI hi", f1), ("p", "p", fmt_p),
                                              ("p_holm", "p Holm", fmt_p), ("b_exposed", "b exposed", f3), ("b_reference", "b reference", f3), ("p_shape", "p shape", fmt_p)],
            "Case-only analyses of genes and common modifiers (difference adjusted for sex; negative = earlier onset).")
    d.table(R.get("genotype", "exposure_c9_interaction"), [("variable", "Variable", None), ("role", "Role", None), ("adjustment", "Adjustment", None), ("n", "n", fint),
                                                            ("C9", "C9orf72", fint), ("OR", "OR", f2), ("ci_lo", "95% CI lo", f2), ("ci_hi", "95% CI hi", f2), ("p", "p", fmt_p)],
            "Case-only association between exposures and C9orf72.")
    si = R.get("simulation", "identifiability_summary")
    if si is not None:
        d.table(R.get("simulation", "identifiability_model_selected"), [(c, c, f3 if c not in ("scenario", "size") else None) for c in R.get("simulation", "identifiability_model_selected").columns],
                "Model selected by AIC in simulated samples.")
        d.table(R.get("simulation", "power_by_cases"), [("true", "Generating model", None), ("N", "Cases", fint), ("AIC_selects_true", "AIC selects true", f2),
                                                         ("selects_SF", "Selects SF", f2), ("dAIC_median", "Median ΔAIC W−G", f1)],
                "Power of AIC to identify the hazard within the susceptible fraction.")
    d.save(os.path.join(outdir, f"{C.name}_paper_tables.docx"))


def comparison_document(R, outdir):
    d = Doc("Comparison between cohorts: paper-ready tables")
    T = R.get("comparison", "table1_characteristics")
    if T is not None:
        d.table(T, [(c, c if c != "characteristic" else "", None) for c in T.columns], "Characteristics of the patients by cohort.", "main")
    S = R.get("comparison", "summary")
    if S is not None:
        d.table(S, [(c, c.replace("_", " "), f3 if S[c].dtype.kind == "f" and c not in ("pi_one_in", "pi_one_in_spline", "pi_one_in_PVF") else (fmt_one_in if "pi_one_in" in c else None))
                    for c in S.columns], "Main estimates by cohort.", "main")
    B = R.get("comparison", "boxcox_common_p")
    if B is not None:
        d.table(B, [("comparison", "Comparison", None), ("common_p", "Common p", f2), ("ci_lo", "lo", f2), ("ci_hi", "hi", f2), ("LR", "LR", f2),
                    ("df", "df", None), ("p_heterogeneity", "p heterogeneity", fmt_p)], "Common Box-Cox exponent.")
    J = R.get("comparison", "joint_fits_shared_years")
    if J is not None:
        d.table(J, [(c, c.replace("_", " "), None if J[c].dtype.kind != "f" else (fmt_p if c == "p" else (fmt_one_in if "one_in" in c else f2))) for c in J.columns],
                "Cohorts compared on the years they share.")
    d.save(os.path.join(outdir, "comparison_paper_tables.docx"))
