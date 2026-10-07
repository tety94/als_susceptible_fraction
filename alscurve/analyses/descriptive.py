"""Description of the cohort: characteristics (Table 1) and incidence by age and sex."""
import numpy as np
import pandas as pd


def _iqr(x, nd=1):
    x = x.dropna()
    return f"{x.median():.{nd}f} ({x.quantile(.25):.{nd}f}-{x.quantile(.75):.{nd}f})" if len(x) else "—"


def characteristics(C):
    D = C.cases
    A = C.table()
    py = A.PY.sum()
    pyM, pyF = A[A.sex == "M"].PY.sum(), A[A.sex == "F"].PY.sum()
    nM, nF = (D.sex == "M").sum(), (D.sex == "F").sum()
    rows = [("Years of diagnosis", f"{C.years[0]}-{C.years[1]}"),
            ("Patients, n", f"{len(D):,}"),
            ("Person-years, millions", f"{py / 1e6:.1f}"),
            ("Crude incidence per 100,000 person-years, all / men / women",
             f"{len(D) / py * 1e5:.2f} / {nM / pyM * 1e5:.2f} / {nF / pyF * 1e5:.2f}"),
            ("Men, n (%)", f"{nM:,} ({100 * nM / len(D):.1f})"),
            ("Age at onset, median (IQR), years", _iqr(D.age)),
            ("   men", _iqr(D[D.sex == "M"].age)),
            ("   women", _iqr(D[D.sex == "F"].age))]
    if C.has["otd_months"]:
        rows.append(("Onset to diagnosis, median (IQR), months", _iqr(D.otd_months)))
    if D.bulbar.notna().any():
        nb = int(D.bulbar.sum())
        rows.append(("Bulbar onset, n (%)", f"{nb:,} ({100 * nb / len(D):.1f})"))
    if C.has["familial"]:
        nf = int((D.familial == "yes").sum())
        rows.append(("Familial ALS, n (%)", f"{nf:,} ({100 * nf / len(D):.1f})"))
    if C.has["gene"]:
        te = D.gene != "not_tested"
        rows.append(("Genetically tested, n (%)", f"{te.sum():,} ({100 * te.mean():.1f})"))
        for g in ["C9orf72", "SOD1", "TARDBP", "FUS"]:
            k = int((D.gene == g).sum())
            if k:
                rows.append((f"   {g}, n (% of tested)", f"{k} ({100 * k / max(te.sum(), 1):.1f})"))
    return pd.DataFrame(rows, columns=["characteristic", C.name])


def run(C, R):
    T = characteristics(C)
    R.add("descriptive", "table1_characteristics", T, "Characteristics of the patients")
    A = C.table()
    A["incidence_per_100k"] = A.n / A.PY * 1e5
    wide = A.pivot(index="lo", columns="sex", values=["n", "PY", "incidence_per_100k"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index().rename(columns={"lo": "age_class_from"})
    wide.insert(1, "age_class", [f"{a}-{a + 4}" if a < 100 else "100+" for a in wide.age_class_from])
    R.add("descriptive", "incidence_by_age_sex", wide, "Cases and incidence per 100,000 person-years by age at onset and sex")
    R.obj["rates"] = A
    if C.has["gene"]:
        D = C.cases
        R.add("descriptive", "genes", D.gene.value_counts().rename_axis("gene").reset_index(name="n"), "Genetic classification")
