# Box-Cox per sede di esordio / genetica

Nuovi file: analyses/strata.py (per coorte), strata_overview.py (tutte le coorti insieme, solo dalle tabelle).
Modificati: config.py (chiave `analyses.strata`), __main__.py (step `strata`, flag `--strata-overview-only`).

    python -m alscurve --config config.yaml --only strata        # per coorte + figure/tabelle cross-coorte
    python -m alscurve --config config.yaml --strata-overview-only   # solo cross-coorte (dalle tabelle gia' calcolate)
    python -m alscurve.strata_overview --output output_newcohorts

Config opzionale (per coorte, sotto `analyses:`):

    strata:
      min_cases: 80            # sotto questa soglia lo strato non viene fittato (curva intera)
      min_cases_rising: 40     # idem per il ramo ascendente
      sexes: [MF, M, F]        # MF = sessi insieme
      site: true               # bulbare / spinale / respiratorio
      site_fine: true          # bulbare / arto superiore / arto inferiore (se la colonna site lo permette)
      genetics: true
      genes: [WT, C9orf72, SOD1, TARDBP, FUS]
      carriers_pooled: true    # + stratum "carriers" (tutti i geni mutati insieme)
      phenotype: false
      rising_windows: null     # es. [[20,59],[20,69]]; default = rising_window della coorte

## Dove finiscono le figure

Le figure non sono piu' tutte in `figures/`: ogni step scrive in una sottocartella col proprio nome
(`figures/rising/`, `figures/wholecurve/`, `figures/phenotype/`, `figures/genotype/`, `figures/lostcases/`, `figures/strata/`...).
`Results.savefig(fig, name, folder=None)`: senza `folder` usa lo step in corso; con `folder="a/b"` crea la cartella.

Prima le immagini singole (un pannello per file), poi quelle unite:

    <coorte>/figures/strata/<stratificazione>/
        <sex>/single/     incidence, profile_whole_curve, profile_rising_<w>, forest_whole_curve, forest_rising_<w>
        <sex>/combined/   overview  (incidenza | profilo curva intera | profilo ramo ascendente)
        all_sexes/        forest    (curva intera e ramo ascendente x sessi)

    strata_overview/figures/<stratificazione>/        (coorti unite)
        <sex>/single/     profile_<scope>_<strato>, incidence_<strato>, forest_<scope>
        <sex>/combined/   profiles_<scope>, incidence   (gli strati affiancati)
        all_sexes/        forest_<scope>, forest_by_cohort_<scope>

`<sex>` = MF (sessi insieme), M, F. Forest: sottogruppi sulle y, p con intervallo al 95% sulle x
(asse da -0.5 a 1.5, cambiabile con `forest_xlim`).
