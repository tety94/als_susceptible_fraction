"""Command line entry point.

    python -m alscurve --config config.yaml                 # all enabled cohorts, all paper analyses
    python -m alscurve --config config.yaml --cohort PARALS # one cohort
    python -m alscurve --config config.yaml --simulations   # also the simulation studies (slow)
    python -m alscurve --config config.yaml --quick         # few bootstrap samples and starts, to test the setup
    python -m alscurve --config config.yaml --force         # recompute everything, ignoring results already in the output folder
    python -m alscurve --config config.yaml --force rising  # recompute only some steps
    python -m alscurve --config config.yaml --only lostcases # run only some steps (the others are loaded if already computed)
    python -m alscurve --config config.yaml --overview       # after the analyses, also the figures with all cohorts together
    python -m alscurve --config config.yaml --overview-only  # only those figures, from the tables already in the output folder (no case data needed)
    python -m alscurve --config config.yaml --joint          # after the analyses, also the joint distribution of pi and the hazard parameters
    python -m alscurve --config config.yaml --joint-only     # only that, from the tables already in the output folder (no case data needed)
    python -m alscurve --config config.yaml --only strata    # only the Box-Cox exponent by site of onset / genetics, cohort by cohort
    python -m alscurve --config config.yaml --strata-overview-only  # only the cross-cohort figures and tables of that analysis (from the tables already computed)
"""
import argparse
import logging
import os
import sys
import time
import warnings

from . import __version__, joint, overview, strata_overview
from .analyses import compare, descriptive, flexible, genotype, lostcases, phenotype, rising, simulation, strata, wholecurve
from .config import load_config
from .data import Cohort
from .paper_tables import cohort_document, comparison_document
from .results import Results

log = logging.getLogger("alscurve")

STEPS = [("rising", rising.run), ("wholecurve", wholecurve.run), ("flexible", flexible.run),
         ("phenotype", phenotype.run), ("genotype", genotype.run), ("lostcases", lostcases.run), ("strata", strata.run)]
DEPENDS = {"flexible": "wholecurve"}      # a step is recomputed when the step it needs was recomputed


def _setup_logging(outdir, logfile="run.log"):
    os.makedirs(outdir, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
    for h in [logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(outdir, logfile), mode="w", encoding="utf-8")]:
        h.setFormatter(fmt)
        log.addHandler(h)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="alscurve", description="Age-incidence analysis of ALS with susceptible-fraction models")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--cohort", action="append", help="run only this cohort (repeatable); default: all enabled cohorts")
    ap.add_argument("--simulations", action="store_true", help="also run the simulation studies (slow)")
    ap.add_argument("--quick", action="store_true", help="few bootstrap samples and starts, to check the setup")
    ap.add_argument("--skip", action="append", default=[], help="skip a step: rising, wholecurve, flexible, phenotype, genotype, lostcases, strata")
    ap.add_argument("--force", nargs="*", default=None, metavar="STEP",
                    help="recompute even if results are already in the output folder: all steps, or only the steps listed")
    ap.add_argument("--only", action="append", default=[], metavar="STEP",
                    help="run only this step (repeatable); the other steps are loaded from the output folder when already computed")
    ap.add_argument("--overview", action="store_true",
                    help="at the end, also the figures and tables that put all cohorts together (output/overview/)")
    ap.add_argument("--joint", action="store_true",
                    help="at the end, also the joint distribution of pi (susceptible fraction) and the hazard parameters (output/joint/)")
    ap.add_argument("--joint-only", action="store_true",
                    help="only the joint-distribution analysis, from the tables already in the output folder: no analysis is run and no case data are read")
    ap.add_argument("--strata-overview-only", action="store_true",
                    help="only the cross-cohort figures and tables of the stratified Box-Cox analysis, from the tables already in the output folder")
    ap.add_argument("--overview-only", action="store_true",
                    help="only the overview, built from the tables already in the output folder: no analysis is run and no case data are read")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    import numpy as np
    np.seterr(all="ignore")

    only = set(a.only)
    if "flexible" in only:
        only.add("wholecurve")      # flexible needs the whole-curve fits
    cfg = load_config(a.config, check_files=not (a.overview_only or a.joint_only or a.strata_overview_only))   # the overview does not read the case files
    S = cfg["settings"]
    if S["workers"] in (0, None):
        S["workers"] = max(1, (os.cpu_count() or 2) - 1)
    if a.quick:
        S.update(starts=8, n_bootstrap_genotype=20, n_bootstrap_poisson=50, n_bootstrap_hazard=20, n_simulations=10, n_bootstrap_lostcases=20)
    age_ranges = {c["name"]: tuple(c["analyses"]["age_range"]) for c in cfg["cohorts"]}
    force_overview = a.force is not None and (not a.force or "overview" in a.force)
    force_joint = a.force is not None and (not a.force or "joint" in a.force)
    if a.strata_overview_only:
        _setup_logging(cfg["output_dir"], "strata_overview.log")
        log.info("alscurve %s; stratified Box-Cox, cross-cohort only; output %s", __version__, cfg["output_dir"])
        strata_overview.run(cfg["output_dir"])
        return
    if a.joint_only:
        _setup_logging(cfg["output_dir"], "joint.log")
        log.info("alscurve %s; joint distribution only; output %s", __version__, cfg["output_dir"])
        joint.run(cfg["output_dir"], age_ranges=age_ranges, workers=S["workers"], force=force_joint, quick=a.quick)
        return
    if a.overview_only:
        _setup_logging(cfg["output_dir"], "overview.log")
        log.info("alscurve %s; overview only; output %s", __version__, cfg["output_dir"])
        overview.run(cfg["output_dir"], age_ranges=age_ranges, workers=S["workers"], force=force_overview)
        return
    _setup_logging(cfg["output_dir"])
    log.info("alscurve %s; config %s; output %s", __version__, os.path.abspath(a.config), cfg["output_dir"])
    t0 = time.time()
    cohorts, results = [], {}
    for cc in cfg["cohorts"]:
        if a.cohort and cc["name"] not in a.cohort:
            continue
        if not a.cohort and not cc["enabled"]:
            log.info("%s: disabled in the config, skipped", cc["name"])
            continue
        C = Cohort(cc)
        outdir = os.path.join(cfg["output_dir"], C.name)
        R = Results(C.name, outdir, S)
        log.info("%s: available variables: %s", C.name, ", ".join(k for k, v in C.has.items() if v))
        descriptive.run(C, R)
        tag = dict(quick=a.quick)
        ran = set()
        for key, f in STEPS:
            if key in a.skip or (key == "flexible" and "wholecurve" in a.skip):
                continue
            if key == "genotype" and not C.has["genotype"]:
                log.info("%s: genotype skipped (no genetic data)", C.name)
                continue
            if key == "phenotype" and not (C.has["phenotype"] or C.has["site"]):
                log.info("%s: phenotype skipped (no phenotype or site of onset)", C.name)
                continue
            selected = not only or key in only or DEPENDS.get(key) in ran
            forced = a.force is not None and (not a.force or key in a.force)
            cached = R.step_cached(key, tag)
            if cached and not forced and DEPENDS.get(key) not in ran:
                R.load_step(key)
                log.info("%s: %s already computed, loaded (use --force to recompute)", C.name, key)
                continue
            if not selected:
                continue
            t1 = time.time()
            log.info("%s: %s ...", C.name, key)
            snap = R.snapshot()
            R.step = key
            f(C, R, S)
            R.step = None
            R.save_step(key, snap, tag)
            ran.add(key)
            log.info("%s: %s done in %.0f s", C.name, key, time.time() - t1)
        if a.simulations:
            forced = a.force is not None and (not a.force or "simulation" in a.force)
            if R.step_cached("simulation", tag) and not forced:
                R.load_step("simulation")
                log.info("%s: simulations already computed, loaded (use --force to recompute)", C.name)
            else:
                log.info("%s: simulations ...", C.name)
                snap = R.snapshot()
                simulation.run(C, R, S)
                R.save_step("simulation", snap, tag)
        R.ran = ran
        R.write_excel()
        try:
            cohort_document(C, R, outdir)
        except Exception as e:  # e.g. steps skipped or not yet computed: tables and Excel are written anyway
            log.warning("%s: paper tables (docx) not written: %s (run all steps to get them)", C.name, e)
        cohorts.append(C)
        results[C.name] = R
    if len(cohorts) >= 2:
        log.info("comparisons between cohorts ...")
        Rc = Results("comparison", os.path.join(cfg["output_dir"], "comparison"), S)
        compare.run(cohorts, results, Rc)
        if "lostcases" not in a.skip and all(results[c.name].get("lostcases", "summary") is not None for c in cohorts):
            ctag = dict(quick=a.quick, cohorts=[c.name for c in cohorts])
            forced = a.force is not None and (not a.force or "lostcases" in a.force)
            if Rc.step_cached("lostcases_global", ctag) and not forced and not any("lostcases" in results[c.name].ran for c in cohorts):
                Rc.load_step("lostcases_global")
                log.info("global lost-cases analysis already computed, loaded (use --force to recompute)")
            else:
                log.info("lost cases, all cohorts pooled ...")
                snap = Rc.snapshot()
                lostcases.run_global(cohorts, results, Rc, S)
                Rc.save_step("lostcases_global", snap, ctag)
        Rc.write_excel()
        try:
            comparison_document(Rc, Rc.outdir)
        except Exception as e:
            log.warning("comparison paper tables (docx) not written: %s", e)
    if len(cohorts) >= 2 and "strata" not in a.skip:
        strata_overview.run(cfg["output_dir"], cohorts=[c.name for c in cohorts])
    if a.overview:
        overview.run(cfg["output_dir"], age_ranges=age_ranges, workers=S["workers"], force=force_overview)
    if a.joint:
        joint.run(cfg["output_dir"], age_ranges=age_ranges, workers=S["workers"], force=force_joint, quick=a.quick)
    log.info("finished in %.1f minutes", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
