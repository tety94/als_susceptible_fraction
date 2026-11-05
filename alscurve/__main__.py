"""Command line entry point.

    python -m alscurve --config config.yaml                 # all enabled cohorts, all paper analyses
    python -m alscurve --config config.yaml --cohort PARALS # one cohort
    python -m alscurve --config config.yaml --jobs 4        # cohorts in parallel, 4 at a time (0 = automatic, 1 = one after the other)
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

Organisation of a run
    1. per cohort (independent, can run in parallel): descriptive, then the steps in STEPS, Excel and paper tables;
    2. across cohorts (always sequential, in the main process): comparisons, pooled lost cases,
       stratified overview, overview figures, joint distribution.
In parallel mode each cohort writes its results to its own folder; the main process then reloads them
from the step caches before stage 2.
"""
import argparse
import contextlib
import logging
import multiprocessing as mp
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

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
BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


# ------------------------------------------------------------------ small helpers
def _setup_logging(outdir, logfile="run.log", tag=None):
    os.makedirs(outdir, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  " + (f"[{tag}] " if tag else "") + "%(message)s", "%H:%M:%S")
    for h in [logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(outdir, logfile), mode="w", encoding="utf-8")]:
        h.setFormatter(fmt)
        log.addHandler(h)


def _quiet():
    """Silence warnings and numpy floating point messages (also needed in every worker process)."""
    import numpy as np
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")


def _forced(force, key):
    """--force with no list = everything; with a list = only those steps."""
    return force is not None and (not force or key in force)


def _skipped(C, key, skip):
    """(skip?, message) for a step that does not apply to this cohort or was excluded with --skip."""
    if key in skip or (key == "flexible" and "wholecurve" in skip):
        return True, None
    if key == "genotype" and not C.has["genotype"]:
        return True, "genotype skipped (no genetic data)"
    if key == "phenotype" and not (C.has["phenotype"] or C.has["site"]):
        return True, "phenotype skipped (no phenotype or site of onset)"
    return False, None


@contextlib.contextmanager
def _single_thread_blas():
    """Child processes inherit one BLAS thread each, so that N processes do not fight over the cores."""
    old = {v: os.environ.get(v) for v in BLAS_VARS}
    for v in BLAS_VARS:
        os.environ[v] = "1"
    try:
        yield
    finally:
        for v, x in old.items():
            if x is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = x


def _parser():
    ap = argparse.ArgumentParser(prog="alscurve", description="Age-incidence analysis of ALS with susceptible-fraction models")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--cohort", action="append", help="run only this cohort (repeatable); default: all enabled cohorts")
    ap.add_argument("--jobs", type=int, default=0, metavar="N",
                    help="cohorts analysed in parallel: 0 = automatic (as many as cores and cohorts allow), 1 = one after the other. "
                         "The workers of the settings are divided among the parallel cohorts")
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
    return ap


# ------------------------------------------------------------------ stage 1: one cohort
def _execute(C, R, S, key, f, tag, mark_step=True):
    """Run one step, with the snapshot / save bookkeeping."""
    t1 = time.time()
    log.info("%s: %s ...", C.name, key)
    snap = R.snapshot()
    if mark_step:
        R.step = key
    f(C, R, S)
    if mark_step:
        R.step = None
    R.save_step(key, snap, tag)
    log.info("%s: %s done in %.0f s", C.name, key, time.time() - t1)


def _run_cohort(cc, S, o):
    """All the analyses of one cohort. o: dict with output_dir, quick, skip, force, only, simulations."""
    C = Cohort(cc)
    outdir = os.path.join(o["output_dir"], C.name)
    R = Results(C.name, outdir, S)
    log.info("%s: available variables: %s", C.name, ", ".join(k for k, v in C.has.items() if v))
    descriptive.run(C, R)
    tag = dict(quick=o["quick"])
    ran = set()
    for key, f in STEPS:
        skip, msg = _skipped(C, key, o["skip"])
        if skip:
            if msg:
                log.info("%s: %s", C.name, msg)
            continue
        selected = not o["only"] or key in o["only"] or DEPENDS.get(key) in ran
        dependency_ran = DEPENDS.get(key) in ran
        if R.step_cached(key, tag) and not _forced(o["force"], key) and not dependency_ran:
            R.load_step(key)
            log.info("%s: %s already computed, loaded (use --force to recompute)", C.name, key)
            continue
        if not selected:
            continue
        _execute(C, R, S, key, f, tag)
        ran.add(key)
    if o["simulations"]:
        if R.step_cached("simulation", tag) and not _forced(o["force"], "simulation"):
            R.load_step("simulation")
            log.info("%s: simulations already computed, loaded (use --force to recompute)", C.name)
        else:
            _execute(C, R, S, "simulation", simulation.run, tag, mark_step=False)
    R.ran = ran
    R.write_excel()
    try:
        cohort_document(C, R, outdir)
    except Exception as e:  # e.g. steps skipped or not yet computed: tables and Excel are written anyway
        log.warning("%s: paper tables (docx) not written: %s (run all steps to get them)", C.name, e)
    return C, R


def _cohort_worker(cc, S, o):
    """Entry point of a worker process: logs to <output>/<cohort>/run.log and returns only small, picklable data."""
    try:
        import matplotlib
        matplotlib.use("Agg")
    except Exception:
        pass
    _quiet()
    name = cc["name"]
    _setup_logging(os.path.join(o["output_dir"], name), "run.log", tag=name)
    t0 = time.time()
    try:
        _, R = _run_cohort(cc, S, o)
        log.info("%s: finished in %.1f minutes", name, (time.time() - t0) / 60)
        return name, set(R.ran), None
    except Exception:
        log.exception("%s: FAILED", name)
        return name, None, traceback.format_exc()


def _reload_cohort(cc, S, o, ran):
    """Main process, parallel mode: rebuild the cohort and its results from the step caches written by the worker."""
    C = Cohort(cc)
    R = Results(C.name, os.path.join(o["output_dir"], C.name), S)
    descriptive.run(C, R)
    tag = dict(quick=o["quick"])
    for key, _ in STEPS:
        skip, _msg = _skipped(C, key, o["skip"])
        if not skip and R.step_cached(key, tag):
            R.load_step(key)
    if o["simulations"] and R.step_cached("simulation", tag):
        R.load_step("simulation")
    R.ran = set(ran)
    return C, R


def _n_jobs(requested, n_cohorts, workers):
    if n_cohorts <= 1:
        return 1
    jobs = requested if requested and requested > 0 else workers
    return max(1, min(jobs, n_cohorts))


def _select_cohorts(cfg, a):
    out = []
    for cc in cfg["cohorts"]:
        if a.cohort and cc["name"] not in a.cohort:
            continue
        if not a.cohort and not cc["enabled"]:
            log.info("%s: disabled in the config, skipped", cc["name"])
            continue
        out.append(cc)
    return out


def _run_cohorts(ccs, cfg, S, a, only):
    """Stage 1. Returns (cohorts, results, failed) with cohorts in the order of the config."""
    o = dict(output_dir=cfg["output_dir"], quick=a.quick, skip=list(a.skip), force=a.force, only=set(only), simulations=a.simulations)
    jobs = _n_jobs(a.jobs, len(ccs), S["workers"])
    cohorts, results, failed = [], {}, []

    if jobs <= 1:                                     # one after the other, in memory, as before
        for cc in ccs:
            C, R = _run_cohort(cc, S, o)
            cohorts.append(C)
            results[C.name] = R
        return cohorts, results, failed

    inner = max(1, S["workers"] // jobs)
    S_cohort = dict(S, workers=inner)                 # bootstrap workers inside a cohort: divide the cores
    log.info("%d cohorts in parallel, %d worker(s) each; per-cohort logs in <output>/<cohort>/run.log", jobs, inner)
    ran = {}
    with _single_thread_blas(), ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_cohort_worker, cc, S_cohort, o): cc["name"] for cc in ccs}
        for fu in as_completed(futs):
            name = futs[fu]
            try:
                _, r, err = fu.result()
            except Exception as e:                    # e.g. a worker killed by the system (memory)
                r, err = None, str(e)
            if r is None:
                failed.append(name)
                log.error("%s: FAILED, left out of the comparisons\n%s", name, err)
            else:
                ran[name] = r
                log.info("%s: analyses completed", name)
    for cc in ccs:                                    # reload sequentially, in config order
        if cc["name"] in ran:
            C, R = _reload_cohort(cc, S, o, ran[cc["name"]])
            cohorts.append(C)
            results[C.name] = R
    return cohorts, results, failed


# ------------------------------------------------------------------ stage 2: all cohorts together (sequential)
def _compare_cohorts(cohorts, results, cfg, S, a):
    if len(cohorts) < 2:
        return
    log.info("comparisons between cohorts ...")
    Rc = Results("comparison", os.path.join(cfg["output_dir"], "comparison"), S)
    compare.run(cohorts, results, Rc)
    if "lostcases" not in a.skip and all(results[c.name].get("lostcases", "summary") is not None for c in cohorts):
        ctag = dict(quick=a.quick, cohorts=[c.name for c in cohorts])
        if Rc.step_cached("lostcases_global", ctag) and not _forced(a.force, "lostcases") \
                and not any("lostcases" in results[c.name].ran for c in cohorts):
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


def _only_modes(a, cfg, S, age_ranges, force_overview, force_joint):
    """The --*-only options: no analysis, no case data. True if one of them was handled."""
    if a.strata_overview_only:
        _setup_logging(cfg["output_dir"], "strata_overview.log")
        log.info("alscurve %s; stratified Box-Cox, cross-cohort only; output %s", __version__, cfg["output_dir"])
        strata_overview.run(cfg["output_dir"])
        return True
    if a.joint_only:
        _setup_logging(cfg["output_dir"], "joint.log")
        log.info("alscurve %s; joint distribution only; output %s", __version__, cfg["output_dir"])
        joint.run(cfg["output_dir"], age_ranges=age_ranges, workers=S["workers"], force=force_joint, quick=a.quick)
        return True
    if a.overview_only:
        _setup_logging(cfg["output_dir"], "overview.log")
        log.info("alscurve %s; overview only; output %s", __version__, cfg["output_dir"])
        overview.run(cfg["output_dir"], age_ranges=age_ranges, workers=S["workers"], force=force_overview)
        return True
    return False


def main(argv=None):
    a = _parser().parse_args(argv)
    _quiet()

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
    force_overview, force_joint = _forced(a.force, "overview"), _forced(a.force, "joint")

    if _only_modes(a, cfg, S, age_ranges, force_overview, force_joint):
        return 0

    _setup_logging(cfg["output_dir"])
    log.info("alscurve %s; config %s; output %s", __version__, os.path.abspath(a.config), cfg["output_dir"])
    t0 = time.time()

    # stage 1: cohort by cohort (parallel)
    cohorts, results, failed = _run_cohorts(_select_cohorts(cfg, a), cfg, S, a, only)

    # stage 2: all cohorts together (sequential, full worker count)
    _compare_cohorts(cohorts, results, cfg, S, a)
    if len(cohorts) >= 2 and "strata" not in a.skip:
        strata_overview.run(cfg["output_dir"], cohorts=[c.name for c in cohorts])
    if a.overview:
        overview.run(cfg["output_dir"], age_ranges=age_ranges, workers=S["workers"], force=force_overview)
    if a.joint:
        joint.run(cfg["output_dir"], age_ranges=age_ranges, workers=S["workers"], force=force_joint, quick=a.quick)

    log.info("finished in %.1f minutes", (time.time() - t0) / 60)
    if failed:
        log.error("cohorts that failed: %s", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())