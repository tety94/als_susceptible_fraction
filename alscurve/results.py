"""Container for the tables, figures and fitted objects of one cohort, and writers for
CSV, Excel and figure files."""
import json
import logging
import os
import pickle
import re

import pandas as pd

log = logging.getLogger("alscurve")


class Results:
    def __init__(self, name, outdir, settings):
        self.name = name
        self.outdir = outdir
        self.settings = settings
        self.tables = {}      # key -> (DataFrame, title)
        self.obj = {}         # fitted parameters and other objects shared between analyses
        self.figures = []
        self.step = None      # name of the step being run: figures go to figures/<step>/ unless a folder is given
        for sub in ["tables", "figures", "cache"]:
            os.makedirs(os.path.join(outdir, sub), exist_ok=True)
        self._titles_path = os.path.join(outdir, "cache", "titles.json")
        self._titles = {}
        if os.path.exists(self._titles_path):
            try:
                with open(self._titles_path, encoding="utf-8") as f:
                    self._titles = json.load(f)
            except (OSError, ValueError):
                self._titles = {}

    def add(self, section, name, df, title=""):
        key = f"{section}__{name}"
        self.tables[key] = (df.reset_index(drop=True) if isinstance(df, pd.DataFrame) else pd.DataFrame(df), title)
        path = os.path.join(self.outdir, "tables", f"{key}.csv")
        self.tables[key][0].to_csv(path, index=False)
        self._titles[key] = title
        with open(self._titles_path, "w", encoding="utf-8") as f:
            json.dump(self._titles, f, ensure_ascii=False, indent=1)
        return self.tables[key][0]

    def get(self, section, name):
        t = self.tables.get(f"{section}__{name}")
        return None if t is None else t[0]

    def savefig(self, fig, name, folder=None):
        """Saves figures/<folder>/<name>.<fmt>; folder defaults to the running step (figures/<step>/), so that the figures
        of the different analyses are not all in the same folder."""
        import matplotlib.pyplot as plt
        sub = folder if folder is not None else (self.step or "")
        d = os.path.join(self.outdir, "figures", *[x for x in sub.split("/") if x])
        os.makedirs(d, exist_ok=True)
        for fmt in self.settings["figure_formats"]:
            fig.savefig(os.path.join(d, f"{name}.{fmt}"), dpi=self.settings["dpi"],
                        facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        self.figures.append(f"{sub}/{name}" if sub else name)

    # ------------------------------------------------------------------ cache of finished steps
    # A step counts as already computed when its tables are in <outdir>/tables and the objects it leaves
    # for later steps are in <outdir>/cache/<step>.pkl. Nothing else is checked: to recompute use --force.
    def _step_path(self, step):
        return os.path.join(self.outdir, "cache", f"{step}.pkl")

    def snapshot(self):
        return set(self.tables), set(self.obj), list(self.figures)

    def step_cached(self, step, tag=None):
        path = self._step_path(step)
        if not os.path.exists(path):
            return False
        try:
            with open(path, "rb") as f:
                meta = pickle.load(f)
        except Exception:  # corrupt or unreadable cache: recompute
            return False
        if meta.get("tag") != tag:
            return False
        return all(os.path.exists(os.path.join(self.outdir, "tables", f"{k}.csv")) for k in meta["tables"])

    def save_step(self, step, before, tag=None):
        t0, o0, f0 = before
        meta = dict(tag=tag, tables=[k for k in self.tables if k not in t0],
                    obj={k: v for k, v in self.obj.items() if k not in o0}, figures=self.figures[len(f0):])
        try:
            with open(self._step_path(step), "wb") as f:
                pickle.dump(meta, f)
        except Exception as e:  # objects that cannot be pickled: the step is simply recomputed next time
            log.warning("  %s: cache not saved (%s)", step, e)
            if os.path.exists(self._step_path(step)):
                os.remove(self._step_path(step))

    def load_step(self, step):
        with open(self._step_path(step), "rb") as f:
            meta = pickle.load(f)
        for k in meta["tables"]:
            self.tables[k] = (pd.read_csv(os.path.join(self.outdir, "tables", f"{k}.csv")), self._titles.get(k, ""))
        self.obj.update(meta["obj"])
        self.figures.extend(meta["figures"])

    def write_excel(self):
        path = os.path.join(self.outdir, f"{self.name}_results.xlsx")
        index = []
        used = set()
        with pd.ExcelWriter(path) as w:
            for key, (df, title) in self.tables.items():
                sheet = re.sub(r"[\[\]\*\?/\\:]", "", key)[:31]
                i = 1
                while sheet in used:
                    sheet = f"{sheet[:28]}_{i}"
                    i += 1
                used.add(sheet)
                index.append(dict(sheet=sheet, csv=f"tables/{key}.csv", description=title))
                df.to_excel(w, sheet_name=sheet, index=False)
            pd.DataFrame(index).to_excel(w, sheet_name="index", index=False)
        log.info("  %s written", path)
