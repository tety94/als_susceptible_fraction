"""Common figure style."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

BG, INK, GRID = "#fcfcfb", "#52514e", "#e6e5e1"
SEX_COL = {"M": "#2a78d6", "F": "#eb6834"}
SEX_LAB = {"M": "Men", "F": "Women"}
GENE_COL = {"WT": "#1baf7a", "C9orf72": "#4a3aa7", "SOD1": "#c2410c", "TARDBP": "#a16207"}
PHEN_COL = {"Classic": "#2a78d6", "Bulbar": "#d1495b", "UMN-predominant": "#7b5ea7", "Flail arm": "#1baf7a",
            "Flail leg": "#edae49", "Respiratory": "#5d576b", "bulbar": "#d1495b", "spinal": "#2a78d6", "respiratory": "#5d576b"}
COHORT_COL = ["#1B2A3A", "#B4541A", "#2463A6", "#1baf7a"]


def style(a):
    a.set_facecolor(BG)
    for s in ["top", "right"]:
        a.spines[s].set_visible(False)
    a.grid(color=GRID, lw=.6)
    a.tick_params(colors=INK, labelsize=8)


def subplots(nrow=1, ncol=2, w=11, h=4.6):
    fig, ax = plt.subplots(nrow, ncol, figsize=(w, h), facecolor=BG, squeeze=False)
    for a in ax.flat:
        style(a)
    return fig, ax


def logx(a, ticks=(20, 30, 40, 50, 60, 70, 80, 90)):
    a.set_xscale("log")
    a.set_xticks(list(ticks))
    a.get_xaxis().set_major_formatter(ScalarFormatter())
    a.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
