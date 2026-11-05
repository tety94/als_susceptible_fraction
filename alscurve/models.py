"""Hazard models and Poisson likelihood on five-year age classes.

Expected cases in class [lo, lo+5) = person-years x hazard averaged over the class
(11 nodes, trapezoid rule). Parameters are on unconstrained scales:
    Weibull      h = c t^m                       theta = (log c, m)          k = m + 1 steps
    Gompertz     h = a exp(b t)                  theta = (log a, b)
    Makeham      + lambda                        theta += log lambda
    gamma frailty (variance s)                   theta += log s
    Beta         h = c t^m (1 - beta t)          theta = (log c, m, log beta)
    SF-<hazard>  h_pop = pi h S / (1 - pi + pi S), S = exp(-H)   theta += logit pi
Flexible hazards within the susceptible fraction (Box-Cox, monotone I-spline) and the
compound Poisson (PVF) frailty are integrated numerically on a 0.02-year grid.
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import expit, gammaln

NODES = np.linspace(0, 5, 11)
W = np.ones(len(NODES))
W[0] = W[-1] = 0.5
SFG, SFW = "SF-Gompertz", "SF-Weibull"

MODELS = {
    "Weibull": [-30, 5], "Gompertz": [-15, 0.1],
    "Gompertz-Makeham": [-15, 0.1, -17], "Weibull-Makeham": [-30, 5, -17],
    "Weibull + gamma frailty": [-30, 5, 5], "Gompertz + gamma frailty": [-15, 0.1, 5],
    "Beta": [-30, 5, -4.5],
    SFW: [-25, 5, -6], SFG: [-10, 0.1, -6],
}
START_SF = {SFG: [-10, 0.105, -7], SFW: [-28, 6, -7]}


def hazard(model, th, t):
    e = np.exp
    if model == "Weibull":
        return e(th[0]) * t ** th[1]
    if model == "Gompertz":
        return e(th[0]) * e(th[1] * t)
    if model == "Gompertz-Makeham":
        return e(th[2]) + e(th[0]) * e(th[1] * t)
    if model == "Weibull-Makeham":
        return e(th[2]) + e(th[0]) * t ** th[1]
    if model == "Weibull + gamma frailty":
        c, m, s = e(th[0]), th[1], e(th[2])
        return c * t ** m / (1 + s * c * t ** (m + 1) / (m + 1))
    if model == "Gompertz + gamma frailty":
        a, b, s = e(th[0]), th[1], e(th[2])
        return a * e(b * t) / (1 + s * a / b * (e(b * t) - 1))
    if model == "Beta":
        c, m, beta = e(th[0]), th[1], e(th[2])
        return c * t ** m * np.clip(1 - beta * t, 1e-12, None)
    if model in (SFG, SFW):
        pi = expit(th[2])
        if model == SFW:
            c, m = e(th[0]), th[1]
            h, H = c * t ** m, c * t ** (m + 1) / (m + 1)
        else:
            a, b = e(th[0]), th[1]
            h, H = a * e(b * t), a / b * (e(b * t) - 1)
        S = np.exp(-H)
        return pi * h * S / (1 - pi + pi * S)
    raise ValueError(model)


def _nodes(width):
    if width == 5:
        return NODES, W
    nd = np.linspace(0, width, 3)
    w = np.array([0.5, 1, 0.5])
    return nd, w


def expected(model, th, lo, E, width=5):
    """Expected cases in classes [lo, lo + width): hazard averaged with the trapezoid rule."""
    nd, w = _nodes(width)
    t = lo[:, None] + nd
    t = np.where(t <= 0, 1e-3, t)
    return E * (hazard(model, th, t) * w).sum(1) / w.sum()


def poisson_ll(n, mu):
    return (n * np.log(mu) - mu - gammaln(n + 1)).sum()


def nll(th, model, lo, n, E, width=5):
    mu = expected(model, th, lo, E, width)
    if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
        return 1e12
    return -poisson_ll(n, mu)


def sat_ll(n):
    return (np.where(n > 0, n * np.log(np.where(n > 0, n, 1)) - n, 0) - gammaln(n + 1)).sum()


def fit_nl(model, lo, n, E, x0=None, starts=25, seed=0, width=5):
    """Multi-start Nelder-Mead maximum likelihood."""
    x0 = np.array(MODELS[model] if x0 is None else x0, float)
    sc = np.r_[2, 0.3 if "Weib" in model else 0.02, 1.5][:len(x0)]
    best = None
    for j in range(starts):
        x = x0 + (np.random.default_rng(seed + j).normal(0, 1, len(x0)) * sc if j else 0)
        r = minimize(nll, x, args=(model, lo, n, E, width), method="Nelder-Mead",
                     options=dict(maxiter=40000, maxfev=40000, xatol=1e-9, fatol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    return best


def describe_sf(model, th):
    """pi as '1 in N', shape and median age at onset among susceptible people."""
    pi = expit(th[2])
    if model == SFG:
        a, b = np.exp(th[0]), th[1]
        return dict(pi_one_in=1 / pi, shape="b", shape_value=b, doubling_years=np.log(2) / b,
                    median_age_susceptible=np.log(1 + np.log(2) * b / a) / b)
    c, m = np.exp(th[0]), th[1]
    return dict(pi_one_in=1 / pi, shape="k", shape_value=m + 1, doubling_years=np.nan,
                median_age_susceptible=(np.log(2) * (m + 1) / c) ** (1 / (m + 1)))


def cumulative_hazard_sf(model, th, t):
    """H(t) among susceptible people."""
    if model == SFG:
        a, b = np.exp(th[0]), th[1]
        return a / b * (np.exp(b * t) - 1)
    c, m = np.exp(th[0]), th[1]
    return c * t ** (m + 1) / (m + 1)


def cif_competing(model, th, mu_fun, ages, step=0.05):
    """Cumulative incidence of the disease with death from other causes as competing event.

    lambda(t) = population incidence (hazard(model, th, t)), mu_fun(t) = all-cause mortality
    per person-year (vectorised). Returns (CIF, net risk) at `ages`:
        CIF(a) = int_0^a lambda(u) exp(-int_0^u [lambda + mu]) du
        net(a) = 1 - exp(-int_0^a lambda)      (no competing deaths; = pi (1 - S(a)) for SF models)
    The likelihood and the estimated parameters are not affected: this is a post-estimation quantity.
    """
    ages = np.atleast_1d(np.asarray(ages, float))
    grid = np.arange(0, ages.max() + step, step)
    lam = np.asarray(hazard(model, th, np.maximum(grid, 1e-6)), float)
    lam = np.where(np.isfinite(lam), lam, 0.0)
    mu = np.asarray(mu_fun(grid), float)
    S_all = np.exp(-cumulative_trapezoid(lam + mu, grid, initial=0))
    cif = cumulative_trapezoid(lam * S_all, grid, initial=0)
    net = 1 - np.exp(-cumulative_trapezoid(lam, grid, initial=0))
    return np.interp(ages, grid, cif), np.interp(ages, grid, net)


def onset_density(model, th, mu_fun, ages, step=0.05):
    """Age distribution of onset, per person born alive and per year of age:
        net          lambda(t) exp(-int lambda)              (no deaths from other causes)
        competing    lambda(t) exp(-int [lambda + mu])       (with all-cause mortality mu)
    The integral of the second over age is the cumulative incidence of cif_competing."""
    ages = np.atleast_1d(np.asarray(ages, float))
    grid = np.arange(0, ages.max() + step, step)
    lam = np.asarray(hazard(model, th, np.maximum(grid, 1e-6)), float)
    lam = np.where(np.isfinite(lam), lam, 0.0)
    mu = np.asarray(mu_fun(grid), float)
    net = lam * np.exp(-cumulative_trapezoid(lam, grid, initial=0))
    comp = lam * np.exp(-cumulative_trapezoid(lam + mu, grid, initial=0))
    return np.interp(ages, grid, net), np.interp(ages, grid, comp)


# ------------------------------------------------------------------ susceptible people with higher mortality (sensitivity)
# Susceptible people die at rr times the all-cause mortality mu of the others (rr = 1: independence, the usual SF model).
# Among the living, the susceptible fraction is pi S'/(1 - pi + pi S') with S' = S exp(-(rr - 1) M(t)),
# M(t) = integral of mu, so   lambda_pop(t) = pi h S' / (1 - pi + pi S').   rr is fixed, not estimated:
# with incidence data alone it cannot be told apart from the shape of the curve and from under-ascertainment.
def cum_mortality(mu_fun, tmax=110.0, step=0.05):
    """M(t) = integral of the all-cause mortality from 0 to t, as a function of t."""
    grid = np.arange(0, tmax + step, step)
    cum = cumulative_trapezoid(np.asarray(mu_fun(grid), float), grid, initial=0)
    return lambda t: np.interp(t, grid, cum)


def _sf_parts(model, th, t):
    """pi, and h and H within the susceptible fraction, for SF-Gompertz / SF-Weibull."""
    pi = expit(th[2])
    if model == SFW:
        c, m = np.exp(th[0]), th[1]
        return pi, c * t ** m, c * t ** (m + 1) / (m + 1)
    a, b = np.exp(th[0]), th[1]
    return pi, a * np.exp(b * t), a / b * (np.exp(b * t) - 1)


def hazard_sfm(model, th, t, Mfun, rr):
    """Population incidence when susceptible people have rr times the mortality of the others."""
    pi, h, H = _sf_parts(model, th, t)
    S = np.exp(-H - (rr - 1) * Mfun(t))
    return pi * h * S / (1 - pi + pi * S)


def nll_sfm(th, model, lo, n, E, Mfun, rr):
    nd, w = _nodes(5)
    t = lo[:, None] + nd
    t = np.where(t <= 0, 1e-3, t)
    mu = E * (hazard_sfm(model, th, t, Mfun, rr) * w).sum(1) / w.sum()
    if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
        return 1e12
    return -poisson_ll(n, mu)


def fit_sfm(model, lo, n, E, Mfun, rr, x0, starts=12, seed=0):
    """Multi-start Nelder-Mead for the SF model with mortality ratio rr fixed."""
    x0 = np.array(x0, float)
    sc = np.r_[2, 0.3 if "Weib" in model else 0.02, 1.5][:len(x0)]
    best = None
    for j in range(starts):
        x = x0 + (np.random.default_rng(seed + j).normal(0, 1, len(x0)) * sc if j else 0)
        r = minimize(nll_sfm, x, args=(model, lo, n, E, Mfun, rr), method="Nelder-Mead",
                     options=dict(maxiter=40000, maxfev=40000, xatol=1e-9, fatol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    return best


def cif_sfm(model, th, Mfun, rr, ages, step=0.05):
    """Cumulative incidence in the whole population (born alive): pi * int h exp(-H - rr M).
    For rr = 1 it equals cif_competing."""
    ages = np.atleast_1d(np.asarray(ages, float))
    grid = np.arange(0, ages.max() + step, step)
    pi, h, H = _sf_parts(model, th, np.maximum(grid, 1e-6))
    dens = np.nan_to_num(pi * h * np.exp(-H - rr * Mfun(grid)))
    return np.interp(ages, grid, cumulative_trapezoid(dens, grid, initial=0))


# ------------------------------------------------------------------ frailty shared between ALS and all-cause mortality
# An alternative to the susceptible fraction, with death as competing event. Everyone has a gamma frailty Z (mean 1,
# variance s) that multiplies both the ALS hazard h(t) (Gompertz or Weibull baseline) and the baseline mortality mu0(t).
# Among the living, Z has mean 1/(1 + s G(t)), G = cumulative baseline hazard (ALS + death), so the incidence is
#       lambda(t) = h(t) / (1 + s G(t)).
# mu0 is not free: it is the one that reproduces the observed all-cause mortality mu(t) of the population,
#       mu(t) = mu0(t) / (1 + s G(t))   =>   G' = h + mu (1 + s G),   G = exp(s M) int (h + mu) exp(-s M) du,   M = int mu.
# Parameters theta = (log a, b, log s) [Gompertz] or (log c, m, log s) [Weibull]: three, like SF-Gompertz, and the likelihood
# is the same Poisson likelihood on the cases, so AIC is directly comparable with all the other models.
# Approximation: people who have had an onset stay in the mortality risk set (ALS is rare, so this changes nothing visible).
SHG, SHW = "Gompertz + frailty shared with mortality", "Weibull + frailty shared with mortality"


class SharedFrailty:
    def __init__(self, mu_fun, tmax=100.0, step=0.05):
        self.g = np.arange(0, tmax + step, step)
        self.mu = np.asarray(mu_fun(self.g), float)
        self.M = cumulative_trapezoid(self.mu, self.g, initial=0)

    @staticmethod
    def _h(model, th, t):
        if model == SHW:
            return np.exp(th[0]) * t ** th[1]
        return np.exp(th[0]) * np.exp(th[1] * t)

    def solve(self, model, th):
        """On the age grid: h, G, s and the incidence lambda = h / (1 + s G)."""
        s = np.exp(th[2])
        h = self._h(model, th, np.maximum(self.g, 1e-6))
        G = np.exp(s * self.M) * cumulative_trapezoid((h + self.mu) * np.exp(-s * self.M), self.g, initial=0)
        return h, G, s, h / (1 + s * G)

    def hazard(self, model, th, t):
        return np.interp(t, self.g, self.solve(model, th)[3])

    def nll(self, th, model, lo, n, E):
        lam = self.solve(model, th)[3]
        if not np.all(np.isfinite(lam)):
            return 1e12
        nd, w = _nodes(5)
        t = lo[:, None] + nd
        t = np.where(t <= 0, 1e-3, t)
        mu = E * (np.interp(t, self.g, lam) * w).sum(1) / w.sum()
        if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
            return 1e12
        return -poisson_ll(n, mu)

    def fit(self, model, lo, n, E, x0=None, starts=12, seed=0):
        """Multi-start Nelder-Mead; the first starts try several values of log s."""
        x0 = np.array([-30, 5, 0.0] if (x0 is None and model == SHW) else ([-16, 0.105, 0.0] if x0 is None else x0), float)
        sc = np.r_[2, 0.3 if model == SHW else 0.02, 1.5]
        inits = [np.r_[x0[:2], v] for v in (-2.0, 0.0, 2.0)]
        inits += [x0 + np.random.default_rng(seed + j).normal(0, 1, 3) * sc for j in range(max(0, starts - 3))]
        best = None
        for x in inits:
            r = minimize(self.nll, x, args=(model, lo, n, E), method="Nelder-Mead",
                         options=dict(maxiter=40000, maxfev=40000, xatol=1e-9, fatol=1e-10))
            if best is None or r.fun < best.fun:
                best = r
        return best

    def cif(self, model, th, ages):
        """Cumulative incidence of ALS in the whole population (born alive): int h (1 + s G)^(-1/s - 1)."""
        h, G, s, _ = self.solve(model, th)
        dens = np.nan_to_num(h * np.exp(-(1 / s + 1) * np.log1p(s * G)))
        return np.interp(ages, self.g, cumulative_trapezoid(dens, self.g, initial=0))


def joint_fit(model, dsets, share, x0s, starts=40):
    """Joint fit of several data sets (lo, n, E). share: indices of common parameters
    (e.g. [1] = common shape, [0, 1] = common shape and level, so that only pi differs)."""
    k = len(x0s[0])
    own = [i for i in range(k) if i not in share]

    def unpack(th):
        out, pos = [], len(share)
        for _ in dsets:
            p = np.empty(k)
            for j, i in enumerate(share):
                p[i] = th[j]
            for i in own:
                p[i] = th[pos]
                pos += 1
            out.append(p)
        return out

    def f(th):
        return sum(nll(p, model, *ds) for p, ds in zip(unpack(th), dsets))

    x0 = np.r_[[x0s[0][i] for i in share], np.concatenate([[x[i] for i in own] for x in x0s])]
    sc = np.array([0.02 if (i == 1 and "Gomp" in model) else (0.3 if i == 1 else 1.0) for i in share]
                  + [1.0] * (len(x0) - len(share)))
    best = None
    for j in range(starts):
        x = x0 + (np.random.default_rng(j).normal(0, 1, len(x0)) * sc if j else 0)
        r = minimize(f, x, method="Nelder-Mead", options=dict(maxiter=80000, maxfev=80000, xatol=1e-9, fatol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    return best, unpack(best.x)


# ------------------------------------------------------------------ flexible hazards (numerical grid)
DT = 0.02
TG = np.arange(DT / 2, 100, DT)


def boxcox(p):
    return (lambda t: np.log(t)) if abs(p) < 1e-9 else (lambda t: (t ** p - 1) / p)


def pop_from_h(h, pi):
    H = np.cumsum(h) * DT - h * DT / 2
    S = np.exp(-H)
    return pi * h * S / (1 - pi + pi * S)


def expected_grid(hp, lo, E):
    idx = ((lo[:, None] + np.arange(0, 5, DT) + DT / 2) / DT).astype(int)
    return E * hp[idx].mean(1)


def nll_grid(hp, lo, n, E):
    if hp is None or not np.all(np.isfinite(hp)):
        return 1e12
    mu = expected_grid(hp, lo, E)
    if np.any(mu <= 0) or not np.all(np.isfinite(mu)):
        return 1e12
    return -poisson_ll(n, mu)


def h_boxcox(th, p):
    """log h = alpha + beta (t^p - 1)/p within the susceptible fraction; p = 0 Weibull, p = 1 Gompertz."""
    lh = th[0] + th[1] * boxcox(p)(TG)
    if np.any(lh > 50):
        return None, None
    return np.exp(lh), expit(th[2])


def nll_boxcox(th, p, lo, n, E):
    h, pi = h_boxcox(th, p)
    return 1e12 if h is None else nll_grid(pop_from_h(h, pi), lo, n, E)


def fit_boxcox(p, x0, ds, starts=6):
    best = None
    for j in range(starts):
        x = np.array(x0) + (np.random.default_rng(j).normal(0, 1, 3) * [0.5, 0.05 * (1 + 3 * (p < 0.5)), 0.5] if j else 0)
        r = minimize(nll_boxcox, x, args=(p, *ds), method="Nelder-Mead",
                     options=dict(maxiter=20000, maxfev=20000, xatol=1e-9, fatol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    return best


class ISpline:
    """Monotone hazard: log h = alpha + sum exp(theta_j) I_j(t), quadratic I-spline basis."""

    def __init__(self, knots=(45, 60, 75), deg=2):
        kn = np.r_[[0] * (deg + 1), list(knots), [100] * (deg + 1)]
        self.nb = len(kn) - deg - 1
        IB = np.column_stack([BSpline(kn, np.eye(self.nb)[j], deg).antiderivative()(TG) for j in range(self.nb)])
        self.IB = IB / IB[-1]
        self.knots = list(knots)

    def h(self, th):
        return np.exp(np.clip(th[0] + self.IB @ np.exp(th[1:1 + self.nb]), -60, 50)), expit(th[-1])

    def nll(self, th, lo, n, E):
        h, pi = self.h(th)
        return nll_grid(pop_from_h(h, pi), lo, n, E)

    def start_from_gompertz(self, g):
        lin = np.linalg.lstsq(self.IB, g[1] * TG, rcond=None)[0].clip(1e-3)
        return np.r_[g[0], np.log(lin), g[2]]


def h_pvf(th):
    """Gompertz baseline with compound Poisson (PVF, nu < 0) frailty: point mass at zero = exp(theta/nu)."""
    a, b, th_, nu = np.exp(th[0]), th[1], np.exp(th[2]), th[3]
    H0 = a / b * np.expm1(b * TG)
    h0 = a * np.exp(b * TG)
    return h0 * th_ ** (1 - nu) * (th_ + H0) ** (nu - 1)


def nll_pvf(th, lo, n, E):
    if th[3] >= 0.99 or abs(th[3]) < 1e-6:
        return 1e12
    return nll_grid(h_pvf(th), lo, n, E)


def multistart(f, x0, ds, sc, starts=12):
    best = None
    for j in range(starts):
        x = np.array(x0, float) + (np.random.default_rng(j).normal(0, 1, len(x0)) * sc if j else 0)
        for meth in ["Nelder-Mead", "Powell"]:
            opt = (dict(maxiter=60000, maxfev=60000, xtol=1e-8, ftol=1e-12) if meth == "Powell"
                   else dict(maxiter=60000, maxfev=60000, xatol=1e-9, fatol=1e-11))
            r = minimize(f, x, args=ds, method=meth, options=opt)
            x = r.x
        if best is None or r.fun < best.fun:
            best = r
    return best