from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from typing import Callable, Iterable, List, Optional, Sequence, Tuple, Union
from dataclasses import dataclass
from typing import Callable, Dict, Tuple
from scipy.stats import t, chi2, norm
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass

ArrayLike = Union[np.ndarray, Sequence[float]]
_EPS = 1e-12

sns.set_theme(style="whitegrid")
plt.style.use('fivethirtyeight')



class DistSimLab:
    """
    Ad-hoc lab for:
      • Simulating paired samples (treatment, control) from
        LogNormal (LN), Hurdle-LogNormal (HLN), Zero-Inflated LogNormal (ZILN),
        Zero-Inflated Poisson (ZIP), Hurdle-Poisson (HP),
        Zero-Inflated Gamma (ZIG), Zero-Inflated Beta (ZIB)
        using a UNIFIED interface with overall (mu, sd) in linear space.
      • OLS ATE test (difference in means), power curves, min-n scans.
      • Quick visualization: hist/ECDF/KDE.

    Notes
    -----
    - Generators accept (n, mu1, sd1, mu2, sd2) in linear space.
    - For zero/hurdle families pass:
        ZILN/ZIG/ZIB: pi1, pi2  (zero probabilities; if omitted some have defaults)
        HLN:          ppos1, ppos2 (Pr[X>0]) — REQUIRED
        ZIP/HP:       pi1/pi2 or ppos1/ppos2 optional; can be inferred heuristically
    - OLS ATE is equivalent to a 2-sample difference in means test.
    """

    # ---------- construction ----------
    def __init__(self, seed: Optional[int] = 2):
        self.rng = np.random.default_rng(seed)

    # ---------- static helpers: parameter conversions ----------
    @staticmethod
    def _ln_params_from_mean_sd(mean: float, sd: float) -> Tuple[float, float]:
        """Map linear-space (m,s) to LogNormal (mu_log, sigma_log)."""
        if mean <= 0:
            raise ValueError("LogNormal requires mean > 0.")
        if sd <= 0:
            sigma2 = 1e-12
            mu_log = np.log(mean) - 0.5 * sigma2
            return mu_log, np.sqrt(sigma2)
        sigma2 = np.log(1.0 + (sd**2) / (mean**2))
        mu_log = np.log(mean) - 0.5 * sigma2
        return mu_log, np.sqrt(sigma2)

    # ----- General mixture moment inversion (used by multiple families) -----
    @staticmethod
    def _pos_moments_from_overall(mean: float, sd: float, one_minus_pi: float) -> Tuple[float, float]:
        """
        For mixture with point mass at zero (prob pi = 1 - one_minus_pi) and a positive part:
            m = (1-pi)*mu_pos
            v = (1-pi)*(var_pos + mu_pos^2) - m^2
        => mu_pos = m/(1-pi)
           var_pos = [ v - m^2 * pi/(1-pi) ] / (1-pi)
        """
        m = float(mean)
        v = float(sd) ** 2
        om = max(_EPS, one_minus_pi)
        if m <= 0.0:
            return _EPS, _EPS
        mu_pos = m / om
        var_pos = (v - (m * m) * ((1 - om) / om)) / om
        return mu_pos, max(var_pos, _EPS)

    # ----- ZILN (zero-inflated lognormal) -----
    @staticmethod
    def _ziln_params_from_overall(mean: float, sd: float, pi: float) -> Tuple[float, float]:
        if not (0.0 <= pi < 1.0):
            raise ValueError("pi must be in [0, 1).")
        mu_pos, var_pos = DistSimLab._pos_moments_from_overall(mean, sd, 1.0 - pi)
        sigma2_log = float(np.log(1.0 + var_pos / (mu_pos * mu_pos)))
        sigma2_log = max(sigma2_log, _EPS)
        mu_log = float(np.log(mu_pos) - 0.5 * sigma2_log)
        return mu_log, np.sqrt(sigma2_log)

    @staticmethod
    def rziln(n: int, pi: float, mu_log: float, sigma_log: float,
              rng: np.random.Generator | None = None) -> np.ndarray:
        rng = np.random.default_rng() if rng is None else rng
        is_zero = rng.binomial(1, pi, size=n).astype(bool)
        y = rng.lognormal(mean=mu_log, sigma=sigma_log, size=n)
        y[is_zero] = 0.0
        return y

    # ----- ZIP (zero-inflated Poisson) -----
    @staticmethod
    def _zip_params_from_mean_sd(mean: float, sd: float) -> Tuple[float, float]:
        m = float(mean)
        v = float(sd) ** 2
        if m < 0:
            raise ValueError("Poisson requires mean ≥ 0.")
        if m == 0.0:
            return 0.0, 0.0
        if v <= m + 1e-10:
            return 0.0, m
        denom = (m * m + v - m)
        if denom <= _EPS:
            return 0.0, m
        pi = (v - m) / denom
        pi = float(np.clip(pi, 0.0, 0.999999))
        lam = m / max(_EPS, (1.0 - pi))
        return pi, lam

    @staticmethod
    def rzip(n: int, pi: float, lam: float,
             rng: np.random.Generator | None = None) -> np.ndarray:
        rng = np.random.default_rng() if rng is None else rng
        is_zero = rng.binomial(1, pi, size=n).astype(bool)
        y = rng.poisson(lam=lam, size=n)
        y[is_zero] = 0
        return y

    # ----- HLN (hurdle lognormal) -----
    @staticmethod
    def _hln_params_from_overall(mean: float, sd: float, p_pos: float) -> Tuple[float, float]:
        if not (0.0 < p_pos <= 1.0):
            raise ValueError("p_pos must be in (0, 1].")
        m = float(mean)
        v = float(sd) ** 2
        if m <= 0.0:
            sigma2_log = _EPS
            mu_log = np.log(_EPS) - 0.5 * sigma2_log
            return mu_log, np.sqrt(sigma2_log)
        mu_pos = m / max(_EPS, p_pos)
        var_pos = (v - p_pos * (1.0 - p_pos) * mu_pos ** 2) / max(_EPS, p_pos)
        var_pos = max(var_pos, _EPS)
        sigma2_log = np.log(1.0 + var_pos / (mu_pos ** 2))
        mu_log = np.log(mu_pos) - 0.5 * sigma2_log
        return mu_log, np.sqrt(sigma2_log)

    @staticmethod
    def rhln(n: int, p_pos: float, mu_log: float, sigma_log: float,
             rng: np.random.Generator | None = None) -> np.ndarray:
        rng = np.random.default_rng() if rng is None else rng
        is_pos = rng.binomial(1, p_pos, size=n).astype(bool)
        y = rng.lognormal(mean=mu_log, sigma=sigma_log, size=n)
        y[~is_pos] = 0.0
        return y

    # ----- HP (hurdle Poisson) - heuristic inversion -----
    @staticmethod
    def _hp_params_from_mean_sd(mean: float, sd: float) -> Tuple[float, float]:
        m = float(mean)
        if m <= 0.0:
            return 0.0, 0.0
        lam = max(_EPS, m)
        for _ in range(6):
            p_pos = 1.0 - np.exp(-lam)
            lam = m / max(_EPS, p_pos)
        p_pos = 1.0 - np.exp(-lam)
        return p_pos, lam

    @staticmethod
    def rhp(n: int, p_pos: float, lam: float,
            rng: np.random.Generator | None = None) -> np.ndarray:
        rng = np.random.default_rng() if rng is None else rng
        is_pos = rng.binomial(1, p_pos, size=n).astype(bool)
        y = rng.poisson(lam=lam, size=n)
        y[~is_pos] = 0
        return y

    # ----- NEW: ZIG (zero-inflated gamma) -----
    @staticmethod
    def _zig_params_from_overall(mean: float, sd: float, pi: float) -> Tuple[float, float]:
        """
        Solve positive-part Gamma(shape=k, scale=theta) from overall (mean, sd, pi)
        using mixture moments: compute (mu_pos, var_pos) then k = mu^2/var, theta = var/mu.
        """
        if not (0.0 <= pi < 1.0):
            raise ValueError("pi must be in [0, 1).")
        mu_pos, var_pos = DistSimLab._pos_moments_from_overall(mean, sd, 1.0 - pi)
        k = max(_EPS, (mu_pos * mu_pos) / var_pos)
        theta = max(_EPS, var_pos / mu_pos)
        return k, theta

    @staticmethod
    def rzig(n: int, pi: float, k: float, theta: float,
             rng: np.random.Generator | None = None) -> np.ndarray:
        """ZIG: zeros with prob pi; else Gamma(k, theta)."""
        rng = np.random.default_rng() if rng is None else rng
        is_zero = rng.binomial(1, pi, size=n).astype(bool)
        y = rng.gamma(shape=k, scale=theta, size=n)
        y[is_zero] = 0.0
        return y

    # ----- NEW: ZIB (zero-inflated beta) -----
    @staticmethod
    def _zib_params_from_overall(mean: float, sd: float, pi: float) -> Tuple[float, float]:
        """
        Solve positive-part Beta(alpha, beta) from overall (mean, sd, pi).
        Steps: (mu_pos, var_pos) via mixture; then
               alpha = mu*(mu*(1-mu)/var - 1), beta = (1-mu)*(mu*(1-mu)/var - 1).
        Clamp to small positives for stability.
        """
        if not (0.0 <= pi < 1.0):
            raise ValueError("pi must be in [0, 1).")
        if not (0.0 <= mean <= 1.0):
            # Overall mean must be in [0,1] for a Beta-based mixture
            raise ValueError("ZIB overall mean must be in [0, 1].")
        mu_pos, var_pos = DistSimLab._pos_moments_from_overall(mean, sd, 1.0 - pi)
        mu_pos = float(np.clip(mu_pos, _EPS, 1 - _EPS))
        var_pos = float(max(var_pos, _EPS))
        # beta variance bound: var < mu(1-mu)
        upper = mu_pos * (1 - mu_pos) - 1e-12
        if var_pos >= upper:
            var_pos = max(_EPS, 0.9 * upper)
        t = (mu_pos * (1 - mu_pos)) / var_pos - 1.0
        alpha = max(_EPS, mu_pos * t)
        beta = max(_EPS, (1 - mu_pos) * t)
        return alpha, beta

    @staticmethod
    def rzib(n: int, pi: float, alpha: float, beta: float,
             rng: np.random.Generator | None = None) -> np.ndarray:
        """ZIB: zeros with prob pi; else Beta(alpha, beta) on (0,1)."""
        rng = np.random.default_rng() if rng is None else rng
        is_zero = rng.binomial(1, pi, size=n).astype(bool)
        y = rng.beta(a=alpha, b=beta, size=n)
        y[is_zero] = 0.0
        return y

    # ---------- generators with a unified signature ----------
    def gen_lognormal(
        self, n: int, mu1: float, sd1: float, mu2: float, sd2: float, **_
    ) -> Tuple[np.ndarray, np.ndarray]:
        m1, s1 = self._ln_params_from_mean_sd(mu1, sd1)
        m2, s2 = self._ln_params_from_mean_sd(mu2, sd2)
        x1 = self.rng.lognormal(mean=m1, sigma=s1, size=n)
        x2 = self.rng.lognormal(mean=m2, sigma=s2, size=n)
        return x1, x2

    def gen_ziln(
        self, n: int, mu1: float, sd1: float, mu2: float, sd2: float, *,
        pi1: float = 0.2, pi2: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray]:
        m1, s1 = self._ziln_params_from_overall(mu1, sd1, pi1)
        m2, s2 = self._ziln_params_from_overall(mu2, sd2, pi2)
        x1 = self.rziln(n, pi1, m1, s1, rng=self.rng)
        x2 = self.rziln(n, pi2, m2, s2, rng=self.rng)
        return x1, x2

    def gen_hln(
        self, n: int, mu1: float, sd1: float, mu2: float, sd2: float, *,
        ppos1: float, ppos2: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        m1, s1 = self._hln_params_from_overall(mu1, sd1, ppos1)
        m2, s2 = self._hln_params_from_overall(mu2, sd2, ppos2)
        x1 = self.rhln(n, ppos1, m1, s1, rng=self.rng)
        x2 = self.rhln(n, ppos2, m2, s2, rng=self.rng)
        return x1, x2

    def gen_zip(
        self, n: int, mu1: float, sd1: float, mu2: float, sd2: float, *,
        pi1: Optional[float] = None, pi2: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        if pi1 is None:
            pi1, lam1 = self._zip_params_from_mean_sd(mu1, sd1)
        else:
            lam1 = mu1 / max(_EPS, (1.0 - pi1))
        if pi2 is None:
            pi2, lam2 = self._zip_params_from_mean_sd(mu2, sd2)
        else:
            lam2 = mu2 / max(_EPS, (1.0 - pi2))
        x1 = self.rzip(n, pi1, lam1, rng=self.rng)
        x2 = self.rzip(n, pi2, lam2, rng=self.rng)
        return x1, x2

    def gen_hp(
        self, n: int, mu1: float, sd1: float, mu2: float, sd2: float, *,
        ppos1: Optional[float] = None, ppos2: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        if ppos1 is None:
            ppos1, lam1 = self._hp_params_from_mean_sd(mu1, sd1)
        else:
            lam1 = mu1 / max(_EPS, ppos1)
        if ppos2 is None:
            ppos2, lam2 = self._hp_params_from_mean_sd(mu2, sd2)
        else:
            lam2 = mu2 / max(_EPS, ppos2)
        x1 = self.rhp(n, ppos1, lam1, rng=self.rng)
        x2 = self.rhp(n, ppos2, lam2, rng=self.rng)
        return x1, x2

    # NEW: ZIG generator
    def gen_zi_gamma(
        self, n: int, mu1: float, sd1: float, mu2: float, sd2: float, *,
        pi1: float = 0.2, pi2: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray]:
        k1, th1 = self._zig_params_from_overall(mu1, sd1, pi1)
        k2, th2 = self._zig_params_from_overall(mu2, sd2, pi2)
        x1 = self.rzig(n, pi1, k1, th1, rng=self.rng)
        x2 = self.rzig(n, pi2, k2, th2, rng=self.rng)
        return x1, x2

    # NEW: ZIB generator
    def gen_zi_beta(
        self, n: int, mu1: float, sd1: float, mu2: float, sd2: float, *,
        pi1: float = 0.2, pi2: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray]:
        a1, b1 = self._zib_params_from_overall(mu1, sd1, pi1)
        a2, b2 = self._zib_params_from_overall(mu2, sd2, pi2)
        x1 = self.rzib(n, pi1, a1, b1, rng=self.rng)
        x2 = self.rzib(n, pi2, a2, b2, rng=self.rng)
        return x1, x2

    # ---------- unified generator router ----------
    def generator(
        self,
        kind: str,
    ) -> Callable[..., Tuple[np.ndarray, np.ndarray]]:
        """
        kind ∈ {"ln","lognormal","ziln","hln","zip","hp","zig","zi_gamma","zib","zi_beta"}.
        """
        kind = kind.lower()
        if kind in {"ln", "lognormal"}:
            return self.gen_lognormal
        if kind == "ziln":
            return self.gen_ziln
        if kind == "hln":
            return self.gen_hln
        if kind == "zip":
            return self.gen_zip
        if kind == "hp":
            return self.gen_hp
        if kind in {"zig", "zi_gamma"}:
            return self.gen_zi_gamma
        if kind in {"zib", "zi_beta"}:
            return self.gen_zi_beta
        raise ValueError(
            "Unknown kind. Use one of: 'ln','lognormal','ziln','hln','zip','hp','zig','zi_gamma','zib','zi_beta'."
        )

    # ---------- batch simulation ----------
    def simulate_pairs(
        self,
        generator: Callable[..., Tuple[np.ndarray, np.ndarray]],
        sims: int,
        n: int,
        mu1: float, sd1: float, mu2: float, sd2: float,
        **gen_kwargs
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        pairs = []
        for _ in range(sims):
            x_t, x_c = generator(n, mu1, sd1, mu2, sd2, **gen_kwargs)
            pairs.append((x_t, x_c))
        return pairs

    # ---------- OLS ATE test from samples (no re-simulation) ----------
    @staticmethod
    def reject_rate_ate_from_samples(
        samples_or_xtreat: Union[Iterable[Tuple[ArrayLike, ArrayLike]], np.ndarray],
        xctrl: Optional[np.ndarray] = None,
        alpha: float = 0.05,
        return_details: bool = False
    ):
        # Normalize inputs
        if xctrl is None:
            pairs_iter = samples_or_xtreat  # iterable of (x_t, x_c)
        else:
            xt = np.asarray(samples_or_xtreat)
            xc = np.asarray(xctrl)
            if xt.ndim != 2 or xc.ndim != 2 or xt.shape[0] != xc.shape[0]:
                raise ValueError("For matrix input, xtreat and xctrl must be 2D with same rows (sims).")
            pairs_iter = ((xt[i, :], xc[i, :]) for i in range(xt.shape[0]))

        rejs, pvals, n_fail, total = 0, [], 0, 0
        for x_treat, x_ctrl in pairs_iter:
            total += 1
            x_treat = np.asarray(x_treat).ravel()
            x_ctrl  = np.asarray(x_ctrl).ravel()

            y = np.concatenate([x_treat, x_ctrl])
            T = np.concatenate([np.ones_like(x_treat, dtype=float),
                                np.zeros_like(x_ctrl,  dtype=float)])
            mask = np.isfinite(y) & np.isfinite(T)
            if mask.sum() < 2 or mask[:len(x_treat)].sum() == 0 or mask[len(x_treat):].sum() == 0:
                n_fail += 1
                pvals.append(np.nan)
                continue

            y_use = y[mask]
            T_use = T[mask]
            X = sm.add_constant(T_use, has_constant='add')
            try:
                fit = sm.OLS(y_use, X).fit()
                p = fit.pvalues[1] if fit.pvalues.size > 1 else np.nan
                pvals.append(p)
                if np.isfinite(p) and (p < alpha):
                    rejs += 1
            except Exception:
                n_fail += 1
                pvals.append(np.nan)

        rate = rejs / max(1, total)
        if return_details:
            return rate, {"pvalues": np.array(pvals), "n_fail": n_fail, "n": total}
        return rate

    # ---------- Visualization ----------
    @staticmethod
    def plot_histograms_from_samples(
        x_treat: ArrayLike, x_ctrl: ArrayLike, bins: int = 50,
        title: Optional[str] = None, log_scale: bool = False
    ):
        plt.figure(figsize=(8, 5))
        sns.histplot(x_treat, bins=bins, alpha=0.4, kde=True, label="Treatment")
        sns.histplot(x_ctrl,  bins=bins, alpha=0.4, kde=True, label="Control")
        if log_scale:
            plt.xscale("log")
        plt.xlabel("Value")
        plt.ylabel("Frequency")
        plt.title(title or "Distribution Comparison — Histogram")
        plt.legend()
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_histogram_from_samples(
        x_treat: ArrayLike, x_ctrl: ArrayLike, bins: int = 50,
        title: Optional[str] = None, log_scale: bool = False
    ):
        DistSimLab.plot_histograms_from_samples(x_treat, x_ctrl, bins, title, log_scale)

    @staticmethod
    def plot_ecdfs_from_samples(
        x_treat: ArrayLike, x_ctrl: ArrayLike,
        title: Optional[str] = None, log_scale: bool = False
    ):
        plt.figure(figsize=(8, 5))
        if log_scale:
            eps = 1e-12
            x_treat = np.asarray(x_treat)
            x_ctrl = np.asarray(x_ctrl)
            x_treat = np.log(np.clip(x_treat, eps, None))
            x_ctrl  = np.log(np.clip(x_ctrl,  eps, None))
            xlabel = "log(Value)"
        else:
            xlabel = "Value"
        sns.ecdfplot(x_treat, label="Treatment")
        sns.ecdfplot(x_ctrl,  label="Control")
        plt.xlabel(xlabel)
        plt.ylabel("Empirical CDF")
        plt.title(title or "Empirical CDF Comparison")
        plt.legend()
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_density_from_samples(
        x_treat: ArrayLike, x_ctrl: ArrayLike,
        title: Optional[str] = None, log_scale: bool = False
    ):
        plt.figure(figsize=(8, 5))
        if log_scale:
            eps = 1e-12
            x_treat = np.log(np.clip(np.asarray(x_treat), eps, None))
            x_ctrl  = np.log(np.clip(np.asarray(x_ctrl),  eps, None))
            xlabel = "log(Value)"
        else:
            xlabel = "Value"
        sns.kdeplot(x_treat, fill=True, alpha=0.4, label="Treatment")
        sns.kdeplot(x_ctrl,  fill=True, alpha=0.4, label="Control")
        plt.xlabel(xlabel)
        plt.ylabel("Density")
        plt.title(title or "Kernel Density Overlay")
        plt.legend()
        plt.tight_layout()
        plt.show()

    # ---------- Power & sample size scans ----------
    def power_vs_effect(
        self,
        generator,
        n: int,
        sims: int,
        mu1: float,
        sd1: float,
        sd2: float,
        effect_grid,
        *,
        alpha: float = 0.05,
        target: float = 0.80,
        effect_mode: str = "additive",
        gen_kwargs: Optional[dict] = None,
        plot: bool = True,
        ax=None,
        label: Optional[str] = None,
    ):
        gen_kwargs = gen_kwargs or {}
        effects = np.asarray(list(effect_grid), dtype=float)
        powers = []

        for eff in effects:
            if effect_mode == "additive":
                mu2 = mu1 + eff
            elif effect_mode == "ratio":
                if eff <= 0:
                    raise ValueError("For effect_mode='ratio', effect values must be > 0.")
                mu2 = mu1 * eff
            else:
                raise ValueError("effect_mode must be 'additive' or 'ratio'.")

            pairs = self.simulate_pairs(
                generator=generator,
                sims=sims, n=n,
                mu1=mu1, sd1=sd1, mu2=mu2, sd2=sd2,
                **gen_kwargs
            )
            pwr = self.reject_rate_ate_from_samples(pairs, alpha=alpha)
            powers.append(pwr)

        powers = np.asarray(powers)
        type2 = 1.0 - powers  # β

        x_for_plot = effects.copy()
        if effect_mode == "ratio":
            x_for_plot = x_for_plot - 1  # show as lift above baseline

        if plot:
            if ax is None:
                _, ax = plt.subplots(figsize=(12, 6))
            ax.plot(x_for_plot, powers, marker="o", linewidth=1.5,
                    label=label or f"{generator.__name__} (n={n})")
            ax.axhline(target, linestyle="--", linewidth=1.25, label=f"Power target = {target:.2f}")
            ax.set_xlabel("Effect size (Δ mean)" if effect_mode == "additive" else "Minimum Detectable Effect (MDE) above baseline")
            ax.set_ylabel("Power")
            ax.set_title(f"Power vs effect (alpha={alpha:.2f}, n={n})")
            ax.grid(True, alpha=0.25)
            ax.legend()
            plt.tight_layout()

        return {
            "effect": effects,
            "power": powers,
            "type2": type2,
            "alpha": float(alpha),
            "target": float(target),
        }

    def min_n_for_power(
        self,
        generator,
        sims: int,
        mu1: float,
        sd1: float,
        mu2: float,
        sd2: float,
        n_grid,
        *,
        alpha: float = 0.05,
        target: float = 0.80,
        gen_kwargs: Optional[dict] = None,
        plot: bool = True,
        ax=None,
        label: Optional[str] = None,
    ):
        # Normalize n_grid to a list of ints
        if isinstance(n_grid, tuple):
            if len(n_grid) == 2:
                n_vals = list(range(n_grid[0], n_grid[1]))
            elif len(n_grid) == 3:
                n_vals = list(range(n_grid[0], n_grid[1], n_grid[2]))
            else:
                raise ValueError("n_grid tuple must be (start, stop) or (start, stop, step).")
        else:
            n_vals = list(n_grid)

        gen_kwargs = gen_kwargs or {}
        powers = []

        for n in n_vals:
            pairs = self.simulate_pairs(
                generator=generator,
                sims=sims, n=n,
                mu1=mu1, sd1=sd1, mu2=mu2, sd2=sd2,
                **gen_kwargs
            )
            pwr = self.reject_rate_ate_from_samples(pairs, alpha=alpha)
            powers.append(pwr)

        powers = np.asarray(powers)
        n_star = None
        for n, p in zip(n_vals, powers):
            if p >= target:
                n_star = n
                break

        if plot:
            if ax is None:
                _, ax = plt.subplots(figsize=(12, 6))
            ax.plot(n_vals, powers, marker="o", linewidth=1.5,
                    label=label or generator.__name__)
            ax.axhline(target, linestyle="--", linewidth=1.25, label=f"Power target = {target:.2f}")
            if n_star is not None:
                ax.axvline(n_star, linestyle=":", linewidth=1)
                ax.scatter([n_star], [powers[n_vals.index(n_star)]], zorder=3)
                ax.text(n_star, target, f"  n*={n_star}", va="bottom", ha="left")
            ax.set_xlabel("Sample size per group (n)")
            ax.set_ylabel(f"Power (alpha={alpha:.2f})")
            ax.set_title("Power vs sample size")
            ax.grid(True, alpha=0.25)
            ax.legend()
            plt.tight_layout()

        return {
            "n": np.asarray(n_vals, dtype=int),
            "power": powers,
            "alpha": float(alpha),
            "target": float(target),
            "n_star": n_star,
        }


# ===== Coverage utilities for ZILN / HLN / ZIP / HP =====
# Assumes: DistSimLab class with rziln/rzip/rhln/rhp and the *_params_* helpers
# Imports needed:
# import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
# from scipy.stats import t, chi2, norm
# ==============================
# Coverage utilities (updated)
# Supports: ZILN, HLN, ZIP, HP, ZIG, ZIB
# ==============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import t, chi2, norm

# ---------- CIs for mean / variance / proportion ----------
def ci_mean_t(x: np.ndarray, alpha=0.05):
    x = np.asarray(x, dtype=float)
    n = x.size
    m = np.mean(x)
    s = np.std(x, ddof=1)
    if n < 2 or not np.isfinite(s):
        return (np.nan, np.nan)
    half = t.ppf(1 - alpha/2, df=n-1) * s / np.sqrt(n)
    return (m - half, m + half)

def ci_sd_chi2(x: np.ndarray, alpha=0.05):
    # exact for Normal; pragmatic yardstick elsewhere; returns CI for **sd**
    x = np.asarray(x, dtype=float)
    n = x.size
    s2 = np.var(x, ddof=1)
    if n < 2 or not np.isfinite(s2):
        return (np.nan, np.nan)
    lo = (n-1) * s2 / chi2.ppf(1 - alpha/2, df=n-1)
    hi = (n-1) * s2 / chi2.ppf(alpha/2, df=n-1)
    return (np.sqrt(lo), np.sqrt(hi))

def ci_prop_wilson(k: int, n: int, alpha=0.05):
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    z = norm.ppf(1 - alpha/2)
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z*np.sqrt((p*(1-p)/n) + (z*z/(4*n*n))) / denom
    return (center - half, center + half)

# ---------- Small helpers ----------
def _summarize(x: np.ndarray):
    m = np.mean(x); s = np.std(x, ddof=1); p0 = np.mean(x == 0)
    return m, s, p0

def run_coverage_for_scenario(
    lab,                    # DistSimLab instance
    sc: dict,               # {"model": "...", "mean": m, "sd": s, "extra": {...}}
    n: int,
    reps: int = 1000,
    alpha: float = 0.05,
    seed: int = 123
) -> dict:
    """
    Runs finite-sample coverage for one scenario dict.
      sc = {"model": "HLN"|"ZILN"|"ZIP"|"HP"|"ZIG"|"ZIB",
            "mean": float, "sd": float, "extra": {...}}
    Returns coverage for mean, sd, zero-rate, and overall (intersection).
    """
    model = sc["model"].upper()
    mean  = float(sc["mean"])
    sd    = float(sc["sd"])
    extra = sc.get("extra", {})

    # --- sampler setup using DistSimLab ---
    def _sampler():
        if model == "ZILN":
            pi = float(extra["pi"])
            mu_log, sigma_log = lab._ziln_params_from_overall(mean, sd, pi)
            return lambda n, rng: lab.rziln(n, pi, mu_log, sigma_log, rng)
        elif model == "ZIP":
            pi, lam = lab._zip_params_from_mean_sd(mean, sd)
            return lambda n, rng: lab.rzip(n, pi, lam, rng)
        elif model == "HLN":
            p_pos = float(extra["p_pos"])
            mu_log, sigma_log = lab._hln_params_from_overall(mean, sd, p_pos)
            return lambda n, rng: lab.rhln(n, p_pos, mu_log, sigma_log, rng)
        elif model == "HP":
            p_pos, lam = lab._hp_params_from_mean_sd(mean, sd)
            return lambda n, rng: lab.rhp(n, p_pos, lam, rng)
        elif model == "ZIG":
            pi = float(extra["pi"])
            k, theta = lab._zig_params_from_overall(mean, sd, pi)
            return lambda n, rng: lab.rzig(n, pi, k, theta, rng)
        elif model == "ZIB":
            pi = float(extra["pi"])
            # mean must be in [0,1]; lab helper will validate/clip as needed
            alpha_b, beta_b = lab._zib_params_from_overall(mean, sd, pi)
            return lambda n, rng: lab.rzib(n, pi, alpha_b, beta_b, rng)
        else:
            raise ValueError(f"Unknown model: {model}")

    sampler = _sampler()
    rng = np.random.default_rng(seed)

    cov_mean = cov_sd = cov_p0 = cov_all = 0
    for _ in range(reps):
        x = sampler(n, rng)
        m, s, p0 = _summarize(x)

        # --- CIs ---
        lo_m, hi_m = ci_mean_t(x, alpha)
        lo_s, hi_s = ci_sd_chi2(x, alpha)
        k0 = int(np.sum(x == 0))
        lo_p, hi_p = ci_prop_wilson(k0, len(x), alpha)

        # --- zero-rate target by model ---
        if model in {"ZILN", "ZIG", "ZIB"}:
            p0_target = float(extra["pi"])
        elif model == "HLN":
            p0_target = 1.0 - float(extra["p_pos"])
        elif model == "ZIP":
            pi, _ = lab._zip_params_from_mean_sd(mean, sd)
            p0_target = pi
        elif model == "HP":
            p_pos, _ = lab._hp_params_from_mean_sd(mean, sd)
            p0_target = 1.0 - p_pos
        else:
            p0_target = np.nan

        # --- inclusion checks ---
        m_in = lo_m <= mean <= hi_m if np.all(np.isfinite([lo_m, hi_m])) else False
        s_in = lo_s <= sd   <= hi_s if np.all(np.isfinite([lo_s, hi_s])) else False
        p_in = lo_p <= p0_target <= hi_p if np.all(np.isfinite([lo_p, hi_p])) else False

        cov_mean += int(m_in)
        cov_sd   += int(s_in)
        cov_p0   += int(p_in)
        cov_all  += int(m_in and s_in and p_in)

    return {
        "model": model,
        "n": n,
        "reps": reps,
        "alpha": alpha,
        "coverage_mean": cov_mean / reps,
        "coverage_sd":   cov_sd   / reps,
        "coverage_p0":   cov_p0   / reps,
        "coverage_overall": cov_all / reps
    }

def run_coverage_suite(
    lab,
    scenarios: dict,
    n_list=(200, 500, 1000),
    reps: int = 1000,
    alpha: float = 0.05,
    seed: int = 123
) -> pd.DataFrame:
    """
    scenarios dict structure:
      {
        "hln":  [(m, s, p_pos), ...],
        "hp":   [(m, s), ...],
        "ziln": [(m, s, pi), ...],
        "zip":  [(m, s), ...],
        "zig":  [(m, s, pi), ...],
        "zib":  [(m, s, pi), ...]   # NOTE: for ZIB, m must be in [0,1]
      }
    """
    rows = []
    for ni, n in enumerate(n_list):
        # HLN
        for (m, s, ppos) in scenarios.get("hln", []):
            sc = {"model": "HLN", "mean": m, "sd": s, "extra": {"p_pos": ppos}}
            rows.append(run_coverage_for_scenario(lab, sc, n, reps, alpha, seed + 10*ni + 0))
        # HP
        for (m, s) in scenarios.get("hp", []):
            sc = {"model": "HP", "mean": m, "sd": s, "extra": {}}
            rows.append(run_coverage_for_scenario(lab, sc, n, reps, alpha, seed + 10*ni + 1))
        # ZILN
        for (m, s, pi) in scenarios.get("ziln", []):
            sc = {"model": "ZILN", "mean": m, "sd": s, "extra": {"pi": pi}}
            rows.append(run_coverage_for_scenario(lab, sc, n, reps, alpha, seed + 10*ni + 2))
        # ZIP
        for (m, s) in scenarios.get("zip", []):
            sc = {"model": "ZIP", "mean": m, "sd": s, "extra": {}}
            rows.append(run_coverage_for_scenario(lab, sc, n, reps, alpha, seed + 10*ni + 3))
        # ZIG
        for (m, s, pi) in scenarios.get("zig", []):
            sc = {"model": "ZIG", "mean": m, "sd": s, "extra": {"pi": pi}}
            rows.append(run_coverage_for_scenario(lab, sc, n, reps, alpha, seed + 10*ni + 4))
        # ZIB (bounded mean)
        for (m, s, pi) in scenarios.get("zib", []):
            sc = {"model": "ZIB", "mean": m, "sd": s, "extra": {"pi": pi}}
            rows.append(run_coverage_for_scenario(lab, sc, n, reps, alpha, seed + 10*ni + 5))

    return pd.DataFrame(rows)

# ---------- Plots ----------
def plot_overall_coverage(df: pd.DataFrame, title="Overall coverage by model"):
    plt.figure(figsize=(9, 5.5))
    sns.pointplot(data=df, x="n", y="coverage_overall", hue="model",
                  errorbar=None, dodge=0.3)
    plt.axhline(1 - df["alpha"].iloc[0], ls="--", lw=1.25, label="Nominal 1 - α")
    plt.ylim(0, 1.02)
    plt.ylabel("Overall coverage (mean ∩ sd ∩ zero-rate)")
    plt.title(title)
    plt.legend(title="Model")
    plt.tight_layout()
    plt.show()

def plot_metric_coverage(df: pd.DataFrame, title="Metric-wise coverage by model"):
    """
    Aggregates coverage across scenarios at each (model, n, metric) by averaging coverage.
    Compatible with various seaborn/matplotlib versions.
    """
    # Melt to long format
    dfm = df.melt(
        id_vars=["model", "n", "alpha"],
        value_vars=["coverage_mean", "coverage_sd", "coverage_p0"],
        var_name="metric", value_name="coverage"
    )
    metric_map = {"coverage_mean": "Mean", "coverage_sd": "SD", "coverage_p0": "Zero rate"}
    dfm["metric"] = dfm["metric"].map(metric_map)

    # Aggregate (if multiple scenarios per model/n)
    agg = (dfm.groupby(["model", "n", "metric", "alpha"], as_index=False)["coverage"]
           .mean())

    plt.figure(figsize=(11, 6))
    try:
        sns.lineplot(
            data=agg, x="n", y="coverage",
            hue="model", style="metric",
            markers=True, dashes=True, linewidth=1.8
        )
    except TypeError:
        sns.lineplot(
            data=agg, x="n", y="coverage",
            hue="model", style="metric", linewidth=1.8
        )

    nominal = 1.0 - float(agg["alpha"].iloc[0])
    plt.axhline(nominal, ls="--", lw=1.25, label=f"Nominal 1 - α = {nominal:.2f}")

    plt.ylim(0, 1.02)
    plt.ylabel("Coverage")
    plt.xlabel("Sample size per group (n)")
    plt.title(title)
    plt.legend(title="Model / Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.show()
