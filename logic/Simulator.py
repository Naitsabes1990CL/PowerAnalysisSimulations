
# distsim_lab.py

from __future__ import annotations
import numpy as np
import statsmodels.api as sm
from typing import Callable, Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="whitegrid")
plt.style.use('fivethirtyeight')

ArrayLike = Union[np.ndarray, Sequence[float]]


class DistSimLab:
    """
    Ad-hoc lab for:
      • Simulating paired samples (treatment, control) from
        Lognormal, Zero-Inflated Lognormal (ZI-LN), and Zero-Inflated Poisson (ZIP)
        using a UNIFIED interface with (mu, sd) in linear space.
      • Computing rejection rate of the ATE via OLS:
           y = b0 + b1 * T + e      (FIRST sample is treatment: T=1)
      • Visualizing pre-generated samples (Histogram, ECDF, KDE).

    Notes
    -----
    - Generators accept (n, mu1, sd1, mu2, sd2) and optional zero probs pi1, pi2.
    - You can reuse the same samples across analyses to avoid re-simulation.
    - OLS-based ATE test is algebraically equivalent to a 2-sample difference in means.
    """

    # ---------- construction ----------
    def __init__(self, seed: Optional[int] = 2):
        self.rng = np.random.default_rng(seed)

    # ---------- static helpers: parameter conversions ----------

    @staticmethod
    def _ln_params_from_mean_sd(mean: float, sd: float) -> Tuple[float, float]:
        """
        Given linear-space mean and sd of a Lognormal, return (mu_log, sigma_log)
        for the underlying Normal distribution.
        """
        if mean <= 0:
            raise ValueError("Lognormal requires mean > 0.")
        if sd <= 0:
            sigma2 = 1e-12
            mu_log = np.log(mean) - 0.5 * sigma2
            return mu_log, np.sqrt(sigma2)
        sigma2 = np.log(1.0 + (sd**2) / (mean**2))
        mu_log = np.log(mean) - 0.5 * sigma2
        return mu_log, np.sqrt(sigma2)

    @staticmethod
    def _ziln_params_from_overall(mean: float, sd: float, pi: float) -> Tuple[float, float]:
        """
        For ZI-Lognormal mixture:
          X = 0 w.p. pi;  X ~ Lognormal(mu_log, sigma_log^2) w.p. 1-pi
        Given overall mean and sd (linear space) and zero prob pi, solve
        the positive-part Lognormal parameters (mu_log, sigma_log).
        """
        if not (0 <= pi < 1):
            raise ValueError("pi must be in [0, 1).")
        m = float(mean)
        v = float(sd) ** 2
        if m <= 0:
            m_pos = 1e-8
            sigma2 = 1e-12
            mu_log = np.log(m_pos) - 0.5 * sigma2
            return mu_log, np.sqrt(sigma2)

        m_pos = m / max(1e-12, (1 - pi))
        v_pos = (v - (m**2) * (pi / max(1e-12, (1 - pi)))) / max(1e-12, (1 - pi))
        if v_pos <= 0:
            v_pos = 1e-12

        sigma2 = np.log(1.0 + v_pos / (m_pos**2))
        mu_log = np.log(m_pos) - 0.5 * sigma2
        return mu_log, np.sqrt(max(1e-12, sigma2))

    @staticmethod
    def _zip_params_from_mean_sd(mean: float, sd: float) -> Tuple[float, float]:
        """
        For ZIP:
          X = 0 w.p. pi;  X ~ Poisson(lambda) w.p. 1-pi
        Overall mean m = (1-pi) * λ
        Overall var  v = m + (pi * m^2) / (1 - pi)
        Solve pi from m and v, then λ.
        If v ≤ m (no overdispersion), return (pi=0, λ=m).
        """
        m = float(mean)
        v = float(sd) ** 2
        if m < 0:
            raise ValueError("Poisson family requires mean ≥ 0.")
        if v <= m or m == 0:
            return 0.0, m

        denom = (m**2 + v - m)
        if denom <= 0:
            return 0.0, m
        pi = (v - m) / denom
        pi = min(max(pi, 0.0), 0.95)
        lam = m / max(1e-12, (1 - pi))
        return pi, lam

    # ---------- generators with a unified signature ----------

    def gen_lognormal(
        self, n: int, mu1: float, sd1: float, mu2: float, sd2: float, *,
        pi1: Optional[float] = None, pi2: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Draw (x_treat, x_ctrl) from Lognormal with linear-space (mu, sd)."""
        m1, s1 = self._ln_params_from_mean_sd(mu1, sd1)
        m2, s2 = self._ln_params_from_mean_sd(mu2, sd2)
        x1 = self.rng.lognormal(mean=m1, sigma=s1, size=n)
        x2 = self.rng.lognormal(mean=m2, sigma=s2, size=n)
        return x1, x2

    def gen_zi_lognormal(
        self, n: int, mu1: float, sd1: float, mu2: float, sd2: float, *,
        pi1: float = 0.2, pi2: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Draw (x_treat, x_ctrl) from Zero-Inflated Lognormal with overall (mu, sd)."""
        m1, s1 = self._ziln_params_from_overall(mu1, sd1, pi1)
        m2, s2 = self._ziln_params_from_overall(mu2, sd2, pi2)

        z1 = self.rng.lognormal(mean=m1, sigma=s1, size=n)
        z2 = self.rng.lognormal(mean=m2, sigma=s2, size=n)

        mask1 = self.rng.random(n) < pi1
        mask2 = self.rng.random(n) < pi2

        x1 = z1.copy()
        x1[mask1] = 0.0

        x2 = z2.copy()
        x2[mask2] = 0.0
        return x1, x2

    def gen_zip(
        self, n: int, mu1: float, sd1: float, mu2: float, sd2: float, *,
        pi1: Optional[float] = None, pi2: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Draw (x_treat, x_ctrl) from Zero-Inflated Poisson with overall (mu, sd)."""
        if pi1 is None:
            pi1, lam1 = self._zip_params_from_mean_sd(mu1, sd1)
        else:
            lam1 = mu1 / max(1e-12, (1 - pi1))

        if pi2 is None:
            pi2, lam2 = self._zip_params_from_mean_sd(mu2, sd2)
        else:
            lam2 = mu2 / max(1e-12, (1 - pi2))

        z1 = self.rng.poisson(lam=lam1, size=n)
        z2 = self.rng.poisson(lam=lam2, size=n)

        mask1 = self.rng.random(n) < pi1
        mask2 = self.rng.random(n) < pi2

        x1 = z1.copy()
        x1[mask1] = 0

        x2 = z2.copy()
        x2[mask2] = 0
        return x1, x2

    # ---------- batch simulation (optional convenience) ----------

    def simulate_pairs(
        self,
        generator: Callable[..., Tuple[np.ndarray, np.ndarray]],
        sims: int,
        n: int,
        mu1: float, sd1: float, mu2: float, sd2: float,
        **gen_kwargs
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Create a list of (x_treat, x_ctrl) pairs. Keep them to reuse across analyses.
        """
        pairs = []
        for _ in range(sims):
            x_t, x_c = generator(n, mu1, sd1, mu2, sd2, **gen_kwargs)
            pairs.append((x_t, x_c))
        return pairs

    # ---------- ATE test from samples (no re-simulation) ----------

    @staticmethod
    def reject_rate_ate_from_samples(
        samples_or_xtreat: Union[Iterable[Tuple[ArrayLike, ArrayLike]], np.ndarray],
        xctrl: Optional[np.ndarray] = None,
        alpha: float = 0.05,
        return_details: bool = False
    ):
        """
        Compute rejection rate for H0: beta1 = 0 in y = b0 + b1*T (OLS),
        **without** simulating. FIRST sample is treatment (T=1), second control (T=0).

        Parameters
        ----------
        samples_or_xtreat :
            Either:
              (A) iterable of pairs [(x_treat, x_ctrl), ...] OR
              (B) 2D array of shape (sims, n_treat) containing all treatment draws.
        xctrl :
            If (B), a 2D array (sims, n_ctrl) with control draws. Else None.
        alpha :
            Two-sided significance level.
        return_details :
            If True, also returns dict with p-values and failure count.

        Returns
        -------
        rate : float
            Fraction of reps with p < alpha.
        details : dict (optional)
        """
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

    # ---------- Visualization (from existing samples) ----------

    @staticmethod
    def plot_histograms_from_samples(
        x_treat: ArrayLike, x_ctrl: ArrayLike, bins: int = 50,
        title: Optional[str] = None, log_scale: bool = False
    ):
        """Overlaid histograms (with KDE) using pre-generated samples."""
        sns.set(style="whitegrid")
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
    def plot_ecdfs_from_samples(
        x_treat: ArrayLike, x_ctrl: ArrayLike,
        title: Optional[str] = None, log_scale: bool = False
    ):
        """Empirical CDFs using pre-generated samples."""
        sns.set(style="whitegrid")
        plt.figure(figsize=(8, 5))
        if log_scale:
            # Avoid taking log of zeros; add small epsilon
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
        """KDE overlay using pre-generated samples."""
        sns.set(style="whitegrid")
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
        """
        Power as a function of the difference in means between groups (alt hypothesis),
        holding sample size n fixed.

        Parameters
        ----------
        generator : callable
            One of the lab's generators (e.g. self.gen_lognormal / self.gen_zi_lognormal / self.gen_zip).
        n : int
            Sample size per group.
        sims : int
            Number of simulated replications per effect value.
        mu1 : float
            Baseline mean for control.
        sd1, sd2 : float
            Overall SDs (linear space). For ZI families these are *overall* SDs.
        effect_grid : iterable[float]
            Grid of effect sizes to test. Meaning depends on `effect_mode`.
        alpha : float
            Size of the ATE test (two-sided).
        target : float
            Target power (default 0.80). Dashed line drawn at 1 - target for β.
        effect_mode : {"additive","ratio"}
            - "additive": sets mu2 = mu1 + delta
            - "ratio":    sets mu2 = mu1 * delta  (delta > 0)
        gen_kwargs : dict
            Extra kwargs passed to generator (e.g., {'pi1':0.2, 'pi2':0.2}).
        plot : bool
            If True, plot Type II error (1 - power) vs effect.
        ax : matplotlib Axes
            Optional axes to draw on.
        label : str
            Optional label for legend.

        Returns
        -------
        dict with:
            'effect' (np.ndarray), 'power' (np.ndarray),
            'type2' (np.ndarray), 'alpha', 'target'
        """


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

        if effect_mode == 'additive':
            pass
        elif effect_mode=='ratio':
            effects = effects - 1
        if plot:
            if ax is None:
                _, ax = plt.subplots(figsize=(12, 6))
            ax.plot(effects, powers, marker="o", linewidth=1.5,
                    label=label or f"{generator.__name__} (n={n})")
            ax.axhline(target, linestyle="--", linewidth=1.25, label=f"Beta={target:.2f}")
            ax.set_xlabel("Effect size (difference in means)" if effect_mode=="additive"
                          else "Effect ratio (lift)")
            ax.set_ylabel("Power")
            ax.set_title(f"Power vs effect (alpha={alpha:.2f}, n={n})")
            #ax.set_ylim(0, 1)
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
        """
        Smallest sample size per group that achieves target power for a fixed alternative.

        Parameters
        ----------
        generator : callable
            One of the lab's generators.
        sims : int
            Replications per n.
        mu1, sd1, mu2, sd2 : float
            Parameters defining the alternative (μ2 ≠ μ1) and dispersions.
        n_grid : iterable[int] or tuple
            If iterable: e.g., range(10, 201, 10). If tuple(len 2 or 3): (start, stop[, step]).
        alpha : float
            Size of the test (two-sided).
        target : float
            Target power (default 0.80).
        gen_kwargs : dict
            Extra kwargs for generator (e.g., {'pi1':0.2, 'pi2':0.2}).
        plot : bool
            If True, plot power vs n and mark n*.
        ax : matplotlib Axes
            Optional axes to draw on.
        label : str
            Optional label for legend.

        Returns
        -------
        dict with:
          'n' (np.ndarray), 'power' (np.ndarray),
          'alpha', 'target', 'n_star' (int or None)
        """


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
            #ax.set_ylim(0, 1)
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

