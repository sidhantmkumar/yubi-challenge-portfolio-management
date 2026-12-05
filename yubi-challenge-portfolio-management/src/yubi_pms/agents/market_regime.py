"""Market Regime & Macro Agent: online EWMA covariance with shrinkage and regime inference."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from yubi_pms.models import AssetSpec, MarketRegime, MarketSnapshot, RegimeEstimate


class MarketRegimeAgent:
    """Infers market regimes and produces shrunk EWMA return & covariance estimates."""

    def __init__(
        self,
        universe: List[AssetSpec],
        ewma_decay: float = 0.94,
        shrinkage: float = 0.22,
    ) -> None:
        self.universe = universe
        self.asset_ids: Tuple[str, ...] = tuple(a.asset_id for a in universe)
        self.n = len(universe)
        self.ewma_decay = ewma_decay
        self.shrinkage = shrinkage

        # Structural priors (annualized)
        self.prior_mu = np.array([a.base_yield_annual for a in universe], dtype=float)
        base_vols = np.array([a.base_vol_annual for a in universe], dtype=float)
        betas = np.array([a.equity_beta for a in universe], dtype=float)
        rate_sens = np.array([a.rate_sensitivity for a in universe], dtype=float)

        # Build positive-definite structural prior covariance matrix
        eq_var = 0.16 ** 2
        rate_var = 0.008 ** 2
        cov_prior = np.outer(betas, betas) * eq_var + np.outer(rate_sens, rate_sens) * rate_var
        np.fill_diagonal(cov_prior, np.maximum(np.diag(cov_prior), base_vols ** 2))

        self._cov_daily = cov_prior / 252.0
        self._mean_daily = self.prior_mu / 252.0
        self._ewma_vol_fast = float(np.mean(base_vols))
        self._rate_ema = 0.065
        self._spread_ema = 110.0
        self._history_returns: List[np.ndarray] = []

    def observe(self, snapshot: MarketSnapshot) -> RegimeEstimate:
        """Update EWMA moments from daily snapshot and infer current macro regime."""
        r = np.array([snapshot.returns[aid] for aid in self.asset_ids], dtype=float)
        self._history_returns.append(r)

        lam = self.ewma_decay
        self._mean_daily = lam * self._mean_daily + (1.0 - lam) * r
        diff = r - self._mean_daily
        self._cov_daily = lam * self._cov_daily + (1.0 - lam) * np.outer(diff, diff)

        # Symmetrize and apply diagonal shrinkage to guarantee positive definiteness
        cov_sym = 0.5 * (self._cov_daily + self._cov_daily.T)
        diag_cov = np.diag(np.diag(cov_sym))
        cov_shrunk_daily = (1.0 - self.shrinkage) * cov_sym + self.shrinkage * diag_cov
        cov_annual = cov_shrunk_daily * 252.0
        # Floor tiny variances for numerical stability
        min_var = 1e-6
        diag_idx = np.diag_indices(self.n)
        cov_annual[diag_idx] = np.maximum(cov_annual[diag_idx], min_var)

        realized_vol_annual = np.sqrt(np.diag(cov_annual))

        # Infer regime purely from observable market indicators (no ground-truth leakage)
        eq_idx = [i for i, a in enumerate(self.universe) if a.equity_beta >= 0.8]
        eq_vol = float(np.mean(realized_vol_annual[eq_idx])) if eq_idx else float(np.mean(realized_vol_annual))
        self._ewma_vol_fast = 0.85 * self._ewma_vol_fast + 0.15 * eq_vol
        rate_delta = snapshot.policy_rate - self._rate_ema
        self._rate_ema = 0.92 * self._rate_ema + 0.08 * snapshot.policy_rate
        spread_delta = snapshot.credit_spread_bps - self._spread_ema
        self._spread_ema = 0.90 * self._spread_ema + 0.10 * snapshot.credit_spread_bps

        trailing_eq_ret = 0.0
        if len(self._history_returns) >= 10 and eq_idx:
            recent = np.array(self._history_returns[-10:])[:, eq_idx]
            trailing_eq_ret = float(np.mean(np.sum(recent, axis=0)))

        stress_score = float(
            np.clip(
                0.45 * max(0.0, (eq_vol - 0.16) / 0.20)
                + 0.30 * max(0.0, (snapshot.credit_spread_bps - 140.0) / 180.0)
                + 0.25 * max(0.0, (snapshot.liquidity_multiplier - 1.2) / 2.5),
                0.0,
                1.0,
            )
        )

        if snapshot.liquidity_multiplier >= 2.6 or (stress_score > 0.65 and spread_delta > 12.0):
            detected = MarketRegime.LIQUIDITY_CRUNCH
        elif stress_score > 0.48 or trailing_eq_ret < -0.055:
            detected = MarketRegime.RISK_OFF_CRISIS
        elif rate_delta > 0.0025 or snapshot.policy_rate > 0.085:
            detected = MarketRegime.INFLATION_RATE_HIKE
        elif trailing_eq_ret > 0.03 and eq_vol < 0.17:
            detected = MarketRegime.BULL_EXPANSION
        else:
            detected = MarketRegime.NORMAL

        # Blend Bayesian prior return with shrunk empirical EWMA drift & regime tilt
        emp_mu = self._mean_daily * 252.0
        blend_mu = 0.72 * self.prior_mu + 0.28 * np.clip(emp_mu, -0.15, 0.30)

        if detected in (MarketRegime.RISK_OFF_CRISIS, MarketRegime.LIQUIDITY_CRUNCH):
            # Penalize high-beta & illiquid credit expectations during crisis
            for i, a in enumerate(self.universe):
                blend_mu[i] -= 0.08 * max(0.0, a.equity_beta) + 0.04 * (a.liquidity_tier.value - 1)
        elif detected == MarketRegime.INFLATION_RATE_HIKE:
            for i, a in enumerate(self.universe):
                blend_mu[i] -= 0.007 * a.duration_years

        return RegimeEstimate(
            day=snapshot.day,
            detected_regime=detected,
            asset_ids=self.asset_ids,
            expected_returns_annual=blend_mu,
            cov_matrix_annual=cov_annual,
            realized_vol_annual=realized_vol_annual,
            stress_score=stress_score,
        )
