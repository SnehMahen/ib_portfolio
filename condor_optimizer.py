from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import log, sqrt
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm

from data_ibkr import OptionPoint, MarketQuote


# ----------------------------
# Models
# ----------------------------

@dataclass(frozen=True)
class Smile:
    expiry: str
    spot: float
    t_years: float
    r: float
    q: float
    strikes: np.ndarray
    ivs: np.ndarray

    def iv_at(self, k: float) -> float:
        if k <= float(self.strikes[0]):
            return float(self.ivs[0])
        if k >= float(self.strikes[-1]):
            return float(self.ivs[-1])
        return float(np.interp(k, self.strikes, self.ivs))

    def cdf(self, x: float) -> float:
        if x <= 0:
            return 0.0

        sigma = self.iv_at(x)
        if sigma <= 0 or self.t_years <= 0:
            return 1.0 if x >= self.spot else 0.0

        t = self.t_years
        mu = (self.r - self.q - 0.5 * sigma * sigma) * t
        denom = sigma * sqrt(t)
        d2 = (log(self.spot / x) + mu) / denom
        return float(1.0 - norm.cdf(d2))


@dataclass(frozen=True)
class IronCondor:
    expiry: str
    put_long: float
    put_short: float
    call_short: float
    call_long: float
    width: float
    credit: float
    max_loss: float
    be_low: float
    be_high: float


@dataclass(frozen=True)
class CondorMetrics:
    pop: float
    ev: float
    ev_per_risk: float
    p_outside_shorts: float
    liquidity_score: float
    assignment_risk: str


@dataclass(frozen=True)
class RankedCondor:
    condor: IronCondor
    metrics: CondorMetrics
    score: float


# ----------------------------
# Time utility
# ----------------------------

def years_to_expiry(expiry_yyyymmdd: str, now: Optional[datetime] = None) -> float:
    if now is None:
        now = datetime.now(timezone.utc)
    exp_dt = datetime.strptime(expiry_yyyymmdd, "%Y%m%d").replace(tzinfo=timezone.utc)
    seconds = (exp_dt - now).total_seconds()
    return max(0.0, seconds / (365.0 * 24.0 * 3600.0))


# ----------------------------

# ----------------------------

class SmileBuilder:
    def __init__(
        self,
        min_mid: float = 0.01,
        max_rel_spread: float = 1.50,
        min_iv: float = 0.01,
        max_iv: float = 3.00,
        min_points: int = 4,
        fallback_iv: float = 0.20,
    ):
        self.min_mid = min_mid
        self.max_rel_spread = max_rel_spread
        self.min_iv = min_iv
        self.max_iv = max_iv
        self.min_points = min_points
        self.fallback_iv = fallback_iv

    def _is_good_quote(self, q: MarketQuote) -> bool:
        if q.mid is None or not np.isfinite(q.mid) or q.mid < self.min_mid:
            return False
        if q.bid < 0 or q.ask < 0:
            return False
        if q.ask > 0 and q.bid > 0 and q.ask >= q.bid:
            rel = (q.ask - q.bid) / max(q.mid, 1e-9)
            if rel > self.max_rel_spread:
                return False
        if q.iv is None:
            return True
        if not np.isfinite(q.iv):
            return False
        if q.iv < self.min_iv or q.iv > self.max_iv:
            return False
        return True

    def build_smile(
        self,
        expiry: str,
        spot: float,
        t_years: float,
        r: float,
        q: float,
        option_points: List[OptionPoint],
    ) -> Smile:
        otm: Dict[float, float] = {}

        for pt in option_points:
            if not self._is_good_quote(pt.quote):
                continue
            if pt.quote.iv is None:
                continue

            k = float(pt.strike)
            iv = float(pt.quote.iv)

            if pt.right == "P" and k < spot:
                otm[k] = iv
            elif pt.right == "C" and k > spot:
                otm[k] = iv

        if len(otm) < self.min_points:
            strikes = np.array([0.85 * spot, spot, 1.15 * spot], dtype=float)
            ivs = np.array([self.fallback_iv, self.fallback_iv, self.fallback_iv], dtype=float)
            return Smile(expiry, float(spot), float(t_years), float(r), float(q), strikes, ivs)

        strikes = np.array(sorted(otm.keys()), dtype=float)
        ivs = np.array([otm[k] for k in strikes], dtype=float)
        return Smile(expiry, float(spot), float(t_years), float(r), float(q), strikes, ivs)


# ----------------------------
# Condor math
# ----------------------------

def condor_payoff_at_expiry(st: float, pl: float, ps: float, cs: float, cl: float, credit: float) -> float:
    put_spread = -max(ps - st, 0.0) + max(pl - st, 0.0)
    call_spread = -max(st - cs, 0.0) + max(st - cl, 0.0)
    return float(credit + put_spread + call_spread)


def compute_ev_from_cdf(smile: Smile, condor: IronCondor, grid_low: float, grid_high: float, n_grid: int = 300) -> float:
    xs = np.linspace(grid_low, grid_high, n_grid)
    cdfs = np.array([smile.cdf(x) for x in xs], dtype=float)
    pmass = np.diff(cdfs)
    pmass = np.maximum(pmass, 0.0)
    total = pmass.sum()
    if total <= 0:
        return 0.0

    mids = 0.5 * (xs[:-1] + xs[1:])
    payoffs = np.array(
        [condor_payoff_at_expiry(m, condor.put_long, condor.put_short, condor.call_short, condor.call_long, condor.credit) for m in mids],
        dtype=float,
    )
    pmass = pmass / total
    return float(np.sum(pmass * payoffs))


# ----------------------------
# Optimizer
# ----------------------------

class SPYCondorOptimizer:
    def __init__(
        self,
        r: float = 0.045,
        q: float = 0.0,
        dte_min: int = 25,
        dte_max: int = 40,
        width: float = 2.0,
        short_delta_min: float = 0.05,
        short_delta_max: float = 0.30,
        min_credit: float = 0.30,
        min_pop: float = 0.55,
        max_rel_spread: float = 0.80,
        n_ev_grid: int = 300,
        top_n: int = 10,
        fallback_iv: float = 0.20,
    ):
        self.r = float(r)
        self.q = float(q)
        self.dte_min = int(dte_min)
        self.dte_max = int(dte_max)
        self.width = float(width)
        self.short_delta_min = float(short_delta_min)
        self.short_delta_max = float(short_delta_max)
        self.min_credit = float(min_credit)
        self.min_pop = float(min_pop)
        self.max_rel_spread = float(max_rel_spread)
        self.n_ev_grid = int(n_ev_grid)
        self.top_n = int(top_n)

        self.smile_builder = SmileBuilder(max_rel_spread=self.max_rel_spread, fallback_iv=fallback_iv)

    def pick_expiry_yyyymmdd(self, expirations: List[str], now_utc: Optional[datetime] = None) -> str:
        if now_utc is None:
            now_utc = datetime.now(timezone.utc)

        best = None
        best_dte = None
        for e in expirations:
            t = years_to_expiry(e, now_utc)
            dte = int(round(t * 365.0))
            if self.dte_min <= dte <= self.dte_max:
                if best is None or dte < best_dte:
                    best = e
                    best_dte = dte

        if best is None:
            future = [e for e in expirations if years_to_expiry(e, now_utc) > 0]
            if not future:
                raise RuntimeError("No future expirations found.")
            best = future[0]
        return best

    def _quote_liquidity_score(self, q: MarketQuote) -> float:
        if q.mid <= 0 or q.bid <= 0 or q.ask <= 0:
            return 0.0
        rel = (q.ask - q.bid) / max(q.mid, 1e-9)
        return float(max(0.0, 1.0 - rel))

    def _select_shorts(self, option_points: List[OptionPoint], spot: float) -> Tuple[List[OptionPoint], List[OptionPoint]]:
        have_any_delta = any((pt.quote.delta is not None and np.isfinite(pt.quote.delta)) for pt in option_points)

        if not have_any_delta:
            put_lo, put_hi = 0.90 * spot, 0.96 * spot
            call_lo, call_hi = 1.04 * spot, 1.10 * spot

            puts = [pt for pt in option_points if pt.right == "P" and put_lo <= pt.strike <= put_hi]
            calls = [pt for pt in option_points if pt.right == "C" and call_lo <= pt.strike <= call_hi]

            puts.sort(key=lambda x: x.strike, reverse=True)
            calls.sort(key=lambda x: x.strike)
            return puts, calls

        puts: List[OptionPoint] = []
        calls: List[OptionPoint] = []

        for pt in option_points:
            d = pt.quote.delta
            if d is None or not np.isfinite(d):
                continue

            if pt.right == "P":
                if (-self.short_delta_max) <= d <= (-self.short_delta_min) and pt.strike < spot:
                    puts.append(pt)
            else:
                if self.short_delta_min <= d <= self.short_delta_max and pt.strike > spot:
                    calls.append(pt)

        puts.sort(key=lambda x: x.strike, reverse=True)
        calls.sort(key=lambda x: x.strike)
        return puts, calls

    def _build_leg_map(self, option_points: List[OptionPoint]) -> Dict[Tuple[str, float], OptionPoint]:
        return {(pt.right, float(pt.strike)): pt for pt in option_points}

    def scan_best_condors(
        self,
        expiry: str,
        spot: float,
        t_years: float,
        option_points: List[OptionPoint],
        ex_div_date=None,
        ex_div_amount=None,
    ) -> List[RankedCondor]:
        smile = self.smile_builder.build_smile(expiry, spot, t_years, self.r, self.q, option_points)
        short_puts, short_calls = self._select_shorts(option_points, spot)
        leg_map = self._build_leg_map(option_points)

        ranked: List[RankedCondor] = []

        atm_iv = smile.iv_at(spot)
        stdev = spot * atm_iv * sqrt(max(t_years, 1e-6))
        grid_low = max(1.0, spot - 5.0 * stdev)
        grid_high = spot + 5.0 * stdev

        for sp in short_puts:
            k_ps = float(sp.strike)
            k_pl = k_ps - self.width
            lp = leg_map.get(("P", k_pl))
            if lp is None:
                continue

            for sc in short_calls:
                k_cs = float(sc.strike)
                k_cl = k_cs + self.width
                lc = leg_map.get(("C", k_cl))
                if lc is None:
                    continue

                if any(not np.isfinite(x.quote.mid) or x.quote.mid <= 0 for x in (sp, lp, sc, lc)):
                    continue

                credit = (sp.quote.mid + sc.quote.mid) - (lp.quote.mid + lc.quote.mid)
                min_credit_ratio = 0.20  # 20% of width
                if credit < min_credit_ratio * self.width:
                    continue


                max_loss = self.width - credit
                if max_loss <= 0:
                    continue

                be_low = k_ps - credit
                be_high = k_cs + credit

                condor = IronCondor(expiry, k_pl, k_ps, k_cs, k_cl, self.width, float(credit), float(max_loss), float(be_low), float(be_high))

                pop = smile.cdf(be_high) - smile.cdf(be_low)
                if pop < self.min_pop:
                    continue

                p_outside = smile.cdf(k_ps) + (1.0 - smile.cdf(k_cs))

                ev = compute_ev_from_cdf(smile, condor, grid_low, grid_high, n_grid=self.n_ev_grid)
                ev_per_risk = ev / max_loss

                liq = float(np.mean([
                    self._quote_liquidity_score(sp.quote),
                    self._quote_liquidity_score(lp.quote),
                    self._quote_liquidity_score(sc.quote),
                    self._quote_liquidity_score(lc.quote),
                ]))

                score = ev_per_risk * liq

                ranked.append(
                    RankedCondor(
                        condor=condor,
                        metrics=CondorMetrics(
                            pop=float(pop),
                            ev=float(ev),
                            ev_per_risk=float(ev_per_risk),
                            p_outside_shorts=float(p_outside),
                            liquidity_score=float(liq),
                            assignment_risk="low",
                        ),
                        score=float(score),
                    )
                )

        ranked.sort(key=lambda x: x.score, reverse=True)
        return ranked[: self.top_n]
