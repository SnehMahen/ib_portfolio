# inspect_smile_and_ranking.py
#
# Debug utility:
# - shows exactly which option quotes were used to build the smile
# - plots the current vol smile
# - prints a breakdown of the ranking inputs for each returned iron condor
#
# Requires: 
#   data_ibkr.py
#   condor_optimizer.py

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from math import sqrt
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt

from data_ibkr import IBKRDataProvider, OptionPoint
from condor_optimizer import SmileBuilder, SPYCondorOptimizer, years_to_expiry


def rel_spread(pt: OptionPoint) -> float:
    q = pt.quote
    if q.mid is None or not np.isfinite(q.mid) or q.mid <= 0:
        return float("inf")
    if q.ask is None or q.bid is None:
        return float("inf")
    if q.ask <= 0 or q.bid <= 0:
        return float("inf")
    return float((q.ask - q.bid) / max(q.mid, 1e-9))


def summarize_option_points(option_points: List[OptionPoint], spot: float) -> None:
    n_total = len(option_points)
    n_iv = sum(1 for p in option_points if (p.quote.iv is not None and np.isfinite(p.quote.iv)))
    n_mid = sum(1 for p in option_points if (p.quote.mid is not None and np.isfinite(p.quote.mid) and p.quote.mid > 0))
    n_otm_iv = sum(
        1
        for p in option_points
        if (p.quote.iv is not None and np.isfinite(p.quote.iv))
        and (
            (p.right == "P" and p.strike < spot) or
            (p.right == "C" and p.strike > spot)
        )
    )
    print("\n--- OptionPoints summary ---")
    print(f"Total points: {n_total}")
    print(f"Points with mid>0: {n_mid}")
    print(f"Points with iv: {n_iv}")
    print(f"OTM points with iv: {n_otm_iv}")

    # show a few “worst spread” quotes
    worst = sorted(option_points, key=rel_spread, reverse=True)[:10]
    print("\nWorst 10 relative spreads (for visibility):")
    for p in worst:
        q = p.quote
        print(
            f"  {p.right} K={p.strike:.2f} mid={q.mid:.4f} bid={q.bid:.4f} ask={q.ask:.4f} "
            f"rel_spread={rel_spread(p):.3f} iv={q.iv}"
        )

    # show a few near spot with IV
    near = sorted(option_points, key=lambda p: abs(p.strike - spot))
    near_iv = [p for p in near if (p.quote.iv is not None and np.isfinite(p.quote.iv))][:10]
    print("\nClosest 10 strikes with IV present:")
    for p in near_iv:
        q = p.quote
        print(
            f"  {p.right} K={p.strike:.2f} mid={q.mid:.4f} rel_spread={rel_spread(p):.3f} iv={q.iv:.4f} delta={q.delta}"
        )


def build_and_plot_smile(
    expiry: str,
    spot: float,
    t_years: float,
    r: float,
    q: float,
    option_points: List[OptionPoint],
    smile_builder: SmileBuilder,
) -> None:
    smile = smile_builder.build_smile(
        expiry=expiry,
        spot=spot,
        t_years=t_years,
        r=r,
        q=q,
        option_points=option_points,
    )

    # Detect whether we fell back (few points, flat ivs)
    unique_ivs = len(set(np.round(smile.ivs, 6).tolist()))
    print("\n--- Smile summary ---")
    print(f"Expiry: {expiry}")
    print(f"Smile points used: {len(smile.strikes)}")
    print(f"IV min/max: {float(np.min(smile.ivs)):.4f} / {float(np.max(smile.ivs)):.4f}")
    print(f"Unique IV values (rounded 1e-6): {unique_ivs}")
    if len(smile.strikes) <= 3 and unique_ivs <= 2:
        print("WARNING: This looks like a fallback/flat smile. Your PoP/EV will not be meaningful.")

    # Print the actual smile points
    print("\nSmile points (strike, iv):")
    for k, iv in zip(smile.strikes, smile.ivs):
        print(f"  K={float(k):.2f}, iv={float(iv):.4f}")

    # Plot
    plt.figure()
    plt.scatter(smile.strikes, smile.ivs)
    plt.axvline(spot, linestyle="--")
    plt.title(f"SPY IV Smile (expiry {expiry})")
    plt.xlabel("Strike")
    plt.ylabel("Implied Vol")
    plt.show()

    # Optional: plot CDF and an implied density proxy
    xs = np.linspace(max(1.0, spot * 0.75), spot * 1.25, 250)
    cdf = np.array([smile.cdf(x) for x in xs])
    dens = np.maximum(np.diff(cdf), 0.0)  # discrete density proxy

    plt.figure()
    plt.plot(xs, cdf)
    plt.axvline(spot, linestyle="--")
    plt.title("Implied CDF F(x)=P(ST<=x) from smile")
    plt.xlabel("Underlying price at expiry")
    plt.ylabel("CDF")
    plt.show()

    plt.figure()
    plt.plot(xs[:-1], dens)
    plt.axvline(spot, linestyle="--")
    plt.title("Implied density proxy (diff of CDF)")
    plt.xlabel("Underlying price at expiry")
    plt.ylabel("Density proxy")
    plt.show()


def explain_rank_inputs(
    expiry: str,
    spot: float,
    t_years: float,
    option_points: List[OptionPoint],
    optimizer: SPYCondorOptimizer,
) -> None:
    print("\n--- Ranking debug ---")
    # Recompute the same smile the optimizer will use (so you see its settings)
    smile = optimizer.smile_builder.build_smile(
        expiry=expiry,
        spot=spot,
        t_years=t_years,
        r=optimizer.r,
        q=optimizer.q,
        option_points=option_points,
    )

    atm_iv = smile.iv_at(spot)
    stdev = spot * atm_iv * sqrt(max(t_years, 1e-6))
    grid_low = max(1.0, spot - 5.0 * stdev)
    grid_high = spot + 5.0 * stdev

    print(f"ATM iv used: {atm_iv:.4f}")
    print(f"Grid low/high used for EV integration: {grid_low:.2f} / {grid_high:.2f}")
    print(f"Width: {optimizer.width}")
    print(f"Delta band: [{optimizer.short_delta_min}, {optimizer.short_delta_max}]")
    print(f"min_credit: {optimizer.min_credit}")
    print(f"min_pop: {optimizer.min_pop}")
    print(f"max_rel_spread (used by optimizer SmileBuilder): {optimizer.smile_builder.max_rel_spread}")

    ranked = optimizer.scan_best_condors(
        expiry=expiry,
        spot=spot,
        t_years=t_years,
        option_points=option_points,
        ex_div_date=None,
        ex_div_amount=None,
    )

    if not ranked:
        print("\nNo candidates returned.")
        print("Most common causes:")
        print("  - Not enough IV points to form a real smile (fallback/flat smile)")
        print("  - Delta is missing for most points (IBKR modelGreeks not present)")
        print("  - min_credit/min_pop too strict for current chain")
        print("  - Not enough strikes requested around spot")
        return

    print(f"\nCandidates returned: {len(ranked)}")
    for i, rc in enumerate(ranked, 1):
        c = rc.condor
        m = rc.metrics
        # This score is basically ev_per_risk * liquidity * assignment penalty
        print(
            f"\n#{i:02d}\n"
            f"  Strikes: Put {c.put_long:.0f}/{c.put_short:.0f}  Call {c.call_short:.0f}/{c.call_long:.0f}\n"
            f"  Credit: {c.credit:.4f}  MaxLoss: {c.max_loss:.4f}\n"
            f"  BE: [{c.be_low:.2f}, {c.be_high:.2f}]\n"
            f"  PoP: {m.pop:.4f}  EV: {m.ev:.4f}  EV/Risk: {m.ev_per_risk:.6f}\n"
            f"  Liquidity: {m.liquidity_score:.4f}\n"
            f"  Assignment risk: {m.assignment_risk}\n"
            f"  Final Score: {rc.score:.6f}"
        )


def main():
    print("Connecting to IBKR...")
    dp = IBKRDataProvider.connect(host="127.0.0.1", port=7496, client_id=9)
    print("Connected")

    try:
        spy = dp.qualify_spy()
        spot = dp.get_spot(spy)

        expirations, chain_strikes, trading_class = dp.get_chain_params(spy)

        optimizer = SPYCondorOptimizer(
            r=0.045,
            q=0.0,
            dte_min=25,
            dte_max=40,
            width=5.0,
            short_delta_min=0.10,
            short_delta_max=0.35,
            min_credit=0.15,
            min_pop=0.50,
            max_rel_spread=0.80,
            top_n=10,
            fallback_iv=0.22,
        )

        expiry = optimizer.pick_expiry_yyyymmdd(expirations)
        t_years = years_to_expiry(expiry)

        # Request <= 100 contracts: 50 strikes * (C,P) = 100
        window = 80.0
        candidates = [k for k in chain_strikes if (spot - window) <= k <= (spot + window)]
        candidates.sort(key=lambda k: abs(k - spot))
        strikes = sorted(candidates[:50])

        print(f"SPY spot: {spot:.2f}")
        print(f"Using expiry: {expiry}  (T={t_years:.4f}y)")
        print(f"Requesting strikes: {len(strikes)} => option contracts: {len(strikes) * 2}")
        print(f"tradingClass: {trading_class}")

        option_points = dp.fetch_option_points_for_expiry(
            symbol="SPY",
            expiry=expiry,
            strikes=strikes,
            rights=("C", "P"),
            exchange="SMART",
            trading_class=trading_class,
            batch_size=40,
        )

        summarize_option_points(option_points, spot)

        # Plot smile using a builder with explicit settings so you can see what gets filtered
        smile_builder = SmileBuilder(
            min_mid=0.01,
            max_rel_spread=1.50,
            min_iv=0.01,
            max_iv=3.00,
            min_points=4,
            fallback_iv=0.20,
        )

        build_and_plot_smile(
            expiry=expiry,
            spot=spot,
            t_years=t_years,
            r=optimizer.r,
            q=optimizer.q,
            option_points=option_points,
            smile_builder=smile_builder,
        )

        explain_rank_inputs(
            expiry=expiry,
            spot=spot,
            t_years=t_years,
            option_points=option_points,
            optimizer=optimizer,
        )

    finally:
        dp.disconnect()
        print("\nDisconnected.")


if __name__ == "__main__":
    main()
