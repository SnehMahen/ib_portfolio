from data_ibkr import IBKRDataProvider
from condor_optimizer import SPYCondorOptimizer, years_to_expiry

def main():
    print("Connecting to IBKR...")
    dp = IBKRDataProvider.connect(port=7496, client_id=9)
    print("Connected")

    try:
        spy = dp.qualify_spy()
        spot = dp.get_spot(spy)

        expirations, all_strikes, trading_class = dp.get_chain_params(spy)

        opt = SPYCondorOptimizer(
            r=0.045,
            q=0.0,
            dte_min=20,
            dte_max=40,
            width=5.0,
            short_delta_min=0.05,
            short_delta_max=0.30,
            min_credit=0.30,
            min_pop=0.55,
            max_rel_spread=0.80,
            top_n=10,
            fallback_iv=0.22,
        )

        expiry = opt.pick_expiry_yyyymmdd(expirations)
        print(expiry)
        t_years = years_to_expiry(expiry)

        window = 80.0
        candidates = [k for k in all_strikes if (spot - window) <= k <= (spot + window)]
        if not candidates:
            raise RuntimeError("No strikes in window. Increase window.")

        candidates.sort(key=lambda k: abs(k - spot))
        strikes = sorted(candidates[:50])  # 50 strikes * 2 rights = 100 option contracts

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

        ranked = opt.scan_best_condors(
            expiry=expiry,
            spot=spot,
            t_years=t_years,
            option_points=option_points,
        )

        print(f"\nCandidates returned: {len(ranked)}\n")
        for i, rc in enumerate(ranked, 1):
            c = rc.condor
            m = rc.metrics
            print(
                f"{i:02d}  Score={rc.score:.6f}  "
                f"Put {c.put_long:.0f}/{c.put_short:.0f}  "
                f"Call {c.call_short:.0f}/{c.call_long:.0f}  "
                f"Credit={c.credit:.2f}  MaxLoss={c.max_loss:.2f}  "
                f"BE=[{c.be_low:.2f}, {c.be_high:.2f}]  "
                f"PoP={m.pop:.3f}  EV={m.ev:.3f}  EV/Risk={m.ev_per_risk:.4f}  "
                f"Liq={m.liquidity_score:.3f}"
            )

    finally:
        dp.disconnect()
        print("\nDisconnected.")

if __name__ == "__main__":
    main()
