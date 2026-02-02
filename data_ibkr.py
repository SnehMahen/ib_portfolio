from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import numpy as np
from ib_insync import IB, Stock, Option


# gpt ahh util funcs 

def _safe_float(x) -> Optional[float]:
    try:
        if x is None:
            return None
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    except Exception:
        return None


def _mid(bid: float, ask: float, last: float) -> float:
    if bid is not None and ask is not None and bid > 0 and ask > 0 and ask >= bid:
        return 0.5 * (bid + ask)
    if last is not None and last > 0:
        return float(last)
    return float("nan")



# data class

@dataclass(frozen=True)
class MarketQuote:
    bid: float
    ask: float
    last: float
    mid: float
    iv: Optional[float]
    delta: Optional[float]
    oi: Optional[int]
    volume: Optional[int]


@dataclass(frozen=True)
class OptionPoint:
    strike: float
    right: str  # "C" or "P"
    quote: MarketQuote


# main data provider class


class IBKRDataProvider:
    def __init__(self, ib: IB):
        self.ib = ib

    @staticmethod
    def connect(host: str = "127.0.0.1", port: int = 7496, client_id: int = 9) -> "IBKRDataProvider":
        ib = IB()
        ib.connect(host, port, clientId=client_id)
        return IBKRDataProvider(ib)

    def disconnect(self) -> None:
        self.ib.disconnect()

    def qualify_spy(self) -> Stock:
        spy = Stock("SPY", "SMART", "USD")
        spy.primaryExchange = "ARCA"
        self.ib.qualifyContracts(spy)
        return spy

    def get_spot(self, spy: Stock) -> float:
        """
        market data types : live(1), frozen(2), delayed(3), delayed-frozen(4)
        Returns first usable marketPrice, else bid/ask/last mid.
        """
        def _try(md_type: int) -> Optional[float]:
            self.ib.reqMarketDataType(md_type)
            t = self.ib.reqMktData(spy, "", False, False)
            self.ib.sleep(1.2)

            px = _safe_float(t.marketPrice())
            if px is not None and px > 0:
                return float(px)

            bid = _safe_float(t.bid)
            ask = _safe_float(t.ask)
            last = _safe_float(t.last)
            px2 = _mid(bid or 0.0, ask or 0.0, last or 0.0)
            if px2 is not None and np.isfinite(px2) and px2 > 0:
                return float(px2)
            return None

        for md in (1, 2, 3, 4):

            px = _try(md)
            if px is not None:
                return float(px)
            print(md, "fail")

        raise RuntimeError("Could not fetch SPY spot price. Try during RTH or verify subscriptions.")

    def get_chain_params(self, spy: Stock) -> Tuple[List[str], List[float], Optional[str]]:
        """
        Returns expirations, strikes, tradingClass for the  SPY chain params object.
        """
        params = self.ib.reqSecDefOptParams(spy.symbol, "", spy.secType, spy.conId)
        if not params:
            raise RuntimeError("reqSecDefOptParams returned no params.")

        best = max(params, key=lambda p: len(p.strikes))
        expirations = sorted(list(best.expirations))
        strikes = sorted([float(k) for k in best.strikes])
        trading_class = getattr(best, "tradingClass", None)
        return expirations, strikes, trading_class

    def fetch_option_points_for_expiry(
        self,
        symbol: str,
        expiry: str,
        strikes: List[float],
        rights: Tuple[str, str] = ("C", "P"),
        exchange: str = "SMART",
        trading_class: Optional[str] = None,
        batch_size: int = 40,
    ) -> List[OptionPoint]:
        """
        get option quotes in batches
        """
        contracts: List[Option] = []
        for k in strikes:
            for right in rights:
                contracts.append(
                    Option(
                        symbol,
                        expiry,
                        float(k),
                        right,
                        exchange=exchange,
                        currency="USD",
                        multiplier="100",
                        tradingClass=trading_class,
                    )
                )

        points: List[OptionPoint] = []

        def _pull(valid_contracts: List[Option]) -> List[OptionPoint]:
            out: List[OptionPoint] = []
            tickers = self.ib.reqTickers(*valid_contracts)
            self.ib.sleep(1.0)

            for t in tickers:
                bid = _safe_float(t.bid) or 0.0
                ask = _safe_float(t.ask) or 0.0
                last = _safe_float(t.last) or 0.0
                mid = _mid(bid, ask, last)

                iv = None
                delta = None
                if t.modelGreeks is not None:
                    iv = _safe_float(t.modelGreeks.impliedVol)
                    delta = _safe_float(t.modelGreeks.delta)

                oi = _safe_float(getattr(t, "putOpenInterest", None)) or _safe_float(getattr(t, "callOpenInterest", None))
                vol = _safe_float(getattr(t, "volume", None))

                q = MarketQuote(
                    bid=float(bid),
                    ask=float(ask),
                    last=float(last),
                    mid=float(mid),
                    iv=iv,
                    delta=delta,
                    oi=int(oi) if oi is not None else None,
                    volume=int(vol) if vol is not None else None,
                )
                c = t.contract
                out.append(OptionPoint(strike=float(c.strike), right=str(c.right), quote=q))
            return out

        for i in range(0, len(contracts), batch_size):
            batch = contracts[i:i + batch_size]

            try:
                self.ib.qualifyContracts(*batch)
            except Exception:
                pass

            valid = [c for c in batch if getattr(c, "conId", 0)]
            if not valid:
                continue

            got_any = False
            for md in (1, 2, 3, 4):
                self.ib.reqMarketDataType(md)
                pulled = _pull(valid)
                points.extend(pulled)
                if any((p.quote.mid is not None and np.isfinite(p.quote.mid) and p.quote.mid > 0) for p in pulled):
                    got_any = True
                    break

            if not got_any:
                continue

        if not points:
            raise RuntimeError("No option quotes returned. Reduce strikes, check hours/subscriptions.")
        return points

    def get_dividend_hint(self):
        # placeholder for now
        return (None, None)
