"""Metrics layer vs hand-computed truths (no engine involved: trades are
constructed directly so every expected value is derivable on paper)."""

import pandas as pd
import pytest

from backtest import (BacktestConfig, Trade, buy_and_hold, confidence_buckets,
                      portfolio_equity, summarize)

T0 = pd.Timestamp("2025-01-01", tz="UTC")


def _trade(confidence=5, net_return=0.05, entry=100.0, stop=98.0,
           reason="tp", i=0):
    ts = T0 + pd.Timedelta(hours=i)
    net_pnl = net_return * entry
    risk = abs(entry - stop)
    return Trade(
        signal_ts=ts, entry_ts=ts, exit_ts=ts + pd.Timedelta(hours=1),
        direction="long", confidence=confidence, entry_price=entry,
        exit_price=entry + net_pnl, stop_price=stop, tp_price=entry * 1.1,
        exit_reason=reason, stop_source="fixed_pct", ambiguous_bar=False,
        bars_held=1, gross_return=net_return, net_return=net_return,
        r_multiple=net_pnl / risk,
    )


# ------------------------------------------------------------- summarize ----

def test_summarize_hand_checked():
    trades = [_trade(net_return=0.10, i=0),    # win
              _trade(net_return=0.02, i=1),    # win
              _trade(net_return=-0.04, i=2)]   # loss
    s = summarize(trades)
    assert s["n"] == 3
    assert s["win_rate"] == pytest.approx(2 / 3)
    assert s["avg_win"] == pytest.approx(0.06)
    assert s["avg_loss"] == pytest.approx(-0.04)
    assert s["expectancy"] == pytest.approx((0.10 + 0.02 - 0.04) / 3)
    assert s["profit_factor"] == pytest.approx(0.12 / 0.04)


def test_summarize_empty():
    assert summarize([]) == {"n": 0}


# ------------------------------------------------------ portfolio equity ----

def test_portfolio_equity_hand_checked():
    cfg = BacktestConfig(initial_equity=10_000.0, risk_per_trade=0.01)
    trades = [_trade(net_return=0.05, entry=100.0, stop=98.0, i=0),
              _trade(net_return=-0.03, entry=100.0, stop=95.0, i=1)]
    # trade 1: risk cash = 100.00; units = 100/2 = 50 (cap 100 units, no bind)
    #          pnl = 50 * 5.00 = +250    -> equity 10250
    # trade 2: risk cash = 102.50; units = 102.5/5 = 20.5
    #          pnl = 20.5 * -3.00 = -61.5 -> equity 10188.5
    p = portfolio_equity(trades, cfg, start_ts=T0)
    assert p.equity.iloc[-1] == pytest.approx(10_188.5, rel=1e-12)
    assert p.total_return == pytest.approx(0.018850, rel=1e-9)
    assert p.max_drawdown == pytest.approx(61.5 / 10_250, rel=1e-9)
    assert p.n_taken == 2 and p.n_zero_sized == 0


def test_portfolio_notional_capped_at_equity():
    # tight stop -> uncapped size would be 10x equity; cap must bind
    cfg = BacktestConfig(initial_equity=10_000.0, risk_per_trade=0.01)
    [p_trade] = [_trade(net_return=0.05, entry=100.0, stop=99.9)]
    p = portfolio_equity([p_trade], cfg, start_ts=T0)
    # capped units = equity/entry = 100 -> pnl = 100 * 5 = 500
    assert p.equity.iloc[-1] == pytest.approx(10_500.0, rel=1e-12)


def test_sizing_bands_route_risk_by_confidence():
    cfg = BacktestConfig(sizing_bands=((8, 0.02), (6, 0.01), (0, 0.0)))
    assert cfg.risk_for(9) == 0.02
    assert cfg.risk_for(8) == 0.02
    assert cfg.risk_for(7) == 0.01
    assert cfg.risk_for(5) == 0.0
    trades = [_trade(confidence=9, net_return=0.05, entry=100, stop=98, i=0),
              _trade(confidence=3, net_return=0.05, entry=100, stop=98, i=1)]
    p = portfolio_equity(trades, cfg, start_ts=T0)
    assert p.n_taken == 1 and p.n_zero_sized == 1
    # only the conf-9 trade: units = 10000*0.02/2 = 100 -> pnl 500
    assert p.equity.iloc[-1] == pytest.approx(10_500.0, rel=1e-12)


# ------------------------------------------------------------ buy & hold ----

def test_buy_and_hold_zero_costs_hand_checked():
    idx = pd.date_range("2025-01-01", periods=3, freq="1h", tz="UTC")
    df = pd.DataFrame({"open": [100.0, 110, 105], "high": [110.0, 111, 106],
                       "low": [99.0, 104, 104], "close": [110.0, 105, 108],
                       "volume": 1.0}, index=idx)
    cfg = BacktestConfig(fee_rate=0.0, slippage_rate=0.0,
                         initial_equity=10_000.0)
    p = buy_and_hold(df, cfg)
    # 100 units bought at 100; closes 110, 105, 108 -> equity 11000, 10500, 10800
    assert p.total_return == pytest.approx(0.08, rel=1e-12)
    assert p.max_drawdown == pytest.approx(1 - 10_500 / 11_000, rel=1e-12)


def test_buy_and_hold_costs_reduce_return():
    idx = pd.date_range("2025-01-01", periods=2, freq="1h", tz="UTC")
    df = pd.DataFrame({"open": [100.0, 100], "high": [100.0, 100],
                       "low": [100.0, 100], "close": [100.0, 100],
                       "volume": 1.0}, index=idx)
    p = buy_and_hold(df, BacktestConfig())      # flat market: pure round-trip cost
    # entry 100*1.0005; units = (1-0.001)*E/entry; exit 100*0.9995*(1-0.001)
    expected = (0.999 * (100 * 0.9995) * 0.999) / (100 * 1.0005) - 1
    assert p.total_return == pytest.approx(expected, rel=1e-12)
    assert p.total_return < 0


# ---------------------------------------------------- confidence buckets ----

def test_confidence_buckets_group_and_flag():
    trades = ([_trade(confidence=2, net_return=0.05, i=i) for i in range(20)]
              + [_trade(confidence=3, net_return=-0.02, i=20 + i) for i in range(20)]
              + [_trade(confidence=9, net_return=0.10, i=50)])
    b = confidence_buckets(trades)
    assert b.loc["2-3", "n"] == 40
    assert bool(b.loc["2-3", "interpretable"]) is True
    assert b.loc["2-3", "win_rate"] == pytest.approx(0.5)
    assert b.loc["2-3", "expectancy"] == pytest.approx((0.05 - 0.02) / 2)
    assert b.loc["8-10", "n"] == 1
    assert bool(b.loc["8-10", "interpretable"]) is False   # n=1: anecdote
    assert b.loc["0-1", "n"] == 0
    assert b.index.tolist() == ["0-1", "2-3", "4-5", "6-7", "8-10"]
