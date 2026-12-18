"""Regime-gated momentum rotation for the make.fun hourly Solana bars replay.

Strategy (deterministic, standard library only, no network, no clock):
  * On the first tradable bar, buy an equal slice of every priced symbol
    (99% of cash in total).  This participates immediately if the 72-hour
    window trends up, instead of sitting out the first move while waiting
    for indicator history, and it alone nearly satisfies the minimum
    trade count.
  * Rebalance 6 hours in, then every 12 hours.  Each symbol is scored by
    multi-horizon log momentum (6h / 12h / 24h) plus its distance above
    its 12-bar mean close, so both recent thrust and trend position count.
  * Gross exposure follows the market regime, measured by the median
    12-hour return across the universe: full exposure when the median is
    positive, 40% on a mild dip, 10% in a clear downtrend and flat in a
    crash.  Cash is the hedge; the book is long-only.
  * Hold at most the top four positive-score symbols, equally weighted
    under the per-symbol weight cap.  Equal weighting beat volatility
    weighting and score tilts in local tests: with seven correlated
    assets, selection noise dominates sizing finesse.
  * A hysteresis band skips rebalances whose total turnover is under
    10% of equity, because every round trip pays the modelled fee,
    slippage and pool impact (roughly 20 bps a side at these sizes).
  * Sells are sent before buys, and any buy the current cash cannot fund
    (sell proceeds only land at the next open) is retried on the next
    bar from the stored target, for at most two bars.

The bot speaks the agent-fun/bars-replay/v1 line protocol directly:
one JSON hello, then batches on stdin, one reply line per batch.
"""

import json
import math
import statistics
import sys

# --- strategy constants (chosen for robustness, not fitted to the dev set) ---
FIRST_REBALANCE_H = 6        # first rotation decision, hours into the window
REBALANCE_EVERY_H = 12       # subsequent rotation cadence
TOP_K = 4                    # maximum symbols held after a rebalance
INITIAL_GROSS = 0.99         # fraction of cash spent on the opening basket
HYSTERESIS = 0.10            # skip rebalances turning over less than this
DUST_FRACTION = 0.005        # ignore target adjustments below 0.5% of equity
MAX_SLIPPAGE_BPS = 500       # refuse fills more than 5% from the decision close
PENDING_TTL_BARS = 2         # bars a stored target may keep retrying buys


class Bot:
    """State for one replay: price history, account, and the pending target."""

    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.warmup = int(hello.get("warmup_bars", 0))
        self.caps = hello["caps"]
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.closes = {symbol: [] for symbol in self.symbols}
        self.latest_close = {}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}          # symbol -> (qty, cost_quote_units)
        self.started = False         # opening basket sent
        self.pending_target = None   # symbol -> target weight, or None
        self.pending_age = 0
        self.order_counter = 0

    # -- account / valuation helpers -------------------------------------
    def apply_batch(self, batch):
        for bar in batch["bars"]:
            symbol = bar["symbol"]
            close = int(bar["c"])
            self.latest_close[symbol] = close
            if symbol in self.closes:
                self.closes[symbol].append(close)
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {
            p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
            for p in account["positions"]
        }

    def position_value(self, symbol):
        """Current value of the held position in quote units (0 if flat)."""
        if symbol not in self.positions or symbol not in self.latest_close:
            return 0
        qty, _cost = self.positions[symbol]
        meta = self.meta[symbol]
        scaled = qty * self.latest_close[symbol] * 10 ** self.quote_scale
        return scaled // 10 ** (meta["qty_scale"] + meta["price_scale"])

    def current_weights(self):
        if self.equity <= 0:
            return {symbol: 0.0 for symbol in self.symbols}
        return {
            symbol: self.position_value(symbol) / self.equity
            for symbol in self.symbols
        }

    # -- signal -----------------------------------------------------------
    def _log_return(self, symbol, bars_back):
        history = self.closes[symbol]
        if len(history) < 2:
            return 0.0
        then = history[-1 - bars_back] if len(history) > bars_back else history[0]
        if then <= 0 or history[-1] <= 0:
            return 0.0
        return math.log(history[-1] / then)

    def score(self, symbol):
        """Multi-horizon momentum plus trend position, in log-return units."""
        history = self.closes[symbol]
        if len(history) < 2:
            return 0.0
        window = history[-12:]
        mean_close = sum(window) / len(window)
        trend = math.log(history[-1] / mean_close) if mean_close > 0 else 0.0
        return (
            0.5 * self._log_return(symbol, 6)
            + 1.0 * self._log_return(symbol, 12)
            + 0.5 * self._log_return(symbol, 24)
            + trend
        )

    def target_weights(self):
        """Desired weights from the current signal and market regime."""
        priced = [s for s in self.symbols if len(self.closes[s]) >= 2]
        target = {symbol: 0.0 for symbol in self.symbols}
        if not priced:
            return target
        median_12h = statistics.median(self._log_return(s, 12) for s in priced)
        if median_12h > 0:
            gross = 1.0
        elif median_12h > -0.01:
            gross = 0.40
        elif median_12h > -0.025:
            gross = 0.10
        else:
            gross = 0.0
        if gross <= 0:
            return target
        ranked = sorted(priced, key=lambda s: (-self.score(s), s))
        picks = [s for s in ranked[:TOP_K] if self.score(s) > 0]
        if not picks:
            return target
        weight_cap = self.caps["max_weight_bps"] / 10_000.0
        each = min(weight_cap, gross / len(picks))
        for symbol in picks:
            target[symbol] = each
        return target

    # -- order construction ------------------------------------------------
    def _next_client_id(self):
        self.order_counter += 1
        return "o%d" % self.order_counter

    def _sell_order(self, symbol, sell_value):
        qty, _cost = self.positions[symbol]
        value = self.position_value(symbol)
        if qty <= 0 or value <= 0:
            return None
        if sell_value >= value:
            sell_qty = qty
        else:
            sell_qty = qty * sell_value // value
        if sell_qty <= 0:
            return None
        return {
            "side": "sell",
            "client_id": self._next_client_id(),
            "symbol": symbol,
            "qty": str(sell_qty),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def _buy_order(self, symbol, notional):
        if notional < self.min_notional:
            return None
        return {
            "side": "buy",
            "client_id": self._next_client_id(),
            "symbol": symbol,
            "notional_quote_units": str(int(notional)),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def orders_toward(self, target):
        """Sells first, then buys the cash on hand can fund.

        Returns (orders, fully_funded).  Buys that must wait for sell
        proceeds make fully_funded False so the caller keeps the target
        pending for the next bar.
        """
        orders = []
        cash_left = self.cash
        fully_funded = True
        # Sells: trim or exit anything above its target weight.
        for symbol in self.symbols:
            target_value = int(target.get(symbol, 0.0) * self.equity)
            excess = self.position_value(symbol) - target_value
            if excess <= 0:
                continue
            if target_value > 0 and excess < DUST_FRACTION * self.equity:
                continue
            order = self._sell_order(symbol, excess)
            if order is not None:
                orders.append(order)
        # Buys: top up anything below target, largest shortfall first.
        shortfalls = []
        for symbol in self.symbols:
            if symbol not in self.latest_close:
                continue
            target_value = int(target.get(symbol, 0.0) * self.equity)
            shortfall = target_value - self.position_value(symbol)
            if shortfall >= max(self.min_notional, DUST_FRACTION * self.equity):
                shortfalls.append((shortfall, symbol))
        for shortfall, symbol in sorted(shortfalls, reverse=True):
            spend = min(shortfall, cash_left)
            order = self._buy_order(symbol, spend)
            if order is None:
                fully_funded = False
                continue
            orders.append(order)
            cash_left -= spend
            if spend < shortfall:
                fully_funded = False
        return orders[: self.caps["max_orders_per_bar"]], fully_funded

    def opening_basket(self):
        """Equal slices of every priced symbol, under the weight cap."""
        priced = [s for s in self.symbols if s in self.latest_close]
        if not priced or self.cash <= 0:
            return []
        count = min(len(priced), self.caps["max_open_positions"],
                    self.caps["max_orders_per_bar"])
        weight_cap = self.caps["max_weight_bps"] / 10_000.0
        slice_value = int(min(INITIAL_GROSS / count, weight_cap) * self.equity)
        slice_value = min(slice_value, self.cash // count)
        orders = []
        for symbol in priced[:count]:
            order = self._buy_order(symbol, slice_value)
            if order is not None:
                orders.append(order)
        return orders

    # -- per-batch decision --------------------------------------------------
    def decide(self, seq):
        elapsed = seq - self.warmup
        if elapsed < 0:
            return []  # warm-up bars: orders would be rejected
        if not self.started:
            orders = self.opening_basket()
            if orders:
                self.started = True
            return orders
        is_rebalance = (
            elapsed >= FIRST_REBALANCE_H
            and (elapsed - FIRST_REBALANCE_H) % REBALANCE_EVERY_H == 0
        )
        if is_rebalance:
            target = self.target_weights()
            current = self.current_weights()
            turnover = sum(abs(target[s] - current[s]) for s in self.symbols)
            if turnover < HYSTERESIS:
                self.pending_target = None
                return []
            orders, funded = self.orders_toward(target)
            self.pending_target = None if funded else target
            self.pending_age = 0
            return orders
        if self.pending_target is not None:
            self.pending_age += 1
            if self.pending_age > PENDING_TTL_BARS:
                self.pending_target = None
                return []
            orders, funded = self.orders_toward(self.pending_target)
            if funded or not orders:
                self.pending_target = None
            return orders
        return []


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        message = json.loads(line)
        kind = message.get("type")
        if kind == "hello":
            bot = Bot(message)
        elif kind == "batch" and bot is not None:
            bot.apply_batch(message)
            reply = {
                "type": "reply",
                "seq": message["seq"],
                "orders": bot.decide(int(message["seq"])),
            }
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
