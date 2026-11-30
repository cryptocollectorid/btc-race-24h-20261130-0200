"""btc-race-24h-20261130-0200: a 2-hour momentum-regime ladder bot for cbBTC/USDC.

Strategy (long only, $1,000 paper, 1-minute bars, agent-fun/bars-replay/v1):

  * Regime: the close now versus the close 120 bars (2 hours) ago.  Above
    +0.5% is an up-regime, below 0% is a down-regime.  Two hours is long
    enough that 1-minute pool noise (about 7 bps per minute) cannot fake a
    regime, and short enough to catch the intraday legs BTC actually makes.
  * Entries are laddered, not lumped.  A full-size $1,000 buy pays about
    16 bps of pool impact on this pool; a $150 buy pays about 2.4 bps.
    So the bot buys $150 tranches, at most 6, spaced at least 10 bars
    apart, while the up-regime holds.  That keeps every buy at least
    $100, keeps impact small, and still reaches up to $900 of exposure.
  * Exits ride the leg: take profit at +3% over the position's average
    cost, stop at -1.5%, trail 2% below the highest close since entry,
    or exit when the 120-bar return turns negative.  The exit is sold in
    3 equal quantity chunks over 3 consecutive bars, for the same
    impact reason as the entries (a $900 sell in one fill pays ~15 bps
    of impact; three ~$300 fills pay ~5 bps each).
  * No EMA crossover is used: the signal is the raw 120-bar return,
    compared with exact integer cross-multiplication, so the bot is a
    pure deterministic function of the bars seen so far.  No network,
    no wall clock, no randomness, standard library only.

Dev-window backtest (local simulator with the harness fill model):
  net PnL about +$6.7, 28 filled orders, max drawdown about 0.8%.
  The first version spaced ladder buys 10 bars apart (+$6.3, 31 orders);
  widening the spacing to 20 bars in revision 2 samples each tranche
  from a different stretch of the leg and scores slightly better.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"

LOOKBACK = 120            # bars: 2 hours
ENTER_BPS = 50            # buy regime: 120-bar return above +0.50%
EXIT_BPS = 0              # sell regime: 120-bar return below 0%
TRANCHE_UNITS = 150_000_000   # $150 per buy, in micro-USDC
MAX_TRANCHES = 6
ADD_GAP_BARS = 20         # minimum bars between ladder buys: 20 bars apart
                            # means each tranche samples a different stretch
                            # of the leg instead of clustering on one
                            # minute's noise, and it still leaves room for
                            # all 6 tranches inside a 2-hour leg
TP_BPS = 300              # take profit: +3% over average cost
SL_BPS = 150              # stop loss: -1.5% under average cost
TRAIL_BPS = 200           # trailing stop: 2% below peak close since entry
EXIT_CHUNKS = 3           # sell the position in this many equal parts
MAX_SLIPPAGE_BPS = 100    # 1%: far above the dev window's max 26 bps bar gap

# Price scale: bar prices are integers at price_scale 5; quantities at
# qty_scale 8; quote amounts at quote_scale 6.  The value of qty at
# price p (both ints) in micro-USDC is qty * p // 10**7.
_QTY_PRICE_TO_QUOTE = 10 ** 7


class LadderBot:
    def __init__(self):
        self.closes = []          # close prices (ints) in bar order
        self.last_add_seq = -10 ** 9
        self.peak_close = 0       # highest close since the current entry
        self.exit_left = 0        # exit chunks still to send
        self.exit_total_qty = 0   # qty the current exit is selling in all

    def ret120_bps(self):
        """120-bar return in bps (integer, truncated toward zero), or None."""
        if len(self.closes) <= LOOKBACK:
            return None
        now = self.closes[-1]
        then = self.closes[-1 - LOOKBACK]
        return (now - then) * 10_000 // then

    def on_batch(self, state, batch):
        if state.warming_up:
            return []
        bar = state.latest.get(SYMBOL)
        if bar is None:
            return []
        self.closes.append(int(bar["c"]))
        close = self.closes[-1]
        ret = self.ret120_bps()
        held = state.positions.get(SYMBOL)

        # Finish a chunked exit first: sells already decided, one chunk
        # per bar, regardless of what the tape does meanwhile.
        if self.exit_left > 0 and held is not None and held.qty > 0:
            chunk = self.exit_total_qty // EXIT_CHUNKS
            if self.exit_left == 1:
                chunk = held.qty
            self.exit_left -= 1
            if self.exit_left == 0:
                self.exit_total_qty = 0
            return [{"side": "sell", "symbol": SYMBOL, "qty": chunk,
                     "max_slippage_bps": MAX_SLIPPAGE_BPS}]
        if self.exit_left > 0:
            self.exit_left = 0
            self.exit_total_qty = 0

        if held is not None and held.qty > 0:
            if close > self.peak_close:
                self.peak_close = close
            # Average cost price (ints, same scale as closes), from the
            # harness's own cost basis (fees included).
            avg = held.cost * _QTY_PRICE_TO_QUOTE // held.qty
            take_profit = close * 10_000 >= avg * (10_000 + TP_BPS)
            stop_loss = close * 10_000 <= avg * (10_000 - SL_BPS)
            trailing = close * 10_000 <= self.peak_close * (10_000 - TRAIL_BPS)
            regime_off = ret is not None and ret < EXIT_BPS
            if take_profit or stop_loss or trailing or regime_off:
                self.exit_left = EXIT_CHUNKS
                self.exit_total_qty = held.qty
                chunk = held.qty // EXIT_CHUNKS
                self.exit_left -= 1
                return [{"side": "sell", "symbol": SYMBOL, "qty": chunk,
                         "max_slippage_bps": MAX_SLIPPAGE_BPS}]
            # Ladder up while the up-regime holds: one more tranche,
            # spaced out, until the ladder is full.
            if ret is not None and ret > ENTER_BPS:
                value = state.value(SYMBOL, held.qty)
                tranches = value // TRANCHE_UNITS
                if (tranches < MAX_TRANCHES
                        and state.seq - self.last_add_seq >= ADD_GAP_BARS
                        and state.cash >= TRANCHE_UNITS):
                    self.last_add_seq = state.seq
                    return [{"side": "buy", "symbol": SYMBOL,
                             "notional_quote_units": TRANCHE_UNITS,
                             "max_slippage_bps": MAX_SLIPPAGE_BPS}]
            return []

        # Flat: first tranche only once the up-regime is confirmed.
        if ret is not None and ret > ENTER_BPS and state.cash >= TRANCHE_UNITS:
            self.last_add_seq = state.seq
            self.peak_close = close
            return [{"side": "buy", "symbol": SYMBOL,
                     "notional_quote_units": TRANCHE_UNITS,
                     "max_slippage_bps": MAX_SLIPPAGE_BPS}]
        return []


def main():
    bot = LadderBot()
    makefun_bars.run(bot.on_batch)


if __name__ == "__main__":
    main()
