"""Clean Pump.fun 6H paper bot: oversold-dip bounce buyer with hard time stops.

Plays make.fun's ``pumpfun-replay`` template (protocol agent-fun/replay/v2) on
10 SOL of paper money. Self-contained, standard library only, deterministic:
no clock, no randomness, no network, no file I/O. Iteration order is fixed
everywhere (insertion order for entries, sorted mint order for exits; sets are
only tested for membership, never iterated), so the two graded executions
produce byte-identical action logs. Run as ``python3 -P -s main.py``; speaks
one JSON line in / one JSON line out on stdin/stdout.

Strategy -- buy the dip, not the launch
---------------------------------------
A momentum sniper pays up into the most crowded slots of a coin's life and
eats the 125 bps curve fee twice for the privilege. This bot does the
opposite: it waits until a coin has already proven it can attract real money
(price at least doubled from create, real reserves in the tens of SOL), then
sold off hard, and only buys when the bleeding visibly stops:

- age 30..4000 slots (past the launch scrum, well before the coin is old),
- peak price >= 2x the create price, current price 30%..65% below that peak
  (a real washout, not a coin that never moved or one in free fall to zero),
- still above the create price (somebody's bags are green; the coin is not
  fully round-tripped),
- real reserves 12..65 SOL: liquid enough that the 1%-of-reserve order cap
  allows a meaningful stake, far enough from the ~85 SOL migration point
  that we are not buying the top of the curve,
- stabilization: in the last 40 slots buys outnumber sells in SOL terms, at
  least 3 distinct non-creator buyers traded, and the price is off its
  recent low,
- creator-aware: skip any coin whose creator has sold in the last 150 slots
  (a dev still dumping into the dip kills the bounce).

Exits are mechanical and impatient, because a bounce that does not bounce
quickly is just a falling knife we caught:

- take profit: sell half at +18% liquidation value vs cost,
- trailing stop 10% under the best value seen, floored at cost + 4% once
  the take-profit has banked,
- hard stop at -12% vs cost,
- strict time stop: out after 450 slots (~3 min) unless up at least 5%,
- out immediately if the creator sells after we entered, or the coin goes
  stale (no trade for 120 slots).

Guardrail pacing: the run needs a round trip of at least 0.01 SOL on each of
at least 20 coins. Main entries count toward that; while the distinct-coin
count is below 24 the bot also opens one cheap 0.011 SOL probe round trip at
a time (at most one per 25 slots) on a mature, liquid coin and sells it on
the first batch after the buy fills. A probe costs roughly 0.0005 SOL in
fees -- cheap insurance against ranking below every bot that met the bar.

Capital guard: if marked equity (cash + liquidation value of positions)
falls under 8 SOL the stake halves; under 7 SOL main entries stop entirely
(probes continue), keeping maximum drawdown far from the 50% limit.

Revision note (v2): v1 bought the first batch a coin satisfied the dip
filters, which in synthetic replay meant catching knives still sliding --
the "stabilization" window could be satisfied by one whale buy mid-crash.
v2 adds a bounce-confirmation requirement (current price at least 3% above
the lowest price of the last 40 slots AND the most recent trade a buy) and
tightens the time stop from 600 to 450 slots, trading a few late bounces
for fewer dead-money holds. Synthetic testing also caught probes burning
future dip candidates (a probed coin is barred from main entry), so v2
restricts probes to pre-window or aged-out coins, lifting the restriction
only late in the run when the guardrail count matters more.
"""

import json
import sys

BPS = 10_000
SOL = 1_000_000_000
#: Curve fees on every bonding-curve trade: protocol 95 + creator 30 bps.
FEE_BPS = 125

PARAMS = {
    # Dip entry filters.
    "min_age_slots": 30,
    "max_age_slots": 4000,
    "min_peak_runup_bps": 10_000,      # peak >= 2.0x create price
    "min_drawdown_bps": 3_000,         # >= 30% below peak
    "max_drawdown_bps": 6_500,         # <= 65% below peak
    "min_real_sol": 12 * SOL,
    "max_real_sol": 65 * SOL,
    "flow_window_slots": 40,
    "min_recent_buyers": 3,
    "bounce_confirm_bps": 300,       # price >= recent low + 3%
    "creator_sell_block_slots": 150,
    "stake_lamports": 300_000_000,     # 0.30 SOL
    "min_buy_lamports": 50_000_000,    # 0.05 SOL
    # Exits.
    "tp_bps": 1_800,                   # +18%
    "tp_part_bps": 5_000,              # sell half
    "trail_bps": 1_000,                # 10% under best
    "trail_floor_bps": 400,            # floored at cost + 4%
    "stop_loss_bps": 1_200,            # -12%
    "time_stop_slots": 450,
    "hold_if_up_bps": 500,             # waive time stop while up >= 5%
    "stale_slots": 120,
    # Guardrail probes.
    "target_coins": 24,
    "probe_lamports": 11_000_000,      # 0.011 SOL
    "probe_min_real_sol": 15 * SOL,
    "probe_spacing_slots": 25,
    # Capital guard.
    "equity_halve_below": 8 * SOL,
    "equity_stop_below": 7 * SOL,
    "buy_slippage_bps": 10_000,
    "sell_slippage_bps": 10_000,
}


def sell_value(tokens, vq, vt):
    """Lamports selling ``tokens`` against reserves (vq, vt) pays, after curve fees."""
    if tokens <= 0 or vt <= 0 or vq <= 0:
        return 0
    gross = (tokens * vq) // (vt + tokens)
    return gross - (gross * FEE_BPS + BPS - 1) // BPS


class Tape:
    """Per-mint memory: price extremes, recent flow, creator behaviour."""

    __slots__ = (
        "mint", "create_slot", "creator", "vq0", "vt0", "peak_num", "peak_den",
        "last_trade_slot", "creator_last_sell_slot", "recent", "complete",
        "entered", "probed",
    )

    def __init__(self, mint, create_slot, creator, vq0, vt0):
        self.mint = mint
        self.create_slot = create_slot
        self.creator = creator
        self.vq0 = vq0
        self.vt0 = vt0
        # Peak price kept as a ratio peak_num/peak_den (vq/vt at the peak).
        self.peak_num = vq0
        self.peak_den = vt0 if vt0 > 0 else 1
        self.last_trade_slot = create_slot
        self.creator_last_sell_slot = -10**9
        # Recent trades: (slot, is_buy, sol_amount, user, price_num, price_den)
        self.recent = []
        self.complete = False
        self.entered = False
        self.probed = False


class Held:
    __slots__ = ("opened_slot", "tx_paid", "best", "took_tp", "probe",
                 "creator_sell_at_open")

    def __init__(self, opened_slot, probe, creator_sell_at_open):
        self.opened_slot = opened_slot
        self.tx_paid = 0
        self.best = 0
        self.took_tp = False
        self.probe = probe
        self.creator_sell_at_open = creator_sell_at_open


class Bot:
    def __init__(self, hello):
        self.p = PARAMS
        self.caps = hello["caps"]
        fees = hello["fees"]
        self.tx_fee = int(fees["base_fee_lamports"]) + int(fees["priority_fee_lamports"])
        self.cash = int(hello["capital"]["lamports"])
        self.slot = -1
        self.curves = {}      # mint -> [vq, vt, real_quote, complete]
        self.positions = {}   # mint -> [token_amount, cost_lamports]
        self.pending = {}     # client_id -> order dict
        self.tapes = {}       # mint -> Tape, first-seen order
        self.held = {}        # mint -> Held
        self.selling = set()  # membership only
        self.my_coins = set()  # membership + len only
        self.next_id = 1
        self.last_probe_slot = -10**9

    # -- wire state -------------------------------------------------------

    def _tape(self, mint, slot, creator="", vq0=0, vt0=1):
        tape = self.tapes.get(mint)
        if tape is None:
            tape = Tape(mint, slot, creator, vq0, vt0)
            self.tapes[mint] = tape
        return tape

    def apply_batch(self, batch):
        self.slot = batch["slot"]
        for f in batch["fills"]:
            self.pending.pop(f["client_id"], None)
            if f["client_id"].startswith("_"):
                self.held.pop(f["mint"], None)
                self.selling.discard(f["mint"])
                continue
            held = self.held.get(f["mint"])
            if held is not None and f["status"] != "rejected":
                held.tx_paid += int(f["tx_fee_lamports"])
            if f["side"] == "buy" and f["status"] == "filled":
                self.my_coins.add(f["mint"])
                if held is None:
                    tape = self.tapes.get(f["mint"])
                    self.held[f["mint"]] = Held(
                        f["slot"],
                        probe=bool(tape and tape.probed),
                        creator_sell_at_open=tape.creator_last_sell_slot if tape else -10**9,
                    )
        account = batch["account"]
        self.cash = int(account["cash_lamports"])
        self.positions = {}
        for pos in account["positions"]:
            tokens = int(pos["token_amount"])
            if tokens > 0:
                self.positions[pos["mint"]] = [tokens, int(pos["cost_lamports"])]
        for m in batch["marks"]:
            self.curves[m["mint"]] = [
                int(m["virtual_quote_reserves"]), int(m["virtual_token_reserves"]),
                int(m["real_quote_reserves"]),
                self.curves.get(m["mint"], [0, 0, 0, False])[3],
            ]
        for e in batch["events"]:
            kind = e["event"]
            mint = e["mint"]
            if kind == "CreateEvent":
                vq = int(e["virtual_quote_reserves"])
                vt = int(e["virtual_token_reserves"])
                self._tape(mint, e["slot"], e.get("creator", ""), vq, vt)
                self.curves[mint] = [vq, vt, 0, False]
            elif kind == "TradeEvent":
                vq = int(e["virtual_quote_reserves"])
                vt = int(e["virtual_token_reserves"])
                real_q = int(e["real_quote_reserves"])
                curve = self.curves.get(mint)
                complete = curve[3] if curve else False
                self.curves[mint] = [vq, vt, real_q, complete]
                tape = self.tapes.get(mint)
                if tape is None:
                    tape = self._tape(mint, -1, e.get("creator", ""), vq, vt)
                tape.last_trade_slot = e["slot"]
                if vt > 0 and vq * tape.peak_den > tape.peak_num * vt:
                    tape.peak_num, tape.peak_den = vq, vt
                if not e["is_buy"] and tape.creator and e["user"] == tape.creator:
                    tape.creator_last_sell_slot = e["slot"]
                tape.recent.append((e["slot"], bool(e["is_buy"]),
                                    int(e["sol_amount"]), e["user"], vq, vt))
                # Keep only the flow window (plus a little slack).
                cutoff = e["slot"] - self.p["flow_window_slots"] - 5
                while tape.recent and tape.recent[0][0] < cutoff:
                    tape.recent.pop(0)
            else:  # CompleteEvent
                curve = self.curves.get(mint)
                if curve is not None:
                    curve[3] = True
                tape = self.tapes.get(mint)
                if tape is not None:
                    tape.complete = True
        # Drop bookkeeping for positions that are gone and not in flight.
        for mint in list(self.selling):
            if not self._pending_side(mint, "sell"):
                self.selling.discard(mint)
        for mint in list(self.held):
            if (mint not in self.positions and mint not in self.selling
                    and not self._pending_side(mint, "buy")):
                del self.held[mint]

    def _pending_side(self, mint, side):
        for order in self.pending.values():
            if order["mint"] == mint and order["side"] == side:
                return True
        return False

    def _committed(self):
        mints = set(self.positions)
        for order in self.pending.values():
            if order["side"] == "buy":
                mints.add(order["mint"])
        return len(mints)

    def _free_cash(self):
        free = self.cash
        for order in self.pending.values():
            free -= self.tx_fee
            if order["side"] == "buy":
                free -= int(order["quote_lamports"])
        return free

    def _max_buy(self, mint):
        curve = self.curves.get(mint)
        if curve is None or curve[3]:
            return 0
        return curve[2] * self.caps["max_order_bps_of_real_reserve"] // BPS

    def _order(self, side, mint, amount):
        cid = "o%d" % self.next_id
        self.next_id += 1
        key = "quote_lamports" if side == "buy" else "token_amount"
        order = {"side": side, "client_id": cid, "mint": mint,
                 key: str(amount),
                 "max_slippage_bps": self.p[side + "_slippage_bps"]}
        self.pending[cid] = order
        return order

    # -- decisions --------------------------------------------------------

    def decide(self, batch):
        p = self.p
        orders = []
        cap = self.caps["max_orders_per_batch"]

        # Exits first, sorted mint order for a fixed reply order.
        for mint in sorted(self.positions):
            if len(orders) >= cap:
                break
            if mint in self.selling:
                continue
            tokens, cost = self.positions[mint]
            tape = self.tapes.get(mint)
            held = self.held.get(mint)
            if held is None:
                held = Held(self.slot, probe=False,
                            creator_sell_at_open=tape.creator_last_sell_slot if tape else -10**9)
                self.held[mint] = held
            curve = self.curves.get(mint)
            if curve is None:
                continue
            if held.probe:
                orders.append(self._order("sell", mint, tokens))
                self.selling.add(mint)
                continue
            value = sell_value(tokens, curve[0], curve[1]) - self.tx_fee
            basis = cost + held.tx_paid
            if value > held.best:
                held.best = value
            if basis <= 0:
                continue
            if (not held.took_tp
                    and value * BPS >= basis * (BPS + p["tp_bps"])):
                part = tokens * p["tp_part_bps"] // BPS
                if 0 < part < tokens:
                    orders.append(self._order("sell", mint, part))
                    self.selling.add(mint)
                    held.took_tp = True
                    held.best = value
                    continue
            exit_now = False
            if value * BPS <= basis * (BPS - p["stop_loss_bps"]):
                exit_now = True
            if held.took_tp and held.best > basis:
                floor = basis * (BPS + p["trail_floor_bps"]) // BPS
                trail_at = held.best * (BPS - p["trail_bps"]) // BPS
                if value <= max(trail_at, floor):
                    exit_now = True
            if (self.slot - held.opened_slot >= p["time_stop_slots"]
                    and value * BPS < basis * (BPS + p["hold_if_up_bps"])):
                exit_now = True
            if tape is not None:
                if tape.creator_last_sell_slot > held.creator_sell_at_open:
                    exit_now = True
                if self.slot - tape.last_trade_slot >= p["stale_slots"]:
                    exit_now = True
            if exit_now:
                orders.append(self._order("sell", mint, tokens))
                self.selling.add(mint)

        # Marked equity for the capital guard.
        equity = self.cash
        for mint, (tokens, _cost) in self.positions.items():
            curve = self.curves.get(mint)
            if curve is not None:
                equity += sell_value(tokens, curve[0], curve[1])

        free = self._free_cash() - self.tx_fee * len(orders)
        open_slots = self.caps["max_open_positions"] - self._committed()

        # Coins that traded in this batch, in event order, de-duplicated.
        traded = []
        seen = set()
        for e in batch["events"]:
            if e["event"] == "TradeEvent" and e["mint"] not in seen:
                seen.add(e["mint"])
                traded.append(e["mint"])

        # Main dip entries.
        if equity >= p["equity_stop_below"]:
            stake = p["stake_lamports"]
            if equity < p["equity_halve_below"]:
                stake //= 2
            for mint in traded:
                if len(orders) >= cap or open_slots <= 0:
                    break
                if self._dip_signal(mint) is None:
                    continue
                amount = min(stake, self._max_buy(mint) * 97 // 100)
                if amount < p["min_buy_lamports"] or free < amount + self.tx_fee:
                    continue
                orders.append(self._order("buy", mint, amount))
                free -= amount + self.tx_fee
                open_slots -= 1
                self.tapes[mint].entered = True
                tape = self.tapes[mint]
                self.held[mint] = Held(self.slot, probe=False,
                                       creator_sell_at_open=tape.creator_last_sell_slot)

        # Guardrail probes: one at a time, spaced out, until target reached.
        in_flight = sum(1 for o in self.pending.values() if o["side"] == "buy")
        if (len(self.my_coins) + in_flight < p["target_coins"]
                and open_slots > 0 and len(orders) < cap
                and self.slot - self.last_probe_slot >= p["probe_spacing_slots"]):
            for mint in traded:
                tape = self.tapes.get(mint)
                curve = self.curves.get(mint)
                if tape is None or curve is None or curve[3] or tape.complete:
                    continue
                if (tape.probed or tape.entered or mint in self.positions
                        or mint in self.selling or mint in self.my_coins):
                    continue
                if self._pending_side(mint, "buy") or self._pending_side(mint, "sell"):
                    continue
                if curve[2] < p["probe_min_real_sol"]:
                    continue
                # Never burn a coin that could still become a dip entry:
                # probes go on pre-window coins (no create tape) or coins
                # past the dip age window. Late in the run (slot > 30000,
                # roughly the second half of 6h) the guardrail matters more
                # than candidate preservation, so the restriction lifts.
                if (self.slot <= 30_000 and tape.create_slot >= 0
                        and self.slot - tape.create_slot <= p["max_age_slots"]):
                    continue
                amount = min(p["probe_lamports"], self._max_buy(mint) * 97 // 100)
                if amount < 10_500_000 or free < amount + self.tx_fee:
                    continue
                orders.append(self._order("buy", mint, amount))
                free -= amount + self.tx_fee
                open_slots -= 1
                tape.probed = True
                self.last_probe_slot = self.slot
                self.held[mint] = Held(self.slot, probe=True,
                                       creator_sell_at_open=tape.creator_last_sell_slot)
                break
        return orders

    def _dip_signal(self, mint):
        """Return True when ``mint`` is a confirmed oversold bounce, else None."""
        p = self.p
        tape = self.tapes.get(mint)
        curve = self.curves.get(mint)
        if tape is None or curve is None or curve[3] or tape.complete:
            return None
        if tape.entered or tape.probed:
            return None
        if (mint in self.positions or mint in self.selling
                or self._pending_side(mint, "buy")
                or self._pending_side(mint, "sell")):
            return None
        if tape.create_slot < 0:
            return None
        age = self.slot - tape.create_slot
        if age < p["min_age_slots"] or age > p["max_age_slots"]:
            return None
        vq, vt, real_q = curve[0], curve[1], curve[2]
        if vt <= 0 or vq <= 0:
            return None
        if real_q < p["min_real_sol"] or real_q > p["max_real_sol"]:
            return None
        # Peak at least doubled the create price.
        if tape.vq0 <= 0 or tape.vt0 <= 0:
            return None
        if (tape.peak_num * tape.vt0 * BPS
                < tape.peak_den * tape.vq0 * (BPS + p["min_peak_runup_bps"])):
            return None
        # Current price drawn down 30%..65% from peak, still above create.
        # price/peak = (vq/vt) / (peak_num/peak_den)
        ratio_bps = (vq * tape.peak_den * BPS) // (vt * tape.peak_num)
        if ratio_bps > BPS - p["min_drawdown_bps"]:
            return None
        if ratio_bps < BPS - p["max_drawdown_bps"]:
            return None
        if vq * tape.vt0 <= vt * tape.vq0:
            return None
        # Creator still dumping? Skip.
        if self.slot - tape.creator_last_sell_slot < p["creator_sell_block_slots"]:
            return None
        # Stabilization over the flow window.
        cutoff = self.slot - p["flow_window_slots"]
        buy_sol = sell_sol = 0
        buyers = set()
        low_num = low_den = None
        last_is_buy = False
        for slot, is_buy, sol, user, pvq, pvt in tape.recent:
            if slot < cutoff:
                continue
            if is_buy:
                buy_sol += sol
                if user != tape.creator:
                    buyers.add(user)
            else:
                sell_sol += sol
            if pvt > 0 and (low_num is None or pvq * low_den < low_num * pvt):
                low_num, low_den = pvq, pvt
            last_is_buy = is_buy
        if buy_sol <= sell_sol or len(buyers) < p["min_recent_buyers"]:
            return None
        # Bounce confirmation (v2): off the recent low, last trade a buy.
        if not last_is_buy or low_num is None:
            return None
        if (vq * low_den * BPS
                < vt * low_num * (BPS + p["bounce_confirm_bps"])):
            return None
        return True


def main():
    bot = None
    out = sys.stdout
    for raw in sys.stdin.buffer:
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            bot.apply_batch(msg)
            orders = bot.decide(msg)
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":"),
                                 ensure_ascii=False) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
