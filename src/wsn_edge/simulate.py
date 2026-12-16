"""Signal generation, three reporting strategies and event-level evaluation."""
import numpy as np
from .detector import EwmaDetector
from .lora import EnergyModel

SAMPLE_S = 10                    # one reading every 10 s
DAY = 86400 // SAMPLE_S          # samples per day
GRACE = 60                       # samples after an event ends in which an alert still counts


def make_signal(n, rng):
    """Temperature-like signal with a daily cycle, correlated noise and injected anomalies.

    Returns (readings, events) where events is a list of (start, end, kind), end exclusive.
    """
    t = np.arange(n)
    base = 22 + rng.uniform(-2, 2) + 4 * np.sin(2 * np.pi * t / DAY + rng.uniform(0, 2 * np.pi))
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.9 * noise[i - 1] + rng.normal(0, 0.11)
    x = base + noise
    events, pos = [], 500
    while True:
        pos += int(rng.integers(600, 1800))
        kind = rng.choice(["spike", "shift", "stuck"])
        length = int(rng.integers(1, 4)) if kind == "spike" else int(rng.integers(30, 91))
        if pos + length + GRACE >= n:
            break
        if kind == "spike":
            x[pos:pos + length] += rng.choice([-1, 1]) * rng.uniform(3, 6)
        elif kind == "shift":
            x[pos:pos + length] += rng.choice([-1, 1]) * rng.uniform(1.5, 3)
        else:
            x[pos:pos + length] = x[pos - 1]
        events.append((pos, pos + length, kind))
        pos += length
    x = np.round(x, 2)           # sensor resolution 0.01
    for s, e, kind in events:    # make the stuck value exactly constant after rounding
        if kind == "stuck":
            x[s:e] = x[s - 1]
    return x, events


def _lost(rng, p):
    return rng.random() < p


def run_baseline(x, rng, loss):
    """Send every reading; the gateway runs the detector."""
    det = EwmaDetector(stuck_n=12)
    alerts, got = [], np.full(len(x), np.nan)
    for i, v in enumerate(x):
        if _lost(rng, loss):
            continue
        got[i] = v
        if det.update(v):
            alerts.append(i)
    return alerts, got, len(x), False


def run_aggregate(x, rng, loss, w=6):
    """Send the mean of every w readings; the gateway runs the detector on the means."""
    det = EwmaDetector(stuck_n=2, warmup=300 // w)
    alerts, got, sent = [], np.full(len(x), np.nan), 0
    for s in range(0, len(x) - w + 1, w):
        sent += 1
        if _lost(rng, loss):
            continue
        m = round(float(np.mean(x[s:s + w])), 2)
        got[s + w - 1] = m
        if det.update(m):
            alerts.append(s + w - 1)
    return alerts, got, sent, False


def run_edge(x, rng, loss, delta=0.5, heartbeat=360, repeat_alert=10):
    """Detect on the node. Send an alert when an anomaly starts (and every 10 samples while it
    lasts, 2 copies each), send-on-delta data when the signal moves, plus an hourly heartbeat."""
    det = EwmaDetector(stuck_n=12)
    alerts, got, sent = [], np.full(len(x), np.nan), 0
    last_sent, last_i, run = None, 0, 0
    for i, v in enumerate(x):
        flagged = det.update(v)
        run = run + 1 if flagged else 0
        if flagged and (run == 1 or run % repeat_alert == 0):
            sent += 2                                   # two copies, no acks on LoRa
            if not (_lost(rng, loss) and _lost(rng, loss)):
                alerts.append(i)
                got[i] = v
            last_sent, last_i = v, i
        elif not flagged and (last_sent is None or abs(v - last_sent) >= delta or i - last_i >= heartbeat):
            sent += 1
            if not _lost(rng, loss):
                got[i] = v
            last_sent, last_i = v, i
    return alerts, got, sent, True


def evaluate(alerts, events, n):
    """Event-level metrics. An event counts as detected if any alert falls in [start, end+GRACE)."""
    alerts = sorted(alerts)
    detected, delays = 0, []
    for s, e, _ in events:
        hit = [a for a in alerts if s <= a < e + GRACE]
        if hit:
            detected += 1
            delays.append((hit[0] - s) * SAMPLE_S)
    in_event = lambda a: any(s <= a < e + GRACE for s, e, _ in events)
    false_bursts, prev = 0, -10 ** 9
    for a in alerts:
        if not in_event(a):
            if a - prev > 30:
                false_bursts += 1
            prev = a
    return detected, len(events), false_bursts, delays


def rmse_hold(x, got):
    """Gateway view of the signal (zero-order hold of received values) versus the true readings."""
    cur, err, cnt = np.nan, 0.0, 0
    for i in range(len(x)):
        if not np.isnan(got[i]):
            cur = got[i]
        if not np.isnan(cur):
            err += (x[i] - cur) ** 2
            cnt += 1
    return float(np.sqrt(err / max(cnt, 1)))


STRATEGIES = {"baseline": run_baseline, "aggregate": run_aggregate, "edge": run_edge}


def simulate(n_nodes=10, days=2, loss=0.05, seed=0, model=None):
    model = model or EnergyModel()
    n = days * DAY
    out = {k: dict(det=0, ev=0, fa=0, delays=[], uplinks=0, energy=0.0, rmse=[]) for k in STRATEGIES}
    for node in range(n_nodes):
        rng = np.random.default_rng([seed, node])
        x, events = make_signal(n, rng)
        for name, fn in STRATEGIES.items():
            r = np.random.default_rng([seed, node, 1])      # same channel luck for every strategy
            alerts, got, sent, on_node = fn(x, r, loss)
            d, ev, fa, delays = evaluate(alerts, events, n)
            o = out[name]
            o["det"] += d; o["ev"] += ev; o["fa"] += fa; o["delays"] += delays
            o["uplinks"] += sent
            o["energy"] += model.node_energy(n, sent, n * SAMPLE_S, on_node_detector=on_node)
            o["rmse"].append(rmse_hold(x, got))
    res = {}
    for name, o in out.items():
        rec = o["det"] / max(o["ev"], 1)
        prec = o["det"] / max(o["det"] + o["fa"], 1)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        e_day = o["energy"] / n_nodes / days
        res[name] = dict(
            uplinks_per_node_day=o["uplinks"] / n_nodes / days,
            energy_j_per_node_day=e_day,
            battery_life_days=model.battery_joules() / e_day,
            recall=rec, precision=prec, f1=f1,
            false_alarms_per_node_day=o["fa"] / n_nodes / days,
            median_delay_s=float(np.median(o["delays"])) if o["delays"] else float("nan"),
            rmse_c=float(np.mean(o["rmse"])),
        )
    return res
