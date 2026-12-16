"""Run the full experiment and write results/results.json, results/results.csv and results/summary.png."""
import csv, json, sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
from wsn_edge.simulate import simulate, STRATEGIES
from wsn_edge.lora import EnergyModel

SEEDS = range(5)
OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

def main():
    runs = [simulate(n_nodes=10, days=2, loss=0.05, seed=s) for s in SEEDS]
    metrics = list(runs[0]["baseline"].keys())
    summary = {name: {m: (float(np.nanmean([r[name][m] for r in runs])),
                          float(np.nanstd([r[name][m] for r in runs]))) for m in metrics}
               for name in STRATEGIES}
    m = EnergyModel()
    meta = dict(seeds=len(list(SEEDS)), nodes=10, days=2, sample_interval_s=10, packet_loss=0.05,
                airtime_ms=round(m.airtime * 1000, 2), energy_per_uplink_mj=round(m.e_uplink * 1000, 2))
    json.dump({"meta": meta, "mean_std": summary}, open(OUT / "results.json", "w"), indent=2)
    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strategy"] + [f"{k}_{s}" for k in metrics for s in ("mean", "std")])
        for name in STRATEGIES:
            w.writerow([name] + [round(v, 4) for k in metrics for v in summary[name][k]])
    plot(summary)
    print(json.dumps(meta))
    for name in STRATEGIES:
        print(name, {k: round(v[0], 3) for k, v in summary[name].items()})

def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(STRATEGIES)
    panels = [("uplinks_per_node_day", "Uplinks per node per day"),
              ("battery_life_days", "Estimated battery life (days)"),
              ("recall", "Event recall"),
              ("median_delay_s", "Median detection delay (s)")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    for ax, (key, title) in zip(axes, panels):
        ax.bar(names, [summary[n][key][0] for n in names], yerr=[summary[n][key][1] for n in names],
               color=["#888", "#c9a227", "#2a7f62"], capsize=3)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "summary.png", dpi=160)

if __name__ == "__main__":
    main()
