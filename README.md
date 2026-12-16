# Energy-aware edge anomaly detection for LoRa wireless sensor networks

A Python simulation that asks one practical question: **if a battery sensor node checks its own
readings and only transmits when something changes or goes wrong, how much battery does it save,
and does it still catch the faults?**

I compare three ways a node can report temperature-like data over a LoRa link:

| Strategy | What the node sends | Where anomalies are detected |
|---|---|---|
| `baseline` | Every reading (every 10 s) | Gateway |
| `aggregate` | The mean of every 6 readings (every 60 s) | Gateway |
| `edge` | Only alerts, changes of 0.5 °C or more, and an hourly heartbeat | On the node |

The on-node detector is small: an exponentially weighted moving average (EWMA) z-score plus a
"stuck sensor" rule. It keeps only a small set of scalar state, so it is suitable for a small microcontroller.

## Results

10 nodes x 2 days x 5 random seeds, 5 % packet loss. Mean over seeds.

| | Uplinks / node / day | Energy (J / node / day) | Est. battery life (days) | Event recall | Precision | Median delay | Signal error (RMSE, °C) |
|---|---|---|---|---|---|---|---|
| baseline | 8640 | 108.3 | 219 | 0.98 | 1.00 | 0 s | 0.04 |
| aggregate | 1440 | 23.0 | 1031 | 0.42 | 0.81 | 175 s | 0.25 |
| **edge** | **291** | **9.7** | **2459** | **0.98** | **1.00** | **0 s** | 0.26 |

The experiment script generates `results/summary.png` alongside the machine-readable result files.

What this shows:

- Edge reporting sends about 97 % fewer packets than sending everything and about 80 % fewer than
  simple averaging.
- Estimated node energy drops by about 91 % compared with the baseline, so battery life is about 11x longer.
- It keeps the same event detection as the baseline (recall 0.98). Plain averaging hides short spikes
  and misses more than half of the events.
- The price is a small loss of signal detail (RMSE about 0.26 °C), because the gateway only sees values
  when they change by 0.5 °C or more.

## Important limits (please read)

- **This is a simulation, not a hardware experiment.** The signal is synthetic (daily cycle plus
  correlated noise plus injected spikes, level shifts and stuck-sensor faults).
- The energy numbers come from a simple model with typical datasheet-style values (see
  `src/wsn_edge/lora.py`). They are assumptions, not measurements. LoRa airtime is computed with the
  Semtech formula (56.6 ms for a 21-byte frame at SF7 / 125 kHz).
- Battery life ignores self-discharge, temperature and radio retries, so use it to compare strategies
  with each other, not as a real-world prediction.
- The `aggregate` baseline reuses the same detector settings and is not tuned. A tuned aggregator
  would do better than 0.42 recall.
- Packet loss is random and independent. Real LoRa links have bursts and collisions.

## Run it

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v   # 6 tests
python run_experiment.py                  # about 10 s, writes results/
```

Outputs: `results/results.json`, `results/results.csv`, `results/summary.png`. All random seeds are
fixed, so you get the same numbers.

## Project layout

```
src/wsn_edge/lora.py       LoRa airtime and node energy model
src/wsn_edge/detector.py   EWMA z-score + stuck-sensor detector
src/wsn_edge/simulate.py   Signal generator, three strategies, evaluation
run_experiment.py          Runs everything and makes the figure
tests/test_core.py         Unit tests
```

## How events are scored

An injected fault is "detected" if at least one alert arrives between its start and 60 samples (10 min)
after its end. An alert outside every such window is a false alarm (alerts within 30 samples of each
other count once). Precision = detected / (detected + false alarms). Delay is time from fault start
to the first alert.

## Reproducibility and references

The airtime calculation follows Semtech's LoRa modem design guidance (AN1200.13). The
simulation's default SF7 / 125 kHz / 21-byte PHY frame evaluates to 56.58 ms using the
implemented formula. Semtech's LoRa/LoRaWAN overview provides background on spreading
factors, bandwidth and time-on-air: [Semtech LoRa® and LoRaWAN® (AN1200.86)](https://www.semtech.com/uploads/technology/LoRa/lora-and-lorawan.pdf).

The experiment is deterministic for the configured seeds. Re-running `python run_experiment.py`
regenerates the JSON/CSV metrics and the summary figure. The reported energy and battery-life
figures remain model estimates under the assumptions documented above; they are not measured
battery performance.

## Future work

- Replace the synthetic signal with a real dataset (for example the Intel Berkeley Lab sensor data).
- Measure real energy on an ESP32 or STM32 node with an SX127x radio and a current meter.
- Try other detectors (median filter, tiny autoencoder) and adaptive send-on-delta thresholds.
- Add collisions and duty-cycle limits for many nodes.

## Cite

See `CITATION.cff`. License: MIT.
