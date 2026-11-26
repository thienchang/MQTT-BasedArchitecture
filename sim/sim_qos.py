"""Monte-Carlo discrete-event simulation of MQTT QoS 0 / 1 / 2 performance.

Methodology mirrors the paper (Section 4.3 / 5.1): 10 fixed sensor nodes,
64-byte JSON payload, 1 s publish interval, one 60 s measurement window per
trial, repeated >=30 times per QoS level to obtain mean +/- SD.

The broker is modelled as a real single-server FIFO queue (M/M/1) built with
a discrete-event loop -- not sampled from the theoretical waiting-time
formula -- so that the closed-form equations in model_equations.py can be
independently validated against this simulation (compare_analysis.py).
"""
import numpy as np
import pandas as pd

from paper_reference import PUBLISH_INTERVAL_S
from model_equations import QOS_EXTRA_LEGS

N_NODES = 10
SIM_DURATION_S = 60.0
N_REPS = 30

MU_MSGS_PER_S = 28.128          # broker service capacity (from closed-form fit)
D_NET_MEAN_MS, D_NET_SD_MS = 43.0, 6.0     # one-way WiFi transmission + base processing
ACK_LEG_MEAN_MS, ACK_LEG_SD_MS = 47.99, 6.0  # one PUBACK/PUBREC/PUBREL/PUBCOMP leg
PACKET_LOSS_PROB = {0: 0.0210, 1: 0.0050, 2: 0.0000}  # calibrated to Table 9


def _generate_arrivals(n_nodes, duration_s, rng):
    # Nodes are not clock-synchronized: each gets a random phase offset within
    # one publish period, so the 1 Hz streams interleave into a near-Poisson
    # superposition at the broker instead of arriving in lockstep bursts.
    arrivals = []
    for _ in range(n_nodes):
        phase = rng.uniform(0, PUBLISH_INTERVAL_S)
        t = phase
        while t < duration_s:
            t_pub = t + rng.normal(0, 0.02)
            if 0 <= t_pub < duration_s:
                arrivals.append(t_pub)
            t += PUBLISH_INTERVAL_S
    return np.sort(np.array(arrivals))


def _simulate_mm1_queue(arrival_times_s, mu_msgs_per_s, rng):
    n = len(arrival_times_s)
    service_ms = rng.exponential(1000.0 / mu_msgs_per_s, size=n)
    arrival_ms = arrival_times_s * 1000.0
    wait_ms = np.zeros(n)
    finish_prev = 0.0
    for i in range(n):
        start = max(arrival_ms[i], finish_prev)
        wait_ms[i] = start - arrival_ms[i]
        finish_prev = start + service_ms[i]
    return wait_ms, service_ms


def run_one_trial(qos_level, rng):
    arrivals = _generate_arrivals(N_NODES, SIM_DURATION_S, rng)
    n_published = len(arrivals)

    wait_ms, service_ms = _simulate_mm1_queue(arrivals, MU_MSGS_PER_S, rng)
    d_net_ms = np.clip(rng.normal(D_NET_MEAN_MS, D_NET_SD_MS, n_published), 1, None)

    legs = QOS_EXTRA_LEGS[qos_level]
    if legs > 0:
        ack_ms = np.clip(
            rng.normal(ACK_LEG_MEAN_MS, ACK_LEG_SD_MS, size=(n_published, legs)), 1, None
        ).sum(axis=1)
    else:
        ack_ms = np.zeros(n_published)

    latency_ms = d_net_ms + wait_ms + service_ms + ack_ms
    lost_mask = rng.random(n_published) < PACKET_LOSS_PROB[qos_level]
    delivered = latency_ms[~lost_mask]

    return dict(
        qos_level=qos_level,
        n_published=n_published,
        collection_rate=100.0 * (1 - lost_mask.mean()),
        avg_latency=delivered.mean(),
        max_latency=delivered.max(),
        min_latency=delivered.min(),
        packet_loss_rate=100.0 * lost_mask.mean(),
    )


def run_qos_experiment(n_reps=N_REPS, seed=42):
    rng_master = np.random.default_rng(seed)
    rows = []
    for qos in (0, 1, 2):
        for rep in range(n_reps):
            rng = np.random.default_rng(rng_master.integers(0, 2**32 - 1))
            row = run_one_trial(qos, rng)
            row["rep"] = rep
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(df):
    agg = df.groupby("qos_level").agg(
        collection_rate_mean=("collection_rate", "mean"), collection_rate_sd=("collection_rate", "std"),
        avg_latency_mean=("avg_latency", "mean"), avg_latency_sd=("avg_latency", "std"),
        max_latency_mean=("max_latency", "mean"), max_latency_sd=("max_latency", "std"),
        min_latency_mean=("min_latency", "mean"), min_latency_sd=("min_latency", "std"),
        packet_loss_mean=("packet_loss_rate", "mean"), packet_loss_sd=("packet_loss_rate", "std"),
    ).reset_index()
    return agg


if __name__ == "__main__":
    raw = run_qos_experiment()
    summary = summarize(raw)

    raw.to_csv("../results/data/sim_qos_raw.csv", index=False)
    summary.to_csv("../results/data/sim_qos_summary.csv", index=False)

    pd.set_option("display.float_format", lambda x: f"{x:.2f}")
    print(f"QoS Monte-Carlo simulation: {N_REPS} reps x 3 QoS levels, "
          f"{N_NODES} nodes, {SIM_DURATION_S:.0f}s/trial")
    print(summary.to_string(index=False))
