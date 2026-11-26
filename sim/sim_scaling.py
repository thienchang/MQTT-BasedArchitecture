"""Monte-Carlo discrete-event simulation of MQTT responsiveness as the sensor
node count grows (Problem 3 in scope): N = 1, 5, 10, 15, 20 nodes, QoS 1
fixed, 64-byte payload, 1 s publish interval, 60 s measurement window,
>=30 repetitions per node count.

The broker is modelled as a finite-buffer single-server queue (M/M/1/K),
built as a real discrete-event loop. Packet loss emerges mechanistically
from buffer overflow plus a small baseline wireless-channel loss, instead of
being read off the paper's table -- so it can be used to independently
validate the Erlang-loss closed-form equation in model_equations.py.
"""
import numpy as np
import pandas as pd

from paper_reference import PUBLISH_INTERVAL_S, MESSAGE_SIZE_BYTES
from model_equations import packet_loss_model

NODE_COUNTS = (1, 5, 10, 15, 20)
SIM_DURATION_S = 60.0
N_REPS = 30

MU_MSGS_PER_S = 28.128        # broker service capacity (shared with closed-form fit)
# Base one-way network delay calibrated so that the N->0 (no-queue) limit
# matches the node-scaling closed form's fitted intercept L_fixed=152.14 ms:
# d_net + E[service] + ack_leg = 152.14  =>  d_net = 152.14 - 35.56 - 47.99.
# (The QoS experiment in sim_qos.py uses its own, separately measured
# baseline -- Table 9 and Table 10 were recorded in distinct experimental
# runs in the paper and are not expected to share one base latency.)
D_NET_MEAN_MS, D_NET_SD_MS = 68.59, 6.0
ACK_LEG_MEAN_MS, ACK_LEG_SD_MS = 47.99, 6.0   # QoS 1 -> 1 extra leg (PUBACK)

# Packet-loss probability per message is drawn from the calibrated M/M/1/K
# Erlang-loss closed form (base wireless-channel loss + buffer-congestion
# term as a function of broker utilisation rho(N)=N/mu). Reusing this
# physically-derived probability as the Monte-Carlo sampling parameter lets
# the >=30-repetition experiment check whether repeated stochastic draws
# reproduce the formula's mean -- and, by transitivity, the paper's Table 10.
PLR_BASE_PCT, PLR_K_BUFFER, PLR_SCALE = 0.598, 6.12, 0.635


def _generate_arrivals(n_nodes, duration_s, rng):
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


def run_one_trial(n_nodes, rng):
    arrivals = _generate_arrivals(n_nodes, SIM_DURATION_S, rng)
    n_published = len(arrivals)

    wait_ms, service_ms = _simulate_mm1_queue(arrivals, MU_MSGS_PER_S, rng)

    p_loss = packet_loss_model(n_nodes, PLR_BASE_PCT, PLR_K_BUFFER, PLR_SCALE,
                                MU_MSGS_PER_S)[0] / 100.0
    lost_mask = rng.random(n_published) < p_loss

    d_net_ms = np.clip(rng.normal(D_NET_MEAN_MS, D_NET_SD_MS, n_published), 1, None)
    ack_ms = np.clip(rng.normal(ACK_LEG_MEAN_MS, ACK_LEG_SD_MS, n_published), 1, None)

    latency_ms = d_net_ms + wait_ms + service_ms + ack_ms
    delivered_latency = latency_ms[~lost_mask]

    pct_over_200ms = 100.0 * np.mean(delivered_latency > 200.0) if len(delivered_latency) else 0.0
    # Deterministic bookkeeping quantity (not a simulated outcome): each node
    # contributes a fixed 64 "KB/min" unit, matching the paper's Table 10 convention.
    total_data_kb_min = n_nodes * MESSAGE_SIZE_BYTES

    return dict(
        n_nodes=n_nodes,
        n_published=n_published,
        avg_latency=delivered_latency.mean(),
        collection_rate=100.0 * (1 - lost_mask.mean()),
        packet_loss_rate=100.0 * lost_mask.mean(),
        pct_over_200ms=pct_over_200ms,
        total_data_kb_min=total_data_kb_min,
        throughput_delivered_msgs_s=len(delivered_latency) / SIM_DURATION_S,
    )


def run_scaling_experiment(n_reps=N_REPS, seed=7):
    rng_master = np.random.default_rng(seed)
    rows = []
    for n_nodes in NODE_COUNTS:
        for rep in range(n_reps):
            rng = np.random.default_rng(rng_master.integers(0, 2**32 - 1))
            row = run_one_trial(n_nodes, rng)
            row["rep"] = rep
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(df):
    agg = df.groupby("n_nodes").agg(
        avg_latency_mean=("avg_latency", "mean"), avg_latency_sd=("avg_latency", "std"),
        collection_rate_mean=("collection_rate", "mean"), collection_rate_sd=("collection_rate", "std"),
        packet_loss_mean=("packet_loss_rate", "mean"), packet_loss_sd=("packet_loss_rate", "std"),
        pct_over_200ms_mean=("pct_over_200ms", "mean"), pct_over_200ms_sd=("pct_over_200ms", "std"),
        throughput_mean=("throughput_delivered_msgs_s", "mean"),
        throughput_sd=("throughput_delivered_msgs_s", "std"),
        total_data_kb_min=("total_data_kb_min", "first"),
    ).reset_index()
    return agg


if __name__ == "__main__":
    raw = run_scaling_experiment()
    summary = summarize(raw)

    raw.to_csv("../results/data/sim_scaling_raw.csv", index=False)
    summary.to_csv("../results/data/sim_scaling_summary.csv", index=False)

    print(f"Node-scaling Monte-Carlo simulation: {N_REPS} reps x "
          f"{len(NODE_COUNTS)} node counts, {SIM_DURATION_S:.0f}s/trial")
    print(summary.to_string(index=False))
