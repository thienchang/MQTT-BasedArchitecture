"""Closed-form (analytical) latency/throughput equations for the two research
problems in scope:

  Problem 2 - MQTT performance across QoS levels (0 / 1 / 2)
  Problem 3 - System responsiveness as the number of sensor nodes grows

Both models are derived from first principles (M/M/1 queueing + MQTT handshake
mechanics) and then calibrated against the published measurements in
Ko & Lee (2025) Tables 9 and 10 so they can later be used to validate the
Monte-Carlo simulation in sim_qos.py / sim_scaling.py.
"""
import numpy as np
from scipy.optimize import curve_fit

from paper_reference import TABLE9_QOS, TABLE10_SCALING, PUBLISH_INTERVAL_S

# ---------------------------------------------------------------------------
# Problem 2: QoS closed-form latency model
# ---------------------------------------------------------------------------
# MQTT handshake message counts per QoS level (protocol semantics):
#   QoS 0 : PUBLISH                                   -> 1 message,  0 extra legs
#   QoS 1 : PUBLISH + PUBACK                           -> 2 messages, 1 extra leg
#   QoS 2 : PUBLISH + PUBREC + PUBREL + PUBCOMP        -> 4 messages, 3 extra legs
# Each extra leg costs one additional one-way network+processing delay (delta).
# L(QoS) = Base + extra_legs(QoS) * delta
QOS_EXTRA_LEGS = {0: 0, 1: 1, 2: 3}


def qos_latency_model(qos_level, base_ms, delta_ms):
    legs = np.array([QOS_EXTRA_LEGS[q] for q in np.atleast_1d(qos_level)])
    return base_ms + legs * delta_ms


def fit_qos_latency_model():
    qos_levels = sorted(TABLE9_QOS.keys())
    legs = np.array([QOS_EXTRA_LEGS[q] for q in qos_levels], dtype=float)
    observed = np.array([TABLE9_QOS[q]["avg_latency"][0] for q in qos_levels])

    # Linear least squares: observed = base + legs * delta
    A = np.vstack([np.ones_like(legs), legs]).T
    (base_ms, delta_ms), *_ = np.linalg.lstsq(A, observed, rcond=None)
    predicted = qos_latency_model(qos_levels, base_ms, delta_ms)
    pct_error = 100 * (predicted - observed) / observed
    return dict(base_ms=base_ms, delta_ms=delta_ms, qos_levels=qos_levels,
                observed=observed, predicted=predicted, pct_error=pct_error)


# ---------------------------------------------------------------------------
# Problem 3: node-scaling closed-form latency / throughput / loss model
# ---------------------------------------------------------------------------
# M/M/1 broker queue: each of N nodes publishes at rate lambda (1 Hz).
# Aggregate arrival rate at the broker: Lambda(N) = N * lambda
# Utilisation: rho(N) = Lambda(N) / mu      (mu = broker service capacity, msg/s)
# Mean queueing wait (M/M/1):  Wq(N) = rho / (mu * (1 - rho)) = N / (mu * (mu - N))
# Total latency:  L(N) = L_fixed + Wq(N) * 1000   [ms], valid for N < mu
def node_queueing_delay_ms(n_nodes, mu_msgs_per_s, lam=1.0 / PUBLISH_INTERVAL_S):
    n = np.atleast_1d(np.asarray(n_nodes, dtype=float))
    rho = n * lam / mu_msgs_per_s
    rho = np.clip(rho, 0, 0.999)
    wq_s = rho / (mu_msgs_per_s * (1 - rho))
    return wq_s * 1000.0


def node_latency_model(n_nodes, l_fixed_ms, mu_msgs_per_s):
    return l_fixed_ms + node_queueing_delay_ms(n_nodes, mu_msgs_per_s)


def fit_node_latency_model():
    nodes = sorted(TABLE10_SCALING.keys())
    observed = np.array([TABLE10_SCALING[n]["avg_latency"][0] for n in nodes])

    def model(n, l_fixed, mu):
        return node_latency_model(n, l_fixed, mu)

    popt, _ = curve_fit(model, nodes, observed, p0=[140.0, 23.0], maxfev=20000)
    l_fixed_ms, mu_msgs_per_s = popt
    predicted = node_latency_model(nodes, *popt)
    pct_error = 100 * (predicted - observed) / observed
    return dict(l_fixed_ms=l_fixed_ms, mu_msgs_per_s=mu_msgs_per_s, nodes=nodes,
                observed=observed, predicted=predicted, pct_error=pct_error)


def find_threshold_node_count(l_fixed_ms, mu_msgs_per_s, threshold_ms=200.0,
                               n_max=29.99):
    n_grid = np.linspace(0.01, min(n_max, mu_msgs_per_s - 0.01), 20000)
    latencies = node_latency_model(n_grid, l_fixed_ms, mu_msgs_per_s)
    idx = np.searchsorted(latencies, threshold_ms)
    return n_grid[idx] if idx < len(n_grid) else float("nan")


# Packet-loss model: baseline wireless-channel loss + M/M/1/K finite-buffer
# blocking probability (Erlang loss formula), using the SAME broker service
# rate mu fitted from the latency model, so both equations share one
# congestion state rho(N) = N*lambda/mu (the common "network coefficient").
def _erlang_block_prob(rho, k_buffer):
    rho = np.clip(rho, 1e-6, 0.9999)
    return (1 - rho) * rho ** k_buffer / (1 - rho ** (k_buffer + 1))


def packet_loss_model(n_nodes, base_pct, k_buffer, scale, mu_msgs_per_s,
                       lam=1.0 / PUBLISH_INTERVAL_S):
    n = np.atleast_1d(np.asarray(n_nodes, dtype=float))
    rho = n * lam / mu_msgs_per_s
    return base_pct + scale * _erlang_block_prob(rho, k_buffer) * 100


def fit_packet_loss_model(mu_msgs_per_s):
    nodes = np.array(sorted(TABLE10_SCALING.keys()), dtype=float)
    observed = np.array([TABLE10_SCALING[n]["packet_loss"][0] for n in nodes])

    def model(n, base_pct, k_buffer, scale):
        return packet_loss_model(n, base_pct, k_buffer, scale, mu_msgs_per_s)

    popt, _ = curve_fit(model, nodes, observed, p0=[0.4, 3.0, 1.0], maxfev=20000)
    base_pct, k_buffer, scale = popt
    predicted = model(nodes, *popt)
    pct_error = 100 * (predicted - observed) / observed
    return dict(base_pct=base_pct, k_buffer=k_buffer, scale=scale,
                mu_msgs_per_s=mu_msgs_per_s, nodes=nodes, observed=observed,
                predicted=predicted, pct_error=pct_error)


# "Network coefficient" (he so mang): local slope of latency degradation,
# i.e. dL/dN evaluated at the paper's operating points, used in Problem 3's
# responsiveness-degradation analysis (P2.4 / P4.4 of the task plans).
def network_degradation_coefficient(l_fixed_ms, mu_msgs_per_s, n_nodes):
    n = np.atleast_1d(np.asarray(n_nodes, dtype=float))
    h = 1e-3
    return (node_latency_model(n + h, l_fixed_ms, mu_msgs_per_s) -
            node_latency_model(n - h, l_fixed_ms, mu_msgs_per_s)) / (2 * h)


if __name__ == "__main__":
    qos_fit = fit_qos_latency_model()
    print("=== QoS closed-form latency model ===")
    print(f"L(QoS) = {qos_fit['base_ms']:.2f} + legs(QoS) * {qos_fit['delta_ms']:.2f}  [ms]")
    for q, obs, pred, err in zip(qos_fit['qos_levels'], qos_fit['observed'],
                                  qos_fit['predicted'], qos_fit['pct_error']):
        print(f"  QoS{q}: observed={obs:.1f} ms, predicted={pred:.1f} ms, error={err:+.2f}%")

    node_fit = fit_node_latency_model()
    print("\n=== Node-scaling closed-form latency model (M/M/1) ===")
    print(f"L(N) = {node_fit['l_fixed_ms']:.2f} + N / (mu*(mu-N)) * 1000, "
          f"mu = {node_fit['mu_msgs_per_s']:.3f} msg/s")
    for n, obs, pred, err in zip(node_fit['nodes'], node_fit['observed'],
                                  node_fit['predicted'], node_fit['pct_error']):
        print(f"  N={n:>2}: observed={obs:.1f} ms, predicted={pred:.1f} ms, error={err:+.2f}%")

    thr = find_threshold_node_count(node_fit['l_fixed_ms'], node_fit['mu_msgs_per_s'])
    print(f"\nPredicted threshold node count for 200ms responsiveness: N* = {thr:.2f}")

    plr_fit = fit_packet_loss_model(node_fit['mu_msgs_per_s'])
    print("\n=== Node-scaling closed-form packet-loss model (M/M/1/K Erlang loss) ===")
    print(f"PLR(N) = {plr_fit['base_pct']:.3f} + {plr_fit['scale']:.3f} * "
          f"ErlangB(rho(N), K={plr_fit['k_buffer']:.2f}) * 100  [%], "
          f"rho(N)=N/{node_fit['mu_msgs_per_s']:.2f}")
    for n, obs, pred, err in zip(plr_fit['nodes'], plr_fit['observed'],
                                  plr_fit['predicted'], plr_fit['pct_error']):
        print(f"  N={int(n):>2}: observed={obs:.2f}%, predicted={pred:.2f}%, error={err:+.2f}%")
