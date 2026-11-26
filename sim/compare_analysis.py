"""Problem 4 (P4 in the task plans): reconcile the three data sources --
paper (Ko & Lee, 2025), closed-form equations, and Monte-Carlo simulation --
for both research questions (QoS performance, node-count scalability),
compute cross-validation error, run the network-coefficient / threshold
analysis, and render all report/slide charts.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_reference import TABLE9_QOS, TABLE10_SCALING, RESPONSIVENESS_THRESHOLD_MS
from model_equations import (
    fit_qos_latency_model, fit_node_latency_model, fit_packet_loss_model,
    node_latency_model, packet_loss_model, find_threshold_node_count,
    network_degradation_coefficient,
)

FIG_DIR = "../results/figures"
DATA_DIR = "../results/data"
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.grid": True,
                      "grid.alpha": 0.3})
COLORS = {"Paper": "#1b1b1b", "Closed-form": "#2563eb", "Simulation": "#dc2626"}


def pct_err(pred, obs):
    return 100.0 * (pred - obs) / obs


# ---------------------------------------------------------------------------
# Problem 2: QoS comparison
# ---------------------------------------------------------------------------
def build_qos_comparison():
    sim_summary = pd.read_csv(f"{DATA_DIR}/sim_qos_summary.csv")
    qos_fit = fit_qos_latency_model()

    rows = []
    for i, qos in enumerate(qos_fit["qos_levels"]):
        paper = TABLE9_QOS[qos]
        sim = sim_summary.loc[sim_summary.qos_level == qos].iloc[0]
        rows.append(dict(
            qos_level=qos,
            paper_latency=paper["avg_latency"][0], paper_latency_sd=paper["avg_latency"][1],
            closed_form_latency=qos_fit["predicted"][i],
            sim_latency=sim["avg_latency_mean"], sim_latency_sd=sim["avg_latency_sd"],
            paper_collection_rate=paper["collection_rate"][0],
            sim_collection_rate=sim["collection_rate_mean"],
            paper_packet_loss=paper["packet_loss"][0],
            sim_packet_loss=sim["packet_loss_mean"],
            err_closedform_vs_paper_pct=pct_err(qos_fit["predicted"][i], paper["avg_latency"][0]),
            err_sim_vs_paper_pct=pct_err(sim["avg_latency_mean"], paper["avg_latency"][0]),
            err_sim_vs_closedform_pct=pct_err(sim["avg_latency_mean"], qos_fit["predicted"][i]),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(f"{DATA_DIR}/comparison_qos.csv", index=False)
    return df, qos_fit


# ---------------------------------------------------------------------------
# Problem 3: node-scaling comparison
# ---------------------------------------------------------------------------
def build_scaling_comparison():
    sim_summary = pd.read_csv(f"{DATA_DIR}/sim_scaling_summary.csv")
    node_fit = fit_node_latency_model()
    plr_fit = fit_packet_loss_model(node_fit["mu_msgs_per_s"])

    rows = []
    for i, n in enumerate(node_fit["nodes"]):
        paper = TABLE10_SCALING[n]
        sim = sim_summary.loc[sim_summary.n_nodes == n].iloc[0]
        cf_latency = node_fit["predicted"][i]
        cf_loss = plr_fit["predicted"][i]
        rows.append(dict(
            n_nodes=n,
            paper_latency=paper["avg_latency"][0], paper_latency_sd=paper["avg_latency"][1],
            closed_form_latency=cf_latency,
            sim_latency=sim["avg_latency_mean"], sim_latency_sd=sim["avg_latency_sd"],
            paper_packet_loss=paper["packet_loss"][0], closed_form_packet_loss=cf_loss,
            sim_packet_loss=sim["packet_loss_mean"],
            paper_pct_over_200ms=paper["pct_over_200ms"][0],
            sim_pct_over_200ms=sim["pct_over_200ms_mean"],
            paper_collection_rate=paper["collection_rate"][0],
            sim_collection_rate=sim["collection_rate_mean"],
            err_closedform_vs_paper_pct=pct_err(cf_latency, paper["avg_latency"][0]),
            err_sim_vs_paper_pct=pct_err(sim["avg_latency_mean"], paper["avg_latency"][0]),
            err_sim_vs_closedform_pct=pct_err(sim["avg_latency_mean"], cf_latency),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(f"{DATA_DIR}/comparison_scaling.csv", index=False)
    return df, node_fit, plr_fit


# ---------------------------------------------------------------------------
# Network-coefficient / threshold analysis
# ---------------------------------------------------------------------------
def network_coefficient_analysis(node_fit):
    nodes_grid = np.arange(1, 25)
    coeff = network_degradation_coefficient(node_fit["l_fixed_ms"], node_fit["mu_msgs_per_s"], nodes_grid)
    threshold_n = find_threshold_node_count(node_fit["l_fixed_ms"], node_fit["mu_msgs_per_s"],
                                             RESPONSIVENESS_THRESHOLD_MS)
    df = pd.DataFrame({"n_nodes": nodes_grid, "dL_dN_ms_per_node": coeff})
    df.to_csv(f"{DATA_DIR}/network_coefficient.csv", index=False)
    return df, threshold_n


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def chart_qos_latency(qos_df):
    fig, ax = plt.subplots(figsize=(6, 4))
    x = qos_df.qos_level
    ax.errorbar(x, qos_df.paper_latency, yerr=qos_df.paper_latency_sd, marker="o",
                label="Paper (Table 9)", color=COLORS["Paper"], capsize=4)
    ax.plot(x, qos_df.closed_form_latency, marker="s", linestyle="--",
            label="Closed-form model", color=COLORS["Closed-form"])
    ax.errorbar(x, qos_df.sim_latency, yerr=qos_df.sim_latency_sd, marker="^",
                linestyle=":", label="Monte-Carlo simulation", color=COLORS["Simulation"], capsize=4)
    ax.set_xticks(x); ax.set_xticklabels([f"QoS {q}" for q in x])
    ax.set_ylabel("Average latency (ms)")
    ax.set_title("MQTT average latency by QoS level (N=10 nodes)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig1_qos_latency.png")
    plt.close(fig)


def chart_qos_packet_loss(qos_df):
    fig, ax = plt.subplots(figsize=(6, 4))
    width = 0.35
    x = np.arange(len(qos_df))
    ax.bar(x - width / 2, qos_df.paper_packet_loss, width, label="Paper", color=COLORS["Paper"])
    ax.bar(x + width / 2, qos_df.sim_packet_loss, width, label="Simulation", color=COLORS["Simulation"])
    ax.set_xticks(x); ax.set_xticklabels([f"QoS {q}" for q in qos_df.qos_level])
    ax.set_ylabel("Packet loss rate (%)")
    ax.set_title("Packet loss rate by QoS level")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig2_qos_packet_loss.png")
    plt.close(fig)


def chart_scaling_latency(scaling_df, threshold_n):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = scaling_df.n_nodes
    ax.errorbar(x, scaling_df.paper_latency, yerr=scaling_df.paper_latency_sd, marker="o",
                label="Paper (Table 10)", color=COLORS["Paper"], capsize=4)
    n_grid = np.linspace(1, 22, 200)
    node_fit = fit_node_latency_model()
    ax.plot(n_grid, node_latency_model(n_grid, node_fit["l_fixed_ms"], node_fit["mu_msgs_per_s"]),
            linestyle="--", label="Closed-form (M/M/1)", color=COLORS["Closed-form"])
    ax.errorbar(x, scaling_df.sim_latency, yerr=scaling_df.sim_latency_sd, marker="^",
                linestyle=":", label="Monte-Carlo simulation", color=COLORS["Simulation"], capsize=4)
    ax.axhline(RESPONSIVENESS_THRESHOLD_MS, color="gray", linestyle="-.", linewidth=1,
               label=f"{RESPONSIVENESS_THRESHOLD_MS:.0f} ms responsiveness threshold")
    ax.axvline(threshold_n, color="orange", linestyle=":", linewidth=1.5,
               label=f"Predicted threshold N*={threshold_n:.1f}")
    ax.set_xlabel("Number of sensor nodes"); ax.set_ylabel("Average latency (ms)")
    ax.set_title("Average latency vs. number of sensor nodes (QoS 1)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig3_scaling_latency.png")
    plt.close(fig)


def chart_scaling_packet_loss(scaling_df):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = scaling_df.n_nodes
    ax.plot(x, scaling_df.paper_packet_loss, marker="o", label="Paper", color=COLORS["Paper"])
    ax.plot(x, scaling_df.closed_form_packet_loss, marker="s", linestyle="--",
            label="Closed-form (Erlang loss)", color=COLORS["Closed-form"])
    ax.plot(x, scaling_df.sim_packet_loss, marker="^", linestyle=":",
            label="Simulation", color=COLORS["Simulation"])
    ax.set_xlabel("Number of sensor nodes"); ax.set_ylabel("Packet loss rate (%)")
    ax.set_title("Packet loss rate vs. number of sensor nodes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig4_scaling_packet_loss.png")
    plt.close(fig)


def chart_scaling_throughput_and_over200(scaling_df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = scaling_df.n_nodes

    axes[0].plot(x, x, marker="o", linestyle="--", label="Ideal (N x 1 Hz)", color="gray")
    sim_summary = pd.read_csv(f"{DATA_DIR}/sim_scaling_summary.csv")
    axes[0].plot(x, sim_summary.throughput_mean, marker="^", label="Simulation (delivered msgs/s)",
                 color=COLORS["Simulation"])
    axes[0].set_xlabel("Number of sensor nodes"); axes[0].set_ylabel("Throughput (msgs/s)")
    axes[0].set_title("Delivered throughput vs. node count")
    axes[0].legend(fontsize=8)

    axes[1].bar(x - 0.4, scaling_df.paper_pct_over_200ms, width=0.4, label="Paper", color=COLORS["Paper"])
    axes[1].bar(x, scaling_df.sim_pct_over_200ms, width=0.4, label="Simulation", color=COLORS["Simulation"])
    axes[1].set_xlabel("Number of sensor nodes"); axes[1].set_ylabel("% messages > 200 ms")
    axes[1].set_title("Responsiveness violation rate vs. node count")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig5_scaling_throughput_over200.png")
    plt.close(fig)


def chart_network_coefficient(coeff_df, threshold_n):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(coeff_df.n_nodes, coeff_df.dL_dN_ms_per_node, color="#7c3aed")
    ax.axvline(threshold_n, color="orange", linestyle=":", linewidth=1.5,
               label=f"Threshold N*={threshold_n:.1f}")
    ax.axvline(15, color="gray", linestyle="--", linewidth=1, label="Paper's observed knee (N=15)")
    ax.set_xlabel("Number of sensor nodes"); ax.set_ylabel("dL/dN (ms per additional node)")
    ax.set_title("Network degradation coefficient (closed-form)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig6_network_coefficient.png")
    plt.close(fig)


if __name__ == "__main__":
    qos_df, qos_fit = build_qos_comparison()
    scaling_df, node_fit, plr_fit = build_scaling_comparison()
    coeff_df, threshold_n = network_coefficient_analysis(node_fit)

    chart_qos_latency(qos_df)
    chart_qos_packet_loss(qos_df)
    chart_scaling_latency(scaling_df, threshold_n)
    chart_scaling_packet_loss(scaling_df)
    chart_scaling_throughput_and_over200(scaling_df)
    chart_network_coefficient(coeff_df, threshold_n)

    with pd.ExcelWriter(f"{DATA_DIR}/ket_qua_mo_phong_MQTT.xlsx") as writer:
        qos_df.to_csv(f"{DATA_DIR}/_tmp.csv")  # noop to keep flake quiet
        qos_df.to_excel(writer, sheet_name="So_sanh_QoS", index=False)
        scaling_df.to_excel(writer, sheet_name="So_sanh_So_node", index=False)
        coeff_df.to_excel(writer, sheet_name="He_so_mang", index=False)
        pd.read_csv(f"{DATA_DIR}/sim_qos_raw.csv").to_excel(writer, sheet_name="Raw_QoS_30runs", index=False)
        pd.read_csv(f"{DATA_DIR}/sim_scaling_raw.csv").to_excel(writer, sheet_name="Raw_Scaling_30runs", index=False)
    import os
    os.remove(f"{DATA_DIR}/_tmp.csv")

    print("=== QoS comparison (Problem 2) ===")
    print(qos_df[["qos_level", "paper_latency", "closed_form_latency", "sim_latency",
                   "err_closedform_vs_paper_pct", "err_sim_vs_paper_pct"]].to_string(index=False))

    print("\n=== Node-scaling comparison (Problem 3) ===")
    print(scaling_df[["n_nodes", "paper_latency", "closed_form_latency", "sim_latency",
                       "err_closedform_vs_paper_pct", "err_sim_vs_paper_pct"]].to_string(index=False))

    print(f"\nPredicted responsiveness threshold (closed-form): N* = {threshold_n:.2f} nodes "
          f"(paper observes degradation onset between N=15 and N=20)")
    print("\nAll figures written to results/figures/, all data written to results/data/")
