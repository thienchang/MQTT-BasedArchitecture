"""Renders (1) the 3-layer MQTT system architecture (adapted from the
paper's Figure 1) and (2) the simulation program's flowchart, for use in the
Word report and PowerPoint deck (deliverable 5.5 of the task plans)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = "../results/figures"


def _box(ax, xy, w, h, text, fc="#eef2ff", ec="#1e3a8a", fontsize=10):
    box = FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                          linewidth=1.4, edgecolor=ec, facecolor=fc)
    ax.add_patch(box)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=fontsize, wrap=True)
    return box


def _arrow(ax, p1, p2, color="#1e3a8a", style="-|>"):
    arr = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=14,
                           linewidth=1.3, color=color)
    ax.add_patch(arr)


def draw_system_architecture():
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    # Perception layer
    _box(ax, (0.4, 7.3), 9.2, 2.0, "", fc="#fef9c3", ec="#92400e")
    ax.text(0.6, 9.0, "Perception Layer", fontsize=11, fontweight="bold", color="#92400e")
    sensor_labels = ["ESP32 + DHT22\n(Temp/Humidity)", "ESP32 + MH-Z19B\n(CO2)",
                     "ESP32 + MQ-135\n(NH3)", "Feeding\nmanagement node"]
    for i, lbl in enumerate(sensor_labels):
        _box(ax, (0.7 + i * 2.25, 7.6), 2.0, 1.2, lbl, fc="#fffbeb", ec="#92400e", fontsize=8.5)

    for i in range(4):
        _arrow(ax, (1.7 + i * 2.25, 7.6), (1.7 + i * 2.25, 6.6), color="#92400e")

    # Network layer
    _box(ax, (0.4, 4.3), 9.2, 2.1, "", fc="#dbeafe", ec="#1e3a8a")
    ax.text(0.6, 6.1, "Network Layer", fontsize=11, fontweight="bold", color="#1e3a8a")
    _box(ax, (1.0, 4.6), 3.6, 1.3,
         "Mosquitto MQTT Broker\n(Jetson TX1, port 1883)\nTopics: /edv01/temp, /co2, /nh3 ...",
         fc="#eff6ff", ec="#1e3a8a", fontsize=8.5)
    _box(ax, (5.4, 4.6), 3.4, 1.3,
         "QoS 0/1/2 handshake\nRetain flag, session\npersistence", fc="#eff6ff", ec="#1e3a8a",
         fontsize=8.5)
    _arrow(ax, (4.6, 5.25), (5.4, 5.25), color="#1e3a8a")
    _arrow(ax, (5.0, 4.3), (5.0, 3.5), color="#1e3a8a")

    # Application layer
    _box(ax, (0.4, 0.5), 9.2, 2.6, "", fc="#dcfce7", ec="#166534")
    ax.text(0.6, 2.8, "Application Layer", fontsize=11, fontweight="bold", color="#166534")
    _box(ax, (0.8, 1.6), 2.6, 1.0, "Python subscriber\n(paho-mqtt)\nJSON parsing",
         fc="#f0fdf4", ec="#166534", fontsize=8.5)
    _box(ax, (3.7, 1.6), 2.6, 1.0, "GRU anomaly\ndetection model\n18.5 ms/sample",
         fc="#f0fdf4", ec="#166534", fontsize=8.5)
    _box(ax, (6.6, 1.6), 2.6, 1.0, "Local storage\n(JSON / SQLite)\n+ control signal",
         fc="#f0fdf4", ec="#166534", fontsize=8.5)
    _arrow(ax, (3.4, 2.1), (3.7, 2.1), color="#166534")
    _arrow(ax, (6.3, 2.1), (6.6, 2.1), color="#166534")

    ax.set_title("MQTT-based smart livestock housing architecture\n"
                 "(3-layer design, adapted from Ko & Lee, 2025 Figure 1)", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig7_system_architecture.png")
    plt.close(fig)


def draw_simulation_flowchart():
    fig, ax = plt.subplots(figsize=(6.2, 10.5))
    ax.set_xlim(0, 6); ax.set_ylim(0, 19.5); ax.axis("off")

    steps = [
        "Set input parameters:\nN nodes, QoS level,\nmessage size 64B,\npublish interval 1s",
        "Generate per-node publish\ntimestamps (random phase,\nPoisson-like superposition)",
        "Discrete-event M/M/1\nbroker queue simulation\n(service rate mu)",
        "Apply QoS handshake legs\n(0 / 1 / 3 extra ACK legs)\n+ network delay draw",
        "Apply packet-loss model\n(Bernoulli draw per message)",
        "Aggregate run metrics:\navg/max/min latency,\ncollection rate, loss rate",
        "Repeat >= 30 times\nper condition",
        "Compute mean +/- SD\nacross repetitions",
        "Export CSV / Excel\n+ compare vs closed-form\n+ paper (Tables 9 & 10)",
    ]
    y_positions = list(range(len(steps) * 2 - 1, 0, -2))
    box_h = 1.35
    for y, text in zip(y_positions, steps):
        is_decision = "Repeat" in text
        fc = "#fef3c7" if is_decision else "#eef2ff"
        ec = "#92400e" if is_decision else "#1e3a8a"
        _box(ax, (0.6, y - box_h / 2), 4.8, box_h, text, fc=fc, ec=ec, fontsize=9)

    for i in range(len(y_positions) - 1):
        _arrow(ax, (3.0, y_positions[i] - box_h / 2), (3.0, y_positions[i + 1] + box_h / 2))

    # loop-back arrow for the repetition step
    loop_y_top = y_positions[6] - box_h / 2
    loop_y_bottom = y_positions[1] + box_h / 2
    _arrow(ax, (5.5, loop_y_top), (5.5, loop_y_bottom + 0.3), color="#92400e", style="-|>")
    ax.plot([5.5, 5.4], [loop_y_top, loop_y_top], color="#92400e", linewidth=1.3)
    ax.plot([5.5, 5.4], [loop_y_bottom + 0.3, loop_y_bottom + 0.3], color="#92400e", linewidth=1.3)
    ax.text(5.6, (loop_y_top + loop_y_bottom) / 2, "n < 30", rotation=90, fontsize=8, color="#92400e")

    ax.text(3.0, 18.7, "Simulation program flowchart\n(sim_qos.py / sim_scaling.py)",
            ha="center", va="top", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig8_simulation_flowchart.png")
    plt.close(fig)


if __name__ == "__main__":
    draw_system_architecture()
    draw_simulation_flowchart()
    print("Saved fig7_system_architecture.png and fig8_simulation_flowchart.png")
