"""Reference data digitized from Ko & Lee (2025), Sensors 25, 7186.

Table 9 - QoS comparison (10 active nodes, 64 B payload, 1 s publish interval).
Table 10 - Node-scaling experiment (QoS 1, 64 B payload, 1 s publish interval, 60 s window).
"""

# Table 9: QoS level -> (data collection rate %, avg latency ms, max latency ms,
#                        min latency ms, packet loss rate %), mean +/- SD
TABLE9_QOS = {
    0: dict(collection_rate=(97.8, 0.6), avg_latency=(95.0, 5.2), max_latency=(132.0, 7.0),
            min_latency=(80.0, 4.5), packet_loss=(2.10, 0.5)),
    1: dict(collection_rate=(99.2, 0.3), avg_latency=(150.2, 6.4), max_latency=(185.0, 8.5),
            min_latency=(140.0, 5.0), packet_loss=(0.50, 0.2)),
    2: dict(collection_rate=(99.9, 0.6), avg_latency=(240.4, 8.1), max_latency=(310.0, 10.5),
            min_latency=(220.0, 7.0), packet_loss=(0.00, 0.0)),
}

# Table 10: node count -> (avg latency ms, data collection rate %, packet loss rate %,
#                           pct messages over 200 ms, total data sent KB/min), mean +/- SD
TABLE10_SCALING = {
    1:  dict(avg_latency=(152.0, 5.8),  collection_rate=(99.2, 0.3), packet_loss=(0.5, 0.2),
             pct_over_200ms=(0.3, 0.1),  data_sent_kb_min=64),
    5:  dict(avg_latency=(160.8, 6.1),  collection_rate=(99.0, 0.3), packet_loss=(0.6, 0.3),
             pct_over_200ms=(0.5, 0.2),  data_sent_kb_min=320),
    10: dict(avg_latency=(169.6, 7.5),  collection_rate=(98.8, 0.4), packet_loss=(0.8, 0.4),
             pct_over_200ms=(0.9, 0.3),  data_sent_kb_min=640),
    15: dict(avg_latency=(196.3, 9.2),  collection_rate=(98.1, 0.7), packet_loss=(1.2, 0.7),
             pct_over_200ms=(6.4, 1.5),  data_sent_kb_min=960),
    20: dict(avg_latency=(238.7, 11.4), collection_rate=(96.8, 1.1), packet_loss=(3.1, 1.1),
             pct_over_200ms=(18.2, 2.5), data_sent_kb_min=1280),
}

# Table 1: qualitative protocol comparison
TABLE1_PROTOCOLS = {
    "RS-485":   dict(physical="Wired (Serial)", scalability="Low", latency="Medium",
                      maintenance="High (cabling)", pattern="Master-Slave (polling)", fit="Low"),
    "Modbus RTU": dict(physical="Wired (RS-485 based)", scalability="Moderate", latency="Low",
                        maintenance="Moderate", pattern="Master-Slave", fit="Moderate"),
    "HTTP (WiFi)": dict(physical="Wired or Wireless", scalability="High", latency="Low",
                         maintenance="Moderate", pattern="Client-Server", fit="Moderate"),
    "MQTT":     dict(physical="Wireless (WiFi based)", scalability="High (Broker-based)",
                      latency="High (Low-latency)", maintenance="Low (lightweight)",
                      pattern="Publish/Subscribe", fit="High"),
}

PUBLISH_INTERVAL_S = 1.0
MESSAGE_SIZE_BYTES = 64
RESPONSIVENESS_THRESHOLD_MS = 200.0
NODE_THRESHOLD = 15
