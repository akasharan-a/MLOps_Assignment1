"""
Simple HTML dashboard renderer for live API metrics and recent request logs.
"""


def render_dashboard_html(metrics, logs):
    """Build the HTML page displaying API metrics cards, endpoint counts, and logs."""
    endpoint_rows = "".join(
        f"<tr><td>{ep}</td><td>{cnt}</td></tr>"
        for ep, cnt in sorted(metrics["requests_by_endpoint"].items())
    ) or "<tr><td colspan='2'>No requests yet</td></tr>"

    log_rows = "".join(
        f"<tr>"
        f"<td>{entry['timestamp']}</td>"
        f"<td>{entry['method']}</td>"
        f"<td>{entry['path']}</td>"
        f"<td>{entry['status_code']}</td>"
        f"<td>{entry['latency_ms']} ms</td>"
        f"</tr>"
        for entry in list(logs)[:20]
    ) or "<tr><td colspan='5'>No logs yet</td></tr>"

    pred_0 = metrics["predictions_by_class"].get("0", 0)
    pred_1 = metrics["predictions_by_class"].get("1", 0)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta http-equiv="refresh" content="5">
  <title>API Metrics & Logs Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #1e222a; color: #e5e9f0; }}
    h1 {{ margin-bottom: 4px; }}
    .sub {{ color: #9aa5b1; margin-top: 0; font-size: 14px; }}
    .cards {{ display: flex; gap: 16px; flex-wrap: wrap; margin: 20px 0; }}
    .card {{ background: #2b303b; padding: 16px 20px; border-radius: 8px; min-width: 160px; }}
    .card .label {{ font-size: 12px; color: #9aa5b1; text-transform: uppercase; }}
    .card .val {{ font-size: 26px; font-weight: bold; margin-top: 6px; }}
    table {{ width: 100%; border-collapse: collapse; background: #2b303b; margin-top: 10px; }}
    th, td {{
      padding: 8px 12px;
      border-bottom: 1px solid #3c4250;
      text-align: left;
      font-size: 14px;
    }}
    th {{ background: #343a46; }}
    h2 {{ margin-top: 28px; }}
  </style>
</head>
<body>
  <h1>Heart Disease API — Metrics &amp; Logs Dashboard</h1>
  <p class="sub">Auto-refreshes every 5 seconds | JSON endpoints: /metrics &amp; /logs</p>

  <div class="cards">
    <div class="card">
      <div class="label">Total Requests</div>
      <div class="val">{metrics['total_requests']}</div>
    </div>
    <div class="card">
      <div class="label">Avg Latency</div>
      <div class="val">{metrics['average_latency_ms']} ms</div>
    </div>
    <div class="card">
      <div class="label">Error Requests</div>
      <div class="val">{metrics['error_requests']}</div>
    </div>
    <div class="card">
      <div class="label">Predictions (0 / 1)</div>
      <div class="val">{pred_0} / {pred_1}</div>
    </div>
  </div>

  <h2>Requests by Endpoint</h2>
  <table>
    <thead><tr><th>Endpoint</th><th>Count</th></tr></thead>
    <tbody>{endpoint_rows}</tbody>
  </table>

  <h2>Recent Request Logs (latest 20)</h2>
  <table>
    <thead><tr><th>Timestamp</th><th>Method</th><th>Path</th><th>Status</th><th>Latency</th></tr></thead>
    <tbody>{log_rows}</tbody>
  </table>
</body>
</html>"""
