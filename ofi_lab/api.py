"""A small JSON web API for post-trade TCA, built on the Python standard library.

Endpoints
    GET  /health          -> {"status": "ok", "version": ...}
    POST /tca/summary     body {"fills": [...], "group": "strategy" (optional),
                                "trade_date": "2012-06-21" (optional)}
                          -> headline figures, summary by group and by symbol
    POST /tca/orders      same body -> one row per parent order

Each fill is an object with the columns required by ofi_lab.report (order_id, symbol,
side, arrival_mid, price, qty, mid_at_fill; optional liquidity and a grouping field).
Invalid input returns HTTP 400 with the list of problems found.

Run a server:   python -m ofi_lab.api --port 8080
Call it:        ofi_lab.api.request_tca("http://127.0.0.1:8080", fills_df, group="strategy")
"""
from __future__ import annotations
import argparse, json, math, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import pandas as pd
from . import __version__, store
from .report import validate

MAX_BODY = 50 * 1024 * 1024


def _clean(obj):
    """JSON-safe conversion (NaN -> None, numpy scalars -> Python)."""
    if isinstance(obj, dict): return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list): return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (float, np.floating)): return None if math.isnan(obj) else float(obj)
    return obj


def compute(payload: dict, what: str = "summary") -> dict:
    """Core of the API, usable without a server. Raises ValueError on bad input."""
    if not isinstance(payload, dict) or "fills" not in payload:
        raise ValueError("body must be a JSON object with a 'fills' list")
    fills = pd.DataFrame(payload["fills"])
    group = payload.get("group")
    date = str(payload.get("trade_date", "unspecified"))
    if fills.empty: raise ValueError("no fills supplied")
    if group and group not in fills.columns: raise ValueError(f"group column '{group}' not in fills")
    issues = validate(fills)
    if issues: raise ValueError("; ".join(issues))
    con = store.connect()
    store.ingest(con, fills, date, group)
    o = store.orders(con, date)
    if what == "orders":
        return _clean({"trade_date": date, "orders": o.to_dict(orient="records")})
    by_group = store.summary(con, date, "grp" if group else "symbol")
    by_symbol = store.summary(con, date, "symbol")
    return _clean({
        "trade_date": date, "orders": int(len(o)), "notional": float(o["notional"].sum()),
        "is_notional_wtd_bps": float(np.average(o["is_bps"], weights=o["notional"])),
        "summary": by_group.to_dict(orient="records"),
        "by_symbol": by_symbol.to_dict(orient="records")})


class Handler(BaseHTTPRequestHandler):
    server_version = f"ofi_lab-tca/{__version__}"

    def _send(self, code: int, body: dict):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "version": __version__})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        routes = {"/tca/summary": "summary", "/tca/orders": "orders"}
        if self.path not in routes:
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > MAX_BODY:
            return self._send(413 if n > MAX_BODY else 400, {"error": "missing or oversized body"})
        try:
            payload = json.loads(self.rfile.read(n))
            self._send(200, compute(payload, routes[self.path]))
        except json.JSONDecodeError:
            self._send(400, {"error": "body is not valid JSON"})
        except ValueError as e:
            self._send(400, {"error": str(e)})

    def log_message(self, *args):     # keep test output quiet
        pass


def serve(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), Handler)


def request_tca(base_url: str, fills: pd.DataFrame, group: str | None = None,
                trade_date: str | None = None, endpoint: str = "summary", timeout: float = 30) -> dict:
    """Client: send fills to a running TCA service and return the decoded JSON."""
    body = {"fills": json.loads(fills.to_json(orient="records", double_precision=15))}
    if group: body["group"] = group
    if trade_date: body["trade_date"] = trade_date
    req = urllib.request.Request(f"{base_url.rstrip('/')}/tca/{endpoint}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main(argv=None):
    ap = argparse.ArgumentParser(description="Serve the TCA JSON API")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args(argv)
    httpd = serve(a.host, a.port)
    print(f"TCA API listening on http://{a.host}:{a.port}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
