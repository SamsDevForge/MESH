# SPDX-License-Identifier: Apache-2.0
"""Local HTTP interface for the R1 mathematical illustration."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from urllib.parse import parse_qs, urlsplit

from .models.mesh_r1 import Parameters, Scenario, simulate


def demo_series(query):
    fields = {name: values[0] for name, values in parse_qs(
        query, strict_parsing=True, keep_blank_values=True, max_num_fields=10).items()}
    u, v, b, g, alpha, beta = (float(fields[name]) for name in ("u", "v", "b", "g", "alpha", "beta"))
    d, horizon = int(fields["d"]), int(fields["horizon"])
    if not 0 <= d <= 100 or not 1 <= horizon <= 2000:
        raise ValueError("Use a delay from 0 to 100 and a horizon from 1 to 2000.")
    history = tuple(float(value.strip()) for value in fields["history"].split(","))
    scenario = Scenario(Parameters(u, v, b, g, alpha, beta, d), history, float(fields["e0"]), horizon)
    result = simulate(scenario)
    return {"p": result.p.tolist(), "e": result.e.tolist()}


class DemoHandler(BaseHTTPRequestHandler):
    def send_content(self, status, content_type, content):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path == "/":
            self.send_content(200, "text/html; charset=utf-8",
                              files("mesh_sim").joinpath("demo.html").read_bytes())
        elif request.path == "/trajectory":
            try:
                result = demo_series(request.query)
            except (KeyError, ValueError, OverflowError) as error:
                self.send_content(400, "application/json", json.dumps({"error": str(error)}).encode("utf-8"))
            else:
                self.send_content(200, "application/json", json.dumps(result, allow_nan=False).encode("utf-8"))
        else:
            self.send_error(404)


def serve(port):
    with ThreadingHTTPServer(("127.0.0.1", port), DemoHandler) as server:
        print(f"Open http://127.0.0.1:{server.server_port} in your browser. Ctrl+C stops the demo.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
