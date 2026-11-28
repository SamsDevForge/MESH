import csv
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlencode

from mesh_sim.demo import demo_series


def test_cli_smoke_and_demo_match(tmp_path):
    config = Path(__file__).parents[1] / "configurations" / "s0-smoke.toml"
    out = tmp_path / "study"
    subprocess.run([sys.executable, "-m", "mesh_sim", "run", "--config", str(config),
                    "--out", str(out)], check=True)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["proposition"] == "MESH-P04"
    with (out / "trajectories.csv").open(newline="") as source:
        reference = [row for row in csv.DictReader(source) if row["case"] == "delay_index"]
    response = demo_series(urlencode(dict(u=-1, v=-1, b=2, g=2, alpha=0.25, beta=0.5, d=2,
                                         history="0.2,0.7,0.5", e0=0.5, horizon=140)))
    assert response == {state: [float(row[state]) for row in reference] for state in ("p", "e")}
    subprocess.run([sys.executable, "-m", "mesh_sim", "analyze", "--run", str(out)], check=True)
    figures = out / "figures"
    assert len(list(figures.glob("*.png"))) == len(list(figures.glob("*.pdf"))) == 6
    assert (figures / "manifest.json").is_file()
