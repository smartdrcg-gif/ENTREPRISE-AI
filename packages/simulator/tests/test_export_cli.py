import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from ea_sim.cli import main
from ea_sim.config import load_config
from ea_sim.engine import simulate
from ea_sim.export import export
from sim_helpers import CONFIGS, with_changes

SALES = "canonical/sales_line.parquet"


def _hashes(folder: Path) -> dict[str, str]:
    return {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path.name != "metadata.json"
    }


def _metadata(folder: Path) -> dict:
    content = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    content.pop("generated_at")
    return content


def test_same_seed_same_files_other_seed_other_data(short_config, tmp_path):
    config = with_changes(short_config, months=8)
    first = export(simulate(config), tmp_path / "a", csv=True)
    second = export(simulate(config), tmp_path / "b", csv=True)
    assert _hashes(first) == _hashes(second)
    assert _metadata(first) == _metadata(second)
    other = export(simulate(with_changes(config, seed=43)), tmp_path / "c")
    assert _hashes(other)[SALES] != _hashes(first)[SALES]


def test_cli_generate_and_report(tmp_path):
    data = yaml.safe_load((CONFIGS / "distribution_pme.yaml").read_text(encoding="utf-8"))
    data["months"] = 8
    data["economy"]["fx_shocks"] = []
    config = tmp_path / "court.yaml"
    config.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    assert main(["generate", "--config", str(config), "--out", str(tmp_path)]) == 0
    folder = tmp_path / "SIM-0001"
    schema = pq.read_schema(folder / SALES)
    assert schema.field("date").type == pa.date32()
    stamp = pq.read_schema(folder / "canonical" / "timesheet.parquet").field("start_at").type
    assert stamp.tz == "UTC"
    metadata = _metadata(folder)
    assert metadata["synthetic"] is True and metadata["seed"] == 42
    graph = json.loads((folder / "ground_truth" / "causal_graph.json").read_text(encoding="utf-8"))
    assert all(e["source"] in graph["nodes"] for e in graph["edges"])

    report = tmp_path / "check.html"
    assert main(["report", "--data", str(folder), "--out", str(report)]) == 0
    html = report.read_text(encoding="utf-8")
    assert "Données synthétiques" in html and "__" not in html.split("<script>")[0]


def test_cli_reports_bad_config(tmp_path, capsys):
    assert main(["generate", "--config", str(tmp_path / "absent.yaml")]) == 1
    assert "Erreur" in capsys.readouterr().err


def test_industry_profile_runs():
    config = with_changes(
        load_config(CONFIGS / "industrie_moyenne.yaml"), months=12, economy__fx_shocks=[]
    )
    tables = simulate(config).tables
    assert len(tables["employees"]) == 140
    assert len(tables["ground_truth_anomalies"]) == 25
