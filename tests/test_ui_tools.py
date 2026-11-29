"""Interfaces web (scripts/ui_server.py, scripts/vm_ui.py) : fonctions de lecture de la configuration et de Prometheus."""

import importlib.util
import sys
from pathlib import Path

import pytest

from fogrl.config import capacity_rps, load_nodes, load_requests

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ui_server = load_script("ui_server")
vm_ui = load_script("vm_ui")
POOL = ROOT / "configs" / "nodes" / "pool6.yaml"


def test_vm_ui_parse_prom_reads_labels_and_values():
    text = '# HELP x\nfog_requests_total{node="fogA",type="light",outcome="ok"} 12\nfog_up 1\nbad line\n'
    rows = vm_ui.parse_prom(text)
    assert ("fog_requests_total", {"node": "fogA", "type": "light", "outcome": "ok"}, 12.0) in rows
    assert ("fog_up", {}, 1.0) in rows
    assert len(rows) == 2


def test_vm_ui_quantile_interpolates_like_prometheus():
    edges = [10.0, 20.0, 40.0, float("inf")]
    counts = [0.0, 10.0, 10.0, 10.0]  # toutes les valeurs entre 10 et 20
    assert vm_ui.quantile_from_buckets(edges, counts, 0.5) == pytest.approx(15.0)
    assert vm_ui.quantile_from_buckets(edges, [0, 0, 0, 0], 0.5) is None


def test_vm_ui_selects_only_nodes_of_the_deployed_configuration():
    active = vm_ui.read_configuration(POOL, "n4")
    assert active == ["fogA", "fogB", "fogC", "cloud"]
    assert vm_ui.read_configuration(POOL, "inconnue") is None
    vm1 = [n["id"] for n in vm_ui.read_nodes(POOL, "vm1") if n["id"] in active]
    assert vm1 == ["fogA", "fogB"]


def test_ui_server_capacity_matches_the_project_formula(monkeypatch):
    # meme resultat avec et sans PyYAML (lecture simple de secours)
    profiles, configurations = load_nodes(POOL)
    fog = [p for p in profiles if p.node_id in configurations["n4"] and not p.is_cloud]
    expected = capacity_rps(fog, load_requests(ROOT / "configs" / "requests.yaml"))
    with_yaml = ui_server.read_scenarios()
    assert with_yaml["capacity_rps"] == pytest.approx(expected)
    monkeypatch.setattr(ui_server, "read_yaml_file", lambda path: {})
    without_yaml = ui_server.read_scenarios()
    assert without_yaml["capacity_rps"] == pytest.approx(expected)
    assert without_yaml["scenarios"] == with_yaml["scenarios"]
    assert without_yaml["types"] == with_yaml["types"]


def test_ui_server_machines_group_nodes_by_vm(monkeypatch):
    class App:
        pc_map = {}

    machines = {m["vm"]: m["nodes"] for m in ui_server.read_machines(App())["machines"]}
    assert machines["vm1"][:2] == ["fogA", "fogB"] and machines["vm3"] == ["cloud"]
    monkeypatch.setattr(ui_server, "read_yaml_file", lambda path: {})
    assert {m["vm"]: m["nodes"] for m in ui_server.read_machines(App())["machines"]} == machines


@pytest.mark.parametrize("host", ["", "a b", "http://x", "x/y", "x;y", "h" * 200])
def test_ui_server_probe_refuses_free_form_addresses(host):
    assert ui_server.probe_vm_ui(host, 8100) == {"up": False, "error": "adresse invalide"}
    assert ui_server.probe_vm_ui("localhost", 0)["up"] is False
