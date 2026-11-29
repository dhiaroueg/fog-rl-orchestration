#!/usr/bin/env python3
"""Interface web : voir comment l'agent distribue les requetes entre les machines.

Lancement (WSL, a la racine du projet, orchestrateur deja demarre) :

    python3 scripts/ui_server.py
    puis ouvrir  http://localhost:8080  dans le navigateur de PC3 (ou --port 8090 si 8080 est pris).

Ce petit serveur n'a besoin d'aucune bibliotheque en plus de Python. Il :
  - relaie Prometheus (/api/prom) : memes donnees que Grafana, redessinees dans la page ;
  - sert la page scripts/ui_page.html (ou scripts/ui/index.html) ;
  - relaie vers l'orchestrateur (/state, /policy, /admin/...) : le navigateur ne parle qu'a ce serveur ;
  - suit en direct le journal logs/decisions.jsonl (une ligne par requete routee) ;
  - lance le generateur de charge (meme commande que make/loadgen) et garde le resume de chaque run ;
  - onglet Admin : scenarios (/api/scenarios), machines et test de leurs interfaces (/api/machines, /api/probe),
    telechargement des CSV (/api/download).

Chaque VM a sa propre interface : python3 scripts/vm_ui.py --vm vm1  (voir docs/runbook.md).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = Path(__file__).resolve().parent / "ui"

DEFAULT_PC = {"fogA": "PC1", "fogB": "PC1", "fogC": "PC2", "fogD": "PC2", "fogE": "PC2", "cloud": "PC3"}
KEEP = ("request_id", "ts", "type", "work_ms", "node", "rejected", "reason", "latency_ms", "deadline_ms", "deadline_met",
        "decision_ms", "fallback", "fallback_reason", "wait_ms", "service_ms", "energy_j", "cost", "policy",
        "rate_rps", "state")


class DecisionTail(threading.Thread):
    """Lit le journal des decisions au fil de l'eau et garde les dernieres lignes en memoire."""

    def __init__(self, path: Path) -> None:
        super().__init__(daemon=True)
        self.path = path
        self.items: deque = deque(maxlen=6000)
        self.seq = 0
        self.last_line_at = 0.0
        self.lock = threading.Lock()

    def run(self) -> None:
        handle, position, buffer = None, 0, ""
        while True:
            try:
                if handle is None:
                    if not self.path.exists():
                        time.sleep(0.5)
                        continue
                    handle = open(self.path, "r", encoding="utf-8", errors="replace")
                    handle.seek(0, 2)  # on ne rejoue pas l'historique
                    position = handle.tell()
                size = self.path.stat().st_size
                if size < position:  # fichier recree ou vide
                    handle.close()
                    handle, position, buffer = None, 0, ""
                    continue
                chunk = handle.read()
                position = handle.tell()
                if not chunk:
                    time.sleep(0.15)
                    continue
                buffer += chunk
                *lines, buffer = buffer.split("\n")
                for line in lines:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    with self.lock:
                        self.seq += 1
                        record = {k: record.get(k) for k in KEEP}
                        record["seq"] = self.seq
                        self.items.append(record)
                        self.last_line_at = time.time()
            except OSError:
                handle = None
                time.sleep(0.5)

    def since(self, after: int, limit: int = 600) -> tuple[int, list]:
        with self.lock:
            fresh = [item for item in self.items if item["seq"] > after]
            if len(fresh) > limit:
                fresh = fresh[-limit:]
            return self.seq, fresh


class Runner:
    """Lance le generateur de charge et garde l'etat du run en cours et l'historique."""

    def __init__(self, orchestrator: str) -> None:
        self.orchestrator = orchestrator
        self.process: subprocess.Popen | None = None
        self.status = {"running": False}
        self.history: list[dict] = []
        self.lock = threading.Lock()

    def start(self, scenario: str, duration: float, seed: int, label: str) -> dict:
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                return {"error": "un run est deja en cours"}
            safe = re.sub(r"[^A-Za-z0-9_.-]", "_", label)
            out = f"results/ui-{safe}-{seed}.csv"
            command = [sys.executable, "-m", "fogrl.loadgen.generator", "--url", self.orchestrator,
                       "--scenario", scenario, "--duration", str(duration), "--seed", str(seed), "--out", out]
            self.process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"})
            self.status = {"running": True, "started": time.time(), "duration": duration, "scenario": scenario,
                           "seed": seed, "label": label, "csv": out, "lines": [], "command": " ".join(command[1:])}
            threading.Thread(target=self._watch, args=(self.process, dict(self.status)), daemon=True).start()
            return {"ok": True, "csv": out}

    def _watch(self, process: subprocess.Popen, meta: dict) -> None:
        collected: list[str] = []
        for line in process.stdout:  # sortie du generateur, ligne par ligne, visible en direct dans l'interface
            collected.append(line.rstrip("\n"))
            with self.lock:
                if self.process is process:
                    self.status["lines"] = collected[-14:]
        process.wait()
        output = "\n".join(collected)
        summary = {}
        for match in re.finditer(r"^\s*([a-z_0-9]+)\s*:\s*(\S+)\s*$", output, re.M):
            try:
                value = float(match.group(2))
                summary[match.group(1)] = None if value != value else value
            except ValueError:
                pass
        count = re.search(r"(\d+) requetes", output)
        with self.lock:
            self.status = {**meta, "running": False, "returncode": process.returncode, "finished": time.time(),
                           "lines": output.strip().splitlines()[-14:]}
            if process.returncode == 0 and summary:
                self.history.append({"label": meta["label"], "seed": meta["seed"], "scenario": meta["scenario"],
                                     "n": int(count.group(1)) if count else None, "csv": meta["csv"],
                                     "summary": summary, "at": time.time()})

    def stop(self) -> None:
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.status)


class App:
    def __init__(self, orchestrator: str, log_path: Path, pc_map: dict, prometheus: str = "http://localhost:9090") -> None:
        self.orchestrator = orchestrator.rstrip("/")
        self.prometheus = prometheus.rstrip("/")
        self.pc_map = pc_map
        self.tail = DecisionTail(log_path)
        self.runner = Runner(self.orchestrator)
        self.log_path = log_path
        self.tail.start()

    def call(self, method: str, path: str, body: dict | None = None, timeout: float = 6.0) -> tuple[int, dict]:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(self.orchestrator + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                return reply.status, json.loads(reply.read() or b"{}")
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read())
            except ValueError:
                detail = {"detail": str(exc)}
            return exc.code, {"error": detail.get("detail", detail)}
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return 503, {"error": f"orchestrateur injoignable : {exc}"}


def prom_range(app: App, query: str, seconds: int, step: int) -> dict:
    """Relaie une requete PromQL (memes donnees que Grafana) vers Prometheus."""

    end = time.time()
    params = urllib.parse.urlencode({"query": query, "start": end - seconds, "end": end, "step": step})
    try:
        with urllib.request.urlopen(f"{app.prometheus}/api/v1/query_range?{params}", timeout=6) as reply:
            return json.loads(reply.read())
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return {"status": "error", "error": f"Prometheus injoignable : {exc}"}


CSV_COLUMNS = ("index", "type", "work_ms", "deadline_ms", "target_s", "policy", "node", "rejected", "reason", "latency_ms",
               "deadline_met", "decision_ms", "fallback", "fallback_reason", "wait_ms", "service_ms", "energy_j", "cost")
NUMERIC = {"index", "work_ms", "deadline_ms", "target_s", "latency_ms", "decision_ms", "wait_ms", "service_ms", "energy_j", "cost"}
BOOLEAN = {"rejected", "deadline_met", "fallback"}


def list_csvs() -> list[dict]:
    """Liste les CSV de results/ (runs du generateur de charge), du plus recent au plus ancien."""

    folder = ROOT / "results"
    items = []
    if folder.is_dir():
        for path in folder.glob("*.csv"):
            try:
                info = path.stat()
            except OSError:
                continue
            items.append({"name": path.name, "size": info.st_size, "mtime": info.st_mtime})
    items.sort(key=lambda item: item["mtime"], reverse=True)
    return items[:200]


def read_csv_columns(name: str, limit: int = 200_000) -> dict:
    """Lit un CSV de results/ et le renvoie en colonnes (compact). Le nom est verifie : pas de chemin."""

    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.csv", name or ""):
        return {"error": "nom de fichier invalide"}
    path = ROOT / "results" / name
    if not path.is_file():
        return {"error": f"{name} introuvable dans results/"}
    columns: dict[str, list] = {}
    count = 0
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            wanted = [c for c in CSV_COLUMNS if c in (reader.fieldnames or [])]
            columns = {c: [] for c in wanted}
            for row in reader:
                if count >= limit:
                    break
                for c in wanted:
                    value = row.get(c, "")
                    if c in NUMERIC:
                        try:
                            number = float(value)
                            columns[c].append(None if number != number else number)
                        except ValueError:
                            columns[c].append(None)
                    elif c in BOOLEAN:
                        columns[c].append(str(value).strip().lower() in ("true", "1"))
                    else:
                        columns[c].append(value or None)
                count += 1
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        return {"error": f"lecture impossible : {exc}"}
    return {"name": name, "n": count, "cols": columns}


def read_yaml_file(path: Path) -> dict:
    try:
        import yaml  # type: ignore

        with path.open(encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}
    except ImportError:
        return {}
    except (OSError, ValueError):
        return {}


def scalar(text: str):
    text = text.split("#", 1)[0].strip().strip("\"'")
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(text.lower(), text)


def mini_two_level(path: Path, top: str) -> dict:
    """Secours sans PyYAML : lit `top:` puis `  nom:` puis `    cle: valeur` (le format de scenarios.yaml / requests.yaml)."""

    out: dict[str, dict] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    inside, name = False, None
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if re.match(rf"^{top}:\s*$", line):
            inside = True
            continue
        if not inside:
            continue
        if re.match(r"^\S", line):
            break
        m = re.match(r"^  ([A-Za-z0-9_]+):\s*(?:#.*)?$", line)
        if m:
            name = m.group(1)
            out[name] = {}
            continue
        m = re.match(r"^    ([A-Za-z0-9_]+):\s*(.*)$", line)
        if m and name:
            out[name][m.group(1)] = scalar(m.group(2))
    return out


def read_scenarios() -> dict:
    """Scenarios de trafic et types de requetes, lus dans configs/ (memes fichiers que le generateur)."""

    scen = read_yaml_file(ROOT / "configs" / "scenarios.yaml").get("scenarios") or mini_two_level(
        ROOT / "configs" / "scenarios.yaml", "scenarios")
    reqs = read_yaml_file(ROOT / "configs" / "requests.yaml").get("requests") or mini_two_level(
        ROOT / "configs" / "requests.yaml", "requests")
    comments = {}
    try:  # le commentaire de fin de ligne decrit chaque scenario
        for line in (ROOT / "configs" / "scenarios.yaml").read_text(encoding="utf-8").splitlines():
            m = re.match(r"^  ([a-z_0-9]+):\s*(?:#\s*(.*))?$", line)
            if m and m.group(2):
                comments[m.group(1)] = m.group(2).strip()
    except OSError:
        pass
    items = [{"name": name, **(spec or {}), "about": comments.get(name, "")} for name, spec in scen.items()]
    types = [{"name": name, **(spec or {})} for name, spec in reqs.items()]
    return {"scenarios": items, "types": types, "yaml": bool(scen), **capacity_info(types)}


POOL_PATH = ROOT / "configs" / "nodes" / "pool6.yaml"


def load_pool() -> list[dict]:
    """Noeuds de configs/nodes/pool6.yaml (id, vm, kind, speed, servers) ; lecture simple si PyYAML manque."""

    pool = read_yaml_file(POOL_PATH).get("nodes")
    if pool:
        return pool
    try:
        blocks = re.split(r"^\s*-\s+id:\s*", POOL_PATH.read_text(encoding="utf-8"), flags=re.M)[1:]
    except OSError:
        return []
    out = []
    for block in blocks:
        node_id = re.match(r"([A-Za-z0-9_]+)", block)
        if not node_id:
            continue
        item: dict = {"id": node_id.group(1)}
        for key in ("vm", "kind", "speed", "servers"):
            m = re.search(rf"^\s+{key}:\s*([^\s#]+)", block, re.M)
            if m:
                item[key] = scalar(m.group(1))
        out.append(item)
    return out


def active_node_ids() -> list[str]:
    """Noeuds de la configuration deployee (configs/deploy/orchestrator.yaml -> configuration -> pool6.yaml)."""

    try:
        name = re.search(r"^configuration:\s*([A-Za-z0-9_]+)", (ROOT / "configs/deploy/orchestrator.yaml").read_text(encoding="utf-8"), re.M)
        text = POOL_PATH.read_text(encoding="utf-8")
    except OSError:
        return []
    if not name:
        return []
    m = re.search(rf"^\s+{name.group(1)}:\s*\[([^\]]*)\]", text, re.M)
    return [x.strip() for x in m.group(1).split(",") if x.strip()] if m else []


def capacity_info(types: list[dict]) -> dict:
    """Debit maximal theorique du fog actif (meme formule que fogrl.config.capacity_rps), pour estimer le debit d'un scenario."""

    weights = sum(float(t.get("weight", 0)) for t in types) or 1.0
    mean_work = sum(float(t.get("weight", 0)) / weights * float(t.get("work_ms", 0)) for t in types)
    active = set(active_node_ids())
    fog = [n for n in load_pool() if (not active or n["id"] in active) and str(n.get("kind", "fog")) != "cloud"]
    if not mean_work or not fog:
        return {"capacity_rps": None, "mean_work_ms": mean_work or None, "active": sorted(active)}
    cap = sum(float(n.get("servers", 1)) * float(n.get("speed", 1)) / mean_work * 1000.0 for n in fog)
    return {"capacity_rps": cap, "mean_work_ms": mean_work, "active": sorted(active)}


VM_TITLES = {"vm1": "PC1 · VM1", "vm2": "PC2 · VM2", "vm3": "PC3 · orchestrateur + cloud"}


def read_machines(app: App) -> dict:
    """Machines du deploiement : noeuds de chaque VM (pool6.yaml) et adresse (deploy/compose.control.yml)."""

    pool = load_pool()
    by_vm: dict[str, list[str]] = {}
    for node in pool:
        by_vm.setdefault(str(node.get("vm") or "vm3"), []).append(str(node["id"]))
    hosts: dict[str, str] = {}
    try:  # ORCH_NODE_URLS=fogA=http://100.x.y.z:8001,...
        text = (ROOT / "deploy" / "compose.control.yml").read_text(encoding="utf-8")
        for node, host in re.findall(r"([A-Za-z0-9_]+)=https?://([^:/\s,\"']+):\d+", text):
            hosts.setdefault(node, host)
    except OSError:
        pass
    machines = []
    for vm, ids in sorted(by_vm.items()):
        host = next((hosts[i] for i in ids if i in hosts), None)
        machines.append({"vm": vm, "title": VM_TITLES.get(vm, vm), "nodes": ids, "host": host, "ui_port": 8100})
    return {"machines": machines, "from_compose": bool(hosts), "pc": app.pc_map}


def probe_vm_ui(host: str, port: int) -> dict:
    """Teste si l'interface d'une VM (scripts/vm_ui.py) repond. Hote et port sont verifies (pas d'URL libre)."""

    if not re.fullmatch(r"[A-Za-z0-9.\-]{1,100}", host or "") or not (1 <= port <= 65535):
        return {"up": False, "error": "adresse invalide"}
    started = time.time()
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/meta", timeout=2.5) as reply:
            meta = json.loads(reply.read())
        return {"up": True, "ms": round((time.time() - started) * 1000), "title": meta.get("title"),
                "nodes": [n.get("id") for n in meta.get("nodes", [])], "read_only": bool(meta.get("read_only"))}
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return {"up": False, "error": str(getattr(exc, "reason", exc))}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # silence
            pass

        def _send(self, status: int, payload, content_type: str = "application/json") -> None:
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # le navigateur a ferme la page

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if not length:
                return {}
            try:
                return json.loads(self.rfile.read(length))
            except ValueError:
                return {}

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            if url.path in ("/", "/index.html"):
                for page in (UI_DIR / "index.html", Path(__file__).resolve().parent / "ui_page.html"):
                    if page.exists():
                        return self._send(200, page.read_bytes(), "text/html; charset=utf-8")
                return self._send(500, "Page introuvable : copiez ui_page.html dans scripts/".encode(), "text/plain; charset=utf-8")
            if url.path == "/api/state":
                status, state = app.call("GET", "/state")
                return self._send(200, {
                    "ok": status == 200, "orch": state if status == 200 else None,
                    "error": None if status == 200 else state.get("error"),
                    "pc": app.pc_map, "run": app.runner.snapshot(), "now": time.time(),
                    "log_exists": app.log_path.exists(), "log_age_s": (time.time() - app.tail.last_line_at)
                    if app.tail.last_line_at else None, "history": app.runner.history[-30:],
                })
            if url.path == "/api/prom":
                q = parse_qs(url.query)
                return self._send(200, prom_range(app, (q.get("query") or [""])[0], int((q.get("seconds") or ["300"])[0]),
                                                  int((q.get("step") or ["5"])[0])))
            if url.path == "/api/scenarios":
                return self._send(200, read_scenarios())
            if url.path == "/api/machines":
                return self._send(200, read_machines(app))
            if url.path == "/api/probe":
                q = parse_qs(url.query)
                try:
                    port = int((q.get("port") or ["8100"])[0])
                except ValueError:
                    port = 0
                return self._send(200, probe_vm_ui((q.get("host") or [""])[0], port))
            if url.path == "/api/download":
                name = (parse_qs(url.query).get("name") or [""])[0]
                path = ROOT / "results" / name
                if not re.fullmatch(r"[A-Za-z0-9_.-]+\.csv", name) or not path.is_file():
                    return self._send(404, {"error": "fichier introuvable"})
                try:
                    body = path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return
            if url.path == "/api/csvs":
                return self._send(200, {"items": list_csvs()})
            if url.path == "/api/csv":
                reply = read_csv_columns((parse_qs(url.query).get("name") or [""])[0])
                return self._send(404 if "error" in reply else 200, reply)
            if url.path == "/api/decisions":
                after = int((parse_qs(url.query).get("after") or ["0"])[0])
                seq, items = app.tail.since(after)
                return self._send(200, {"seq": seq, "items": items})
            self._send(404, {"error": "inconnu"})

        def do_POST(self) -> None:
            url = urlparse(self.path)
            body = self._body()
            if url.path == "/api/policy":
                spec = str(body.get("spec", "least_connections"))
                status, reply = app.call("POST", "/policy", {"spec": spec})
                return self._send(status, reply)
            if url.path == "/api/reset":
                status, reply = app.call("POST", "/admin/reset", {"seed": int(body.get("seed", 1001)),
                                                                  "reset_workers": True}, timeout=20)
                return self._send(status, reply)
            if url.path == "/api/node":
                node, action = str(body.get("id", "")), str(body.get("action", ""))
                if action not in ("fail", "recover"):
                    return self._send(400, {"error": "action inconnue"})
                status, reply = app.call("POST", f"/admin/nodes/{node}/{action}")
                return self._send(status, reply)
            if url.path == "/api/policy-fault":
                status, reply = app.call("POST", "/admin/policy-fault", {"mode": str(body.get("mode", "none"))})
                return self._send(status, reply)
            if url.path == "/api/run":
                label = str(body.get("label") or "run")
                reply = app.runner.start(str(body.get("scenario", "medium")), float(body.get("duration", 60)),
                                         int(body.get("seed", 1001)), label)
                return self._send(409 if "error" in reply else 200, reply)
            if url.path == "/api/stop":
                app.runner.stop()
                return self._send(200, {"ok": True})
            self._send(404, {"error": "inconnu"})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--orchestrator", default="http://localhost:9000")
    parser.add_argument("--log", default="logs/decisions.jsonl", help="journal des decisions de l'orchestrateur")
    parser.add_argument("--prometheus", default="http://localhost:9090")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--pc", nargs="*", default=[], help="noeud=machine, ex. fogA=PC1 fogC=PC2 cloud=PC3")
    args = parser.parse_args()
    pc_map = dict(DEFAULT_PC)
    pc_map.update(dict(item.split("=", 1) for item in args.pc))
    log_path = Path(args.log)
    if not log_path.is_absolute():
        log_path = ROOT / log_path
    app = App(args.orchestrator, log_path, pc_map, args.prometheus)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"Interface : http://localhost:{args.port}   (orchestrateur : {args.orchestrator} ; journal : {log_path})",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
