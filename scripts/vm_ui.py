#!/usr/bin/env python3
"""Interface web d'UNE machine (VM) : ce que ses noeuds recoivent et leur etat, en direct.

A lancer sur chaque machine, a cote des conteneurs (aucune bibliotheque a installer : Python seul).

    python3 scripts/vm_ui.py --vm vm1          # PC1 : fogA et fogB
    python3 scripts/vm_ui.py --vm vm2          # PC2 : fogC
    python3 scripts/vm_ui.py --vm vm3          # PC3 : cloud
    puis ouvrir  http://<adresse de la machine>:8100  (Tailscale : le nom ou l'IP 100.x de la machine)

Les noeuds de la machine sont lus dans configs/nodes/pool6.yaml (colonnes ``vm`` et ``port``).
Pour des noeuds ailleurs : ``--nodes fogA=http://localhost:8001,fogB=http://localhost:8002``.

Ce serveur interroge chaque worker toutes les secondes (GET /state, /metrics, /recent) et garde 1 heure
d'historique en memoire ; la page ne parle qu'a lui. Les boutons de panne (Couper / Retablir / Remise a zero)
appellent /admin/* du worker ; ``--read-only`` les desactive.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).resolve().with_name("vm_ui_page.html")
HISTORY = 3600  # echantillons gardes (1 s chacun)
TYPES = ("light", "medium", "heavy")
VM_NAMES = {"vm1": "PC1 · VM1", "vm2": "PC2 · VM2", "vm3": "PC3 · même machine que l'orchestrateur"}


# ------------------------------------------------------------------ lecture de la liste des noeuds


def read_configuration(nodes_file: Path, name: str) -> list[str] | None:
    """Noeuds actifs de la configuration `name` (ex. n4 : fogA, fogB, fogC, cloud) ; None si introuvable."""

    try:
        text = nodes_file.read_text(encoding="utf-8")
    except OSError:
        return None
    inside = False
    for line in text.splitlines():
        line = line.split("#", 1)[0].rstrip()
        if re.match(r"^configurations:\s*$", line):
            inside = True
            continue
        if inside:
            m = re.match(r"^\s+([A-Za-z0-9_]+):\s*\[([^\]]*)\]", line)
            if m and m.group(1) == name:
                return [x.strip() for x in m.group(2).split(",") if x.strip()]
            if line and not line.startswith(" "):
                break
    return None


def read_nodes(nodes_file: Path, vm: str) -> list[dict]:
    """Noeuds de la machine ``vm``. PyYAML si present, sinon lecture simple (champs a plat suffisent)."""

    text = nodes_file.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        raw = yaml.safe_load(text)["nodes"]
        items = [{k: v for k, v in n.items() if not isinstance(v, dict)} for n in raw]
    except Exception:  # noqa: BLE001 - repli sans dependance
        items, cur = [], None
        for line in text.splitlines():
            line = line.split("#", 1)[0].rstrip()
            m = re.match(r"\s*-\s+id:\s*(\S+)", line)
            if m:
                cur = {"id": m.group(1)}
                items.append(cur)
                continue
            m = re.match(r"\s+([a-z_0-9]+):\s*([^\s{][^{]*)$", line)
            if m and cur is not None:
                val: object = m.group(2).strip()
                try:
                    val = float(val) if "." in val else int(val)  # type: ignore[arg-type]
                except ValueError:
                    pass
                cur[m.group(1)] = val
    return [n for n in items if str(n.get("vm")) == vm]


# ------------------------------------------------------------------ lecture de Prometheus (format texte)

_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+)")
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_prom(text: str) -> list[tuple[str, dict, float]]:
    out = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        out.append((m.group(1), dict(_LABEL.findall(m.group(2) or "")), value))
    return out


def quantile_from_buckets(edges: list[float], counts: list[float], q: float) -> float | None:
    """``counts`` cumules par borne ``edges`` (la derniere vaut +inf) ; interpolation lineaire (comme Prometheus)."""

    total = counts[-1] if counts else 0.0
    if total <= 0:
        return None
    rank = q * total
    prev_edge, prev_count = 0.0, 0.0
    for edge, count in zip(edges, counts):
        if count >= rank:
            if math.isinf(edge):
                return prev_edge
            span = count - prev_count
            return edge if span <= 0 else prev_edge + (edge - prev_edge) * (rank - prev_count) / span
        prev_edge, prev_count = edge, count
    return prev_edge


# ------------------------------------------------------------------ echantillonnage


def http_json(url: str, timeout: float = 1.5, method: str = "GET"):
    req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_text(url: str, timeout: float = 1.5) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


class NodeFeed:
    """Un worker : dernier etat, historique, requetes recentes, evenements."""

    def __init__(self, meta: dict, url: str) -> None:
        self.meta = meta
        self.url = url.rstrip("/")
        self.lock = threading.Lock()
        self.samples: deque = deque(maxlen=HISTORY)
        self.recent: deque = deque(maxlen=800)
        self.recent_seq = 0
        self.recent_supported: bool | None = None
        self.recent_retry = 0.0
        self.info: dict = {}
        self.info_at = 0.0
        self.error = ""
        self.last_ok = 0.0
        self.prev_available: bool | None = None
        self.prev_reachable: bool | None = None
        self.edges: list[float] = []

    def poll(self, events: deque) -> None:
        now = time.time()
        sample: dict = {"t": now, "ok": False}
        try:
            if now - self.info_at > 30:
                self.info = http_json(self.url + "/info")
                self.info_at = now
            state = http_json(self.url + "/state")
            prom = parse_prom(http_text(self.url + "/metrics"))
            sample.update(ok=True, state=state, prom=self._digest(prom))
            self.last_ok, self.error = now, ""
        except (urllib.error.URLError, OSError, ValueError) as exc:
            self.error = str(getattr(exc, "reason", exc))
        with self.lock:
            self.samples.append(sample)
        reachable = sample["ok"]
        available = sample.get("state", {}).get("available") if reachable else None
        if self.prev_reachable is not None and reachable != self.prev_reachable:
            events.append({"t": now, "node": self.meta["id"], "kind": "up" if reachable else "unreachable",
                           "text": "de nouveau joignable" if reachable else "injoignable : " + (self.error or "pas de réponse")})
        if reachable and self.prev_available is not None and available != self.prev_available:
            events.append({"t": now, "node": self.meta["id"], "kind": "up" if available else "down",
                           "text": "remis en service" if available else self._down_text(sample)})
        self.prev_reachable = reachable
        if reachable:
            self.prev_available = available
            self._poll_recent(now)

    @staticmethod
    def _down_text(sample: dict) -> str:
        batt = sample.get("state", {}).get("battery_fraction")
        if batt is not None and batt < 0.35:
            return f"hors service : batterie simulée épuisée ({batt * 100:.0f} %), redémarre après recharge, ou panne injectée"
        return "hors service : panne injectée (bouton Rétablir) ou arrêt du nœud"

    def _poll_recent(self, now: float) -> None:
        if self.recent_supported is False and now < self.recent_retry:
            return
        try:
            data = http_json(f"{self.url}/recent?after={self.recent_seq}&limit=300")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:  # worker plus ancien : pas de liste de requetes
                self.recent_supported, self.recent_retry = False, now + 60
            return
        except (urllib.error.URLError, OSError, ValueError):
            return
        self.recent_supported = True
        with self.lock:
            for item in data.get("items", []):
                self.recent.append(item)
            self.recent_seq = max(self.recent_seq, int(data.get("seq", 0)))

    def _digest(self, prom: list) -> dict:
        """Compteurs utiles, compacts : requetes par type et issue, histogrammes service / attente."""

        req: dict = {}
        svc = {t: {"sum": 0.0, "count": 0.0, "b": {}} for t in TYPES}
        wait = {"sum": 0.0, "count": 0.0, "b": {}}
        for name, labels, value in prom:
            if name == "fog_worker_requests_total":
                req.setdefault(labels.get("type", "?"), {})[labels.get("outcome", "?")] = value
            elif name.startswith("fog_worker_service_seconds"):
                slot = svc.get(labels.get("type", ""))
                if slot is None:
                    continue
                if name.endswith("_sum"):
                    slot["sum"] = value
                elif name.endswith("_count"):
                    slot["count"] = value
                elif name.endswith("_bucket"):
                    slot["b"][labels["le"]] = value
            elif name.startswith("fog_worker_wait_seconds"):
                if name.endswith("_sum"):
                    wait["sum"] = value
                elif name.endswith("_count"):
                    wait["count"] = value
                elif name.endswith("_bucket"):
                    wait["b"][labels["le"]] = value
        if not self.edges and wait["b"]:
            self.edges = sorted((float("inf") if k == "+Inf" else float(k)) for k in wait["b"])

        def arr(buckets: dict) -> list[float]:
            out = []
            for e in self.edges:
                key = "+Inf" if math.isinf(e) else next((k for k in buckets if k != "+Inf" and float(k) == e), None)
                out.append(buckets.get(key, 0.0) if key is not None else 0.0)
            return out

        return {
            "req": req,
            "svc": {t: {"sum": v["sum"], "count": v["count"], "b": arr(v["b"])} for t, v in svc.items()},
            "wait": {"sum": wait["sum"], "count": wait["count"], "b": arr(wait["b"])},
        }


class HostFeed:
    """Mesures de la machine elle-meme (Linux : /proc)."""

    def __init__(self) -> None:
        self.samples: deque = deque(maxlen=HISTORY)
        self.prev_cpu: tuple[float, float] | None = None
        self.prev_net: tuple[float, float, float] | None = None
        self.hostname = socket.gethostname()

    def poll(self) -> None:
        now = time.time()
        s: dict = {"t": now}
        try:
            fields = [float(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
            idle, total = fields[3] + fields[4], sum(fields)
            if self.prev_cpu and total > self.prev_cpu[1]:
                s["cpu"] = max(0.0, min(1.0, 1.0 - (idle - self.prev_cpu[0]) / (total - self.prev_cpu[1])))
            self.prev_cpu = (idle, total)
            mem = {k: float(v.split()[0]) for k, v in (l.split(":", 1) for l in Path("/proc/meminfo").read_text().splitlines())}
            s["mem_total_mb"] = mem["MemTotal"] / 1024.0
            s["mem_used_mb"] = (mem["MemTotal"] - mem.get("MemAvailable", mem.get("MemFree", 0.0))) / 1024.0
            s["load1"] = float(Path("/proc/loadavg").read_text().split()[0])
            s["uptime_s"] = float(Path("/proc/uptime").read_text().split()[0])
            rx = tx = 0.0
            for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
                name, data = line.split(":", 1)
                if name.strip() == "lo":
                    continue
                cols = data.split()
                rx, tx = rx + float(cols[0]), tx + float(cols[8])
            if self.prev_net:
                dt = max(now - self.prev_net[2], 1e-6)
                s["rx_bps"], s["tx_bps"] = max(0.0, (rx - self.prev_net[0]) / dt), max(0.0, (tx - self.prev_net[1]) / dt)
            self.prev_net = (rx, tx, now)
            s["cpus"] = os.cpu_count() or 1
        except (OSError, ValueError, KeyError, IndexError):
            s["unsupported"] = True  # pas Linux : pas de mesures machine
        self.samples.append(s)


class Hub:
    def __init__(self, vm: str, feeds: list[NodeFeed], interval: float, read_only: bool) -> None:
        self.vm, self.feeds, self.interval, self.read_only = vm, feeds, interval, read_only
        self.host = HostFeed()
        self.events: deque = deque(maxlen=200)
        self.started = time.time()

    def loop(self) -> None:
        while True:
            t0 = time.time()
            threads = [threading.Thread(target=f.poll, args=(self.events,), daemon=True) for f in self.feeds]
            for t in threads:
                t.start()
            self.host.poll()
            for t in threads:
                t.join(timeout=4)
            time.sleep(max(0.05, self.interval - (time.time() - t0)))

    # ---------------------------------------------------------- vues JSON

    def meta(self) -> dict:
        return {
            "vm": self.vm,
            "title": VM_NAMES.get(self.vm, self.vm),
            "hostname": self.host.hostname,
            "read_only": self.read_only,
            "started": self.started,
            "now": time.time(),
            "nodes": [
                {**{k: v for k, v in f.meta.items()}, "url": f.url, "recent_supported": f.recent_supported}
                for f in self.feeds
            ],
        }

    def _latest(self, f: NodeFeed) -> dict:
        with f.lock:
            last = f.samples[-1] if f.samples else None
            last_ok = next((s for s in reversed(f.samples) if s["ok"]), None)
        out = {"id": f.meta["id"], "reachable": bool(last and last["ok"]), "error": f.error,
               "last_ok_age_s": (time.time() - f.last_ok) if f.last_ok else None, "info": f.info}
        if last_ok:
            out["state"] = last_ok["state"]
            req = last_ok["prom"]["req"]
            tot = {t: dict(v) for t, v in req.items()}
            out["received"] = tot
        return out

    def overview(self) -> dict:
        host = next((s for s in reversed(self.host.samples) if "cpu" in s or "unsupported" in s), {})
        return {"now": time.time(), "nodes": [self._latest(f) for f in self.feeds], "host": host}

    def history(self, window: float) -> dict:
        now = time.time()
        res: dict = {"now": now, "window": window, "nodes": {}, "host": self._host_hist(now - window), "events": list(self.events)[-60:]}
        for f in self.feeds:
            with f.lock:
                rows = [s for s in f.samples if s["t"] >= now - window - 12]
            res["nodes"][f.meta["id"]] = self._series(f, rows, now - window)
        return res

    def _host_hist(self, since: float) -> dict:
        rows = [s for s in self.host.samples if s["t"] >= since and not s.get("unsupported")]
        keys = ("cpu", "mem_used_mb", "mem_total_mb", "load1", "rx_bps", "tx_bps", "uptime_s", "cpus")
        out = {"t": [round(s["t"], 2) for s in rows]}
        for k in keys:
            out[k] = [s.get(k) for s in rows]
        return out

    def _series(self, f: NodeFeed, rows: list, since: float) -> dict:
        edges = f.edges or []
        cols = {k: [] for k in ("t", "up", "available", "queue_ms", "cpu", "in_flight", "battery", "power_w",
                                "energy_dyn", "energy_idle", "rate", "rej_full", "rej_down",
                                "svc_mean", "svc_p95", "wait_mean", "wait_p95", "svc_light", "svc_medium", "svc_heavy",
                                "rate_light", "rate_medium", "rate_heavy")}
        prev = None
        for i, s in enumerate(rows):
            keep = s["t"] >= since
            if not s["ok"]:
                if keep:
                    cols["t"].append(round(s["t"], 2))
                    for k in cols:
                        if k != "t":
                            cols[k].append(0 if k == "up" else None)
                continue
            st, pm = s["state"], s["prom"]
            if prev is not None and keep:
                dt = max(s["t"] - prev["t"], 1e-6)
                preq, creq = prev["prom"]["req"], pm["req"]

                def d(t: str, outcome: str) -> float:
                    return max(0.0, creq.get(t, {}).get(outcome, 0.0) - preq.get(t, {}).get(outcome, 0.0))

                def dall(outcomes: tuple[str, ...]) -> float:
                    return sum(d(t, o) for t in TYPES for o in outcomes)

                per_type = {t: sum(d(t, o) for o in ("ok", "queue_full", "unavailable")) / dt for t in TYPES}
                cols["t"].append(round(s["t"], 2))
                cols["up"].append(1)
                cols["available"].append(1 if st.get("available") else 0)
                cols["queue_ms"].append(st.get("queue_ms"))
                cols["cpu"].append(st.get("cpu_load"))
                cols["in_flight"].append(st.get("in_flight"))
                cols["battery"].append(st.get("battery_fraction"))
                energy = (st.get("energy_dynamic_j", 0.0) + st.get("energy_idle_j", 0.0))
                penergy = (prev["state"].get("energy_dynamic_j", 0.0) + prev["state"].get("energy_idle_j", 0.0))
                cols["power_w"].append(max(0.0, energy - penergy) / dt if energy >= penergy else None)
                cols["energy_dyn"].append(st.get("energy_dynamic_j"))
                cols["energy_idle"].append(st.get("energy_idle_j"))
                cols["rate"].append(sum(per_type.values()))
                for t in TYPES:
                    cols["rate_" + t].append(per_type[t])
                cols["rej_full"].append(dall(("queue_full",)) / dt)
                cols["rej_down"].append(dall(("unavailable",)) / dt)
                # moyennes sur l'intervalle ; p95 sur les ~10 dernieres secondes
                dsum = sum(max(0.0, pm["svc"][t]["sum"] - prev["prom"]["svc"][t]["sum"]) for t in TYPES)
                dcnt = sum(max(0.0, pm["svc"][t]["count"] - prev["prom"]["svc"][t]["count"]) for t in TYPES)
                cols["svc_mean"].append(1000.0 * dsum / dcnt if dcnt > 0 else None)
                for t in TYPES:
                    ds, dc = pm["svc"][t]["sum"] - prev["prom"]["svc"][t]["sum"], pm["svc"][t]["count"] - prev["prom"]["svc"][t]["count"]
                    cols["svc_" + t].append(1000.0 * ds / dc if dc > 0 and ds >= 0 else None)
                wsum, wcnt = pm["wait"]["sum"] - prev["prom"]["wait"]["sum"], pm["wait"]["count"] - prev["prom"]["wait"]["count"]
                cols["wait_mean"].append(1000.0 * wsum / wcnt if wcnt > 0 and wsum >= 0 else None)
                back = next((r for r in reversed(rows[:i]) if r["ok"] and s["t"] - r["t"] >= 9.5), None)
                p_s = p_w = None
                n_e = len(edges)
                if back is not None and n_e and len(pm["wait"]["b"]) == n_e and len(back["prom"]["wait"]["b"]) == n_e:
                    sv = [sum(pm["svc"][t]["b"][j] - back["prom"]["svc"][t]["b"][j] for t in TYPES) for j in range(len(edges))]
                    wt = [pm["wait"]["b"][j] - back["prom"]["wait"]["b"][j] for j in range(len(edges))]
                    if all(x >= 0 for x in sv):
                        q = quantile_from_buckets(edges, sv, 0.95)
                        p_s = None if q is None else 1000.0 * q
                    if all(x >= 0 for x in wt):
                        q = quantile_from_buckets(edges, wt, 0.95)
                        p_w = None if q is None else 1000.0 * q
                cols["svc_p95"].append(p_s)
                cols["wait_p95"].append(p_w)
            prev = s
        out = dict(cols)
        out["edges_ms"] = [None if math.isinf(e) else 1000.0 * e for e in edges]
        out["dist"] = self._dist(rows, since)
        return out

    @staticmethod
    def _dist(rows: list, since: float) -> dict:
        """Histogramme du temps de service par type, sur la fenetre (difference des compteurs cumules)."""

        ok = [s for s in rows if s["ok"] and s["prom"]["wait"]["b"]]
        if len(ok) < 2:
            return {}
        first = next((s for s in ok if s["t"] >= since), ok[0])
        last = ok[-1]
        out = {}
        for t in TYPES:
            a, b = first["prom"]["svc"][t], last["prom"]["svc"][t]
            counts = [max(0.0, y - x) for x, y in zip(a["b"], b["b"])] if len(a["b"]) == len(b["b"]) else []
            out[t] = {"cum": counts, "count": max(0.0, b["count"] - a["count"]), "sum": max(0.0, b["sum"] - a["sum"])}
        req_first, req_last = first["prom"]["req"], last["prom"]["req"]
        recv = {}
        for t in TYPES:
            recv[t] = {o: max(0.0, req_last.get(t, {}).get(o, 0.0) - req_first.get(t, {}).get(o, 0.0))
                       for o in set(req_last.get(t, {})) | set(req_first.get(t, {}))}
        out["received"] = recv
        return out

    def recent(self, node: str | None, after_t: float, limit: int) -> dict:
        items = []
        for f in self.feeds:
            if node and f.meta["id"] != node:
                continue
            with f.lock:
                items.extend(i for i in f.recent if i["t"] > after_t)
        items.sort(key=lambda i: i["t"])
        supported = [f.recent_supported for f in self.feeds if not node or f.meta["id"] == node]
        return {"items": items[-limit:], "supported": any(s is True for s in supported),
                "unknown": any(s is None for s in supported)}

    def node_action(self, node: str, action: str) -> dict:
        if self.read_only:
            raise PermissionError("interface en lecture seule (--read-only)")
        feed = next((f for f in self.feeds if f.meta["id"] == node), None)
        if feed is None or action not in ("fail", "recover", "reset"):
            raise KeyError(node)
        out = http_json(f"{feed.url}/admin/{action}", timeout=5, method="POST")
        self.events.append({"t": time.time(), "node": node, "kind": "admin", "text": {"fail": "panne injectée depuis cette interface",
                            "recover": "remise en service demandée", "reset": "remise à zéro demandée"}[action]})
        return out


# ------------------------------------------------------------------ serveur HTTP


def make_handler(hub: Hub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # silence
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, allow_nan=False, default=lambda o: None).encode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            q = parse_qs(url.query)
            try:
                if url.path in ("/", "/index.html"):
                    if not PAGE.exists():
                        return self._send(500, f"{PAGE.name} introuvable à côté de vm_ui.py".encode(), "text/plain; charset=utf-8")
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if url.path == "/api/meta":
                    return self._json(hub.meta())
                if url.path == "/api/overview":
                    return self._json(hub.overview())
                if url.path == "/api/history":
                    window = min(float(q.get("window", ["300"])[0]), HISTORY)
                    return self._json(hub.history(window))
                if url.path == "/api/recent":
                    return self._json(hub.recent(q.get("node", [None])[0], float(q.get("after", ["0"])[0]), int(q.get("limit", ["200"])[0])))
                self._send(404, b'{"error":"inconnu"}')
            except Exception as exc:  # noqa: BLE001
                self._json({"error": str(exc)}, 500)

        def do_POST(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                if url.path == "/api/node":
                    return self._json(hub.node_action(str(body.get("id")), str(body.get("action"))))
                self._send(404, b'{"error":"inconnu"}')
            except PermissionError as exc:
                self._json({"error": str(exc)}, 403)
            except KeyError as exc:
                self._json({"error": f"noeud ou action inconnu : {exc}"}, 404)
            except (urllib.error.URLError, OSError) as exc:
                self._json({"error": "le worker ne répond pas : " + str(getattr(exc, "reason", exc))}, 502)
            except Exception as exc:  # noqa: BLE001
                self._json({"error": str(exc)}, 500)

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="Interface web d'une machine (VM) : requêtes reçues et état des nœuds.")
    p.add_argument("--vm", default="vm1", help="machine : vm1 | vm2 | vm3 (colonne 'vm' de configs/nodes/pool6.yaml)")
    p.add_argument("--nodes-file", default=str(ROOT / "configs" / "nodes" / "pool6.yaml"))
    p.add_argument("--nodes", default="", help="liste explicite : fogA=http://localhost:8001,fogB=http://localhost:8002")
    p.add_argument("--configuration", default="n4", help="configuration déployée (n3, n4 ou n6) : seuls ses nœuds sont affichés")
    p.add_argument("--host", default="localhost", help="adresse des workers (défaut : cette machine)")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--bind", default="0.0.0.0", help="adresse d'écoute (0.0.0.0 : joignable par Tailscale)")
    p.add_argument("--interval", type=float, default=1.0, help="période d'interrogation des workers (s)")
    p.add_argument("--read-only", action="store_true", help="désactive les boutons de panne")
    args = p.parse_args()

    feeds: list[NodeFeed] = []
    if args.nodes:
        for part in args.nodes.split(","):
            node_id, _, url = part.partition("=")
            feeds.append(NodeFeed({"id": node_id.strip(), "vm": args.vm}, url.strip()))
    else:
        nodes = read_nodes(Path(args.nodes_file), args.vm)
        active = read_configuration(Path(args.nodes_file), args.configuration)
        if active is not None:
            nodes = [n for n in nodes if str(n["id"]) in active]
        if not nodes:
            raise SystemExit(f"Aucun noeud pour --vm {args.vm} dans {args.nodes_file} (essayez vm1, vm2 ou vm3, ou --nodes ...)")
        for n in nodes:
            feeds.append(NodeFeed(n, f"http://{args.host}:{int(n['port'])}"))
    hub = Hub(args.vm, feeds, args.interval, args.read_only)
    threading.Thread(target=hub.loop, daemon=True).start()
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(hub))
    names = ", ".join(f"{f.meta['id']} ({f.url})" for f in feeds)
    print(f"Interface de {VM_NAMES.get(args.vm, args.vm)} : http://localhost:{args.port}   (nœuds : {names})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
