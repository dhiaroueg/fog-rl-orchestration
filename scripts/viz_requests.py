#!/usr/bin/env python3
"""Graphiques par requete a partir des CSV du generateur de charge (et du journal des decisions).

Usage (depuis la racine du projet, environnement Python actif) :

    # un seul run
    python3 scripts/viz_requests.py results/rl-1001.csv --out figures/rl

    # comparer deux politiques (meme trafic) : une etiquette par CSV
    python3 scripts/viz_requests.py results/lc-1001.csv results/rl-1001.csv \
        --labels least_connections ppo --out figures/comparaison

    # avec le journal des decisions de l'orchestrateur (etat vu par l'agent)
    python3 scripts/viz_requests.py results/rl-1001.csv --decisions logs/decisions.jsonl --out figures/rl

Sortie : des images PNG et une page ``index.html`` qui les regroupe (ouvrez-la dans le navigateur).
Seuls pandas, numpy et matplotlib sont necessaires.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Machine qui heberge chaque noeud dans le montage a 3 PC (modifiable avec --pc).
DEFAULT_PC = {"fogA": "PC1 (VM1)", "fogB": "PC1 (VM1)", "fogC": "PC2 (VM2)", "fogD": "PC2 (VM2)", "fogE": "PC2 (VM2)", "cloud": "PC3"}
NODE_COLORS = {"fogA": "#2a9d8f", "fogB": "#e9c46a", "fogC": "#e76f51", "fogD": "#8e6bbf", "fogE": "#6c757d", "cloud": "#264653", "none": "#b0b0b0"}
TYPE_COLORS = {"light": "#4c9be8", "medium": "#f4a259", "heavy": "#c1292e"}


def _color(node: str) -> str:
    return NODE_COLORS.get(node, "#888888")


def _box(ax, data, labels) -> None:
    """Boite a moustaches compatible avec toutes les versions de matplotlib."""
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["rejected"] = df["rejected"].astype(str).str.lower().isin(["true", "1"])
    df["node"] = df["node"].fillna("none")
    for column in ("latency_ms", "wait_ms", "service_ms", "decision_ms", "energy_j", "cost", "target_s", "deadline_ms", "e2e_ms"):
        if column in df:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    df["on_time"] = (~df["rejected"]) & (df["latency_ms"] <= df["deadline_ms"])
    if "wait_ms" in df and "service_ms" in df:
        df["network_ms"] = (df["latency_ms"] - df["wait_ms"].fillna(0) - df["service_ms"].fillna(0)).clip(lower=0)
    return df


def summary_table(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = {}
    for label, d in runs.items():
        ok = d[~d["rejected"]]
        rows[label] = {
            "requetes": len(d),
            "rejetees (%)": 100 * d["rejected"].mean(),
            "latence moyenne (ms)": ok["latency_ms"].mean(),
            "latence p95 (ms)": ok["latency_ms"].quantile(0.95) if len(ok) else np.nan,
            "latence p99 (ms)": ok["latency_ms"].quantile(0.99) if len(ok) else np.nan,
            "dans les delais (%)": 100 * d["on_time"].mean(),
            "part cloud (%)": 100 * (d["node"] == "cloud").mean(),
            "energie (J/req)": d["energy_j"].mean() if "energy_j" in d else np.nan,
            "cout cloud (/req)": d["cost"].mean() if "cost" in d else np.nan,
            "decision p99 (ms)": d["decision_ms"].quantile(0.99) if "decision_ms" in d else np.nan,
            "repli (%)": 100 * d["fallback"].astype(str).str.lower().isin(["true", "1"]).mean() if "fallback" in d else np.nan,
        }
    return pd.DataFrame(rows).round(2)


def _save(fig, out: Path, name: str, figures: list, title: str, note: str = "") -> None:
    path = out / f"{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    figures.append((title, path, note))


def fig_timeline(d: pd.DataFrame, label: str, out: Path, figures: list) -> None:
    ok = d[~d["rejected"]]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for node, g in ok.groupby("node"):
        ax.scatter(g["target_s"], g["latency_ms"], s=9, alpha=0.65, color=_color(node), label=node)
    rej = d[d["rejected"]]
    if len(rej):
        ax.scatter(rej["target_s"], np.full(len(rej), ok["latency_ms"].max() * 1.05 if len(ok) else 1), marker="x", color="black", s=18, label="rejetee")
    ax.set_xlabel("instant d'envoi (s)")
    ax.set_ylabel("latence (ms)")
    ax.set_title(f"Chaque requete : latence selon l'instant d'envoi et le noeud choisi - {label}")
    ax.legend(ncol=6, fontsize=8)
    ax.grid(alpha=0.25)
    _save(fig, out, f"01_chaque_requete_{label}", figures, f"Chaque requete dans le temps ({label})",
          "Un point = une requete. La couleur indique le noeud qui l'a traitee.")


def fig_cumulative(d: pd.DataFrame, label: str, out: Path, figures: list) -> None:
    nodes = sorted(d["node"].unique())
    bins = np.arange(0, d["target_s"].max() + 2, 2)
    counts = np.array([np.histogram(d.loc[d["node"] == n, "target_s"], bins=bins)[0] for n in nodes])
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.stackplot(bins[:-1] + 1, counts / 2.0, labels=nodes, colors=[_color(n) for n in nodes], alpha=0.9)
    ax.set_xlabel("temps (s)")
    ax.set_ylabel("requetes par seconde")
    ax.set_title(f"Qui traite quoi au fil du temps - {label}")
    ax.legend(ncol=6, fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)
    _save(fig, out, f"02_charge_par_noeud_{label}", figures, f"Charge par noeud au fil du temps ({label})",
          "Debit de requetes recues par chaque noeud, par tranches de 2 secondes.")


def fig_by_pc(d: pd.DataFrame, label: str, out: Path, figures: list, pc_map: dict) -> None:
    d = d[~d["rejected"]].assign(pc=lambda x: x["node"].map(pc_map).fillna("inconnu"))
    ok = d
    pcs = sorted(d["pc"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    share = d["pc"].value_counts().reindex(pcs)
    axes[0].bar(share.index, share.values, color="#264653")
    axes[0].set_title("Requetes recues par machine")
    axes[0].tick_params(axis="x", rotation=15)
    _box(axes[1], [ok.loc[ok["pc"] == p, "latency_ms"].dropna() for p in pcs], pcs)
    axes[1].set_title("Latence par machine (ms)")
    axes[1].tick_params(axis="x", rotation=15)
    ontime = d.groupby("pc")["on_time"].mean().reindex(pcs) * 100
    axes[2].bar(ontime.index, ontime.values, color="#2a9d8f")
    axes[2].set_ylim(0, 100)
    axes[2].set_title("Requetes dans les delais (%)")
    axes[2].tick_params(axis="x", rotation=15)
    for ax in axes:
        ax.grid(alpha=0.25, axis="y")
    _save(fig, out, f"03_par_pc_{label}", figures, f"Vue par ordinateur ({label})",
          "Regroupe les noeuds par machine : PC1 (fogA, fogB), PC2 (fogC), PC3 (cloud).")


def fig_by_node(d: pd.DataFrame, label: str, out: Path, figures: list) -> None:
    ok = d[~d["rejected"]]
    nodes = sorted(d["node"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    shares = d["node"].value_counts().reindex(nodes)
    axes[0].bar(nodes, shares.values, color=[_color(n) for n in nodes])
    axes[0].set_title("Requetes par noeud")
    _box(axes[1], [ok.loc[ok["node"] == n, "latency_ms"].dropna() for n in nodes], nodes)
    axes[1].set_title("Latence par noeud (ms)")
    ontime = d.groupby("node")["on_time"].mean().reindex(nodes) * 100
    axes[2].bar(nodes, ontime.values, color=[_color(n) for n in nodes])
    axes[2].set_ylim(0, 100)
    axes[2].set_title("Requetes dans les delais (%)")
    for ax in axes:
        ax.grid(alpha=0.25, axis="y")
        ax.tick_params(axis="x", rotation=15)
    _save(fig, out, f"04_par_noeud_{label}", figures, f"Vue par noeud ({label})")


def fig_by_type(d: pd.DataFrame, label: str, out: Path, figures: list) -> None:
    types = [t for t in ("light", "medium", "heavy") if t in set(d["type"])]
    nodes = sorted(d["node"].unique())
    table = pd.crosstab(d["type"], d["node"]).reindex(types).reindex(columns=nodes).fillna(0)
    share = table.div(table.sum(axis=1), axis=0) * 100
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    bottom = np.zeros(len(types))
    for n in nodes:
        axes[0].bar(types, share[n].values, bottom=bottom, color=_color(n), label=n)
        bottom += share[n].values
    axes[0].set_ylabel("% des requetes du type")
    axes[0].set_title("Quel noeud choisit l'agent selon le type de requete")
    axes[0].legend(ncol=3, fontsize=8)
    ontime = d.groupby("type")["on_time"].mean().reindex(types) * 100
    axes[1].bar(types, ontime.values, color=[TYPE_COLORS[t] for t in types])
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Requetes dans les delais par type (%)")
    for ax in axes:
        ax.grid(alpha=0.25, axis="y")
    _save(fig, out, f"05_par_type_{label}", figures, f"Choix selon le type de requete ({label})",
          "light = capteurs (delai 100 ms), medium = image (300 ms), heavy = inference (1000 ms).")


def fig_breakdown(d: pd.DataFrame, label: str, out: Path, figures: list) -> None:
    if "network_ms" not in d or d["wait_ms"].isna().all():
        return
    ok = d[~d["rejected"]]
    nodes = sorted(ok["node"].unique())
    parts = ok.groupby("node")[["network_ms", "wait_ms", "service_ms"]].mean().reindex(nodes)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bottom = np.zeros(len(nodes))
    for column, name, color in (("network_ms", "reseau + orchestrateur", "#8d99ae"), ("wait_ms", "attente dans le noeud", "#ef8354"), ("service_ms", "calcul", "#2d6a4f")):
        ax.bar(nodes, parts[column].values, bottom=bottom, label=name, color=color)
        bottom += parts[column].values
    ax.set_ylabel("ms (moyenne)")
    ax.set_title(f"D'ou vient la latence - {label}")
    ax.legend()
    ax.grid(alpha=0.25, axis="y")
    _save(fig, out, f"06_decomposition_latence_{label}", figures, f"Decomposition de la latence ({label})",
          "Si la barre 'reseau' domine, la lenteur vient de la liaison entre PC et pas des noeuds.")


def fig_decision(d: pd.DataFrame, label: str, out: Path, figures: list) -> None:
    if "decision_ms" not in d:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(d["decision_ms"].dropna(), bins=40, color="#264653")
    axes[0].axvline(20, color="red", linestyle="--", label="budget 20 ms")
    axes[0].set_xlabel("temps de decision (ms)")
    axes[0].set_title("Rapidite de la decision")
    axes[0].legend()
    fallback = d["fallback"].astype(str).str.lower().isin(["true", "1"]) if "fallback" in d else pd.Series(False, index=d.index)
    reasons = d.loc[fallback, "fallback_reason"].fillna("?").value_counts() if "fallback_reason" in d else pd.Series(dtype=int)
    if len(reasons):
        axes[1].bar(reasons.index.astype(str), reasons.values, color="#c1292e")
        axes[1].set_title("Decisions confiees au repli (par motif)")
    else:
        axes[1].text(0.5, 0.5, "aucun repli : la politique a decide seule", ha="center", va="center")
        axes[1].set_axis_off()
    _save(fig, out, f"07_decision_{label}", figures, f"Temps de decision et replis ({label})")


def fig_energy_cost(d: pd.DataFrame, label: str, out: Path, figures: list) -> None:
    if "energy_j" not in d:
        return
    nodes = sorted(d["node"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    energy = d.groupby("node")["energy_j"].sum().reindex(nodes)
    cost = d.groupby("node")["cost"].sum().reindex(nodes)
    axes[0].bar(nodes, energy.values, color=[_color(n) for n in nodes])
    axes[0].set_title("Energie dynamique simulee (J)")
    axes[1].bar(nodes, cost.values, color=[_color(n) for n in nodes])
    axes[1].set_title("Cout cloud cumule")
    for ax in axes:
        ax.grid(alpha=0.25, axis="y")
    _save(fig, out, f"08_energie_cout_{label}", figures, f"Energie et cout ({label})",
          "L'energie est un modele simule : elle n'est pas mesurable sur des machines virtuelles.")


def fig_rejections(d: pd.DataFrame, label: str, out: Path, figures: list) -> None:
    rej = d[d["rejected"]]
    if rej.empty:
        return
    reasons = rej["reason"].fillna("?").value_counts()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(reasons.index.astype(str), reasons.values, color="#c1292e")
    ax.set_title(f"Pourquoi des requetes sont rejetees - {label}")
    ax.grid(alpha=0.25, axis="x")
    _save(fig, out, f"09_rejets_{label}", figures, f"Motifs de rejet ({label})")


def fig_decision_state(path: str, out: Path, figures: list) -> None:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        for node, values in rec.get("state", {}).items():
            rows.append({"ts": rec["ts"], "node": node, "queue_ms": values[0], "cpu": values[1], "rtt_ms": values[2],
                         "battery": values[3], "available": values[4], "in_flight": values[5], "chosen": rec.get("node")})
    if not rows:
        return
    s = pd.DataFrame(rows)
    s["t"] = s["ts"] - s["ts"].min()
    nodes = sorted(s["node"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), constrained_layout=True)
    for ax, column, title in ((axes[0, 0], "queue_ms", "Attente estimee vue par l'agent (ms)"), (axes[0, 1], "rtt_ms", "Latence reseau vue par l'agent (ms)"),
                              (axes[1, 0], "in_flight", "Requetes en cours par noeud"), (axes[1, 1], "battery", "Batterie virtuelle")):
        for n in nodes:
            g = s[s["node"] == n]
            if column == "battery" and g[column].isna().all():
                continue
            ax.plot(g["t"], g[column], label=n, color=_color(n), linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("temps (s)")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(ncol=3, fontsize=8)
    _save(fig, out, "10_etat_vu_par_agent", figures, "Ce que l'agent voit a chaque decision",
          "Tire du journal des decisions : l'etat des noeuds au moment ou chaque requete est routee.")


def fig_compare(runs: dict[str, pd.DataFrame], out: Path, figures: list) -> None:
    labels = list(runs)
    colors = ["#264653", "#e76f51", "#2a9d8f", "#e9c46a"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for i, (label, d) in enumerate(runs.items()):
        ok = d[~d["rejected"]]["latency_ms"].dropna().sort_values()
        axes[0].plot(ok.values, np.arange(1, len(ok) + 1) / len(ok), label=label, color=colors[i % 4])
    axes[0].set_xlabel("latence (ms)")
    axes[0].set_ylabel("part des requetes")
    axes[0].set_title("Courbe cumulee des latences (plus a gauche = mieux)")
    axes[0].legend()
    ontime = [100 * runs[l]["on_time"].mean() for l in labels]
    axes[1].bar(labels, ontime, color=colors[: len(labels)])
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Requetes dans les delais (%)")
    cloud = [100 * (runs[l]["node"] == "cloud").mean() for l in labels]
    axes[2].bar(labels, cloud, color=colors[: len(labels)])
    axes[2].set_title("Part envoyee au cloud (%)")
    for ax in axes:
        ax.grid(alpha=0.25)
    _save(fig, out, "00_comparaison", figures, "Comparaison des politiques (meme trafic)",
          "Meme graine de trafic pour chaque CSV : seule la politique change.")


def write_index(out: Path, table: pd.DataFrame, figures: list, title: str) -> Path:
    parts = [f"<html><head><meta charset='utf-8'><title>{html.escape(title)}</title>",
             "<style>body{font-family:Arial,sans-serif;max-width:1150px;margin:24px auto;color:#222}table{border-collapse:collapse}"
             "td,th{border:1px solid #ccc;padding:5px 9px;text-align:right}th:first-child,td:first-child{text-align:left}"
             "img{max-width:100%;border:1px solid #ddd}h2{margin-top:34px}.note{color:#555;font-size:14px}</style></head><body>",
             f"<h1>{html.escape(title)}</h1><h2>Resume des metriques</h2>", table.to_html(classes="t")]
    for name, path, note in figures:
        data = base64.b64encode(path.read_bytes()).decode()
        parts.append(f"<h2>{html.escape(name)}</h2>")
        if note:
            parts.append(f"<p class='note'>{html.escape(note)}</p>")
        parts.append(f"<img src='data:image/png;base64,{data}'>")
    parts.append("</body></html>")
    index = out / "index.html"
    index.write_text("\n".join(parts), encoding="utf-8")
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="+", help="CSV du generateur de charge (un par politique)")
    parser.add_argument("--labels", nargs="*", help="etiquettes (une par CSV)")
    parser.add_argument("--out", default="figures", help="dossier de sortie")
    parser.add_argument("--decisions", help="journal des decisions (logs/decisions.jsonl)")
    parser.add_argument("--pc", nargs="*", default=[], help="correspondance noeud=machine, ex. fogA=PC1 fogC=PC2 cloud=PC3")
    args = parser.parse_args()

    labels = args.labels or [Path(p).stem for p in args.csv]
    if len(labels) != len(args.csv):
        parser.error("il faut autant d'etiquettes que de CSV")
    pc_map = dict(DEFAULT_PC)
    pc_map.update(dict(item.split("=", 1) for item in args.pc))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = {label: load(path) for label, path in zip(labels, args.csv)}
    figures: list = []
    if len(runs) > 1:
        fig_compare(runs, out, figures)
    for label, d in runs.items():
        fig_timeline(d, label, out, figures)
        fig_cumulative(d, label, out, figures)
        fig_by_pc(d, label, out, figures, pc_map)
        fig_by_node(d, label, out, figures)
        fig_by_type(d, label, out, figures)
        fig_breakdown(d, label, out, figures)
        fig_decision(d, label, out, figures)
        fig_energy_cost(d, label, out, figures)
        fig_rejections(d, label, out, figures)
    if args.decisions and Path(args.decisions).exists():
        fig_decision_state(args.decisions, out, figures)

    table = summary_table(runs)
    table.to_csv(out / "resume_metriques.csv")
    index = write_index(out, table, figures, "Visualisation des requetes - " + ", ".join(labels))
    print(table.to_string())
    print(f"\n{len(figures)} figures -> {out}/  |  page : {index}")


if __name__ == "__main__":
    main()
