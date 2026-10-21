"""Report figures, drawn only from the tables in reports/results/ (no recomputation)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from amtgraph.plotting import (AXIS, INK_2, METHOD_COLOR, METHOD_LABEL, MUTED, SERIES, TYPE_COLOR, apply_style,
                               save)

TITLES = {
    "hero": "Graph retrieval finds far less gold evidence than vector search; fusing BM25 helps, fusing the graph hurts",
    "curve": "Graph-only retrieval never catches up with vector search or BM25 within the top 20",
    "sensitivity": "Each hop along graph edges lowers recall: entity matching alone works best",
    "answers": "Answers follow retrieval: graph-only context gives the fewest correct answers",
    "extraction": "Validation kept 72% of the triples; most are PART_OF links between components",
    "ego": "The best-connected entity",
    "coverage": "Graph retrieval does much better when the LLM read the gold chunks",
    "agreement": "The key-term rule matches the reference labels; the judge's 'partial' is not a pass",
}
ORDER = ["bm25", "vector", "graph", "vector+bm25", "hybrid", "vector+expansion"]


def _boot_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fig_hero(res: Path, out: Path) -> None:
    df = pd.read_csv(res / "retrieval_per_question.csv")
    df = df[df.variant == "default"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, metric, lab in ((axes[0], "recall@5", "Recall@5 (share of evidence pieces in the top 5)"),
                            (axes[1], "complete@10", "Complete@10 (all evidence pieces in the top 10)")):
        width = 0.135
        for j, m in enumerate(ORDER):
            vals, los, his = [], [], []
            for hops in ("single", "multi"):
                x = df[(df.method == m) & (df.hops == hops)][metric].values
                lo, hi = _boot_ci(x)
                vals.append(x.mean())
                los.append(x.mean() - lo)
                his.append(hi - x.mean())
            pos = np.arange(2) + (j - 2.5) * width
            ax.bar(pos, vals, width * 0.92, color=METHOD_COLOR[m], label=METHOD_LABEL[m], yerr=[los, his],
                   error_kw={"ecolor": INK_2, "elinewidth": 0.8, "capsize": 2})
        ax.set_xticks(np.arange(2), ["Single-hop (30)", "Multi-hop (30)"])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.01), columnspacing=1.2)
    fig.suptitle(TITLES["hero"], fontweight="bold", fontsize=11.5, x=0.01, ha="left")
    fig.text(0.01, 0.905, "60 reference questions on FAA-H-8083-31B ch. 12-13; error bars: 95% bootstrap CI", color=MUTED,
             fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    save(fig, out / "01_retrieval_hero.png")


def fig_curve(res: Path, out: Path) -> None:
    df = pd.read_csv(res / "recall_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    for ax, hops in zip(axes, ("single", "multi")):
        for m in ORDER:
            g = df[(df.method == m) & (df.hops == hops)].sort_values("k")
            ax.plot(g.k, g.recall, color=METHOD_COLOR[m], label=METHOD_LABEL[m], lw=1.8)
        ax.set_title(f"{'Single' if hops == 'single' else 'Multi'}-hop questions", fontsize=10)
        ax.set_xlabel("k (chunks retrieved)")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Recall@k (share of evidence pieces)")
    axes[1].legend(loc="lower right", fontsize=8.5)
    fig.suptitle(TITLES["curve"], fontweight="bold", fontsize=11.5, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out / "02_recall_curve.png")


def fig_sensitivity(res: Path, out: Path) -> None:
    df = pd.read_csv(res / "graph_sensitivity.csv")
    labels = {"llm": "LLM relations", "llm_lenient": "LLM relations, lenient types", "cooc": "Co-mention edges (no LLM relations)"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    for ax, method in zip(axes, ("graph", "hybrid")):
        for j, edges in enumerate(("llm", "llm_lenient", "cooc")):
            for ls, hops in (("-", "single"), ("--", "multi")):
                g = df[(df.method == method) & (df.edges == edges) & (df.hops == hops)].sort_values("expansion_hops")
                ax.plot(g.expansion_hops, g["recall@5"], ls=ls, marker="o", color=SERIES[[0, 6, 3][j]],
                        label=f"{labels[edges]}, {hops}-hop" if method == "graph" else None)
        ax.set_title({"graph": "Graph only", "hybrid": "Hybrid (vector + graph, RRF)"}[method], fontsize=10)
        ax.set_xticks([0, 1, 2])
        ax.set_xlabel("Expansion hops from the linked entities")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Recall@5")
    fig.legend(loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(TITLES["sensitivity"], fontweight="bold", fontsize=11.5, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    save(fig, out / "03_graph_sensitivity.png")


def fig_answers(res: Path, out: Path) -> None:
    df = pd.read_csv(res / "answer_summary.csv")
    df = df[df.hops == "all"].set_index("system")
    raters = [c for c in ("ref_correct", "judge_correct", "rule_correct") if c in df.columns and df[c].notna().all()]
    names = {"ref_correct": "Reference labels", "judge_correct": "LLM judge (qwen3:4b)", "rule_correct": "Key-term rule"}
    systems = ["vector", "graph", "hybrid"]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    width = 0.8 / len(raters)
    for j, r in enumerate(raters):
        vals = [df.loc[s, r] for s in systems]
        err = [[df.loc[s, r] - df.loc[s, f"{r}_ci_low"] for s in systems], [df.loc[s, f"{r}_ci_high"] - df.loc[s, r] for s in systems]]
        pos = np.arange(3) + (j - (len(raters) - 1) / 2) * width
        ax.bar(pos, vals, width * 0.9, color=SERIES[[2, 3, 6][j]], label=names[r], yerr=err,
               error_kw={"ecolor": INK_2, "elinewidth": 0.8, "capsize": 2})
        for x, v in zip(pos, vals):
            ax.text(x, 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="white", fontweight="bold")
    n = int(df["n"].iloc[0])
    ax.set_xticks(np.arange(3), [f"{METHOD_LABEL[s]}" for s in systems], fontsize=9)
    ax.set_ylabel(f"Share of answers correct (n = {n} per system)")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", fontsize=8.5, ncol=len(raters))
    ax.grid(axis="x", visible=False)
    ax.set_title(TITLES["answers"], loc="left")
    save(fig, out / "04_answers.png")


def fig_extraction(res: Path, out: Path) -> None:
    tri = pd.read_csv(res / "triples.csv")
    ents = pd.read_csv(res / "graph_entities.csv")
    kept = tri[tri.status == "kept"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    st = tri.status.str.replace("rejected:", "", regex=False).value_counts()
    lab = {"kept": "kept", "type_mismatch": "type outside relation rules", "not_grounded": "entity not in passage",
           "generic_entity": "generic entity", "schema": "schema-invalid", "self_loop": "self-loop"}
    axes[0].barh([lab.get(i, i) for i in st.index][::-1], st.values[::-1],
                 color=[SERIES[2] if i == "kept" else AXIS for i in st.index][::-1])
    axes[0].set_title("Triples returned, by validation outcome", fontsize=10)
    axes[0].set_xlabel("Triples")
    rel = kept.relation.value_counts()
    axes[1].barh(rel.index[::-1], rel.values[::-1], color=SERIES[0])
    axes[1].set_title("Kept triples by relation", fontsize=10)
    axes[1].set_xlabel("Triples")
    ty = ents.type.value_counts()
    axes[2].barh(ty.index[::-1], ty.values[::-1], color=[TYPE_COLOR.get(t, MUTED) for t in ty.index[::-1]])
    axes[2].set_title("Entities by (majority) type", fontsize=10)
    axes[2].set_xlabel("Entities")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.suptitle(TITLES["extraction"], fontweight="bold", fontsize=11.5, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out / "05_extraction.png")


def fig_ego(res: Path, out: Path, center: str | None = None) -> None:
    ents = pd.read_csv(res / "graph_entities.csv").set_index("key")
    rels = pd.read_csv(res / "graph_relations.csv")
    G = nx.Graph()
    for r in rels.itertuples():
        G.add_edge(r.head, r.tail, relation=r.relation)
    if center is None or center not in G:
        center = max(G.degree, key=lambda kv: kv[1])[0]
    H = nx.ego_graph(G, center, radius=1)
    if H.number_of_nodes() > 22:
        keep = [center] + sorted((n for n in H if n != center), key=lambda n: -G.degree(n))[:21]
        H = H.subgraph(keep)
    pos = nx.spring_layout(H, seed=3, k=1.4)
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.set_axis_off()
    nx.draw_networkx_edges(H, pos, ax=ax, edge_color=AXIS, width=1.2)
    colors = [TYPE_COLOR.get(ents.type.get(n, "component"), MUTED) for n in H]
    sizes = [900 if n == center else 260 for n in H]
    nx.draw_networkx_nodes(H, pos, ax=ax, node_color=colors, node_size=sizes, linewidths=0)
    for n, (x, y) in pos.items():
        ax.text(x, y + 0.07, ents.name.get(n, n), ha="center", va="bottom", fontsize=8, color=INK_2,
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.75})
    rel_lab = {(u, v): d["relation"].replace("_", " ").lower() for u, v, d in H.edges(data=True) if center in (u, v)}
    nx.draw_networkx_edge_labels(H, pos, edge_labels=rel_lab, ax=ax, font_size=6.5, font_color=MUTED,
                                 bbox={"fc": "white", "ec": "none", "alpha": 0.6})
    for t, c in TYPE_COLOR.items():
        ax.scatter([], [], color=c, label=t, s=40)
    ax.legend(loc="lower left", fontsize=8, ncol=4, bbox_to_anchor=(0, -0.08))
    rel_center = rels[(rels["head"] == center) | (rels["tail"] == center)].relation
    share = (rel_center == "PART_OF").mean()
    ax.set_title(f"{TITLES['ego']}, '{ents.name.get(center, center)}': {G.degree(center)} neighbours, "
                 f"{share:.0%} of its links PART_OF", loc="left", fontsize=11, fontweight="bold")
    save(fig, out / "06_graph_neighbourhood.png")


def fig_coverage(res: Path, out: Path) -> None:
    df = pd.read_csv(res / "retrieval_by_extraction_coverage.csv")
    cats = [c for c in ("none", "some", "all") if c in set(df.gold_extracted)]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    width = 0.26
    for j, m in enumerate(("vector", "graph", "hybrid")):
        g = df[df.method == m].set_index("gold_extracted")
        vals = [g.loc[c, "recall@5"] for c in cats]
        pos = np.arange(len(cats)) + (j - 1) * width
        ax.bar(pos, vals, width * 0.9, color=METHOD_COLOR[m], label=METHOD_LABEL[m])
    ns = df[df.method == "graph"].set_index("gold_extracted")["n"]
    names = {"none": "no gold chunk\nwas extracted", "some": "some gold chunks\nextracted", "all": "every gold chunk\nextracted"}
    ax.set_xticks(np.arange(len(cats)), [f"{names[c]} (n={int(ns[c])})" for c in cats], fontsize=8.5)
    ax.set_ylabel("Recall@5")
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(fontsize=8.5, loc="upper left", ncol=3)
    ax.grid(axis="x", visible=False)
    ax.set_title(TITLES["coverage"], loc="left")
    save(fig, out / "07_extraction_coverage.png")


def fig_agreement(res: Path, out: Path) -> None:
    path = res / "judge_agreement.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    df = df[df.hops == "all"].set_index("rater")
    names = {"rule_correct": "Key-term rule", "judge_correct": "LLM judge, 'correct' only",
             "judge_lenient": "LLM judge, 'correct' or 'partial'"}
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    raters = [r for r in names if r in df.index][::-1]
    y = np.arange(len(raters))
    ax.barh(y + 0.18, [df.loc[r, "rater_yes_ref_no"] for r in raters], 0.34, color=SERIES[7], label="says correct, reference says not")
    ax.barh(y - 0.18, [df.loc[r, "rater_no_ref_yes"] for r in raters], 0.34, color=SERIES[0], label="says incorrect, reference says correct")
    ax.set_yticks(y, [f"{names[r]}\nagreement {df.loc[r, 'agreement']:.2f}, kappa {df.loc[r, 'kappa']:.2f}" for r in raters],
                  fontsize=8.5)
    ax.set_xlabel(f"Disagreements with the reference labels (of {int(df['n'].iloc[0])} answers)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_title(TITLES["agreement"], loc="left")
    save(fig, out / "08_judge_agreement.png")


def make_all(res: Path, out: Path) -> None:
    """Draw every figure from the result tables in ``res`` into ``out``."""
    apply_style()
    meta = json.loads((res / "run_metadata.json").read_text()) if (res / "run_metadata.json").exists() else {}
    for f in (fig_hero, fig_curve, fig_sensitivity, fig_answers, fig_extraction, fig_coverage, fig_agreement):
        f(res, out)
    fig_ego(res, out, meta.get("figure_center"))
