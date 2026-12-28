"""Parse the handbook, extract the knowledge graph, evaluate vector vs graph vs hybrid retrieval and answers.

    python scripts/run_pipeline.py            # full run (about 9 GPU-minutes with empty caches, most of it LLM calls)
    python scripts/run_pipeline.py --quick    # smoke test: 3 extraction windows, 2 answered questions -> data/cache/smoke/

The handbook PDF is cached in data/raw/, chunks, embeddings and per-variant retrieval runs in data/cache/, and every
LLM reply in data/cache/llm_cache.sqlite (keyed by model, options, messages and schema), so a re-run only computes
what changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from amtgraph.chunking import Chunk, split_sentences  # noqa: E402
from amtgraph.corpus import CHAPTERS, HANDBOOK_FILE, HANDBOOK_SHA256, HANDBOOK_URL, fetch_handbook, load_corpus  # noqa: E402
from amtgraph.evalset import Question, load_questions, locate_evidence  # noqa: E402
from amtgraph.extract import EXTRACT_MAX_TOKENS, extract_window, extraction_windows  # noqa: E402
from amtgraph.figures import make_all  # noqa: E402
from amtgraph.graph import KnowledgeGraph, find_acronyms  # noqa: E402
from amtgraph.labels import sync_sheet  # noqa: E402
from amtgraph.llm import CachedChat, make_llm_from_env  # noqa: E402
from amtgraph.neo4j_export import export_cypher, graph_tables  # noqa: E402
from amtgraph.qa import answer_question, judge_answer  # noqa: E402
from amtgraph.retrieval import EMBED_MODEL, BM25Index, DenseIndex, Encoder, encode_cached, rrf  # noqa: E402
from amtgraph.schema import MAX_TRIPLES, tokens  # noqa: E402
from amtgraph.scoring import (bootstrap_diff, cohen_kappa, holm, key_terms_match, mcnemar_exact, piece_ranks,  # noqa: E402
                              retrieval_metrics, wilson)

torch.set_num_threads(2)

RAW, CACHE = ROOT / "data" / "raw", ROOT / "data" / "cache"
EVAL, LABELS = ROOT / "data" / "eval" / "questions.json", ROOT / "data" / "labels"
DEPTH = 50  # length of every ranked list (fusion input); metrics use k <= 20
K_CONTEXT = 5
GRAPH_DEFAULT = {"edges": "llm", "hops": 1, "decay": 0.5, "max_neighbors": 10}  # fixed before any evaluation run
METHODS = ["bm25", "vector", "graph", "vector+bm25", "hybrid", "vector+expansion"]
ANSWER_SYSTEMS = ["vector", "graph", "hybrid"]
N_ANSWER_PER_HOPS = 12
WINDOW_SIZE, WINDOW_EVERY = 2, 3
STOPWORDS = set("""what which when where why how does do is are was were the a an of to in on for and or with by from that this
these those its it be can must should what's into at as than then there their they them about after before during
while also any some each other more most such only own same so too very just over under again further once both""".split())


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


NARRATED = re.compile(r"The question asks|Let me (?:check|analy|review|look)|I need to (?:check|find|look)")
N_TRIPLE_CHECK = 40


def lexical_overlap(question: str, gold: list[Chunk]) -> float:
    """Share of the question's content words (singular, no stopwords) that occur in any of its gold chunks."""
    q = {t for t in tokens(question) if t not in STOPWORDS and len(t) > 2}
    g = set().union(*(set(tokens(c.indexed_text())) for c in gold)) if gold else set()
    return len(q & g) / len(q) if q else 0.0


def sha(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ------------------------------------------------------------------------------------------------- extraction


def run_extraction(llm: CachedChat, windows: list[list[Chunk]]) -> tuple[pd.DataFrame, dict, list, list]:
    """Extract every window (cached); returns the triple table, a summary, kept triples and lenient triples."""
    rows, kept, lenient = [], [], []
    secs, new_secs, out_tokens, parse_fail = 0.0, 0.0, [], 0
    for i, w in enumerate(windows):
        ex = extract_window(llm, w)
        secs += ex.latency_s
        new_secs += 0.0 if ex.cached else ex.latency_s
        out_tokens.append(ex.output_tokens or 0)
        parse_fail += not ex.parse_ok
        for t, prov in ex.kept:
            kept.append((t, prov))
            lenient.append((t, prov))
            rows.append({"window": ex.window_id, "head": t.head, "head_type": t.head_type.value, "relation": t.relation.value,
                         "tail": t.tail, "tail_type": t.tail_type.value, "provenance": ";".join(prov), "status": "kept"})
        for t, prov in ex.type_mismatch:
            lenient.append((t, prov))
        for item, reason in ex.rejected:
            vals = (list(item) + [""] * 5)[:5] if isinstance(item, list) else [str(item), "", "", "", ""]
            rows.append({"window": ex.window_id, "head": vals[0], "head_type": vals[1], "relation": vals[2], "tail": vals[3],
                         "tail_type": vals[4], "provenance": "", "status": f"rejected:{reason}"})
        if (i + 1) % 10 == 0:
            log(f"  extraction {i + 1}/{len(windows)} windows ({new_secs:.0f} s of new model time)")
    df = pd.DataFrame(rows)
    status = df.status.value_counts().to_dict() if len(df) else {}
    summary = {"windows": len(windows), "chunks_covered": sum(len(w) for w in windows), "max_triples_per_window": MAX_TRIPLES,
               "max_tokens": EXTRACT_MAX_TOKENS, "parse_failures": parse_fail, "triples_returned": int(len(df)),
               "triples_kept": len(kept), "status_counts": status, "model_seconds": round(secs, 1),
               "model_seconds_new_this_run": round(new_secs, 1),
               "mean_output_tokens": float(np.mean(out_tokens)) if out_tokens else 0.0}
    return df, summary, kept, lenient


# ------------------------------------------------------------------------------------------------- retrieval


class Retrievers:
    """All retrieval methods over one corpus; graph variants are built on demand."""

    def __init__(self, chunks: list[Chunk], encoder: Encoder, triples: dict[str, list], acronyms: dict[str, str],
                 questions: list[Question], timer: dict) -> None:
        self.chunks = chunks
        self.encoder = encoder
        texts = [c.indexed_text() for c in chunks]
        emb, s = encode_cached(encoder, texts, CACHE)
        timer["embed_gpu_s"] = timer.get("embed_gpu_s", 0.0) + s
        self.dense = DenseIndex(emb)
        self.bm25 = BM25Index(texts)
        self.q_emb, s = encode_cached(encoder, [q.question for q in questions], CACHE, kind="query")
        timer["embed_gpu_s"] += s
        self.qrow = {q.qid: i for i, q in enumerate(questions)}
        self.triples = triples
        self.acronyms = acronyms
        self.timer = timer
        self.graphs: dict[str, KnowledgeGraph] = {}
        self.ent_index: dict[str, tuple[list[str], np.ndarray]] = {}

    def graph(self, name: str) -> KnowledgeGraph:
        """'llm' (validated triples), 'llm_lenient' (plus grounded triples outside the type rules), 'cooc'."""
        if name not in self.graphs:
            source = "lenient" if name == "llm_lenient" else "kept"
            kg = KnowledgeGraph(self.triples[source], self.chunks, self.acronyms, "cooc" if name == "cooc" else "llm")
            keys = sorted(kg.df)
            emb, s = encode_cached(self.encoder, [kg.entities[k].name for k in keys], CACHE) if keys else (np.zeros((0, 384)), 0.0)
            self.timer["embed_gpu_s"] += s
            self.graphs[name], self.ent_index[name] = kg, (keys, emb)
        return self.graphs[name]

    def run(self, q: Question, method: str, cfg: dict = GRAPH_DEFAULT) -> tuple[list[tuple[int, float]], dict]:
        qe = self.q_emb[self.qrow[q.qid]]
        info: dict = {}
        if method == "vector":
            return self.dense.search(qe, DEPTH), info
        if method == "bm25":
            return self.bm25.search(q.question, DEPTH), info
        if method in ("graph", "hybrid"):
            kg = self.graph(cfg["edges"])
            keys, emb = self.ent_index[cfg["edges"]]
            seeds, how = kg.link_question(q.question, qe, keys, emb)
            g = kg.retrieve(seeds, self.dense.all_scores(qe), DEPTH, cfg["hops"], cfg["decay"], cfg["max_neighbors"])
            info = {"seeds": ";".join(seeds), "n_seeds": len(seeds), "link": how, "graph_candidates": len(g)}
            if method == "graph":
                return g, info
            return rrf([self.dense.search(qe, DEPTH), g])[:DEPTH], info
        if method == "vector+expansion":
            kg = self.graph(cfg["edges"])
            return kg.expand_from_chunks(self.dense.search(qe, DEPTH), 3, cfg["decay"], cfg["max_neighbors"])[:DEPTH], info
        if method == "vector+bm25":
            return rrf([self.dense.search(qe, DEPTH), self.bm25.search(q.question, DEPTH)])[:DEPTH], info
        raise ValueError(method)


def evaluate_retrieval(R: Retrievers, questions: list[Question], methods: list[str], cfg: dict, extracted: set[str],
                       label: str = "") -> pd.DataFrame:
    rows = []
    for q in questions:
        for m in methods:
            ranked, info = R.run(q, m, cfg)
            ids = [R.chunks[r].chunk_id for r, _ in ranked]
            ranks = piece_ranks(ids, q.gold)
            rows.append({"qid": q.qid, "hops": q.hops, "kind": q.kind, "cross_chapter": len(q.chapters) > 1,
                         "method": m, "variant": label, "ranks": ";".join("" if r is None else str(r) for r in ranks),
                         "gold_pieces_extracted": float(np.mean([bool(p & extracted) for p in q.gold])),
                         "top5": ";".join(ids[:5]), **retrieval_metrics(ranks), **info})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    cols = ["recall@1", "recall@3", "recall@5", "recall@10", "recall@20", "complete@5", "complete@10", "complete@20", "mrr@10"]
    out = df.groupby(by)[cols].mean().reset_index()
    out.insert(len(by), "n", df.groupby(by).size().values)
    return out


def retrieval_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Paired bootstrap per hop type for the planned comparisons; Holm over the whole family."""
    comps = [("graph vs vector", "vector", "graph"), ("hybrid vs vector", "vector", "hybrid"),
             ("vector+expansion vs vector", "vector", "vector+expansion"),
             ("hybrid vs vector+bm25", "vector+bm25", "hybrid"), ("bm25 vs vector", "vector", "bm25")]
    rows = []
    for hops in ("single", "multi"):
        sub = df[df.hops == hops]
        for metric in ("recall@5", "complete@10"):
            piv = sub.pivot_table(index="qid", columns="method", values=metric)
            for name, a, b in comps:
                d, lo, hi, p = bootstrap_diff(piv[a].values, piv[b].values)
                rows.append({"comparison": name, "hops": hops, "metric": metric, "n": len(piv), "value_a": piv[a].mean(),
                             "value_b": piv[b].mean(), "diff": d, "ci_low": lo, "ci_high": hi, "p_bootstrap": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_bootstrap.tolist())
    return out


def recall_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Mean recall@k for k = 1..20 per method and hop type (from the stored piece ranks)."""
    rows = []
    for (m, hops), g in df.groupby(["method", "hops"]):
        ranks = [[int(x) if x else None for x in s.split(";")] for s in g.ranks]
        for k in range(1, 21):
            rows.append({"method": m, "hops": hops, "k": k,
                         "recall": float(np.mean([np.mean([r is not None and r <= k for r in rr]) for rr in ranks])),
                         "complete": float(np.mean([all(r is not None and r <= k for r in rr) for rr in ranks]))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- answers


def run_answers(R: Retrievers, llm: CachedChat, questions: list[Question]) -> pd.DataFrame:
    rows = []
    for q in questions:
        for system in ANSWER_SYSTEMS:
            ranked, _ = R.run(q, system)
            ctx = [R.chunks[r] for r, _ in ranked[:K_CONTEXT]]
            a = answer_question(llm, q.question, ctx)
            ctx_ids = [c.chunk_id for c in ctx]
            rows.append({"qid": q.qid, "hops": q.hops, "kind": q.kind, "system": system, "answer": a.text,
                         "citations": ";".join(map(str, a.citations)), "parse_ok": a.parse_ok, "context": ";".join(ctx_ids),
                         "n_context": len(ctx), "context_recall": float(np.mean([bool(set(ctx_ids) & p) for p in q.gold])),
                         "context_complete": all(set(ctx_ids) & p for p in q.gold),
                         "rule_correct": key_terms_match(a.text, q.key_terms), "narrated": bool(NARRATED.search(a.text)),
                         "latency_s": a.latency_s})
    return pd.DataFrame(rows)


def run_judge(llm: CachedChat, answers: pd.DataFrame, questions: dict[str, Question]) -> pd.DataFrame:
    rows = []
    for r in answers.itertuples():
        q = questions[r.qid]
        v, secs, _ = judge_answer(llm, q.question, q.reference_answer, r.answer)
        rows.append({"qid": r.qid, "system": r.system, "verdict": v, "judge_correct": v == "correct",
                     "judge_lenient": v in ("correct", "partial"), "latency_s": secs})
    return pd.DataFrame(rows)


def label_items(answers: pd.DataFrame, questions: dict[str, Question]) -> pd.DataFrame:
    """Blind labelling sheet: answers shuffled, system names replaced by an opaque item id."""
    items = answers[["qid", "system", "answer"]].copy()
    items["item"] = [hashlib.sha1(f"{q}|{s}".encode()).hexdigest()[:8] for q, s in zip(items.qid, items.system)]
    items["question"] = [questions[q].question for q in items.qid]
    items["reference_answer"] = [questions[q].reference_answer for q in items.qid]
    return items.sample(frac=1.0, random_state=0)[["item", "qid", "question", "reference_answer", "answer"]]


def answer_summary(ans: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (system, hops), g in list(ans.groupby(["system", "hops"])) + [((s, "all"), g) for s, g in ans.groupby("system")]:
        row = {"system": system, "hops": hops, "n": len(g), "narrated": int(g.narrated.sum()),
               "unparsed": int((~g.parse_ok.astype(bool)).sum())}
        for col in ("rule_correct", "judge_correct", "judge_lenient", "ref_correct", "context_complete"):
            if col in g and g[col].notna().all():
                k = int(g[col].sum())
                lo, hi = wilson(k, len(g))
                row.update({col: k / len(g), f"{col}_ci_low": lo, f"{col}_ci_high": hi})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["hops", "system"]).reset_index(drop=True)


def answer_tests(ans: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    piv = ans.pivot_table(index="qid", columns="system", values=col, aggfunc="first").astype(bool)
    for a, b in (("vector", "graph"), ("vector", "hybrid"), ("graph", "hybrid")):
        b_only = int((~piv[a] & piv[b]).sum())
        a_only = int((piv[a] & ~piv[b]).sum())
        rows.append({"metric": col, "comparison": f"{b} vs {a}", "n": len(piv), "acc_a": piv[a].mean(), "acc_b": piv[b].mean(),
                     "b_only_correct": b_only, "a_only_correct": a_only, "p_mcnemar": mcnemar_exact(a_only, b_only)})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_mcnemar.tolist())
    return out


def agreement(ans: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ("rule_correct", "judge_correct", "judge_lenient"):
        for hops in ("all", "single", "multi"):
            g = ans if hops == "all" else ans[ans.hops == hops]
            g = g[g.ref_correct.notna()]
            if len(g) == 0:
                continue
            x, y = g[col].astype(bool).tolist(), g.ref_correct.astype(bool).tolist()
            rows.append({"rater": col, "hops": hops, "n": len(g), "agreement": float(np.mean(np.array(x) == np.array(y))),
                         "kappa": cohen_kappa(x, y), "rater_correct_rate": float(np.mean(x)), "reference_correct_rate": float(np.mean(y)),
                         "rater_yes_ref_no": int(sum(a and not b for a, b in zip(x, y))),
                         "rater_no_ref_yes": int(sum(b and not a for a, b in zip(x, y)))})
    return pd.DataFrame(rows)


def triple_spotcheck(triples_df: pd.DataFrame, by_id: dict[str, Chunk], labels_dir: Path) -> pd.DataFrame | None:
    """Random sample of kept triples with their source sentences; joined with the labels if they belong to this sample."""
    kept = triples_df[triples_df.status == "kept"]
    kept = kept.sample(min(N_TRIPLE_CHECK, len(kept)), random_state=0).reset_index(drop=True)
    kept.insert(0, "item", range(1, len(kept) + 1))
    kept["source_sentences"] = [
        " | ".join(s for cid in str(r.provenance).split(";") for s in split_sentences(by_id[cid].text)
                   if set(tokens(r.head)) & set(tokens(s)) or set(tokens(r.tail)) & set(tokens(s)))[:1500]
        for r in kept.itertuples()]
    content = ["head", "head_type", "relation", "tail", "tail_type", "provenance"]
    path = labels_dir / "triple_labels.csv"
    if not sync_sheet(kept[["item", *content, "source_sentences"]], labels_dir / "triples_to_check.csv", path, content):
        return None
    lab = pd.read_csv(path)
    return kept.drop(columns=["source_sentences"]).merge(lab, on="item")


# ------------------------------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 extraction windows, 2 answered questions")
    args = ap.parse_args()
    out = CACHE / "smoke" / "results" if args.quick else ROOT / "reports" / "results"
    figs = CACHE / "smoke" / "figures" if args.quick else ROOT / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    timer: dict = {}
    t_all = time.perf_counter()

    log("corpus")
    pdf = fetch_handbook(RAW)
    chunks, parse_report = load_corpus(pdf, CACHE)
    questions = load_questions(EVAL)
    problems = locate_evidence(questions, chunks)
    if problems:
        raise SystemExit("evaluation set does not match the corpus:\n" + "\n".join(problems))
    qmap = {q.qid: q for q in questions}
    pd.DataFrame([{"chunk_id": c.chunk_id, "chapter": c.chapter, "section": c.section, "pages": c.pages,
                   "n_words": c.n_words, "text": c.text} for c in chunks]).to_csv(out / "chunks.csv", index=False)
    by_id = {c.chunk_id: c for c in chunks}
    pd.DataFrame([{"qid": q.qid, "hops": q.hops, "kind": q.kind, "cross_chapter": len(q.chapters) > 1, "question": q.question,
                   "overlap_gold": lexical_overlap(q.question, [by_id[c] for p in q.gold for c in p]),
                   "reference_answer": q.reference_answer, "key_terms": json.dumps(q.key_terms),
                   "gold_pieces": json.dumps([sorted(p) for p in q.gold])} for q in questions]).to_csv(out / "eval_set.csv", index=False)

    log("extraction")
    llm = make_llm_from_env(CACHE / "llm_cache.sqlite")  # qwen3:4b through Ollama unless AMTGRAPH_LLM says otherwise
    windows = extraction_windows(chunks, WINDOW_SIZE, WINDOW_EVERY)
    if args.quick:
        windows = windows[:3]
    t0 = time.perf_counter()
    triples_df, ext_summary, kept, lenient = run_extraction(llm, windows)
    timer["extraction_wall_s"] = time.perf_counter() - t0
    triples_df.to_csv(out / "triples.csv", index=False)
    extracted = {c.chunk_id for w in windows for c in w}

    log("graph + retrieval")
    acronyms = find_acronyms([c.text for c in chunks])
    t0 = time.perf_counter()
    encoder = Encoder()
    R = Retrievers(chunks, encoder, {"kept": kept, "lenient": lenient}, acronyms, questions, timer)
    kg = R.graph("llm")
    tables = graph_tables(kg)
    for name, tab in tables.items():
        tab.to_csv(out / f"graph_{name}.csv", index=False)
    n_stmts = export_cypher(kg, chunks, (CACHE / "smoke" if args.quick else ROOT / "data" / "neo4j") / "graph.cypher")
    ret = evaluate_retrieval(R, questions, METHODS, GRAPH_DEFAULT, extracted, "default")
    ret.to_csv(out / "retrieval_per_question.csv", index=False)
    summ = pd.concat([summarize(ret, ["method", "hops"]), summarize(ret.assign(hops="all"), ["method", "hops"])])
    summ.to_csv(out / "retrieval_summary.csv", index=False)
    summarize(ret[ret.hops == "multi"], ["method", "kind"]).to_csv(out / "retrieval_by_kind.csv", index=False)
    summarize(ret[ret.hops == "multi"], ["method", "cross_chapter"]).to_csv(out / "retrieval_by_chapter_span.csv", index=False)
    retrieval_tests(ret).to_csv(out / "retrieval_tests.csv", index=False)
    recall_curve(ret).to_csv(out / "recall_curve.csv", index=False)
    # graph sensitivity (post hoc; the default above was fixed before the first evaluation run)
    sens = []
    for edges in ("llm", "llm_lenient", "cooc"):
        for hops in (0, 1, 2):
            cfg = {**GRAPH_DEFAULT, "edges": edges, "hops": hops}
            d = evaluate_retrieval(R, questions, ["graph", "hybrid", "vector+expansion"] if hops == 1 else ["graph", "hybrid"],
                                   cfg, extracted, f"{edges}/{hops}")
            s = summarize(pd.concat([d, d.assign(hops="all")]), ["method", "hops"])
            s.insert(0, "edges", edges)
            s.insert(1, "expansion_hops", hops)
            sens.append(s)
    pd.concat(sens).to_csv(out / "graph_sensitivity.csv", index=False)
    # coverage: does the graph do better when the gold chunks were inside an extraction window?
    cov = ret[ret.method.isin(["graph", "vector", "hybrid"])].assign(
        gold_extracted=lambda d: np.where(d.gold_pieces_extracted >= 1, "all", np.where(d.gold_pieces_extracted > 0, "some", "none")))
    summarize(cov, ["method", "gold_extracted"]).to_csv(out / "retrieval_by_extraction_coverage.csv", index=False)
    graph_stats = {name: R.graph(name).stats() for name in ("llm", "llm_lenient", "cooc")}
    gq = ret[ret.method == "graph"]
    linking = {"string": int((gq.link == "string").sum()), "dense_fallback": int((gq.link == "dense").sum()),
               "none": int((gq.link == "none").sum()), "mean_seeds": float(gq.n_seeds.mean()),
               "questions_with_fewer_than_5_graph_candidates": int((gq.graph_candidates < 5).sum())}
    timer["retrieval_wall_s"] = time.perf_counter() - t0

    log("answers + judge")
    rng = np.random.default_rng(0)
    n_per = 1 if args.quick else N_ANSWER_PER_HOPS
    subset = []
    for hops in ("single", "multi"):
        pool = sorted(q.qid for q in questions if q.hops == hops)
        subset += sorted(rng.choice(pool, size=n_per, replace=False).tolist())
    ans_q = [qmap[q] for q in subset]
    t0 = time.perf_counter()
    ans = run_answers(R, llm, ans_q)
    judge = run_judge(llm, ans, qmap)
    timer["answer_judge_wall_s"] = time.perf_counter() - t0
    ans.to_csv(out / "answers.csv", index=False)
    judge.to_csv(out / "judge_results.csv", index=False)
    ans = ans.merge(judge[["qid", "system", "verdict", "judge_correct", "judge_lenient"]], on=["qid", "system"])
    # labels only score the items they were assigned to; a smoke run samples others, so it neither reads nor writes them
    for name in ("judge_agreement.csv", "triple_spotcheck.csv"):
        (out / name).unlink(missing_ok=True)
    ref_path = LABELS / "reference_labels.csv"
    ans["ref_correct"] = np.nan
    if args.quick:
        log("  smoke test: reference labels not used")
    elif not sync_sheet(label_items(ans, qmap), LABELS / "answers_to_label.csv", ref_path, ["qid", "answer"]):
        log("  no reference labels for these answers; agreement not computed")
    else:
        ref = pd.read_csv(ref_path)
        ans["item"] = [hashlib.sha1(f"{q}|{s}".encode()).hexdigest()[:8] for q, s in zip(ans.qid, ans.system)]
        lab = dict(zip(ref.item, ref.label))
        missing = [i for i in ans["item"] if i not in lab]
        if missing:
            log(f"  reference labels missing for {len(missing)} items; agreement not computed")
        else:
            ans["ref_correct"] = [lab[i] == "correct" for i in ans["item"]]
    ans.to_csv(out / "answers_scored.csv", index=False)
    answer_summary(ans).to_csv(out / "answer_summary.csv", index=False)
    tests = [answer_tests(ans, "rule_correct"), answer_tests(ans, "judge_correct")]
    if ans.ref_correct.notna().all():
        tests.append(answer_tests(ans.assign(ref_correct=ans.ref_correct.astype(bool)), "ref_correct"))
        agreement(ans).to_csv(out / "judge_agreement.csv", index=False)
    pd.concat(tests).to_csv(out / "answer_tests.csv", index=False)
    by_ctx = ans.groupby("context_complete").agg(n=("qid", "size"), rule_correct=("rule_correct", "mean"),
                                                 judge_correct=("judge_correct", "mean"))
    if ans.ref_correct.notna().all():
        by_ctx["ref_correct"] = ans.assign(r=ans.ref_correct.astype(float)).groupby("context_complete").r.mean()
    by_ctx.reset_index().to_csv(out / "answer_by_context.csv", index=False)
    triple_check = None if args.quick else triple_spotcheck(triples_df, by_id, LABELS)
    if triple_check is None:
        log("  no reference labels for these triples; spot-check not scored")
    else:
        triple_check.to_csv(out / "triple_spotcheck.csv", index=False)

    n_cached, model_secs = llm.total_model_seconds()
    meta = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "quick": args.quick,
        "data": {"handbook": "FAA-H-8083-31B Aviation Maintenance Technician Handbook - Airframe (2023)", "url": HANDBOOK_URL,
                 "file": HANDBOOK_FILE, "sha256": HANDBOOK_SHA256, "chapters": CHAPTERS,
                 "parse": {k: v for k, v in parse_report.items() if k != "toc_missing"}},
        "eval": {"questions": len(questions), "single": sum(q.hops == "single" for q in questions),
                 "multi": sum(q.hops == "multi" for q in questions),
                 "multi_cross_chapter": sum(q.hops == "multi" and len(q.chapters) > 1 for q in questions),
                 "answered_subset": subset},
        "extraction": ext_summary, "extraction_windows": {"size": WINDOW_SIZE, "every": WINDOW_EVERY},
        "graph_default": GRAPH_DEFAULT, "graph_stats": graph_stats, "entity_linking": linking,
        "acronyms_found": len(acronyms), "neo4j_cypher_statements": n_stmts,
        "retrieval": {"embed_model": EMBED_MODEL, "depth": DEPTH, "k_context": K_CONTEXT, "rrf_k": 60},
        "llm": {"model": llm.name, "options": llm.inner.options, "think": False},
        "llm_usage": {"replies_in_cache": n_cached, "model_seconds_all_cached_replies": round(model_secs, 1),
                      "new_calls_this_run": llm.misses, "new_model_seconds_this_run": round(llm.new_seconds, 1),
                      "cache_hits_this_run": llm.hits},
        "timings_s": {k: round(v, 1) for k, v in {**timer, "total_wall_s": time.perf_counter() - t_all}.items()},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "threads": 2},
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("figures")
    make_all(out, figs)
    log(f"done in {time.perf_counter() - t_all:.0f} s; new LLM calls {llm.misses} ({llm.new_seconds:.0f} s model time)")


if __name__ == "__main__":
    main()
