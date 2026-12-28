<!-- header:start -->
<div align="center">

<img src=".github/assets/banner.png" alt="Graph RAG lost to plain vector search Graph and vector retrieval compared on 60 questions over two chapters of an FAA maintenance manual." width="100%">

<br>

[![CI](https://github.com/ChetanYarlagadda/graph-rag-aviation-maintenance/actions/workflows/ci.yml/badge.svg)](https://github.com/ChetanYarlagadda/graph-rag-aviation-maintenance/actions/workflows/ci.yml)
![graph: NetworkX](https://img.shields.io/badge/graph-NetworkX-1b1b1f?style=flat-square)
![LLM: qwen3:4b via Ollama](https://img.shields.io/badge/LLM-qwen3%3A4b_via_Ollama-1b1b1f?style=flat-square)
![retrieval: FAISS + BM25](https://img.shields.io/badge/retrieval-FAISS_%2B_BM25-1b1b1f?style=flat-square)
![data: FAA handbook](https://img.shields.io/badge/data-FAA_handbook-1b1b1f?style=flat-square)

**[Key findings](#key-findings)** · **[Results](#results)** · **[Method](#method)** · **[Limitations](#validation-and-limitations)**

</div>
<!-- header:end -->

## What this is

In a maintenance manual one answer can span several pages: which pump feeds a unit, which fluid it uses, which seals that fluid needs. This project tests two ways of finding those pages for an AI assistant: a knowledge graph of parts and their relations, built by a small local model, and ordinary similarity search.

On 60 questions from an FAA handbook **the graph lost**: it found the right passage in the top 5 for 47% of simple questions, against 97% for vector search. **Plain keyword search did best.**

**Does a knowledge graph extracted by a small local LLM retrieve maintenance-manual evidence better than plain vector
search, especially for multi-hop questions?** This project builds both pipelines over two chapters of the FAA
*Aviation Maintenance Technician Handbook - Airframe* and compares them on 60 reference questions with gold evidence
chunks, then compares the answers a local LLM writes from each system's context.

It mirrors engineering knowledge retrieval for maintenance teams: a technician asks which pump feeds a unit, which fluid
that system uses, which seals that fluid needs, and the answer is spread over several pages of a manual. Graph RAG is
often proposed for exactly these relational questions. Here the graph is built the way a team with a laptop GPU would
build it: `qwen3:4b` (through Ollama) extracts typed triples, Pydantic validates them, NetworkX stores them, and
retrieval links the question to entities and expands along the graph. Everything runs locally; the verified run used
NetworkX, and a Neo4j `docker-compose.yml` plus loader are included for real use.

![Retrieval of gold evidence](reports/figures/01_retrieval_hero.png)

## Key findings

| Question | Result | Validation |
|---|---|---|
| Graph vs vector retrieval, recall@5 | graph **0.47 / 0.23** vs vector **0.97 / 0.72** (single-hop / multi-hop) | paired bootstrap, 30 + 30 questions, Holm p < 0.001 for both |
| Hybrid (vector + graph, RRF) vs vector | single-hop 0.67 vs 0.97 (-0.30, 95% CI [-0.47, -0.17], Holm p < 0.001); multi-hop 0.63 vs 0.72 (n.s.) | same |
| Best retriever | BM25 alone or fused with vector: recall@5 1.00 / 0.80-0.82, complete@10 multi-hop 0.77-0.90 | the questions share ~76% of their content words with the gold chunks |
| Answer correctness, 24 questions x 3 systems | vector **15 / 24**, hybrid **13 / 24**, graph **4 / 24** correct | reference labels; graph vs vector exact McNemar Holm p = 0.010, hybrid vs vector p = 0.75 |
| Graders vs reference labels, 72 answers | key-term rule kappa **0.94**; LLM judge ("correct") kappa 0.75; judge counting "partial" as a pass kappa 0.40 | reference labels from a blind sheet, single annotator |
| Extracted graph quality | 272 of 378 triples (72%) pass validation; 25 of 40 sampled kept triples fully supported by the source, 10 partly, 5 not | spot-check against the source sentences, single annotator |

1. **On this corpus and these questions, graph retrieval loses to vector search, and hybrid fusion does not recover the
   gap.** Linking the question to entities and expanding one hop finds a gold passage in the top 5 for 47% of
   single-hop and 23% of multi-hop evidence; vector search finds 97% and 72%. Fusing the graph list into the vector list
   lowers single-hop recall@5 from 0.97 to 0.67. The same fusion with BM25 instead of the graph raises it to 1.00, so
   fusion itself is not the problem: the graph list is.
2. **The multi-hop case Graph RAG is designed for does not favour the graph either.** On 16 bridge questions (the second
   passage is reached through an entity named only in the first, e.g. "red oil" -> MIL-H-5606 -> its seal materials),
   complete@10 is 0.25 for the graph, 0.50 for hybrid and 0.62 for vector. A vector-seeded variant that adds chunks
   about graph neighbours of the top-3 hits keeps single-hop recall (0.97) but halves multi-hop complete@10 (0.70 ->
   0.37, Holm p < 0.001): the neighbour chunks push the second gold passage out of the top 10.
3. **Every hop along graph edges lowers recall** ([sensitivity](#graph-settings)). Entity matching alone (0 hops)
   reaches recall@5 0.77 / 0.62, one hop 0.47 / 0.23, two hops 0.30 / 0.18. Expansion from broad seeds ("brake",
   "wheel", "pump", each mentioned in 20-35% of chunks) floods the ranking. At 0 hops no edges are used at all, and
   that is the best setting: the extracted relations add nothing that matching entity names does not already give.
4. **Extraction coverage matters.** The LLM read 126 of 375 chunks (the GPU budget). Where every gold chunk was in an
   extracted window (10 questions), graph recall@5 is 0.75; where none was (36 questions), 0.25. Vector search is at
   1.00 and 0.90 on the same groups.
5. **Answers follow retrieval.** With every gold passage in the 5-chunk context, `qwen3:4b` answers 30 of 34 correctly;
   without, 2 of 38. Graph context produced 4 correct answers out of 24 and 11 replies that narrate a search instead of
   answering. On the 12 multi-hop questions hybrid answers 6 correctly and vector 4 (not significant).
6. **A 4B judge needs a strict verdict.** Taking only "correct" as a pass, the judge agrees with the reference labels on
   88% of answers (6 false passes, 3 false fails; kappa 0.56 on multi-hop answers). Counting "partial" as a pass adds 17
   false passes. A key-term rule per question disagrees on 2 of 72.

These are negative results for Graph RAG under a tight budget, not a general verdict: the questions were written from
the text and favour lexical matching, the graph covers a third of the corpus and came from a 4B model. The
[limitations](#validation-and-limitations) section lists what could change them.

## Results

### Retrieval

| Method (60 questions) | recall@5 single | recall@5 multi | complete@10 single | complete@10 multi | MRR@10 all |
|---|---:|---:|---:|---:|---:|
| BM25 | **1.000** | 0.800 | **1.000** | **0.900** | 0.888 |
| Vector (BGE-small, FAISS) | 0.967 | 0.717 | 0.967 | 0.700 | 0.848 |
| Graph (entity linking + 1 hop) | 0.467 | 0.233 | 0.567 | 0.200 | 0.281 |
| Vector + BM25 (RRF) | **1.000** | **0.817** | **1.000** | 0.767 | **0.887** |
| Hybrid: vector + graph (RRF) | 0.667 | 0.633 | 0.833 | 0.600 | 0.564 |
| Vector + graph expansion | 0.967 | 0.633 | 0.967 | 0.367 | 0.844 |

<sub>[`retrieval_summary.csv`](reports/results/retrieval_summary.csv), per question in
[`retrieval_per_question.csv`](reports/results/retrieval_per_question.csv). recall@k: share of a question's evidence
pieces found in the top k; complete@k: all pieces found.</sub>

| Paired comparison (Holm over 20 tests) | single-hop recall@5 | multi-hop recall@5 | multi-hop complete@10 |
|---|---|---|---|
| graph - vector | -0.50 [-0.67, -0.33] \*\* | -0.48 [-0.63, -0.33] \*\* | -0.50 [-0.70, -0.27] \*\* |
| hybrid - vector | -0.30 [-0.47, -0.17] \*\* | -0.08 [-0.23, 0.07] | -0.10 [-0.30, 0.10] |
| hybrid - (vector + BM25) | -0.33 [-0.50, -0.17] \*\* | -0.18 [-0.32, -0.05] (p = 0.11) | -0.17 [-0.37, 0.03] |
| (vector + graph expansion) - vector | 0.00 | -0.08 [-0.15, -0.02] (p = 0.10) | -0.33 [-0.50, -0.17] \*\* |
| BM25 - vector | +0.03 [0.00, 0.10] | +0.08 [-0.02, 0.18] | +0.20 [0.00, 0.40] (p = 0.48) |

<sub>Paired bootstrap (4,000 resamples), 95% CI in brackets; \*\* Holm-adjusted p < 0.001
([`retrieval_tests.csv`](reports/results/retrieval_tests.csv)).</sub>

![Recall at k](reports/figures/02_recall_curve.png)

Graph-only retrieval stays below every other method at all k up to 20 (multi-hop recall@20 0.53 vs 0.90 for vector).
On the 10 cross-chapter multi-hop questions vector complete@10 falls to 0.40 (0.85 within one chapter), the graph to
0.10 and hybrid to 0.20; BM25 stays at 0.90 ([`retrieval_by_chapter_span.csv`](reports/results/retrieval_by_chapter_span.csv)).
Entity linking found an exact entity name in 54 of 60 questions (1.9 seeds on average) and used the embedding fallback
for 6.

### Graph settings

![Graph sensitivity](reports/figures/03_graph_sensitivity.png)

| Graph only, recall@5 (single / multi) | 0 hops | 1 hop (default) | 2 hops |
|---|---|---|---|
| LLM relations (validated) | 0.77 / 0.62 | 0.47 / 0.23 | 0.30 / 0.18 |
| LLM relations incl. type-rule violations | 0.73 / 0.62 | 0.50 / 0.28 | 0.37 / 0.23 |
| Co-mention edges, no LLM relations | 0.77 / 0.62 | 0.23 / 0.28 | 0.20 / 0.18 |

<sub>[`graph_sensitivity.csv`](reports/results/graph_sensitivity.csv). Computed after the main run; the default (1 hop,
neighbour weight 0.5, at most 10 neighbours per node) was fixed before any evaluation. Even at 0 hops, hybrid
(0.90 / 0.65) stays below vector (0.97 / 0.72).</sub>

At one hop, the LLM's typed relations beat plain co-mention edges for single-hop questions (0.47 vs 0.23): the
extracted relations are more selective than co-occurrence. They still do worse than not expanding at all.

![Extraction coverage](reports/figures/07_extraction_coverage.png)

<sub>[`retrieval_by_extraction_coverage.csv`](reports/results/retrieval_by_extraction_coverage.csv). The groups differ in
difficulty too (vector also scores higher on the 10 fully extracted questions), but the graph's gap to vector narrows
from 0.65 to 0.25.</sub>

### Answers

![Answers](reports/figures/04_answers.png)

| 24 questions (12 single, 12 multi) | Vector | Graph | Hybrid |
|---|---:|---:|---:|
| Correct (reference labels) | **0.62** [0.43, 0.79] | 0.17 [0.07, 0.36] | 0.54 [0.35, 0.72] |
| Correct (LLM judge, "correct" only) | 0.58 | 0.25 | 0.62 |
| Correct (key-term rule) | 0.67 | 0.21 | 0.54 |
| Context contains every gold passage | 0.71 | 0.17 | 0.54 |
| Single-hop / multi-hop correct (reference) | 11 / 4 | 4 / 0 | 7 / 6 |
| Replies narrating a search instead of answering | 1 | 11 | 3 |

<sub>Wilson 95% intervals. [`answer_summary.csv`](reports/results/answer_summary.csv),
[`answer_tests.csv`](reports/results/answer_tests.csv) (exact McNemar, Holm per grader: graph vs vector p = 0.010,
hybrid vs graph p = 0.023, hybrid vs vector p = 0.75 with the reference labels), every answer in
[`answers_scored.csv`](reports/results/answers_scored.csv).</sub>

The answer model is not the bottleneck when retrieval works: 30 of 34 answers with complete context are correct
([`answer_by_context.csv`](reports/results/answer_by_context.csv)). The four failures with complete context are a
misread value (twice: the pump's zero-flow pressure answered with the 1,100 psi depressurized value), an answer to only
one half of a two-part question, and a Cleveland brake answer that borrows the Goodyear brake's wear pin. When the context lacks the answer, `qwen3:4b` (run with thinking off) often writes
"The question asks ... Let me check the excerpts" into the answer field, 15 of 72 replies, 4 of them cut off at the
200-token cap.

### Judging the judge

![Judge agreement](reports/figures/08_judge_agreement.png)

| Grader vs reference labels (72 answers) | Agreement | Cohen's kappa | False passes | False fails |
|---|---:|---:|---:|---:|
| Key-term rule | **0.97** | **0.94** | 2 | 0 |
| LLM judge, "correct" only | 0.88 | 0.75 (multi-hop 0.56) | 6 | 3 |
| LLM judge, "correct" or "partial" | 0.68 | 0.40 | 23 | 0 |

<sub>[`judge_agreement.csv`](reports/results/judge_agreement.csv). The judge is the same `qwen3:4b` with a reference
answer in the prompt.</sub>

The judge's false passes are mostly multi-hop answers that get one half right, e.g. an answer that identifies "red oil"
as MIL-H-5606 but never names the seal materials the question asks for.

### The extracted graph

![Extraction](reports/figures/05_extraction.png)

| | |
|---|---|
| Extraction | 63 windows of 2 consecutive chunks (every third pair: 126 of 375 chunks), up to 6 triples each, 193 output tokens per call on average, 0 unparseable replies |
| Validation | 378 triples returned; rejected: 47 types outside the relation's domain/range, 32 with an entity not in the passage, 16 schema-invalid (e.g. invented relation names), 10 generic entities, 1 self-loop; **272 kept** |
| Graph | 297 entities (172 component, 42 system, 34 hazard, 20 material, 20 procedure, 6 inspection, 3 tool), 264 distinct relation edges, 44 connected components (largest 155 entities), 85% of entities with at most 2 relations |
| Entity mentions | 2,829 chunk-entity links by exact token match on every chunk's section path and text; every chunk mentions at least one entity |
| Spot-check of 40 kept triples | 25 supported, 10 partly (right entities, wrong relation, direction or type), 5 unsupported; PART_OF 14 / 15 supported, CAUSES 1 / 6 ([`triple_spotcheck.csv`](reports/results/triple_spotcheck.csv)) |

![Graph neighbourhood](reports/figures/06_graph_neighbourhood.png)

## Data

| | |
|---|---|
| Source | FAA, *Aviation Maintenance Technician Handbook - Airframe*, **FAA-H-8083-31B (2023)**, the single 1,052-page PDF linked from [faa.gov handbooks](https://www.faa.gov/regulations_policies/handbooks_manuals/aviation) (112 MB, SHA-256 checked on every run, see [`run_metadata.json`](reports/results/run_metadata.json)) |
| Chapters used | **Chapter 12, Hydraulic & Pneumatic Power Systems** (handbook pages 12-1 to 12-52, PDF pages 680-731) and **Chapter 13, Aircraft Landing Gear Systems** (13-1 to 13-92, PDF pages 732-823) |
| Corpus | 144 pages -> 1,048 body paragraphs, 237 figure captions, 198 headings -> 188 sections -> **375 chunks**, 60,850 words (139 chunks in chapter 12, 236 in chapter 13; median 176 words) ([`chunks.csv`](reports/results/chunks.csv)) |
| Questions | 60 reference questions written from the handbook text (30 single-hop, 30 multi-hop: 16 bridge, 14 compound, 10 spanning both chapters) with verbatim evidence quotes, reference answers and key terms ([`data/eval/questions.json`](data/eval/questions.json)) |
| License | FAA handbooks are U.S. Government works in the public domain. The PDF is downloaded to `data/raw/` and not redistributed; chunk text derived from it is included in the results |

Models: [`qwen3:4b`](https://ollama.com/library/qwen3) through Ollama (Apache-2.0) for extraction, answers and
judging; [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT) for embeddings.

## Method

```
PDF (PyMuPDF) -> lines classified by font -> sections -> ~180-word sentence-aligned chunks with "chapter > section" headers
   |                                                   |
   |  every 3rd pair of chunks -> qwen3:4b JSON triples -> Pydantic + grounding + type rules -> NetworkX graph
   |                                                   |       entity names matched in every chunk (mentions)
   v                                                   v
vector: BGE-small + FAISS            graph: question -> entities (longest exact match, else 2 nearest names)
BM25 (bm25s)                                -> 1-hop expansion (weight 0.5) -> chunks scored by sum of weight x IDF
                                     hybrid: RRF(vector, graph); control: RRF(vector, BM25)
   -> top 5 chunks -> qwen3:4b answer (JSON, citations) -> key-term rule, qwen3:4b judge, reference labels
```

- **Parsing.** Body text is Times 10 pt; headings are bold sans or bold-italic serif at 10-11 pt; figure callouts are
  small Helvetica and are dropped; page footers and soft hyphens are removed. Blocks are read column by column. All 198
  headings of the PDF outline for the two chapters were detected (one bold figure label was dropped because it is not in
  the outline). PyMuPDF's table finder proposed 107 grids, all line drawings inside figures, and a quality filter
  rejected every one; no page lacked a text layer, so the OCR fallback (PyMuPDF + Tesseract) never ran.
- **Chunks.** Sections under 40 words fold into the next section; sections are split into balanced chunks of whole
  sentences (~180 words) with figure captions appended; each chunk is indexed with the header
  `chapter > section > subsection`.
- **Extraction.** Up to 6 triples per window as `[head, head_type, relation, tail, tail_type]` arrays (arrays instead of
  keyed objects roughly halve the generated tokens). Entity types: system, component, procedure, hazard, tool,
  inspection, material. Relations: PART_OF, CONNECTED_TO, POWERED_BY, CONTROLS, USES_MATERIAL, PROCEDURE_FOR,
  INSPECTION_OF, REQUIRES_TOOL, CAUSES, PREVENTS, each with domain/range rules. A triple is kept only if it is
  schema-valid, both entities are specific, the types fit the relation, and every word of both entities occurs in the
  passage ([`amtgraph/schema.py`](amtgraph/schema.py)).
- **Graph.** Entities are normalised (lower case, singular, no article) and corpus-defined acronyms such as `PTU`
  are mapped to their long form. Chunks link to every entity whose tokens occur in their section path or text.
  `idf(e) = ln((N + 1) / (df(e) + 1)) + 1` over the 375 chunks.
- **Graph retrieval.** `score(chunk) = sum over linked or expanded entities e it mentions of w(e) * idf(e)`, with
  `w = 1` for question entities and `0.5` per hop for neighbours; ties broken by vector similarity. The sum is
  correctly rounded (`math.fsum`), so equal scores tie exactly and do not depend on the order in which entities are
  visited. Hybrid uses reciprocal rank fusion, `score(d) = sum over lists of 1 / (60 + rank(d))`.
- **Metrics.** A multi-hop question has two evidence pieces; a piece counts as found if any chunk containing one of its
  quotes is retrieved. recall@k, complete@k, MRR@10; paired bootstrap with Holm correction for retrieval, exact McNemar
  with Holm for answers, Wilson intervals for proportions, Cohen's kappa for grader agreement.
- **Answers.** 12 single-hop and 12 multi-hop questions drawn at random (seed 0) before any answer was generated.
  `qwen3:4b`, thinking off, temperature 0, seed 0, JSON schema output, 200-token cap; every reply is cached in SQLite
  under a hash of the model, options, messages and schema.
- **Reference labels** (answers and triples) were assigned from blind sheets: answers shuffled with the
  system names and judge verdicts hidden, judged against the reference answer and handbook text (correct = every part of
  the question answered without error); triples judged against their source sentences. A single annotator, not
  independently validated: [`data/labels/`](data/labels/).

## Validation and limitations

- **No external benchmark exists for this corpus**, so validation is internal: the parser against the PDF outline
  (198 / 198 headings), the graders against reference labels, the extracted triples against their sources, and the
  retrieval comparison against two non-graph controls (BM25 and vector + BM25 fusion).
- **The questions favour lexical retrieval.** All 60 were written from the handbook text by a single annotator; on average 76% of a
  question's content words occur in its gold chunks ([`eval_set.csv`](reports/results/eval_set.csv)). This is why
  BM25 is the strongest retriever, and paraphrased questions from technicians could narrow the gap between vector and
  BM25. They would not obviously help the graph, whose entity linking also relies on exact names.
- **The graph is small and partial.** One 4B model, one prompt, 6 triples per window, a third of the corpus read; 85%
  of entities have one or two relations and 15 of 40 sampled kept triples are wrong or mis-typed. A larger
  extraction model, extraction from every chunk, entity resolution beyond string normalisation, community summaries
  (as in Microsoft's GraphRAG) or a reranker on top of graph candidates could all change the outcome; none was tested.
- **Small samples.** 30 + 30 retrieval questions and 24 answered questions. Differences of a few questions between
  hybrid and vector answers are within noise.
- **One development fix after the first full run.** Entity mentions were first linked on each chunk's full header,
  which includes the chapter title, so every chunk "mentioned" chapter-title entities such as *aircraft landing gear
  system*. Mentions now use the section path and text only. This changed little (graph recall@5 0.375 -> 0.350,
  hybrid 0.633 -> 0.650; 14 answers regenerated); the first-run tables are kept in
  [`reports/results/first_run_chapter_title_mentions/`](reports/results/first_run_chapter_title_mentions/). The
  *vector + graph expansion* method and the answer prompt's "write only the final answer" sentence were added after a
  3-window smoke test and before the full run.
- **One run, greedy decoding, one model.** The narrated replies (15 of 72) count as wrong; a model with a separate
  reasoning channel or a larger token cap would answer some of them.
- **Neo4j was not run.** The verified run used NetworkX in process. `docker-compose.yml`,
  [`scripts/load_neo4j.py`](scripts/load_neo4j.py) and the Cypher export written by the pipeline
  (`data/neo4j/graph.cypher`) are provided for real use but were not executed against a database.
- **Compute.** About 8.5 GPU-minutes on a laptop RTX 4050: 244 LLM calls with 500 s of model time in total (63
  extraction calls, 151 answer and judge calls including 14 after the fix above, 22 answer and judge calls in two
  smoke tests, 8 prompt and timing probes; all stored in the reply cache, see `llm_usage` in
  [`run_metadata.json`](reports/results/run_metadata.json)) plus under 10 s of embedding. The full run took 6.6 minutes;
  re-runs from the caches take about 10 s.

## Reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -r requirements.txt
ollama pull qwen3:4b                      # Ollama must be running on localhost:11434
python scripts/run_pipeline.py --quick    # smoke test: 3 extraction windows, 2 answered questions (data/cache/smoke/)
python scripts/run_pipeline.py            # full run: downloads the 112 MB handbook once, ~7 min with empty caches
python scripts/make_figures.py            # redraw figures from reports/results/
pytest
```

The handbook PDF is cached in `data/raw/`, chunks and embeddings in `data/cache/`, and every LLM reply in
`data/cache/llm_cache.sqlite`, so a re-run only computes what changed. If `data/labels/reference_labels.csv` and
`data/labels/triple_labels.csv` exist, a full run scores the graders and the triples against them, but only if the
answers and sampled triples are the ones in the saved labelling sheets. After a change that alters them (another model,
prompt or sample) the scores are left out; delete the labels file to get a new sheet to label.

| Environment variable | Effect |
|---|---|
| `AMTGRAPH_LLM` | `ollama` (default) or `openai` (needs `pip install openai` and `OPENAI_API_KEY`; not used for the results) |
| `AMTGRAPH_OLLAMA_MODEL`, `OLLAMA_HOST` | Ollama model (default `qwen3:4b`) and server |
| `AMTGRAPH_OPENAI_MODEL` | OpenAI model name |

### Neo4j (optional)

```bash
docker compose up -d                                   # Neo4j 5 community, browser on http://localhost:7474
pip install neo4j
python scripts/load_neo4j.py --password "$NEO4J_PASSWORD"   # MERGE chunks, entities, RELATED and MENTIONS edges
docker compose down
```

The graph model is `(:Chunk)-[:MENTIONS]->(:Entity)-[:RELATED {relation}]->(:Entity)`, and
`amtgraph.neo4j_export.RETRIEVAL_CYPHER` is the 1-hop retrieval query.

## Project structure

```
amtgraph/
  pdfparse.py      font-based line classification, headings vs PDF outline, table filter, OCR fallback
  chunking.py      sections, sentence splitting, balanced ~180-word chunks with contextual headers
  corpus.py        handbook download (SHA-256 pinned), parse + chunk cache
  schema.py        Pydantic triple schema, relation domain/range rules, entity normalisation, grounding check
  extract.py       extraction prompt, extraction windows, validation and provenance of triples
  llm.py           Ollama / OpenAI chat with JSON schemas and a SQLite reply cache
  graph.py         NetworkX knowledge graph, acronym aliases, entity mentions, entity linking, k-hop and expansion retrieval
  retrieval.py     BGE-small + FAISS, BM25 (bm25s), reciprocal rank fusion
  evalset.py       reference questions, gold chunks located by verbatim quotes
  qa.py            answer prompt and reference-guided judge
  scoring.py       evidence-piece recall, key-term rule, bootstrap, McNemar, Holm, Wilson, kappa
  labels.py        labelling sheets, and the check that reference labels still belong to the current items
  neo4j_export.py  graph tables, Cypher export, retrieval query
  figures.py       report figures; plotting.py shared colorblind-safe styling
scripts/           run_pipeline.py (everything), make_figures.py, load_neo4j.py
data/eval/         questions.json (60 reference questions)
data/labels/       reference labels for answers and triples, and the blind sheets they were assigned from
notebooks/         analysis.ipynb, the walkthrough with tables and example answers
reports/           figures/ and results/ (every number quoted above)
tests/             pytest suite on synthetic chunks: parsing helpers, chunking, triple validation, graph linking and
                   retrieval, evidence location, metrics, LLM cache, label sheets, Cypher export
.github/workflows/ CI: pyflakes and pytest on every push (CPU-only PyTorch; no handbook, model or Ollama needed)
docker-compose.yml Neo4j 5 for real use
```

## License

Code: Copyright (c) 2026 Chetan Sai Yarlagadda, licensed under the GNU Affero General Public License v3.0 (see
[LICENSE](LICENSE)), because the project uses PyMuPDF, which is dual-licensed AGPL-3.0 / commercial. Data: the FAA
handbook is a public-domain U.S. Government work. Models keep their own licenses (qwen3 Apache-2.0,
bge-small-en-v1.5 MIT).

---

<div align="center">
<sub>Built by <a href="https://chetansaiyarlagadda.com">Chetan Sai Yarlagadda</a> · <a href="https://github.com/ChetanYarlagadda">more projects</a></sub>
</div>
