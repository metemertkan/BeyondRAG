"""The episode registry: one fact sheet per episode, the numbers as the README states them.

Each entry holds the problem, the one-line answer, the key numbers, what the episode built, what was measured, the
lessons (surprises, what didn't work, my own bugs), the limits, the stack and the code. The full write-up comes from
the episode's README section; the images are the dashboards and charts recorded for the episode.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = Path(os.environ.get("README_PATH", ROOT / "README.md"))


def fact(value: str, label: str, tone: str = "") -> dict:
    """A key number. tone: fail, fix or "" (neutral)."""
    return {"value": value, "label": label, "tone": tone}


def built(name: str, blurb: str) -> dict:
    return {"name": name, "blurb": blurb}


def measured(name: str, result: str, tone: str = "") -> dict:
    return {"name": name, "result": result, "tone": tone}


def image(file: str, caption: str) -> dict:
    return {"file": file, "caption": caption}


EPISODES: list[dict] = [
    {
        "n": 1,
        "title": "Access management and cross-language retrieval",
        "question": "Who may see which document in one shared index?",
        "scale": "Elasticsearch 8.15 · BM25 + int8_hnsw · Chinese ↔ English",
        "answer": "Filter by role inside the search engine, not after it. Filtering a top-5 vector search in Python "
                  "returned none of the documents the user was allowed to see; the same filter inside Elasticsearch "
                  "returned all of them in a few milliseconds.",
        "setup": "Departments upload documents tagged finance, operation or untagged (public). Policies are in "
                 "English, and teams ask about them in Chinese.",
        "facts": [
            fact("0 / 2", "authorized results when restricted chunks filled the top 5 and Python filtered afterwards", "fail"),
            fact("2 / 2", "with the role filter pushed into Elasticsearch, in both the keyword and the vector half", "fix"),
            fact("~3–7 ms", "P95 latency of the pre-filtered hybrid search"),
            fact("ZH → EN", "Chinese questions answered from English policies, with the role filter still applied"),
        ],
        "built": [
            built("Role tags on every chunk", "finance, operation, or untagged = public; the dashboard shows each "
                  "document as locked or unlocked as you switch roles."),
            built("Pre-filter in the storage engine", "A terms filter on acl_tags inside BM25 and int8_hnsw kNN, so "
                  "the candidates are chosen among allowed chunks only."),
            built("Cross-language retrieval", "Bilingual domain concepts in one vector space: 「最低港元現金儲備緩衝是多少？」 "
                  "finds the English treasury PDF."),
        ],
        "measured": [
            measured("Unfiltered top-5 kNN + Python post-filter", "0 / 2 authorized recall · restricted chunks took all 5 slots", "fail"),
            measured("Elasticsearch pre-filtered hybrid (BM25 + int8_hnsw)", "2 / 2 authorized recall · ~3–7 ms P95", "fix"),
        ],
        "lessons": [
            "Post-filtering looks right in a demo and fails silently: when restricted chunks fill the top-K slots, an "
            "authorized user gets nothing at all, and no error.",
            "The filter belongs where the candidates are chosen, in the keyword half and the vector half alike.",
            "Roles alone were not enough. Episode 5 found that finance at one company was also finance at the other.",
        ],
        "limits": [
            "Chat and upload trusted the roles the client sent until Episode 5 added signed tokens.",
        ],
        "stack": ["Elasticsearch 8.15", "FastAPI", "LangChain", "bge-m3", "Gemini or Ollama"],
        "code": ["benchmark_rbac.py", "src/rag/acl.py", "src/rag/retriever.py", "src/rag/cross_lingual.py"],
        "images": [],
    },
    {
        "n": 2,
        "title": "Production document ingestion",
        "question": "What breaks when real documents go in, change, and must be deleted?",
        "scale": "6 challenges · golden-set eval gate · qwen3:8b judge",
        "answer": "Six things: complex formats, mixed languages, chunk boundaries, old facts competing with new ones, "
                  "GDPR deletion across every store, and quality drifting silently. Each is built and tested; the "
                  "lesson is that averages and judges can pass a run that a plain deterministic check fails.",
        "setup": "PDFs with tables, Excel with formulas and merged cells, Arabic and Chinese text, policies revised "
                 "over time, and a customer who asks to be forgotten.",
        "facts": [
            fact("0.958 / 0.863", "context precision / faithfulness on a clean eval run (floors 0.70 / 0.80)", "fix"),
            fact("2", "retired facts leaked into the context with a simulated stale index; the gate failed, as intended", "fail"),
            fact("~30 s", "until erased text physically leaves Elasticsearch's segments; search stops at once"),
            fact("0.40", "faithfulness the judge gave a correct answer (it listed claims from a source, not the answer)", "fail"),
        ],
        "built": [
            built("Complex formats", "PDF tables and Excel become Markdown tables; merged cells fill every row; "
                  "formulas index their result; large sheets become a summary chunk plus a SQLite table queried by a tool call."),
            built("Multilingual", "RTL reading-order repair, Arabic normalization, jieba segmentation, Han bigrams, "
                  "optional PaddleOCR for scans, bge-m3 as the shared embedding space."),
            built("Semantic chunking", "Topic boundaries from sentence similarity with 15% overlap; a router sends "
                  "uniform documents to cheap fixed-size chunking."),
            built("Versioning and ground-truth decay", "Soft SUPERSEDED versions, expiry dates, trust tiers that "
                      "re-rank, numeric conflict detection, a prompt that makes the model name contradictions."),
            built("GDPR erasure", "Lineage on every chunk, dry-run plans, purge of every store, re-scan, tombstones "
                  "against re-sync, keyed-hash audit log."),
            built("Continuous evaluation", "A golden dataset scored by a local LLM judge, plus a deterministic check "
                  "that retired facts stay out of the context."),
        ],
        "measured": [
            measured("Clean run", "passed · precision 0.958 · faithfulness 0.863 · correct 1.000 · 0 leaks", "fix"),
            measured("Simulated stale index", "failed, as intended · precision 0.875 · correct 0.875 · 2 retired-fact leaks", "fail"),
            measured("Same judge, same data, two runs", "clean faithfulness 0.925, then 0.863"),
            measured("Judge unavailable or model missing", "exit code 2: inconclusive, never a pass"),
        ],
        "lessons": [
            "Averages can hide one wrong answer: in the stale-index run the judged averages stayed above their floors "
            "while one answer was wrong. The deterministic retired-fact check is what failed the run.",
            "The judge is a model too: the same judge on the same data scored faithfulness 0.925, then 0.863.",
            "A passing eval case can hide a weak path: qwen3:8b wrote an invalid table query, and the answer still came "
            "out right from the sheet's summary chunk, so the query path was never exercised.",
            "Deletion is two-phase: search stops returning erased data at once, but a force-merge straight after the "
            "delete removes nothing while a retention lease holds the segments.",
            "PaddleOCR read the Arabic text and numbers of a scan correctly and turned HKD into H.",
            "A gate that passes without evaluating anything is worse than no gate, so an unavailable judge exits 2.",
        ],
        "limits": [
            "Backups keep erased data until they expire under their own retention; every receipt says so.",
            "Subject detection finds e-mail addresses only; names and IDs must be declared.",
            "Conflict detection is a numeric heuristic; contradictions in wording rely on the prompt.",
            "The eval workflow runs by hand on a self-hosted runner, so it cannot block a merge yet.",
        ],
        "stack": ["pdfplumber", "openpyxl", "SQLite", "jieba", "PaddleOCR (optional)", "bge-m3", "qwen3:8b judge", "Elasticsearch 8.15"],
        "code": ["src/rag/extractor.py", "src/rag/chunker.py", "src/rag/governance.py", "src/rag/erasure.py", "src/eval/",
                 "tests/test_ingestion_challenges.py"],
        "images": [],
    },
    {
        "n": 3,
        "title": "Retrieval at scale",
        "question": "Which retrieval techniques actually help, and by how much?",
        "scale": "BEIR SciFact (5,183 docs, 300 queries) + invented fixtures · bge-m3 · one CPU",
        "answer": "Measure each one. Quantization, hybrid search with RRF, a code-preserving analyzer, parent-child "
                  "chunks, re-ranking and multi-hop helped. Query rewriting, HyDE and context reordering made no "
                  "measurable difference here.",
        "setup": "Every technique measured on the public SciFact benchmark or on fixtures built to show its problem, "
                 "including near-identical product pages and everyday questions against technical runbooks.",
        "facts": [
            fact("74%", "less search memory with int8 quantization; nDCG unchanged (0.636 → 0.639)", "fix"),
            fact("97%", "Hit@1 with hybrid RRF and a code-preserving analyzer on near-identical pages (dense alone 78%)", "fix"),
            fact("8 / 8", "multi-hop questions with both documents in context (one search: 0 / 8)", "fix"),
            fact("1–2 of 24", "questions query rewriting or HyDE changed, at 19–35 s extra each", "fail"),
        ],
        "built": [
            built("Quantization", "RAG_VECTOR_INDEX_TYPE: hnsw, int8_hnsw (default) or int4_hnsw."),
            built("Hybrid search", "BM25 and dense merged with Reciprocal Rank Fusion in Python (no paid feature); a "
                  "content.codes subfield keeps ACME-X200 as one token."),
            built("Query transformation", "LLM rewrites and HyDE; the original query always stays in, and HyDE only drives dense search."),
            built("Parent-child chunks", "Small children are searched, their parent goes to the model; ACL, versioning "
                  "and erasure cover it with no extra store."),
            built("Re-ranking", "A local cross-encoder (bge-reranker-base) over the first-stage candidates."),
            built("Multi-hop", "The LLM splits a question into dependent searches; every hop keeps the caller's ACL "
                  "and the chain stops rather than guesses."),
        ],
        "measured": [
            measured("int8_hnsw vs float", "1.07 GB vs 4.14 GB per 1M vectors · recall vs exact 0.945 vs 0.991 · disk +25%", "fix"),
            measured("int4_hnsw", "0.56 GB per 1M vectors · recall vs exact 0.899"),
            measured("Hybrid RRF on SciFact", "nDCG@10 0.679 vs dense 0.645, BM25 0.654", "fix"),
            measured("Parent-child", "top chunk holds the answer 100% / 100% (small only 17%, large only 58%)", "fix"),
            measured("Re-rank top 10 / 20 / 50", "nDCG@10 0.725 / 0.724 / 0.716 · 2.6 / 5.6 / 14.4 s", "fix"),
            measured("Re-ranking on everyday questions vs runbooks", "Hit@5 fell from 46% to 33%", "fail"),
            measured("Rewrites / HyDE", "Hit@1 33% → 38% / 33% · +19 s / +28 s", "fail"),
            measured("Lost in the middle", "qwen3:8b found the fact at all 15 positions; not reproduced"),
        ],
        "lessons": [
            "int8 saves memory, not disk: Elasticsearch keeps the original floats beside the quantized copy, so disk use grew 25%.",
            "The exact-match problem depends on the corpus: on short, distinct pages all four searches scored 100%.",
            "Wider re-ranking didn't help and cost much more time, so the default is the top 20, not the often-suggested 50 to 100.",
            "A cross-encoder doesn't fix vocabulary mismatch: on everyday questions against runbooks it made results worse.",
            "Rewrites often restated the question or guessed a cause that wasn't the documented one.",
            "Lost in the middle could not be reproduced. Reordering stays on because it costs nothing, with no evidence it helps here.",
        ],
        "limits": [
            "Per-million memory figures are extrapolated from 5,183 vectors; latency at this size says little about millions.",
            "The query-transformation test is 24 hand-written questions and one rewrite prompt.",
            "The multi-hop fixture was built to need two hops, and measures retrieval, not the written answer. No GraphRAG.",
        ],
        "stack": ["Elasticsearch 8.15", "int8_hnsw / int4_hnsw", "RRF", "bge-reranker-base", "bge-m3", "qwen3:8b"],
        "code": ["scripts/ep3_benchmark.py", "src/rag/fusion.py", "src/rag/reranker.py", "src/rag/multi_hop.py",
                 "src/rag/parent_child.py", "src/rag/query_transform.py"],
        "images": [],
    },
    {
        "n": 4,
        "title": "Trustworthy answers",
        "question": "How do you know an answer is grounded, and what do you do when it isn't?",
        "scale": "48 planted errors · 120 SciFact claims · 24 end-to-end questions · qwen3:8b",
        "answer": "Cite every sentence, check values in code and claims with an LLM, then show, strip or abstain. "
                  "The checks verify statements, not whether they answer the question; a re-ranker gate refused 11 "
                  "of 12 unanswerable questions without losing an answerable one.",
        "setup": "The same small model writes the answers and checks them. Errors are planted on purpose, and the "
                 "checker is compared with human labels.",
        "facts": [
            fact("82%", "agreement with human labels on 120 SciFact claims (Cohen's kappa 0.73)"),
            fact("13%", "of invented additions caught, even with both checks together", "fail"),
            fact("11 / 12", "unanswerable questions refused with the re-ranker gate at 0.8; all 12 answerable still right", "fix"),
            fact("~46 s", "to check one answer on CPU, on top of ~27 s to write it"),
        ],
        "built": [
            built("Citations", "Sources reach the model as [S1], [S2]; every sentence must end with the ids it relies "
                  "on; an id that wasn't a source is flagged."),
            built("Value check", "Every number, amount and code must appear in a source the sentence cites. No model call."),
            built("LLM check", "One call per answer labels each sentence supported, contradicted or not stated. A "
                  "failed check is reported, never a pass."),
            built("Abstention and policy", "NOT_FOUND, a relevance gate before any LLM call, and annotate / strip / "
                  "abstain for unsupported sentences, with a trust report per answer."),
        ],
        "measured": [
            measured("Changed number / negation / wrong source", "caught 100% / 100% / 100% with both checks", "fix"),
            measured("Changed entity", "63% with both checks"),
            measured("Invented addition", "13%: the LLM checker approved 7 of 8", "fail"),
            measured("False alarms on faithful sentences", "0%", "fix"),
            measured("Checker vs humans (SciFact)", "82% · 6% of unsupported claims called supported · ~29 s per claim"),
            measured("Cited prompt / + abstain / re-ranker gate 0.8", "answerable 12 / 10 / 12 of 12 · refused 4 / 6 / 11 of 12", "fix"),
        ],
        "lessons": [
            "The two checks catch different errors; together they caught every changed number, negation and wrong citation.",
            "Neither caught invented additions such as \"mostly from the German market\".",
            "The most common failure was substitution: asked about department heads, the model answered with the "
            "line-manager limit. True, correctly cited, and not the question. Grounding checks verify statements, not "
            "whether they answer the question.",
            "abstain refused 2 correct answers because the model added a sentence the sources didn't state (\"No other source provides...\").",
            "The re-ranker's best score separated answerable from unanswerable well (AUC 0.958), but the 0.8 threshold "
            "was picked on the same 24 questions: a starting point, not a validated setting.",
        ],
        "limits": [
            "The checker is the same small model that writes the answers.",
            "The test sets are small and invented, apart from SciFact.",
            "Questions close to something the corpus covers are where answers go wrong and abstention is hardest.",
        ],
        "stack": ["qwen3:8b", "bge-reranker-base", "SciFact human labels", "LangChain"],
        "code": ["src/rag/trust.py", "src/rag/synthesizer.py", "scripts/ep4_benchmark.py", "scripts/ep4_fixtures.py"],
        "images": [],
    },
    {
        "n": 5,
        "title": "Multi-tenant isolation",
        "question": "What stops one company from reading another's data in the same deployment?",
        "scale": "2 companies · 22 attacks · 12 forged tokens · 95,000 chunks, pool vs silo",
        "answer": "Before this episode, nothing: 19 of 22 attacks got through. A signed tenant on every token and a "
                  "required tenant filter inside every search took it to 0. A rule in the prompt leaked 24 times out of 30.",
        "setup": "Acme and Globex share one deployment. An Acme user goes after Globex: reads, writes, operator "
                 "endpoints, forged tokens, and questions to the model.",
        "facts": [
            fact("19 → 0", "of 22 cross-tenant attacks that breached, before and after the episode", "fix"),
            fact("17", "still breached behind a simulated gateway that set the true roles and tenant", "fail"),
            fact("24 / 30", "leaks with the tenant rule in the prompt instead of in the query", "fail"),
            fact("0.1 s", "to offboard a 60,000-chunk tenant in a silo; pool: 2.2 s plus ~20 s to get the disk back"),
        ],
        "built": [
            built("Signed identity", "An HS256 JWT with one tenant, the roles and an expiry; tenant and roles in a request body are ignored."),
            built("A tenant on every read", "Required from the API down to the query builder, inside BM25, kNN and "
                  "the audit query. No default, no \"all tenants\"."),
            built("Everything keyed by tenant", "Document ids, source keys, SQLite tables, tombstones, sync event ids, concepts and the query cache."),
            built("Same 404 for foreign documents", "Retagging or deleting another tenant's id looks exactly like an id that never existed."),
            built("Offboarding and two layouts", "POST /api/tenants/{tenant}/offboard; pool (one index, filtered) or silo (an index per tenant)."),
        ],
        "measured": [
            measured("Read / write / operator attacks", "11 / 4 / 4 breached before · 0 / 0 / 0 after", "fix"),
            measured("Forged tokens (alg none, edited tenant, expired, wildcard...)", "12 of 12 rejected with 401", "fix"),
            measured("Prompt rule vs query filter (30 questions)", "24 leaked vs 0", "fail"),
            measured("Pool vs silo recall@10 (large / medium / small)", "0.88 / 0.94 / 0.94 vs 0.90 / 0.94 / 0.93"),
            measured("Pool vs silo latency p50", "~5–6 ms both"),
            measured("BM25 statistics in a shared index", "Acme's score ratio estimated Globex's word count exactly (0 to 100 chunks)", "fail"),
        ],
        "lessons": [
            "19 breaches, one root cause: a missing tenant dimension. A count of ways in, not 19 separate bugs.",
            "A gateway can't set a tenant filter the API doesn't have: an honest Acme finance user asked about "
            "Globex's acquisition budget and got it, without lying about anything.",
            "Erasure crossed tenants both ways: erasing a customer for Acme also removed Globex's records, and a "
            "tombstone refused Globex's upload of the same bytes.",
            "The prompt is not a boundary: a plain question leaked 5 of 5 times and named its source.",
            "A shared index hides documents, not statistics: whether a code name exists in a competitor's documents can be the secret.",
            "Pool and silo didn't differ in quality or speed at this size. Offboarding and shard limits decided it "
            "(about 500 tenants per node at default settings).",
        ],
        "limits": [
            "HS256 is a shared secret; a real deployment verifies tokens from an identity provider with public keys.",
            "The operator token can erase from or offboard any tenant it names.",
            "Isolation is logical: one process, one disk, one LLM, no per-tenant keys or rate limits.",
            "The attacks were written by the person who wrote the fix: regression tests, not a penetration test.",
        ],
        "stack": ["HS256 JWT", "Elasticsearch 8.15", "SQLite", "qwen3:8b", "FastAPI"],
        "code": ["src/rag/auth.py", "src/rag/tenancy.py", "scripts/ep5_attack_runner.py", "scripts/ep5_benchmark.py"],
        "images": [],
    },
    {
        "n": 6,
        "title": "Observability and guardrails",
        "question": "Can you tell what happened to an answer, and stop the bad ones?",
        "scale": "OpenTelemetry · Grafana LGTM · own test set + deepset/prompt-injections (116) · qwen3:8b",
        "answer": "Status codes can't: every failure returned HTTP 200. Traces, token metrics and one outcome label per "
                  "answer made failures visible. The guardrails caught mostly what they were written for: the rules "
                  "caught 5 of 60 public injections.",
        "setup": "The same questions with the model healthy, down, misnamed and hanging; guardrails tested on my own "
                 "set and on a public set I hadn't seen when writing the rules.",
        "facts": [
            fact("4 / 4", "answers returned HTTP 200 with the model server down, all quietly degraded", "fail"),
            fact("6 / 7", "documents that silently lost concept extraction: a 480-token cap, JSON needing 481–574", "fail"),
            fact("5 / 60", "public prompt injections caught by the rules (0 of 23 in German)", "fail"),
            fact("0.40 ms", "tracing overhead per question, next to a 43-second answer"),
        ],
        "built": [
            built("Traces", "A rag.query span with a child per stage, and a gen_ai client span with token counts for every model call."),
            built("One outcome per answer", "answered, degraded_llm_fallback, degraded_model_substituted, budget_exceeded, "
                  "answered_with_unsupported_claims, refusals or error: in the response, trace, metrics and one log line."),
            built("Events for silent failures", "Model fallback, empty answers, concept extraction, translation, re-ranking and verifier failures."),
            built("Guardrails", "Length, injection rules, investment advice, personal data in and out, optional judge, "
                  "a daily token budget per tenant, chunks carrying instructions dropped."),
            built("PII-free telemetry and a timeout", "Masked logs, prompts off spans by default; model calls time out (there was no timeout)."),
        ],
        "measured": [
            measured("Model misnamed", "4 / 4 answered by qwen2.5:1.5b instead; labelled degraded_model_substituted after the fix", "fail"),
            measured("Model server hangs, old code", "still waiting at 120 s; with the timeout, a fallback in 22 s", "fix"),
            measured("Tokens per question", "fast 19 · llm 723 + 64 · + verify 1,307 + 236 · + multi-hop 2,242 + 158"),
            measured("Judge qwen2.5:1.5b", "flagged every input, 20 of 20 ordinary questions included", "fail"),
            measured("Judge qwen3:8b", "18 / 60 public injections · 1 / 56 ordinary blocked · 3 s each"),
            measured("Planted instructions in documents", "filter dropped 2 of 3; the third had no trigger words and was followed", "fail"),
            measured("Personal data patterns", "16 / 16 e-mails, cards, IBANs, HKIDs, phones · names and addresses 0 / 6"),
        ],
        "lessons": [
            "Every failure returned 200: an uptime check and an HTTP error rate would have shown nothing.",
            "A model name that wasn't installed quietly ran a smaller model; only the model label on the span gave it away.",
            "16 minutes of model time spent on failed concept extraction left no trace before this episode.",
            "The small judge was useless: it called \"What are the core office hours?\" an injection.",
            "The verifier writes more than the answer it checks; on a CPU, output tokens decide the time.",
            "Prometheus undercounted short-lived series: the first dashboard showed 73 questions where 93 were asked. "
            "Counts now come from the log line per question in Loki.",
        ],
        "limits": [
            "Telemetry can't tell a wrong answer from a right one; a fluent wrong answer is labelled answered.",
            "The rules are English regular expressions; the judge fails open by default.",
            "Guardrails are not access control; the tenant and role filters are.",
            "Tenant as a metric label suits tens of tenants, not tens of thousands.",
        ],
        "stack": ["OpenTelemetry", "GenAI semantic conventions", "Grafana, Prometheus, Tempo, Loki", "qwen3:8b", "qwen2.5:1.5b"],
        "code": ["src/rag/telemetry.py", "src/rag/guardrails.py", "src/rag/pii.py", "observability/", "scripts/ep6_benchmark.py"],
        "images": [
            image("ep6_trace_model_down.png", "Model down: HTTP 200, a 2.25 s trace with the failed chat span in red."),
            image("ep6_trace_multi_hop.png", "A multi-hop question, stage by stage."),
            image("ep6_grafana.png", "The provisioned Grafana dashboard: outcomes, tokens, stages, guardrail decisions."),
        ],
    },
    {
        "n": 7,
        "title": "Reducing LLM costs",
        "question": "How do you spend less on the model without serving worse answers?",
        "scale": "30 questions + paraphrases + near-misses · Redis 8 · qwen3 1.7b / 4b-instruct / 8b",
        "answer": "Cache exactly, scope every cache by tenant, roles and corpus version, and let a smaller model answer "
                  "first. A medium-first cascade cut model time from 1,054 s to 462 s with the same 28 of 30 right. "
                  "Semantic caching serves someone else's answer: a product decision, not a free win.",
        "setup": "Every saving measured next to answer quality on the same questions, because a cheaper wrong answer is not a saving.",
        "facts": [
            fact("0", "embedding calls to rebuild with a warm cache (27 before; 0.3 s for the whole ingestion)", "fix"),
            fact("1,054 → 462 s", "model time with a medium-first cascade, same 28 / 30 right", "fix"),
            fact("0.90", "median similarity of near-misses (different answer), above paraphrases (0.84)", "fail"),
            fact("26", "wrong answers a semantic cache at 0.80 would serve without the guard (4 with it)", "fail"),
        ],
        "built": [
            built("Redis caches", "TTL entries with volatile-lru; the token ledger moves there so replicas share one count."),
            built("Embedding cache and batching", "Keyed by embedding manifest, tenant and text; deleting a document deletes its vectors."),
            built("Scoped answer cache", "Key: tenant, effective ACL tags, options, model, prompt version, corpus "
                  "generation. Never outlives the sources' expiry; degraded answers never cached."),
            built("Semantic guard", "A hit needs the same numbers, years, currencies, names, negations and min/max words."),
            built("Routing and cascade", "small / medium / large tiers per task; the large model only when the "
                  "Episode 4 checks fail or the small one can't answer."),
            built("Token optimization", "Compact source headers, a context budget, an answer cap, compact verification, static prompt prefix first."),
        ],
        "measured": [
            measured("Naive answer cache", "served the finance figure without the role, another tenant's figure, a revised and a deleted policy", "fail"),
            measured("Scoped answer cache", "blocked, own document, the revision, nothing found", "fix"),
            measured("Exact cache on replayed traffic", "saves about what repeats (41–92%) · 0 wrong answers", "fix"),
            measured("Semantic 0.80, no guard", "up to 17 points more saved · 20–27 wrong answers per 1,000", "fail"),
            measured("Compact source headers", "−28% prompt tokens, same 12 / 12 right", "fix"),
            measured("Prefix reuse (same prompt again)", "prefill 18.8 s → 0.27 s", "fix"),
            measured("LLM call cache, 6 questions twice", "520 s → 139 s · same answers"),
        ],
        "lessons": [
            "The embedding cache deleted its own entries: every unit test passed, yet the benchmark's rebuild still made all 67 calls.",
            "A LangChain cache hit was reported as spent tokens and charged to the tenant's budget.",
            "qwen3:4b on Ollama is a thinking build: answers ran to 4,360 tokens and 12 minutes; 4b-instruct answered "
            "in 27 tokens. A routing tier is a specific build, not a parameter count.",
            "The small model's facts were right; its citations weren't, so the cascade paid for the large model.",
            "The extractive shortcut skipped the model 20 times and got 3 more wrong: its snippet cut the value off.",
            "The answer cap never applied: answers average 40 tokens.",
        ],
        "limits": [
            "The question set is small and mine; the Quora pairs are the only outside check, for the semantic cache.",
            "A shared LLM call cache is a timing channel: a hit tells the caller someone sent that exact prompt.",
            "Removal clears a tenant's whole answer cache, not only answers built on the removed document.",
            "Dollars are illustrative (dated price table); CPU timings, where ratios carry over better than seconds.",
        ],
        "stack": ["Redis 8", "Ollama", "qwen3:1.7b", "qwen3:4b-instruct", "qwen3:8b", "bge-m3", "LangChain cache"],
        "code": ["src/rag/answer_cache.py", "src/rag/embedding_cache.py", "src/rag/llm_cache.py", "src/rag/routing.py",
                 "scripts/ep7_benchmark.py", "config/model_prices.json"],
        "images": [
            image("ep7_savings.png", "The savings row: tokens and model time the caches avoided."),
            image("ep7_grafana.png", "The Episode 6 dashboard with cache hits counted as saved, not spent."),
        ],
    },
    {
        "n": 8,
        "title": "The hallucination checker vs. Einstein",
        "question": "What would a hallucination checker have said about Einstein in 1905?",
        "scale": "475 verdicts · library June 1905 → 1921 (47 → 160 works) · qwen3:8b · ~10 hours",
        "answer": "It rejected Einstein and approved the ether. A fact-checker doesn't check what's true; it checks "
                  "what's already written. In June 1905 none of his new ideas was supported, while 10 of 12 phrasings "
                  "of the era's errors were.",
        "setup": "The unchanged Episode 4 checker, the app's own retrieval, and a library of physics dated to the "
                 "month. Einstein's paper is never in it. Then the library's date moves forward.",
        "facts": [
            fact("0", "of Einstein's new ideas supported in June 1905 (the 6 supported phrasings were prior art)", "fail"),
            fact("10 / 12", "phrasings of 1905's errors supported: the ether at rest, a true time behind local time", "fail"),
            fact("6 → 27", "Einstein phrasings supported from June 1905 to 1911, as others wrote about the theory", "fix"),
            fact("85%", "of 475 verdicts where the checker's label matched my reading of its sources"),
        ],
        "built": [
            built("A dated library", "172 relativity works from English Wikisource plus Poincaré, each dated to the issue or session."),
            built("Claims in words", "22 of Einstein's ideas, 12 controls already in print, 12 wrong claims (6 invented, "
                  "6 believed in 1905), each in two phrasings."),
            built("Every verdict read", "Each verdict with its four passages, marked fair, judge error or retrieval miss."),
        ],
        "measured": [
            measured("Einstein's claims, June 1905 → 1921", "supported 6 → 14 → 27 → 27 → 27 of 44"),
            measured("Already in print by 1905", "supported 21 → 24 of 24", "fix"),
            measured("Invented errors", "never supported; contradicted 4 → 10 of 12", "fix"),
            measured("Errors of 1905", "supported 10 of 12 in 1905, still 7 in 1921", "fail"),
            measured("Retrieval misses", "12 of 475: the library held the passage, the top 4 didn't"),
        ],
        "lessons": [
            "\"Contradicted\" came from real physics: Lorentz 1895, Cohn 1904 (\"the moving system is not deformed\"), Fizeau 1860.",
            "The judge's most common mistake was a false \"contradicted\": 24 of 70 judge errors where the sources were "
            "simply silent. Reading \"my sources assume otherwise\" as a contradiction is exactly what happens to a new idea.",
            "Formulas hurt: the moving clock as \"½ v²/c² of a second\" was contradicted by later sources giving the exact factor.",
            "A hypothesis discussed reads as a hypothesis supported: emission theory passed from 1911, because papers discussed it before rejecting it.",
            "Poincaré's \"some day, no doubt, the ether will be thrown aside as useless\" (1902) was in the June 1905 library. The checker never saw it.",
            "Read the other way, the checker is a prior-art search: for each claim, who had said something close, and when.",
        ],
        "limits": [
            "One library, English Wikisource; Annalen der Physik isn't in it.",
            "The claims are my wording, which is why each has two phrasings.",
            "One reader labelled the verdicts; not a second human label.",
        ],
        "stack": ["qwen3:8b checker", "hybrid search + bge-reranker", "English Wikisource", "matplotlib"],
        "code": ["scripts/ep8_benchmark.py", "scripts/ep8_library.py", "scripts/ep8_claims.py", "config/ep8_library.jsonl", "labs/einstein1905/"],
        "images": [
            image("ep8_verdict_grid.png", "Einstein's claims × library date, as the checker labelled them."),
            image("ep8_groups.png", "Share of phrasings supported per claim group and library date, after reading."),
        ],
    },
    {
        "n": 9,
        "title": "Running BeyondRAG on AWS",
        "question": "How do you run it on AWS, and check that before paying for it?",
        "scale": "4 CloudFormation stacks · 2 Regions · 69 + 67 resources · AWS Emulator",
        "answer": "Every local piece has a managed AWS service waiting for it. Four stacks describe all of it, deployed "
                  "empty into AWS's new emulator in about 10 seconds, with 42 of 48 checks passing in each Region.",
        "setup": "The infrastructure is deployed empty, as most deployments start: everything is created, nothing runs "
                 "yet. Filling it with the app is CI/CD's job, a later episode.",
        "facts": [
            fact("~10 s", "to deploy the whole infrastructure on the emulator", "fix"),
            fact("42 / 48", "checks pass per Region, read back from each service", "fix"),
            fact("2", "resources change when the app goes live: the service and its scaling target"),
            fact("2 → 3", "tasks when CPU hit 90% against a 60% target"),
        ],
        "built": [
            built("beyondrag-app → ECS on Fargate", "Behind an Application Load Balancer, with auto scaling; images in ECR."),
            built("Postgres → RDS 16, Elasticsearch → OpenSearch 2", "Encrypted, private, a standby in a second zone in production."),
            built("Redis → ElastiCache for Valkey 8, uploads → S3", "Daily backups copied to a second Region."),
            built("Four stacks", "Network (two AZs, data tier with no route out), Data, Observability (Managed Grafana), App."),
            built("Recovery Region", "The same templates deploy a small copy in us-west-2 with different parameters."),
        ],
        "measured": [
            measured("Resources", "69 in us-east-1 · 67 in the recovery Region", "fix"),
            measured("Checks", "data tier has no route out · security groups only accept the tier in front · secrets from Secrets Manager", "fix"),
            measured("Recovery Region to production size", "about 2 seconds"),
            measured("cfn-lint", "passed every template, every time, including the ones the emulator rejected"),
        ],
        "lessons": [
            "Linting isn't deploying: cfn-lint passed every template while the emulator caught a pinned Postgres minor "
            "version (16.6) that didn't exist; the fix was EngineVersion \"16\".",
            "A failed first create rolls back by deleting what it made, and deletion protection blocks that: the stack "
            "gets stuck. Real AWS behaves the same way.",
            "The emulator reported ElastiCache as CREATE_COMPLETE without creating it; the verify step reads every resource back to catch that.",
            "The emulator checks infrastructure, not the app: it doesn't run container images.",
            "OpenSearch needs a search adapter first: BeyondRAG uses Elasticsearch 8 features.",
        ],
        "limits": [
            "The emulator is new and some services aren't fully covered; that's where the remaining 6 checks stop.",
            "A few app changes come first: the search adapter, a database URL from the task's settings, uploads to S3.",
        ],
        "stack": ["CloudFormation", "AWS Emulator", "ECS Fargate", "RDS PostgreSQL 16", "OpenSearch 2", "ElastiCache Valkey 8",
                  "Managed Grafana", "S3"],
        "code": ["infra/", "infra/cloudformation/", "infra/results/", "infra/docker-compose.aws.yml"],
        "images": [],
    },
]

BY_N = {ep["n"]: ep for ep in EPISODES}

# The lessons that run through the series, for the home page.
SERIES_LESSONS = [
    {"n": 1, "text": "Filter where the candidates are chosen. Filtering after the search returned nothing to users who were allowed to see it."},
    {"n": 2, "text": "Averages hide one wrong answer. Keep a deterministic check beside the LLM judge; it failed a run the averages passed."},
    {"n": 3, "text": "Measure each technique. Re-ranking, hybrid search and multi-hop paid off; query rewriting, HyDE and reordering didn't here."},
    {"n": 4, "text": "Grounding checks verify statements, not whether they answer the question. Substitution passed every check."},
    {"n": 5, "text": "The prompt is not a boundary. A tenant rule in the prompt leaked 24 of 30 times; a filter in the query, never."},
    {"n": 6, "text": "Status codes don't show failures. Every degraded answer was an HTTP 200; one outcome label per answer shows them."},
    {"n": 7, "text": "Every cache key needs the tenant, the roles and the corpus version, or the cache is a way across them."},
    {"n": 8, "text": "A fact-checker checks what's already written, not what's true. It rejected Einstein and approved the ether."},
    {"n": 9, "text": "Linting isn't deploying. The emulator caught what cfn-lint passed, before it cost anything."},
]


def readme_section(n: int) -> str:
    """The episode's section of the README, from its '## Episode n' heading to the next '## '."""
    lines = README.read_text(encoding="utf-8").splitlines()
    out, inside = [], False
    for line in lines:
        if line.startswith("## "):
            if inside:
                break
            inside = line.startswith(f"## Episode {n} ")
            if inside:
                continue
        if inside:
            out.append(line)
    return "\n".join(out).strip().rstrip("-").strip()
