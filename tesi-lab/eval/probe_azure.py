#!/usr/bin/env python3
"""probe_azure.py — gold-hit / retrieval eval degli indici Azure (arm azure), re-interrogando l'indice.

Perche': sull'arm azure le citazioni dell'agente escono ANONIME ("Citation-1") -> il gold-hit
NON e' calcolabile dalle citazioni (come nel managed, results.py). Si ricava allora re-interrogando
l'indice con un protocollo di query FISSO (deterministico) e leggendo il `title` dei chunk restituiti:
    docid = title.split('__')[0]  ->  dedup a livello-doc  ->  gold-hit + rank vs probe.csv
E' la valutazione IR standard di un retriever (recall/nDCG@k) e misura DIRETTAMENTE l'effetto
di chunk/embedding/semantic (semon vs semoff via queryType).

Il retrieval e' IBRIDO e FISSO su tutte e 8 le celle (search testuale su `chunk` + vector su
`text_vector` via integrated vectorization); l'UNICO interruttore e' semantic: semon -> queryType=semantic
(la config semantica e' cotta nell'indice), semoff -> ibrido puro. L'embedding e' gestito dal
vectorizer dell'indice (kind:"text" -> l'indice vettorizza la query col SUO deployment) -> niente
chiamata AOAI qui. Il probe gira UNA volta per indice (non per agente: il retrieval non dipende dal modello).

Deadline-free: tocca SOLO il search service, nessun tenant/agente. Config: matrix/azure_config.json. Solo stdlib.

USO:
  python eval/probe_azure.py --list                                     # le 8 celle azure da variants.csv
  python eval/probe_azure.py --only scifact-c1k-e3s-semoff --sample 5   # SMOKE: stampa title->docid dei primi hit (no output)
  python eval/probe_azure.py --only scifact-c1k-e3s-semoff              # 1 indice -> results/probe_azure/<idx>.json
  python eval/probe_azure.py --all                                      # tutte e 8 le celle
  (opz.) --k-retrieve 50 . --limit N . --probe <probe.csv>

MINI-STUDIO REST (D1, strato B): stesso codice, celle = le 48 config di matrix/rest_study.csv
(retriever keyword/vector/hybrid x top_k 3/5/10 x semantic). top = top_k della config.
  python eval/probe_azure.py --rest --list
  python eval/probe_azure.py --rest --only r13 --sample 5    # SMOKE
  python eval/probe_azure.py --rest --all                    # -> results/rest_study/<config_id>.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parent / "matrix" / "azure_config.json"
VARIANTS = HERE.parent / "matrix" / "variants.csv"
REST_STUDY = HERE.parent / "matrix" / "rest_study.csv"
DEFAULT_PROBE = HERE.parent / "corpus" / "data" / "scifact_full" / "probe.csv"
OUT_DIR = HERE / "results" / "probe_azure"
KS = (1, 3, 5, 10)   # @k su cui si leggono hit/recall/nDCG (dedup a doc-level)

sys.path.insert(0, str(HERE))
from results import qkey   # stessa chiave di join del managed (collapse + tronca a 500) -> il fuse azure combacia


# --- config + REST (api-key) -------------------------------------------------
def load_config() -> dict:
    if not CONFIG.exists():
        sys.exit(f"[ERRORE] manca {CONFIG} — copia azure_config.example.json e metti la admin key.")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if "INCOLLA" in cfg.get("admin_key", ""):
        sys.exit("[ERRORE] admin_key non impostata in azure_config.json.")
    return cfg


def _req(method: str, url: str, key: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"api-key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"[HTTP {e.code}] {method} {url}\n{detail}")


def _u(cfg, path):
    return f"{cfg['endpoint']}/{path}?api-version={cfg['api_version']}"


# --- celle azure dal manifest (single source of truth) -----------------------
def read_cells() -> list[dict]:
    seen, cells = set(), []
    with VARIANTS.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("retrieval_config") != "azure_index":
                continue
            iid = row["index_id"]
            if iid in seen:
                continue
            seen.add(iid)
            cells.append({"index": iid, "corpus": row.get("corpus", "scifact"),
                          "semantic": row.get("semantic_ranker") == "on"})
    return cells


def read_rest_cells() -> list[dict]:
    """Mini-studio REST (D1): una cella per config di rest_study.csv. Il manifest usa i vecchi nomi
    (idx_c1k_e3s) -> si mappa sugli indici reali: semantic on -> -semon (l'unico con la semantic config),
    off -> -semoff. Stesso contenuto (chunk+vettori), cambia solo la config semantica cotta."""
    with REST_STUDY.open(encoding="utf-8") as fh:
        return [{"index": f"scifact-{r['index_id'][4:].replace('_', '-')}-sem{r['semantic']}",
                 "corpus": "scifact", "semantic": r["semantic"] == "on",
                 "config_id": r["config_id"], "retriever": r["retriever"], "top_k": int(r["top_k"]),
                 "use_search": r["use_search"] == "1", "use_vector": r["use_vector"] == "1"}
                for r in csv.DictReader(fh) if r["valid"] in ("ok", "anchor")]


def semantic_config_name(cfg, index) -> str | None:
    """Nome della semantic configuration cotta nell'indice (None se semoff). Fonte di verita' = l'indice stesso."""
    idx = _req("GET", _u(cfg, f"indexes/{index}"), cfg["admin_key"])
    sem = idx.get("semantic") or {}
    if sem.get("defaultConfiguration"):
        return sem["defaultConfiguration"]
    cfgs = sem.get("configurations") or []
    return cfgs[0]["name"] if cfgs else None


# --- query all'indice (ibrida; semantic se cotta) ----------------------------
def search_titles(cfg, index, query, k_retrieve, semantic_config, tries=5,
                  use_search=True, use_vector=True) -> list[str]:
    """Default = ibrido (probe). Mini-studio REST: keyword = solo `search`, vector = solo `vectorQueries`."""
    body = {"top": k_retrieve, "select": "title"}
    if use_search:
        body["search"] = query
    if use_vector:
        body["vectorQueries"] = [{"kind": "text", "text": query, "fields": "text_vector", "k": k_retrieve}]
    if semantic_config:
        body["queryType"] = "semantic"
        body["semanticConfiguration"] = semantic_config
    for attempt in range(tries):
        try:
            r = _req("POST", _u(cfg, f"indexes/{index}/docs/search"), cfg["admin_key"], body)
            return [row.get("title", "") for row in r.get("value", [])]
        except (RuntimeError, urllib.error.URLError, TimeoutError) as e:
            transient = not isinstance(e, RuntimeError) or "[HTTP 429]" in str(e) or "[HTTP 503]" in str(e)
            if transient and attempt < tries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            raise
    return []


def docid_of(title: str) -> str:
    return (title or "").split("__")[0].strip()


def dedup_docs(titles: list[str]) -> list[str]:
    """docid in ordine di rank, deduplicati a livello-doc (piu' chunk dello stesso doc collassano)."""
    seen, out = set(), []
    for t in titles:
        d = docid_of(t)
        if d and d not in seen:
            seen.add(d)
            out.append(d)
    return out


# --- metriche IR (rilevanza binaria) -----------------------------------------
def first_gold_rank(docs, gold) -> int | None:
    for i, d in enumerate(docs, 1):
        if d in gold:
            return i
    return None


def recall_at(docs, gold, k) -> float:
    return len(set(docs[:k]) & gold) / len(gold)


def ndcg_at(docs, gold, k) -> float:
    dcg = sum((1.0 if d in gold else 0.0) / math.log2(i + 2) for i, d in enumerate(docs[:k]))
    ideal = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal))
    return dcg / idcg if idcg else 0.0


# --- probe di un indice -------------------------------------------------------
def load_probe(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{"qid": r.get("query_id", ""), "q": r["query_text"],
                 "gold": {g for g in (r.get("gold_doc_ids") or "").split("|") if g}}
                for r in csv.DictReader(f)]


def probe_index(cfg, cell, queries, k_retrieve, limit=None) -> dict:
    index = cell["index"]
    sem_name = semantic_config_name(cfg, index)
    if bool(sem_name) != cell["semantic"]:
        print(f"[warn] {index}: semantic nell'indice={bool(sem_name)} ma variants.csv dice {cell['semantic']} "
              f"(uso l'indice come verita')")
    qs = queries[:limit] if limit else queries
    per_q, n_gold = {}, 0
    agg = {f"hit@{k}": 0.0 for k in KS}
    agg.update({f"recall@{k}": 0.0 for k in KS})
    agg.update({f"ndcg@{k}": 0.0 for k in KS})
    agg["mrr"] = 0.0
    for row in qs:
        gold = row["gold"]
        docs = dedup_docs(search_titles(cfg, index, row["q"], k_retrieve, sem_name,
                                        use_search=cell.get("use_search", True),
                                        use_vector=cell.get("use_vector", True)))
        rank = first_gold_rank(docs, gold)
        entry = {"query_id": row["qid"], "gold": sorted(gold), "docs": docs[:max(KS)], "gold_rank": rank}
        if gold:
            n_gold += 1
            agg["mrr"] += (1.0 / rank) if rank else 0.0
            for k in KS:
                h = 1.0 if (rank and rank <= k) else 0.0
                entry[f"hit@{k}"] = h
                entry[f"recall@{k}"] = round(recall_at(docs, gold, k), 4)
                entry[f"ndcg@{k}"] = round(ndcg_at(docs, gold, k), 4)
                agg[f"hit@{k}"] += h
                agg[f"recall@{k}"] += recall_at(docs, gold, k)
                agg[f"ndcg@{k}"] += ndcg_at(docs, gold, k)
        per_q[qkey(row["q"])] = entry
    if n_gold:
        agg = {m: round(v / n_gold, 4) for m, v in agg.items()}
    mode = cell.get("retriever", "hybrid")
    return {
        **{k: v for k, v in cell.items() if k not in ("index", "corpus", "semantic")},
        "index": index, "corpus": cell["corpus"], "semantic": bool(sem_name),
        "query_mode": f"{mode}+semantic" if sem_name else mode,
        "k_retrieve": k_retrieve, "n_queries": len(qs), "n_with_gold": n_gold,
        "aggregate": agg, "per_query": per_q,
    }


def sample_index(cfg, cell, queries, k_retrieve, n):
    """SMOKE: stampa title grezzo -> docid parsato per i primi n hit di poche query (nessun output su file)."""
    index = cell["index"]
    sem_name = semantic_config_name(cfg, index)
    mode = cell.get("retriever", "hybrid")
    print(f"\n=== SAMPLE {cell.get('config_id', '')} {index}  (mode={mode + '+semantic' if sem_name else mode}, "
          f"top={k_retrieve}, semantic_config={sem_name}) ===")
    for row in queries[:3]:
        titles = search_titles(cfg, index, row["q"], k_retrieve, sem_name,
                               use_search=cell.get("use_search", True), use_vector=cell.get("use_vector", True))
        docs = dedup_docs(titles)
        rank = first_gold_rank(docs, row["gold"])
        print(f"\nQ{row['qid']}: {row['q'][:80]!r}  gold={sorted(row['gold'])}  gold_rank={rank}")
        for i, t in enumerate(titles[:n], 1):
            mark = "  <-- GOLD" if docid_of(t) in row["gold"] else ""
            print(f"   {i:>2}. docid={docid_of(t):<12} title={t!r}{mark}")


# --- main ---------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Gold-hit / retrieval eval degli indici Azure (re-query dell'indice).")
    ap.add_argument("--list", action="store_true", help="elenca le celle azure da variants.csv ed esci")
    ap.add_argument("--only", help="probe di UNA cella (index_id, es. scifact-c1k-e3s-semoff)")
    ap.add_argument("--all", action="store_true", help="probe di tutte le celle azure")
    ap.add_argument("--sample", type=int, metavar="N", help="SMOKE: stampa i primi N hit (title->docid) di 3 query e esci (no file)")
    ap.add_argument("--k-retrieve", type=int, default=50, help="chunk recuperati per query prima del dedup a doc (default 50 = finestra del semantic ranker)")
    ap.add_argument("--limit", type=int, help="processa solo le prime N query (per test)")
    ap.add_argument("--probe", type=Path, default=DEFAULT_PROBE, help="probe.csv (default scifact_full)")
    ap.add_argument("--rest", action="store_true", help="mini-studio REST (D1): celle = config di rest_study.csv "
                    "(--only <config_id>); top = top_k della config, output in results/rest_study/")
    args = ap.parse_args()

    cells = read_rest_cells() if args.rest else read_cells()
    name = "config_id" if args.rest else "index"
    out_dir = OUT_DIR.parent / "rest_study" if args.rest else OUT_DIR
    if args.list:
        for c in cells:
            print(f"  {c.get('config_id', ''):4} {c['index']:26} retriever={c.get('retriever', 'hybrid'):7} "
                  f"top_k={c.get('top_k', args.k_retrieve):<3} semantic={'on' if c['semantic'] else 'off'}")
        return 0

    if args.only:
        targets = [c for c in cells if c[name] == args.only]
        if not targets:
            sys.exit(f"[ERRORE] cella '{args.only}' non in variants.csv. Vedi --list.")
    elif args.all:
        targets = cells
    else:
        sys.exit("Specifica --only <cella> oppure --all (o --list).")

    cfg = load_config()
    if not args.probe.exists():
        sys.exit(f"[ERRORE] probe non trovato: {args.probe}")
    queries = load_probe(args.probe)
    print(f"[i] {len(queries)} query da {args.probe.name} . k_retrieve={args.k_retrieve}"
          + (f" . limit={args.limit}" if args.limit else ""))

    if args.sample:
        for c in targets:
            sample_index(cfg, c, queries, c.get("top_k", args.k_retrieve), args.sample)
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'cell':26} {'mode':16} {'n':>4}  hit@10 rec@10 ndcg@10  mrr")
    for c in targets:
        if args.rest and (out_dir / f"{c[name]}.json").exists():   # resume: le config gia' fatte si saltano
            continue
        res = probe_index(cfg, c, queries, c.get("top_k", args.k_retrieve), args.limit)
        (out_dir / f"{c[name]}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        a = res["aggregate"]
        print(f"{c[name]:26} {res['query_mode']:16} {res['n_with_gold']:>4}  "
              f"{a['hit@10']:.3f}  {a['recall@10']:.3f}  {a['ndcg@10']:.3f}  {a['mrr']:.3f}")
    print(f"\n[FATTO] {len(targets)} celle -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
