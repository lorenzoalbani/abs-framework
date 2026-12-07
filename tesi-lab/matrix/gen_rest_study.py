#!/usr/bin/env python3
"""MINI-STUDIO REST (strato B del D5) — espande la griglia di retrieval in rest_study.csv.

Offline, zero tenant. Scrive il manifest `rest_study.csv` (una riga = una configurazione di
query REST) da eseguire contro gli indici Azure AI Search, **senza passare dall'agente**.

PERCHE' ESISTE (D5, panoramica §3.2/§4).
  Copilot Studio interroga l'indice a scatola chiusa: retriever (keyword/vector/hybrid) e top-k
  NON sono esposti all'agente. Ma via REST sull'indice SONO pienamente controllabili → li
  valutiamo qui, allo stadio in cui operano, con metriche di *retrieval*. Lo strato e':
    - TENANT-INDEPENDENT / DEADLINE-FREE: tocca solo Azure (subscription), non il tenant del lab →
      rifattibile anche dopo la scadenza del tenant, su qualsiasi sub Azure.
    - un FINDING in se': quantifica l'opacita' del managed-RAG (cosa il retriever fa davvero,
      a valle di cio' che l'agente lascia scegliere a Copilot Studio).

VALIDITA' ACCADEMICA (paradigma consolidato, NON serviva un audit).
  Valutazione IR in stile TREC/BEIR: query con giudizi di rilevanza (qrels) -> metriche di ranking.
    - Metrica PRIMARIA = **nDCG@10** (Thakur et al. 2021 §3.3, BEIR: "we compute nDCG@10 for all
      datasets"; adatta a rilevanza binaria E graduata, a differenza di Precision/Recall
      rank-unaware e di MRR/MAP che falliscono su rilevanza graduata).
    - Secondarie = recall@k, MRR, MAP (tutte da `pytrec_eval` / TREC eval tool).
    - Ponte RAG-flavored = **context relevance** reference-free (Es et al. 2024, RAGAS).
  OFAT sui moduli di retrieval = Wang et al. 2024 ("testing one method at a time for an
  individual module"; chunk piu' piccolo -> piu' recall).
  LIMITE ONESTO (mediazione, da dichiarare): qui misuriamo la qualita' del RETRIEVAL, non
  direttamente la risposta dell'agente; il ponte "miglior contesto -> miglior risposta" e' la
  premessa consolidata del RAG.

FATTORI (tutti query-time sugli STESSI indici del layer-agente; niente rebuild):
  - retriever : keyword (BM25) . vector (kNN puro) . hybrid (RRF)
  - top_k     : 3 . 5 . 10
  - semantic  : off . on   (semantic ranker = queryType=semantic + semanticConfiguration)
  Sfondo (dagli indici, 4 = chunk x embedding): chunk 1000/5000 . embedding 3-small/3-large.
  VINCOLI (dalla KB Azure):
    * semantic ranker richiede una `search` NON vuota (reranka i top-50 di BM25/RRF) -> NON e'
      applicabile al **vector puro** (che non ha stringa di ricerca) => semantic solo su
      keyword & hybrid.
    * keyword (BM25) non usa i vettori -> l'embedding e' irrilevante => si esegue solo sugli
      indici che variano per chunk (embedding nominale).

ARM RUMORE = posizione del gold & distrattori (Cuconasu 2024
  SIGIR; Liu 2024 TACL): vivono nell'ASSEMBLAGGIO del contesto (NON un parametro REST del
  retriever) e si misurano DOWNSTREAM (contesto controllato -> API del modello -> robustezza
  della risposta). Manifest separato `noise_study.csv` (build_noise). Deadline-free.

MECCANICA REST (dalla KB, `POST {endpoint}/indexes/{index}/docs/search?api-version=2026-04-01`):
  - keyword : `search=<q>` (queryType `simple`); niente `vectorQueries`. top = `top`.
  - vector  : `vectorQueries=[{kind:text, k:<top_k>}]`; niente `search`. top = vector `k`.
  - hybrid  : `search=<q>` + `vectorQueries=[{kind:text, k:<top_k>}]` -> RRF automatica; top = `top`.
  - semantic on: aggiungi `queryType=semantic` + `semanticConfiguration=<name>` (reranka top-50).
  ⚠ BM25 Azure usa default k1=1.2/b=0.75 (≠ Anserini BEIR k1=0.9/b=0.4) -> il confronto tra
    retriever e' RELATIVO interno alla nostra pipeline, non comparabile alla leaderboard BEIR.

CORPUS: BEIR (default **SciFact**: ~5k doc, claim scientifici, qrels puliti; estendibile a
  NFCorpus/FiQA ricostruendo i 4 indici sul nuovo corpus e ri-eseguendo). Strato A (RealTime
  QA/FreshQA/RGB) ha gold-answer ma non qrels di passaggio -> qui non usato (solo BEIR).

ANALISI: unita' = la query BEIR (con qrels). Per ogni config: nDCG@10 medio sulle query.
  Confronto tra config sulle STESSE query = non-parametrico appaiato (Friedman omnibus +
  Wilcoxon signed-rank + Benjamini-Hochberg) + effect size (Cliff's delta). Coerente con la
  macchina statistica della panoramica (§8).

Rif. disegno: panoramica-disegno-sperimentale-cap5-v2.md §4 (strato B) + §8 · KB
  research_azure_ai_search (A4 retrieval, A5 semantic). Anchor: thakur2021, wang2024, es2024,
  cuconasu2024, liu2024 (anchor_fulltext_md).
Solo stdlib (itertools + csv) -> riproducibile, nessuna dipendenza.
"""
from __future__ import annotations

import csv
import itertools
from pathlib import Path

CORPUS = "beir_scifact"          # dataset BEIR pilota (con qrels); estendibile NFCorpus/FiQA

# Sfondo: i 4 indici chunk x embedding del layer-agente (semantic = query-time, non nel nome).
CHUNK = [("c1k", 1000), ("c5k", 5000)]
EMBED = [("e3s", "text-embedding-3-small"), ("e3l", "text-embedding-3-large")]

# Fattori query-time del mini-studio.
RETRIEVERS = ["keyword", "vector", "hybrid"]
TOPK = [3, 5, 10]
SEMANTIC = ["off", "on"]

SEMANTIC_CONFIG = "sem-default"  # nome della semantic.configuration sugli indici (per queryType=semantic)

COLUMNS = ["config_id", "corpus", "index_id", "chunk_chars", "embedding_model",
           "retriever", "top_k", "semantic",
           "use_search", "use_vector", "query_type", "vector_k", "top", "semantic_config", "valid"]

# --- ARM RUMORE / DISTRATTORI (promosso da future work, 22/07) ------------------
# Studio DOWNSTREAM (non retriever query-time): si ASSEMBLA il contesto (gold + distrattori a
# posizioni fisse) dall'indice e lo si passa all'API del modello -> robustezza della risposta al
# rumore (RGB noise robustness). Cuconasu 2024 SIGIR (Power of Noise) + Liu 2024 TACL (posizione).
# Deadline-free (indice + API modello, nessun agente/tenant). Caveat "Powerless Noise" (SIGIR-2027):
# effetto fragile a prompt/decoding -> prompt+decoding FISSI, letture per effect size.
NOISE_TYPE = ["clean", "hard", "random"]     # clean=solo gold . hard=distrattori related (hard-negative) . random=distrattori casuali
GOLD_POSITION = ["near", "mid", "far"]       # posizione del gold nel contesto (Liu, lost-in-the-middle)
N_DISTRACTORS = 9                            # contesto = 1 gold + 9 distrattori (clean = 0)
NOISE_INDEX = "idx_c1k_e3s"                  # indice baseline (il piu' lean; = celle-ancora)
NOISE_COLUMNS = ["config_id", "corpus", "index_id", "noise_type", "gold_position",
                 "n_gold", "n_distractors", "n_context", "valid"]


def _rest_params(retriever, top_k, semantic):
    """Deriva i parametri REST concreti dalla terna (retriever, top_k, semantic)."""
    use_search = 1 if retriever in ("keyword", "hybrid") else 0
    use_vector = 1 if retriever in ("vector", "hybrid") else 0
    query_type = ("semantic" if semantic == "on" else "simple") if use_search else ""
    vector_k = top_k if use_vector else ""
    top = top_k if use_search else ""          # keyword/hybrid usano `top`; vector usa `k`
    sem_cfg = SEMANTIC_CONFIG if semantic == "on" else ""
    return use_search, use_vector, query_type, vector_k, top, sem_cfg


def build():
    rows = []
    n = 0
    for retriever in RETRIEVERS:
        for chunk_code, chunk_chars in CHUNK:
            # keyword ignora l'embedding -> 1 solo indice per chunk (embedding nominale = e3s fisico)
            embeds = EMBED if retriever in ("vector", "hybrid") else [("na", "")]
            for embed_code, embed_model in embeds:
                idx = f"idx_{chunk_code}_{embed_code}" if embed_code != "na" else f"idx_{chunk_code}_e3s"
                for top_k, semantic in itertools.product(TOPK, SEMANTIC):
                    # semantic ranker richiede una `search` non vuota -> non sul vector puro
                    if retriever == "vector" and semantic == "on":
                        continue
                    n += 1
                    use_search, use_vector, query_type, vector_k, top, sem_cfg = _rest_params(
                        retriever, top_k, semantic)
                    rows.append({
                        "config_id": f"r{n:02d}",
                        "corpus": CORPUS,
                        "index_id": idx,
                        "chunk_chars": chunk_chars,
                        "embedding_model": embed_model,
                        "retriever": retriever,
                        "top_k": top_k,
                        "semantic": semantic,
                        "use_search": use_search,
                        "use_vector": use_vector,
                        "query_type": query_type,
                        "vector_k": vector_k,
                        "top": top,
                        "semantic_config": sem_cfg,
                        "valid": "ok",
                    })
    # ANCORE di letteratura (06/10), fuori dalla griglia delle 48: top=50 chunk -> dedup a doc -> nDCG@10
    # confrontabile con BEIR Tab. 2 (SciFact: BM25 0.665, dense 0.318-0.644). c5k = ~1 chunk/abstract,
    # il piu' vicino all'indicizzazione a documento intero di BEIR. Il hybrid top-50 c'e' gia' (probe_azure).
    for n, (retriever, idx, embed_model) in enumerate([("keyword", "idx_c5k_e3s", ""),
                                                       ("vector", "idx_c5k_e3l", "text-embedding-3-large")], 1):
        use_search, use_vector, query_type, vector_k, top, sem_cfg = _rest_params(retriever, 50, "off")
        rows.append({"config_id": f"a{n:02d}", "corpus": CORPUS, "index_id": idx, "chunk_chars": 5000,
                     "embedding_model": embed_model, "retriever": retriever, "top_k": 50, "semantic": "off",
                     "use_search": use_search, "use_vector": use_vector, "query_type": query_type,
                     "vector_k": vector_k, "top": top, "semantic_config": sem_cfg, "valid": "anchor"})
    return rows


def build_noise():
    """ARM RUMORE: configurazioni di ASSEMBLAGGIO del contesto (gold + distrattori a posizione
    fissa) da passare DOWNSTREAM all'API del modello -> robustezza della risposta al rumore.
    clean = solo gold (posizione n/a); hard/random = 1 gold + N_DISTRACTORS, gold a near/mid/far."""
    rows, n = [], 0
    for noise_type in NOISE_TYPE:
        positions = ["na"] if noise_type == "clean" else GOLD_POSITION
        nd = 0 if noise_type == "clean" else N_DISTRACTORS
        for pos in positions:
            n += 1
            rows.append({
                "config_id": f"n{n:02d}",
                "corpus": CORPUS,
                "index_id": NOISE_INDEX,
                "noise_type": noise_type,
                "gold_position": pos,
                "n_gold": 1,
                "n_distractors": nd,
                "n_context": 1 + nd,
                "valid": "ok",
            })
    return rows


def main():
    rows = build()
    out = Path(__file__).with_name("rest_study.csv")
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    by_ret = {}
    for r in rows:
        by_ret[r["retriever"]] = by_ret.get(r["retriever"], 0) + 1
    print(f"[OK] {len(rows)} configurazioni REST -> {out}  (corpus={CORPUS})")
    print("     retriever: " + " . ".join(f"{k}={v}" for k, v in sorted(by_ret.items())))
    print("     metrica primaria = nDCG@10 (BEIR/Thakur) + recall@k/MRR/MAP + context-relevance (RAGAS)")
    print("     nota: semantic solo su keyword & hybrid (richiede `search`); keyword ignora l'embedding")

    # ARM RUMORE (22/07) -> noise_study.csv (assemblaggio del contesto, downstream)
    noise = build_noise()
    nout = Path(__file__).with_name("noise_study.csv")
    with nout.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=NOISE_COLUMNS)
        w.writeheader()
        w.writerows(noise)
    by_type = {}
    for r in noise:
        by_type[r["noise_type"]] = by_type.get(r["noise_type"], 0) + 1
    print(f"[OK] {len(noise)} configurazioni RUMORE -> {nout}")
    print("     tipo: " + " . ".join(f"{k}={v}" for k, v in sorted(by_type.items())))
    print("     downstream: contesto assemblato -> API modello -> robustezza risposta (RGB); prompt+decoding fissi")


if __name__ == "__main__":
    main()
