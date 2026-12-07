#!/usr/bin/env python3
"""FASE A — espande la matrice dei fattori di Design (X) in variants.csv.

Offline, zero tenant: scrive il manifest `variants.csv` (una riga per agente) che
il driver di FASE B consuma per `create -> clone -> edita -> push -> publish`.

Disegno DECISO (15-16/07, post-audit cowork + KB Azure AI Search):
  D0  ibrido 2 fasi: Fase 1 NATIVA (managed RAG, headless, in-mano) + Fase 2 AZURE
      (indici nostri su 1 servizio Basic; persistono oltre il tenant).
  D1  primari incrociati: Modello x Config-retrieval.
  D3  fattori agentici (self-reflection, tool, orchestrazione) = OFAT esplorativi/novita'.
  D4  controlli fissi: useModelKnowledge=off (anti-memorizzazione + negative-rejection) sui 54 core, Work IQ/semantic=on.
      NB 22/07: grounding REINTRODOTTO come OFAT (useModelKnowledge=on) su v04/v41/v51 = sonda negative-rejection;
      distractor RIMOSSO dal managed (il rumore/distrattori -> mini-studio REST controllabile, non fattore agente).
  D5  SPLIT index-baked / query-time (dalla KB Azure): Copilot Studio interroga l'indice a
      SCATOLA CHIUSA -> all'agente arrivano solo i fattori COTTI NELL'INDICE al build-time.
        * Fattori-AGENTE (index-baked, end-to-end):  chunk . embedding . semantic-ranker
          -> full 2^3 = 8 INDICI fisici, incrociati con Modello (3) = 24 agenti azure.
        * Fattori NON-agente (query-time, non esposti da CS):  retriever . top-k
          -> MINI-STUDIO REST separato sugli STESSI 8 indici (tenant-independent, deadline-free).
            NON genera agenti -> fuori da questo manifest.

Repliche (D2 - ampiezza non profondita'): 1 agente = 1 estrazione casuale della sua cella;
  il driver randomizza UNA nuisance scambiabile per agente via `nuisance_seed` (seed build
  indice / shard corpus / parafrasi prompt). NIENTE celle bilanciate come backbone; solo
  ~6 AGENTI-ANCORA (repliche di 2 celle-baseline con seed distinto) = diagnostica di varianza.

Livelli pinnati dalla KB (research_azure_ai_search, verificati lug 2026, tutti [GA] su Basic):
  chunk    = SplitSkill.maximumPageLength (caratteri) 1000/5000, overlap 200/500 (< meta').
  embedding= text-embedding-3-small (1536) / text-embedding-3-large (3072).
  semantic = indice CON / SENZA semantic.configuration (piano Standard, richiede Basic+).

Corpus (17/07, opzione A): il DOMINIO e' un fattore = colonna `corpus`. Il braccio MANAGED
  (SharePoint) gira su TUTTI e 3 i domini BEIR (scifact/fiqa/nfcorpus) = generalizzazione di
  dominio; il fattoriale AZURE (8 indici) gira SOLO su scifact (cap Basic 15 indici: 8x3=24 non
  ci sta). Manifest UNICO (il corpus e' un fattore, non un file-split); esecuzione scalata via
  filtro -Corpus del driver. Totale = 37 (scifact) + 10 (fiqa) + 10 (nfcorpus) = 57 agenti.

Rif. disegno: panoramica-disegno-sperimentale-cap5-v2.md §3/§8 · research_azure_ai_search/*.
Solo stdlib (itertools + csv + hashlib) -> riproducibile, nessuna dipendenza.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
from pathlib import Path

# Publisher-prefix dell'env di lab (schema del seme UI = crbab_Smoke01) -> vincola gli schemaName.
PREFIX = "crbab_"

# --- PRIMARI ------------------------------------------------------------------
MODELS = ["GPT41", "GPT5Chat", "Sonnet46"]      # modelNameHint (nativo) — forte in letteratura (Rau/Pawlik)

CORPORA = ["scifact", "fiqa", "nfcorpus"]        # fattore DOMINIO (BEIR-family) — managed su tutti e 3
AZURE_CORPUS = "scifact"                          # il fattoriale Azure (8 indici) gira SOLO qui (cap Basic 15 indici)

# Fattori Azure index-baked (D5) = i 3 che raggiungono l'agente end-to-end. Full 2^3 = 8 indici.
# Ogni tupla = (codice per index_id, valori concreti per il build dell'indice).
CHUNK = [("c1k", 1000, 200), ("c5k", 5000, 500)]                        # (code, maximumPageLength, overlap)
EMBED = [("e3s", "text-embedding-3-small"), ("e3l", "text-embedding-3-large")]
SEM = [("semOff", "off"), ("semOn", "on")]                              # semantic ranker (semantic.configuration)
INDICES = list(itertools.product(CHUNK, EMBED, SEM))                    # 8 indici fisici

# --- Baseline dei fattori NON-primari (livello base per crossing e OFAT) -------
NATIVE_BASE = {                      # baseline dei fattori non-primari (distractor RIMOSSO 22/07: rumore -> mini-studio REST, non fattore managed)
    "self_reflection": "off",        # agentico (deep-reasoning UI-toggle / instructions)
    "tool": "off",                   # agentico (+ connessione env-level una-tantum)
    "orchestration": "generative",   # agentico (classic = OFAT)
}
CONTROLS = {                         # fissi su tutti gli agenti (D4)
    "use_model_knowledge": "off",    # anti-memo + negative-rejection (toggle "grounding") — off sui 54 core; OFAT on su v04/v41/v51 (22/07)
    "semantic_search": "on",         # Work IQ nativo tenuto costante (!= semantic ranker Azure)
}

# --- OFAT nativi: flip di UN fattore dalla baseline (Fase 1, attorno a GPT41 . managed_url) ---
OFAT_NATIVE = [
    ("use_model_knowledge", "on"),   # grounding: off-forzato -> on = sonda negative-rejection (RGB); era distractor=related (22/07)
    ("self_reflection", "on"),
    ("tool", "on"),
    ("orchestration", "classic"),
]

# --- Ancore (D2): repliche EXTRA di 2 celle-baseline con nuisance_seed distinto ---
ANCHOR_REPLICAS = 3                  # repliche aggiuntive per cella (l'originale = replica_id 1)

KNOWLEDGE_URL = {                    # target managed per-corpus (un sito/libreria SharePoint ciascuno) — caricati 17/07, URL reali 21/07
    "scifact": "https://TENANT.sharepoint.com/sites/Tesi-Lab/Shared%20Documents",
    "fiqa": "https://TENANT.sharepoint.com/sites/FiQAv2/Shared%20Documents",
    "nfcorpus": "https://TENANT.sharepoint.com/sites/NFCorpusv2/Shared%20Documents",
}

NOGOLD_URL = {                       # target GOLD-LESS per il grounding OFAT (negative rejection): stesso corpus SENZA i doc gold (22/07)
    "scifact": "https://TENANT.sharepoint.com/sites/SciFact_NoGold/Shared%20Documents",
    "fiqa": "https://TENANT.sharepoint.com/sites/FiQA_NoGold/Shared%20Documents",
    "nfcorpus": "https://TENANT.sharepoint.com/sites/NFCorpus_NoGold/Shared%20Documents",
}

AZURE_COLS = ["chunk_chars", "chunk_overlap", "embedding_model", "semantic_ranker"]
FACTOR_COLS = ["primary_model", "retrieval_config",
               *NATIVE_BASE.keys(), *AZURE_COLS, *CONTROLS.keys()]
COLUMNS = ["variant_id", "block", "phase", "corpus", "display_name", "description", "schema_name",
           *FACTOR_COLS, "knowledge_target", "index_id", "nuisance_seed", "replica_id"]


def _seed(key: str) -> int:
    """Seed deterministico e riproducibile per la nuisance scambiabile dell'agente."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _index_id(index) -> str:
    (cc, _, _), (ce, _), (cs, _) = index
    sem = "semon" if cs == "semOn" else "semoff"
    return f"{AZURE_CORPUS}-{cc}-{ce}-{sem}"


def _factors(corpus, model, retrieval, index, overrides):
    """Valori-fattore di un agente: primari + baseline nativa + controlli + (azure se index) + override."""
    f = {"primary_model": model, "retrieval_config": retrieval}
    f.update(NATIVE_BASE)
    f.update(CONTROLS)
    if index is None:                                   # nativo (Fase 1) — nessun fattore azure
        f.update({c: "" for c in AZURE_COLS})
        # grounding OFAT (useModelKnowledge=on) -> sito GOLD-LESS (KB in-tema SENZA le risposte = negative rejection)
        nogold = overrides.get("use_model_knowledge") == "on"
        ktarget, index_id = (NOGOLD_URL[corpus] if nogold else KNOWLEDGE_URL[corpus]), ""
    else:                                               # azure (Fase 2) — indice cotto
        (cc, chars, ov), (ce, emb), (cs, sem) = index
        f.update({"chunk_chars": chars, "chunk_overlap": ov,
                  "embedding_model": emb, "semantic_ranker": sem})
        index_id = _index_id(index)
        ktarget = index_id
    f.update(overrides)
    return f, ktarget, index_id


def _spec(block, phase, corpus, model, retrieval, index, overrides, label, replica=1):
    return {"block": block, "phase": phase, "corpus": corpus, "model": model, "retrieval": retrieval,
            "index": index, "overrides": overrides, "label": label, "replica": replica}


def build():
    specs = []
    for corpus in CORPORA:                              # fattore DOMINIO (managed su tutti; azure solo scifact)
        # ---- FASE 1 — NATIVO (managed RAG) — su OGNI corpus (generalizzazione di dominio) ----
        for model in MODELS:                            # primari nativi: Modello x managed_url
            specs.append(_spec("primary", "native", corpus, model, "managed_url", None, {}, f"{model} . managed_url"))
        for factor, level in OFAT_NATIVE:               # OFAT nativi attorno a GPT41 . managed_url
            specs.append(_spec("ofat", "native", corpus, "GPT41", "managed_url", None, {factor: level},
                               f"OFAT {factor}={level}"))
        # ---- FASE 2 — AZURE (full 2^3 x Modello) — SOLO su SciFact (cap Basic 15 indici: 8x3=24 no) ----
        if corpus == AZURE_CORPUS:
            for model in MODELS:
                for index in INDICES:
                    specs.append(_spec("primary", "azure", corpus, model, "azure_index", index, {},
                                       f"{model} . {_index_id(index)}"))
        # ---- ANCORE — repliche extra delle celle-baseline (varianza tra-build) ----
        for r in range(2, 2 + ANCHOR_REPLICAS):         # nativa: GPT41 . managed_url
            specs.append(_spec("anchor", "native", corpus, "GPT41", "managed_url", None, {},
                               "ancora native-baseline", replica=r))
        if corpus == AZURE_CORPUS:
            base_index = INDICES[0]                     # azure: GPT41 . idx_c1k_e3s_semOff (corner leanest)
            for r in range(2, 2 + ANCHOR_REPLICAS):
                specs.append(_spec("anchor", "azure", corpus, "GPT41", "azure_index", base_index, {},
                                   "ancora azure-baseline", replica=r))
    return specs


def main():
    specs = build()
    rows = []
    for n, s in enumerate(specs, 1):
        vid = f"v{n:02d}"
        f, ktarget, index_id = _factors(s["corpus"], s["model"], s["retrieval"], s["index"], s["overrides"])
        row = {
            "variant_id": vid, "block": s["block"], "phase": s["phase"], "corpus": s["corpus"],
            "display_name": f"tlab{vid}",
            "description": f"tlab {vid} - {s['corpus']} . {s['label']}",
            "schema_name": f"{PREFIX}tlab{n:02d}",
            "knowledge_target": ktarget, "index_id": index_id,
            "nuisance_seed": _seed(vid), "replica_id": s["replica"],
        }
        row.update({c: f[c] for c in FACTOR_COLS})
        rows.append(row)

    out = Path(__file__).with_name("variants.csv")
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    by_block = {}
    for r in rows:
        by_block[r["block"]] = by_block.get(r["block"], 0) + 1
    by_corpus = {}
    for r in rows:
        by_corpus[r["corpus"]] = by_corpus.get(r["corpus"], 0) + 1
    n_native = sum(1 for r in rows if r["phase"] == "native")
    n_azure = sum(1 for r in rows if r["phase"] == "azure")
    n_idx = len({r["index_id"] for r in rows if r["index_id"]})
    print(f"[OK] {len(rows)} agenti -> {out}")
    print("     corpus: " + " . ".join(f"{k}={v}" for k, v in sorted(by_corpus.items())))
    print("     block: " + " . ".join(f"{k}={v}" for k, v in sorted(by_block.items())))
    print(f"     phase: native={n_native} . azure={n_azure}  |  indici azure unici={n_idx} (atteso 8, solo {AZURE_CORPUS})")
    print(f"     nota: retriever + top-k = mini-studio REST sugli stessi {n_idx} indici (fuori dal manifest agenti)")


if __name__ == "__main__":
    main()
