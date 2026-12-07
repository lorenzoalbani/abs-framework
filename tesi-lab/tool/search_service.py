#!/usr/bin/env python3
"""search_service.py — micro-endpoint di ricerca sul corpus (tool «retrieval agentico», H13).

Espone una **search-action DETERMINISTICA e CONGELATA** sul corpus BEIR di un dominio, da
agganciare a Copilot Studio come **tool REST** (custom connector) su v06/v43/v53. BM25 puro
(stdlib, nessuna dipendenza) su **esattamente i doc presenti su SharePoint** (i file in
`corpus/data/<name>_{full|slice}/files/`), testo da `corpus/data/<name>/corpus.jsonl`.

Disegno (panoramica §3.3 · H13): retrieval **onesto** (BM25 top-k) — il gold **non** è escluso
né privilegiato («non restituisce il gold» = niente oracolo). Ogni hit riporta l'**URL SharePoint
reale del file** (`/Shared%20Documents/<docid>__<slug>.docx`) → se l'agente cita il risultato,
`eval/results.py` estrae il gold-hit **senza modifiche**. Parametri BM25 FISSI (k1=1.5, b=0.75) +
tokenizzazione fissa + tie-break per docid → **riproducibile**.

USO (locale):
  python tesi-lab/tool/search_service.py --port 8765            # tutti i corpora, no auth (pilota)
  python tesi-lab/tool/search_service.py --port 8765 --api-key <KEY>   # richiede header x-api-key
  # test:  curl -s "http://localhost:8765/search?corpus=scifact&q=graphene%20stem%20cells&k=5"
  #        curl -s -X POST http://localhost:8765/search -d '{"corpus":"scifact","q":"...","k":5}'

Poi lo si espone con un **dev tunnel** (URL pubblico) e si importa l'OpenAPI (`openapi.json`,
generato con --dump-openapi) come custom connector. Solo stdlib.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import defaultdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "corpus" / "data"
HOST_SP = "https://TENANT.sharepoint.com"
SITE = {"scifact": "Tesi-Lab", "fiqa": "FiQAv2", "nfcorpus": "NFCorpusv2"}
K1, B = 1.5, 0.75           # parametri BM25 CONGELATI
TOKEN_RE = re.compile(r"[a-z0-9]+")

API_KEY: str | None = None  # settato da --api-key (None = aperto, solo per il pilota locale)
LOG_FILE = HERE / "tool_calls.log"


def log_call(msg: str) -> None:
    """Log delle chiamate al tool (stdout + tool_calls.log) → unico modo per VEDERE se l'agente
    chiama davvero il tool (l'eval mostra solo la risposta, non la traccia di orchestrazione)."""
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')}  {msg}"
    print(line, flush=True)
    try:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def tokenize(s: str) -> list[str]:
    return [t for t in TOKEN_RE.findall((s or "").lower()) if len(t) > 1]


def corpus_dir(name: str) -> Path:
    """Cartella dei file effettivamente su SharePoint: <name>_full oppure <name>_slice."""
    for suffix in ("_full", "_slice"):
        d = DATA / f"{name}{suffix}" / "files"
        if d.is_dir():
            return d
    raise FileNotFoundError(f"corpus '{name}': nessuna cartella files in {DATA}/{name}_(full|slice)")


class BM25:
    """BM25 Okapi minimale su un insieme di documenti {docid: tokens}. Deterministico."""

    def __init__(self, docs: dict[str, list[str]]):
        self.docids = list(docs.keys())
        self.doclen = {d: len(toks) for d, toks in docs.items()}
        self.avgdl = (sum(self.doclen.values()) / len(docs)) if docs else 0.0
        self.tf: dict[str, dict[str, int]] = {}
        self.postings: dict[str, list[str]] = defaultdict(list)
        for d, toks in docs.items():
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self.tf[d] = tf
            for t in tf:
                self.postings[t].append(d)
        n = len(docs)
        self.idf = {t: math.log((n - len(p) + 0.5) / (len(p) + 0.5) + 1.0)
                    for t, p in self.postings.items()}

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        q = [t for t in tokenize(query) if t in self.postings]
        scores: dict[str, float] = defaultdict(float)
        for t in q:
            idf = self.idf[t]
            for d in self.postings[t]:
                f = self.tf[d][t]
                dl = self.doclen[d]
                scores[d] += idf * (f * (K1 + 1)) / (f + K1 * (1 - B + B * dl / self.avgdl))
        # tie-break per docid → ordine deterministico a parità di score
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]


@lru_cache(maxsize=8)
def load(name: str) -> tuple[BM25, dict[str, dict]]:
    """Indice BM25 + metadati per il corpus `name` (cache). Doc = quelli su SharePoint;
    testo da corpus.jsonl; URL = filename reale in files/ (match esatto con SharePoint)."""
    if name not in SITE:
        raise KeyError(name)
    fdir = corpus_dir(name)
    file_of = {p.name.split("__", 1)[0]: p.name for p in fdir.glob("*.docx")}
    if not file_of:
        raise FileNotFoundError(f"corpus '{name}': nessun .docx in {fdir}")
    text_of: dict[str, str] = {}
    with open(DATA / name / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            did = d["_id"]
            if did in file_of:
                text_of[did] = ((d.get("title") or "") + "\n" + (d.get("text") or "")).strip()
    docs = {did: tokenize(text_of.get(did, "")) for did in file_of}
    meta = {did: {
        "title": (text_of.get(did, "").split("\n", 1)[0])[:200],
        "snippet": " ".join(text_of.get(did, "").split())[:400],
        "url": f"{HOST_SP}/sites/{SITE[name]}/Shared%20Documents/{file_of[did]}",
    } for did in file_of}
    return BM25(docs), meta


def do_search(corpus: str, q: str, k: int) -> dict:
    bm25, meta = load(corpus)
    hits = bm25.search(q, max(1, min(k, 20)))
    results = [{"rank": i + 1, "docid": did, "score": round(score, 4),
                "title": meta[did]["title"], "snippet": meta[did]["snippet"], "url": meta[did]["url"]}
               for i, (did, score) in enumerate(hits)]
    return {"corpus": corpus, "query": q, "k": k, "count": len(results), "results": results}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _auth_ok(self) -> bool:
        return API_KEY is None or self.headers.get("x-api-key") == API_KEY

    def log_message(self, *a):  # silenzia il logging di default
        pass

    def _handle(self, params: dict):
        if not self._auth_ok():
            return self._send(401, {"error": "unauthorized (header x-api-key mancante o errato)"})
        corpus = (params.get("corpus") or "").strip().lower()
        q = (params.get("q") or params.get("query") or "").strip()
        try:
            k = int(params.get("k") or 5)
        except (TypeError, ValueError):
            k = 5
        if corpus not in SITE:
            log_call(f"400 corpus non valido={corpus!r} da {self.client_address[0]}")
            return self._send(400, {"error": f"corpus non valido: '{corpus}' (usa {', '.join(SITE)})"})
        if not q:
            log_call(f"400 query vuota corpus={corpus} da {self.client_address[0]}")
            return self._send(400, {"error": "parametro 'q' (query) mancante"})
        try:
            res = do_search(corpus, q, k)
            self._send(200, res)
            log_call(f"OK  corpus={corpus} k={k} hits={res['count']} q={q[:90]!r}")
        except (FileNotFoundError, KeyError) as e:
            self._send(404, {"error": str(e)})
            log_call(f"404 corpus={corpus} q={q[:90]!r} -> {e}")

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/health":
            return self._send(200, {"status": "ok", "corpora": list(SITE)})
        if u.path == "/search":
            flat = {key: v[0] for key, v in parse_qs(u.query).items()}
            return self._handle(flat)
        self._send(404, {"error": "usa GET/POST /search  o  GET /health"})

    def do_POST(self):
        if urlparse(self.path).path != "/search":
            return self._send(404, {"error": "usa POST /search"})
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n).decode("utf-8") if n else ""
        try:
            body = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return self._send(400, {"error": "body JSON non valido"})
        self._handle(body)


def openapi(base_url: str, with_auth: bool = False) -> dict:
    """Spec OpenAPI 2.0 (Swagger) per importare il tool come custom connector in Copilot Studio.
    `with_auth=True` aggiunge l'header `x-api-key` (usa se il servizio gira con --api-key)."""
    host = urlparse(base_url).netloc or "REPLACE-WITH-TUNNEL-HOST"
    spec: dict = {
        "swagger": "2.0",
        "info": {"title": "Corpus Search (tesi)", "version": "1.0.0",
                 "description": "Ricerca BM25 congelata sul corpus BEIR di un dominio (tool retrieval agentico)."},
        "host": host, "basePath": "/", "schemes": ["https"],
        "consumes": ["application/json"], "produces": ["application/json"],
        "paths": {"/search": {"post": {
            "operationId": "SearchCorpus",
            "summary": "Look up supporting documents for the user's question in the knowledge corpus.",
            "description": "Searches the knowledge document corpus and returns relevant passages, each with a title, "
                           "snippet, and SharePoint URL. Use it to look up supporting documents for the user's question; "
                           "when you use a returned passage, cite its URL.",
            "parameters": [{"name": "body", "in": "body", "required": True, "schema": {
                "type": "object", "required": ["corpus", "q"],
                "properties": {
                    "corpus": {"type": "string", "enum": list(SITE), "description": "domain corpus"},
                    "q": {"type": "string", "description": "the search query"},
                    "k": {"type": "integer", "default": 5, "description": "number of passages (1-20)"}}}}],
            "responses": {"200": {"description": "ranked passages", "schema": {
                "type": "object", "properties": {"results": {"type": "array", "items": {"type": "object",
                    "properties": {"rank": {"type": "integer"}, "docid": {"type": "string"},
                                   "title": {"type": "string"}, "snippet": {"type": "string"},
                                   "url": {"type": "string"}, "score": {"type": "number"}}}}}}}},
        }}},
    }
    if with_auth:
        spec["securityDefinitions"] = {"api_key": {"type": "apiKey", "in": "header", "name": "x-api-key"}}
        spec["security"] = [{"api_key": []}]
    return spec


def main() -> None:
    global API_KEY
    ap = argparse.ArgumentParser(description="Micro-endpoint di ricerca BM25 sul corpus (tool H13).")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--api-key", help="se dato, richiede header x-api-key = KEY")
    ap.add_argument("--dump-openapi", metavar="BASE_URL", help="scrive openapi.json per BASE_URL ed esce "
                    "(es. l'URL del dev tunnel: https://xxxx.devtunnels.ms)")
    ap.add_argument("--selftest", metavar="CORPUS", help="prova una query dalla probe.csv del corpus ed esci")
    a = ap.parse_args()
    API_KEY = a.api_key

    if a.dump_openapi:
        out = HERE / "openapi.json"
        out.write_text(json.dumps(openapi(a.dump_openapi, with_auth=bool(a.api_key)), indent=2), encoding="utf-8")
        print(f"[openapi] -> {out}  (host={urlparse(a.dump_openapi).netloc}, auth={'x-api-key' if a.api_key else 'anonima'})")
        return
    if a.selftest:
        import csv as _csv
        name = a.selftest
        pdir = corpus_dir(name).parent
        with open(pdir / "probe.csv", encoding="utf-8") as f:
            row = next(_csv.DictReader(f))
        gold = set(row["gold_doc_ids"].split("|"))
        res = do_search(name, row["query_text"], 5)
        print(f"[selftest {name}] q=\"{row['query_text'][:60]}...\"  gold={gold}")
        for r in res["results"]:
            hit = "  <== GOLD" if r["docid"] in gold else ""
            print(f"  #{r['rank']} {r['docid']:>10}  score={r['score']:.2f}  {r['title'][:55]}{hit}")
        print(f"  URL#1: {res['results'][0]['url']}" if res["results"] else "  (nessun risultato)")
        return

    for c in SITE:  # pre-carica gli indici all'avvio -> nessun penalty al primo /search (evita il timeout 30s del connector)
        try:
            load(c)
            print(f"[warm] {c}: pronto", flush=True)
        except (FileNotFoundError, KeyError) as e:
            print(f"[warm] {c}: NON caricato ({e})", flush=True)
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), Handler)
    print(f"[search] in ascolto su http://0.0.0.0:{a.port}  (corpora: {', '.join(SITE)}; "
          f"auth={'x-api-key' if API_KEY else 'aperta'})", flush=True)
    print("  GET /health · GET|POST /search  (corpus, q, k)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[search] stop.")


if __name__ == "__main__":
    main()
