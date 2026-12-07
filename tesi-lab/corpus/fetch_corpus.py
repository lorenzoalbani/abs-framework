#!/usr/bin/env python3
"""fetch_corpus.py — scarica un dataset BEIR (default SciFact) e ne ispeziona lo shape.

CORPUS del data-prep (D5, panoramica §3.2). La stessa sorgente alimenta DUE consumatori:
  - SharePoint MANAGED (agenti nativi v01-v07): i doc diventano file su un sito SharePoint
    -> retrieval black-box (SharePointSearchSource, gia' validato 16/07).
  - Azure CONTROLLATO (agenti azure v08+ e mini-studio REST): i doc alimentano gli 8 indici
    Azure AI Search (chunk x embedding x semantic).

SORGENTE: BEIR (Thakur et al. 2021, NeurIPS Datasets&Benchmarks). SciFact = ~5k abstract
  scientifici + query (claim) + qrels puliti. Layout dello zip:
    <name>/corpus.jsonl     -> {"_id","title","text","metadata"}
    <name>/queries.jsonl    -> {"_id","text","metadata"}
    <name>/qrels/test.tsv   -> header "query-id\tcorpus-id\tscore" + righe di giudizio
    <name>/qrels/train.tsv  -> (idem, non usato)

Estendibile a NFCorpus/FiQA: `--name nfcorpus` / `--name fiqa` (ricostruendo poi indici/slice).

USO:  python tesi-lab/corpus/fetch_corpus.py            # scarica scifact in ./data/ + stampa shape
      python tesi-lab/corpus/fetch_corpus.py --force    # riscarica
      python tesi-lab/corpus/fetch_corpus.py --name nfcorpus

Solo stdlib (urllib, zipfile, json). I dati finiscono in tesi-lab/corpus/data/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

# URL canonico di hosting BEIR (Thakur et al.). Fallback: HF mirror huggingface.co/datasets/BeIR/<name>.
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def _ssl_context() -> ssl.SSLContext:
    """Contesto SSL robusto per reti/PC dove urllib non trova la CA (tipico su Windows +
    Python nuovo). Ordine: OS trust store via truststore (gestisce gli intermedi on-demand)
    -> bundle certifi -> default. NON disabilita mai la verifica dei certificati."""
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        pass
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass
    return ssl.create_default_context()


def download(name: str, force: bool = False) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    zpath = DATA / f"{name}.zip"
    if zpath.exists() and not force:
        print(f"[skip] zip gia' presente: {zpath}  (usa --force per riscaricare)")
        return zpath
    url = BEIR_URL.format(name=name)
    print(f"[get ] {url}")
    try:
        with urllib.request.urlopen(url, timeout=120, context=_ssl_context()) as r:
            data = r.read()
    except Exception as e:  # noqa: BLE001 — vogliamo un messaggio chiaro, qualunque errore di rete
        sys.exit(
            f"[errore] download fallito da:\n  {url}\n  {e}\n"
            f"  Se e' un errore SSL (CERTIFICATE_VERIFY_FAILED): `pip install truststore certifi` e rilancia.\n"
            f"  Fallback manuale: https://huggingface.co/datasets/BeIR/{name} (layout .jsonl.gz)"
        )
    zpath.write_bytes(data)
    print(f"[ok  ] scaricati {len(data) / 1e6:.1f} MB -> {zpath}")
    return zpath


def unzip(zpath: Path, name: str) -> Path:
    out = DATA / name
    with zipfile.ZipFile(zpath) as z:
        z.extractall(DATA)  # crea DATA/<name>/...
    print(f"[ok  ] estratto -> {out}")
    return out


def read_jsonl(p: Path):
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_qrels(p: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    if not p.exists():
        return rows
    with open(p, encoding="utf-8") as f:
        next(f, None)  # header: query-id \t corpus-id \t score
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 3:
                rows.append(parts)
    return rows


def inspect(root: Path) -> None:
    corpus = root / "corpus.jsonl"
    queries = root / "queries.jsonl"
    qrels = root / "qrels" / "test.tsv"

    ndoc = sum(1 for _ in read_jsonl(corpus))
    nq = sum(1 for _ in read_jsonl(queries))
    qr = read_qrels(qrels)
    q_with_gold = sorted({r[0] for r in qr})

    print("\n=== SHAPE ===")
    print(f"corpus docs : {ndoc:>6}   ({corpus})")
    print(f"queries     : {nq:>6}   ({queries})")
    print(f"qrels(test) : {len(qr):>6} giudizi su {len(q_with_gold)} query   ({qrels})")

    d0 = next(read_jsonl(corpus))
    q0 = next(read_jsonl(queries))
    tlen = len(d0.get("text", ""))
    print("\n--- sample doc ---")
    print(f"_id   : {d0.get('_id')}")
    print(f"title : {d0.get('title')}")
    print(f"text  : {d0.get('text', '')[:220]}...  (len={tlen} char)")
    print("\n--- sample query ---")
    print(f"_id   : {q0.get('_id')}")
    print(f"text  : {q0.get('text')}")
    if qr:
        print("\n--- sample qrel (query-id, corpus-id, score) ---")
        print(f"{qr[0]}")
        # quante query di test hanno gold, e quanti gold/query in media
        per_q: dict[str, int] = {}
        for qid, _cid, _s in qr:
            per_q[qid] = per_q.get(qid, 0) + 1
        avg = sum(per_q.values()) / len(per_q)
        print(f"\ngold/query (test): min={min(per_q.values())} max={max(per_q.values())} media={avg:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Scarica+ispeziona un dataset BEIR (default SciFact).")
    ap.add_argument("--name", default="scifact", help="dataset BEIR: scifact | nfcorpus | fiqa | ...")
    ap.add_argument("--force", action="store_true", help="riscarica lo zip anche se presente")
    a = ap.parse_args()
    z = download(a.name, a.force)
    root = unzip(z, a.name)
    inspect(root)
    print("\n[fatto] prossimo passo: build della slice pilota (query + gold + distrattori -> file per-doc).")


if __name__ == "__main__":
    main()
