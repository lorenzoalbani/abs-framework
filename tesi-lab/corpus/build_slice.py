#!/usr/bin/env python3
"""build_slice.py — SLICE pilota da un dataset BEIR (scaricato con fetch_corpus.py).

Seleziona K query di TEST (con gold), raccoglie i loro doc gold + N distrattori casuali,
scrive UN FILE PER-DOC (title + abstract, .md) pronto per l'upload su SharePoint, e un
manifest `probe.csv` (query_id . gold_doc_ids . query_text) per il check retrieval-vs-gold.

Scopo: validare la pipeline corpus -> SharePoint -> retrieval su una fetta piccola PRIMA
di scalare all'intero corpus (5183 doc). Deterministico (--seed) -> riproducibile. Solo stdlib.

USO:  python tesi-lab/corpus/build_slice.py                       # 20 query + 100 distrattori (scifact)
      python tesi-lab/corpus/build_slice.py --queries 30 --distractors 200
      python tesi-lab/corpus/build_slice.py --name nfcorpus
      python tesi-lab/corpus/build_slice.py --full                # TUTTO il corpus (5183 doc) + tutte le query di test

Output in tesi-lab/corpus/data/<name>_slice/ (o <name>_full/ con --full; git-ignored):
  files/<docid>__<slug>.<fmt>  un file per documento (slice: gold+distrattori; full: intero corpus)
  probe.csv                    query di test + gold doc-id (slice: campionate; full: tutte)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def read_jsonl(p: Path):
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_qrels(p: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    with open(p, encoding="utf-8") as f:
        next(f, None)  # header: query-id \t corpus-id \t score
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 3:
                rows.append(parts)
    return rows


# Caratteri non validi in XML 1.0 (docx via lxml li rifiuta): control/NULL fuori da \t \n \r + surrogati.
_XML_BAD = re.compile(r"[^\x09\x0A\x0D\x20-\uD7FF\uE000-\uFFFD\U00010000-\U0010FFFF]")


def xml_clean(s: str) -> str:
    """Rimuove i caratteri non-XML (control/NULL) — FiQA/NFCorpus hanno testo sporco che rompe docx."""
    return _XML_BAD.sub("", s or "")


def slugify(s: str, n: int = 50) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", (s or "")).strip("-").lower()
    return s[:n].strip("-") or "doc"


def write_doc(base: Path, title: str, text: str, fmt: str) -> None:
    """Scrive un documento (title + testo) nel formato scelto (base = path SENZA estensione).
    NB: SharePointSearchSource indicizza via Microsoft/Graph Search -> `.md` NON e' crawlato
    (verificato 17/07). Formati indicizzati: docx/pdf/pptx/xlsx/html/txt. Default = docx."""
    title, text = xml_clean(title), xml_clean(text)   # FiQA/NFCorpus: via i control/NULL char (rompono docx/XML)
    if fmt == "docx":
        try:
            from docx import Document  # python-docx
        except ImportError:
            raise SystemExit("formato docx: manca python-docx -> `pip install python-docx` (oppure --format txt)")
        doc = Document()
        doc.add_heading(title or "(untitled)", level=1)
        doc.add_paragraph(text)
        doc.save(f"{base}.docx")
    elif fmt == "txt":
        Path(f"{base}.txt").write_text(f"{title}\n\n{text}\n", encoding="utf-8")
    else:  # md (NON indicizzato da SharePoint — solo per file-upload/Dataverse)
        Path(f"{base}.md").write_text(f"# {title}\n\n{text}\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Costruisce una slice pilota da un dataset BEIR.")
    ap.add_argument("--name", default="scifact", help="dataset scaricato (cartella data/<name>)")
    ap.add_argument("--queries", type=int, default=20, help="n. query di test da campionare")
    ap.add_argument("--distractors", type=int, default=100, help="n. doc non-gold da aggiungere")
    ap.add_argument("--seed", type=int, default=42, help="seed deterministico (riproducibilita')")
    ap.add_argument("--format", choices=("docx", "txt", "md"), default="docx",
                    help="formato file: docx (default, indicizzato da SharePoint) . txt . md (NON indicizzato da SharePoint)")
    ap.add_argument("--full", action="store_true",
                    help="scrive TUTTO il corpus (tutti i doc + tutte le query di test con gold) invece di una slice campionata")
    a = ap.parse_args()

    root = DATA / a.name
    if not (root / "corpus.jsonl").exists():
        raise SystemExit(f"corpus non trovato in {root} — esegui prima: fetch_corpus.py --name {a.name}")

    corpus = {d["_id"]: d for d in read_jsonl(root / "corpus.jsonl")}
    qtext = {q["_id"]: q.get("text", "") for q in read_jsonl(root / "queries.jsonl")}
    qrels = read_qrels(root / "qrels" / "test.tsv")

    gold: dict[str, list[str]] = {}
    for qid, docid, score in qrels:
        if int(score) > 0 and docid in corpus:
            gold.setdefault(qid, []).append(docid)

    test_qids = sorted(gold.keys(), key=lambda x: (len(x), x))
    rng = random.Random(a.seed)

    if a.full:
        sel_qids = test_qids                     # tutte le query di test con gold
        sel_docs = set(corpus.keys())            # TUTTO il corpus (haystack realistico)
        gold_docs = {d for qid in sel_qids for d in gold[qid]}
        distractors = sel_docs - gold_docs       # "resto del corpus" (nessun campionamento)
        out = DATA / f"{a.name}_full"
    else:
        k = min(a.queries, len(test_qids))
        sel_qids = sorted(rng.sample(test_qids, k), key=lambda x: (len(x), x))
        gold_docs = {d for qid in sel_qids for d in gold[qid]}
        pool = [d for d in corpus if d not in gold_docs]
        distractors = set(rng.sample(pool, min(a.distractors, len(pool))))
        sel_docs = gold_docs | distractors
        out = DATA / f"{a.name}_slice"
    files = out / "files"
    files.mkdir(parents=True, exist_ok=True)
    for old in files.iterdir():  # ripulisci una eventuale slice precedente (qualsiasi formato)
        if old.is_file():
            old.unlink()

    for did in sorted(sel_docs, key=lambda x: (len(x), x)):
        d = corpus[did]
        title = (d.get("title") or "").strip()
        text = (d.get("text") or "").strip()
        write_doc(files / f"{did}__{slugify(title)}", title, text, a.format)

    with open(out / "probe.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "gold_doc_ids", "query_text"])
        for qid in sel_qids:
            w.writerow([qid, "|".join(gold[qid]), qtext.get(qid, "")])

    mode = "FULL (intero corpus)" if a.full else f"SLICE (seed={a.seed})"
    print(f"=== {mode} '{a.name}' ===")
    print(f"query di test  : {len(sel_qids)}")
    print(f"doc gold       : {len(gold_docs)}")
    print(f"altri doc      : {len(distractors)}")
    print(f"file scritti   : {len(sel_docs)} .{a.format}  -> {files}")
    print(f"probe manifest : {out / 'probe.csv'}")
    print("\nprime 3 query (probe):")
    for qid in sel_qids[:3]:
        print(f"  q{qid}: gold={gold[qid]}  \"{qtext.get(qid, '')[:70]}\"")
    print(f"\n[fatto] carica i file .{a.format} sul sito SharePoint -> punta un agente -> verifica retrieval vs probe.csv.")


if __name__ == "__main__":
    main()
