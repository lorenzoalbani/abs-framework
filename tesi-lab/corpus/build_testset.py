#!/usr/bin/env python3
"""build_testset.py — genera i CSV di import per Agent Evaluation da probe.csv + corpus.

Da un dataset BEIR (scaricato con fetch_corpus.py; probe da build_slice.py --full):
per ogni query di test (claim) produce UNA riga di test case per l'Agent Evaluation
nativa di Copilot Studio. Formato import = il template ufficiale (2 colonne, verificato
su EvaluationTemplate.csv):
    question,expectedResponse

Il METODO di test NON e' nel CSV: si sceglie in UI dopo l'import (default = General quality).
  general  -> expectedResponse VUOTO   (General quality: relevance/groundedness/completeness/abstention)
  compare  -> expectedResponse = abstract del gold  (Compare meaning: semantica vs riferimento)
             NB 06/10: compare ABBANDONATO come misura (01-04/10); resta solo per i set storici.
  both     -> genera entrambi i set (stesso formato; cambia solo la colonna expectedResponse)

Cosa misura, mappato sulle NOSTRE metriche (panoramica §7):
  General quality = groundedness/relevance/completeness + ABSTENTION (= negative-rejection RGB),
    senza gold -> segnale robusto di "l'agente ha fondato/si e' astenuto" a scala.
  Compare meaning = quanto la risposta si avvicina all'abstract del gold -> PROXY di answer
    correctness / "ha recuperato il contenuto giusto?" (imperfetto sui claim refute di SciFact).
  NB: i chunk recuperati e le citazioni ("gold citato?") NON escono da qui -> Direct Line (§3b).

Vincoli nativi (import Agent Evaluation, verificati in UI 25/07):
  - <=100 test case per test set -> lo script SPEZZA l'output in piu' file da <=100.
  - il compare gira via Copilot Studio Kit (import Excel) -> NIENTE cap 1000-char: il gold resta
    INTEGRALE su TUTTE le query (il vecchio cap <1000 era solo per l'import nativo, ora abbandonato).

USO:  python tesi-lab/corpus/build_testset.py                    # scifact · General quality
      python tesi-lab/corpus/build_testset.py --method compare   # Expected = abstract gold
      python tesi-lab/corpus/build_testset.py --method both --name scifact
      python tesi-lab/corpus/build_testset.py --method compare --kit --owner "<owner>" --set "<nome test set>"   # colonne per l'import Excel del Copilot Agent Kit

Sorgenti (default): corpus = data/<name>/corpus.jsonl · probe = data/<name>_full/probe.csv
Output (git-ignored): <cartella del probe>/testsets/testset_<method>_<k>.csv  (default data/<name>_full/, oppure la slice se passi --probe)

Solo stdlib.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

METHOD_LABEL = {"general": "General quality (nessun expected)", "compare": "Compare meaning (expected = abstract gold)"}
CHUNK = 100                # limite nativo: test case per test set


def read_jsonl(p: Path):
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def collapse(s: str) -> str:
    """Comprime gli spazi (CSV a riga singola, no newline nei campi)."""
    return re.sub(r"\s+", " ", (s or "")).strip()


def build_rows(probe, corpus, method):
    """(rows, n_missing_gold) — una tupla (question, expectedResponse) per query, TESTO INTEGRALE (nessun troncamento).
    Il METODO di test si sceglie in UI dopo l'import (non e' una colonna del CSV):
    'general' -> expectedResponse vuoto · 'compare' -> expectedResponse = abstract(s) del gold."""
    rows, n_missing = [], 0
    for r in probe:
        question = collapse(r["query_text"])
        expected = ""
        if method == "compare":
            abstracts = []
            for g in (r["gold_doc_ids"] or "").split("|"):
                if not g:
                    continue
                d = corpus.get(g)
                if d:
                    abstracts.append(collapse(f"{d.get('title', '')}. {d.get('text', '')}"))
                else:
                    n_missing += 1
            expected = " ".join(abstracts)
        rows.append((question, expected))
    return rows, n_missing


def write_chunked(rows, out: Path, method: str, chunk: int) -> int:
    """Scrive i test case in file da <=chunk righe (header nativo). Ritorna il n. di file."""
    for old in out.glob(f"testset_{method}_*.csv"):
        old.unlink()
    n_files = 0
    for i in range(0, len(rows), chunk):
        n_files += 1
        with open(out / f"testset_{method}_{n_files}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["question", "expectedResponse"])   # header ESATTO del template ufficiale (2 colonne)
            w.writerows(rows[i:i + chunk])
    return n_files


def write_kit(rows, out: Path, owner: str, test_set: str, prefix: str, chunk: int) -> int:
    """Scrive i test nelle colonne del Copilot Agent Kit (import Excel Online): csv_testset_kit_<k>.csv.
    question -> Test Utterance ; expectedResponse -> Expected Response ; il resto sono costanti/richiesti
    (Name generato, Test Type=Generative Answers, Outcome=Answered, Owner, Agent Test Set = genitore)."""
    for old in out.glob("csv_testset_kit_*.csv"):
        old.unlink()
    header = ["Name", "Owner", "Test Type", "Test Utterance", "Expected Response",
              "Expected Generative Answers Outcome", "Agent Test Set"]
    n_files = 0
    for i in range(0, len(rows), chunk):
        n_files += 1
        with open(out / f"csv_testset_kit_{n_files}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for j, (q, e) in enumerate(rows[i:i + chunk], start=i + 1):
                w.writerow([f"{prefix}-{j:03d}", owner, "Generative Answers", q, e, "Answered", test_set])
    return n_files


def main() -> None:
    ap = argparse.ArgumentParser(description="Genera i CSV di import per Agent Evaluation da un dataset BEIR.")
    ap.add_argument("--name", default="scifact", help="dataset (cartella data/<name> + data/<name>_full)")
    ap.add_argument("--method", choices=("general", "compare", "both"), default="general",
                    help="general = General quality (no expected) · compare = Compare meaning (expected = abstract gold) · both")
    ap.add_argument("--probe", help="override path del probe.csv (default data/<name>_full/probe.csv)")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="max test case per file (limite nativo 100)")
    ap.add_argument("--kit", action="store_true", help="output nelle colonne del Copilot Agent Kit (csv_testset_kit_<k>.csv) invece del 2-colonne nativo")
    ap.add_argument("--owner", default="", help="colonna Owner richiesta dall'import Kit (es. '<owner>')")
    ap.add_argument("--set", dest="set_name", default="", help="nome del test set genitore (colonna Agent Test Set)")
    ap.add_argument("--prefix", default="", help="prefisso della colonna Name (default = --name)")
    a = ap.parse_args()

    corpus_path = DATA / a.name / "corpus.jsonl"
    if a.probe:
        probe_path = Path(a.probe)
    else:  # default: prova <name>_full, poi <name>_slice (FiQA e' una slice, non ha _full)
        probe_path = DATA / f"{a.name}_full" / "probe.csv"
        if not probe_path.exists():
            probe_path = DATA / f"{a.name}_slice" / "probe.csv"
    if not corpus_path.exists():
        raise SystemExit(f"corpus non trovato: {corpus_path} — esegui prima: fetch_corpus.py --name {a.name}")
    if not probe_path.exists():
        raise SystemExit(f"probe non trovato: {probe_path} — esegui prima: build_slice.py --name {a.name} --full")

    corpus = {d["_id"]: d for d in read_jsonl(corpus_path)} if a.method in ("compare", "both") else {}
    with open(probe_path, encoding="utf-8") as f:
        probe = list(csv.DictReader(f))

    out = probe_path.parent / "testsets"   # i testset stanno accanto al loro probe (full o slice)
    out.mkdir(parents=True, exist_ok=True)

    methods = ["general", "compare"] if a.method == "both" else [a.method]
    print(f"=== TEST SET '{a.name}' ({len(probe)} query di test) ===")
    for method in methods:
        rows, n_missing = build_rows(probe, corpus, method)
        if a.kit:
            n_files = write_kit(rows, out, a.owner, a.set_name, a.prefix or a.name, a.chunk)
            print(f"\n[{METHOD_LABEL[method]}]  (colonne Copilot Agent Kit)")
            print(f"  test case : {len(rows)}  ->  {n_files} file csv_testset_kit_<k>.csv (<= {a.chunk})  in {out}")
            if not a.owner or not a.set_name:
                print("  [ricorda] Owner e/o Agent Test Set vuoti -> riempili in Excel (o rilancia con --owner / --set)")
        else:
            n_files = write_chunked(rows, out, method, a.chunk)   # gold INTEGRALE, nessun taglio
            print(f"\n[{METHOD_LABEL[method]}]")
            print(f"  test case : {len(rows)}  ->  {n_files} file (<= {a.chunk})  in {out}")
        if method == "compare":
            avg = sum(len(e) for _, e in rows) // max(len(rows), 1)
            print(f"  expected  : abstract del gold INTEGRALE (media {avg} char)")
            if n_missing:
                print(f"  gold mancanti nel corpus: {n_missing}")
    print("\n[fatto] importa i file in Copilot Studio (Agent Evaluation -> New evaluation -> Import),")
    print("        poi lancia via REST: POST .../makerevaluation/testsets/{id}/run -> GET .../testruns/{runId}.")


if __name__ == "__main__":
    main()
