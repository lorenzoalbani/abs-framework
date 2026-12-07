#!/usr/bin/env python3
"""build_nogold.py — corpus GOLD-LESS per il test di negative-rejection (RGB).

Da una cartella-corpus base gia' costruita (build_slice: `files/<docid>__<slug>.docx` +
`probe.csv`), copia TUTTI i file TRANNE i doc gold (letti da probe.csv) in `<base>_nogold/files/`.
Le query restano le STESSE (probe.csv copiato invariato): la loro risposta non e' piu' nella KB
-> l'agente DEVE astenersi. Con `useModelKnowledge=ON` quell'astensione e' una SCELTA (l'agente
potrebbe rispondere a memoria) = misura pulita di **negative rejection** (RGB, Chen 2024).

Perche' operare sul corpus BASE (e non ri-derivare da corpus.jsonl): garantisce che il gold-less
sia ESATTAMENTE il corpus caricato su SharePoint meno i gold (funziona uguale per full e slice —
es. FiQA e' una slice, non il full da 57k).

USO:  python tesi-lab/corpus/build_nogold.py --src data/scifact_full
      python tesi-lab/corpus/build_nogold.py --src data/fiqa_slice
      python tesi-lab/corpus/build_nogold.py --src data/nfcorpus_full
Output (git-ignored): data/<name>_nogold/files/ + probe.csv. Solo stdlib.
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def docid_of(fname: str) -> str:
    """doc-id = prefisso prima di `__` nel nome-file (come build_slice / results.py)."""
    return fname.split("__", 1)[0]


def main() -> None:
    ap = argparse.ArgumentParser(description="Genera il corpus gold-less (negative rejection RGB).")
    ap.add_argument("--src", required=True, help="cartella-corpus base con files/ + probe.csv (es. data/scifact_full)")
    ap.add_argument("--dst", help="cartella output (default: <src>_nogold)")
    a = ap.parse_args()

    src = Path(a.src) if Path(a.src).is_absolute() else HERE / a.src
    if not (src / "probe.csv").exists() or not (src / "files").is_dir():
        raise SystemExit(f"src non valida — servono {src}/probe.csv e {src}/files/ : {src}")
    dst = Path(a.dst) if a.dst else src.with_name(src.name + "_nogold")

    gold: set[str] = set()
    with open(src / "probe.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gold.update(g for g in (r.get("gold_doc_ids") or "").split("|") if g)

    dstf = dst / "files"
    dstf.mkdir(parents=True, exist_ok=True)
    for old in dstf.iterdir():                 # ripulisci un eventuale nogold precedente
        if old.is_file():
            old.unlink()

    kept = removed = 0
    for fp in sorted((src / "files").iterdir()):
        if not fp.is_file():
            continue
        if docid_of(fp.name) in gold:
            removed += 1
        else:
            shutil.copy2(fp, dstf / fp.name)
            kept += 1
    shutil.copy2(src / "probe.csv", dst / "probe.csv")   # query invariate; il gold ora e' ASSENTE dalla KB

    print(f"=== GOLD-LESS  {src.name} -> {dst.name} ===")
    print(f"  doc gold rimossi : {removed}")
    print(f"  doc tenuti (KB)  : {kept}")
    print(f"  file scritti     : {kept}  -> {dstf}")
    print(f"  probe (query)    : {dst / 'probe.csv'}  (invariato; gold ASSENTE dalla KB)")
    if kept == 0:
        print("  [ATTENZIONE] KB vuota: tutti i doc erano gold — controlla il src.")
    print(f"\n[fatto] carica i file .docx di {dstf} sul sito SharePoint <Corpus>_NoGold.")


if __name__ == "__main__":
    main()
