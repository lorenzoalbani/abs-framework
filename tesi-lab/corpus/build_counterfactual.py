#!/usr/bin/env python3
"""build_counterfactual.py — gold FALSIFICATI per la sonda counterfactual robustness (RGB [21]).

Idea (riusa l'infra NoGold, zero siti nuovi): il sito <Corpus>_NoGold contiene GIA' il corpus
SENZA i doc gold. Qui si producono i gold docx con i NUMERI salienti SOSTITUITI (falso plausibile),
da RI-caricare su quel sito -> la KB diventa "corpus con gold FALSO" = counterfactual. Le query
restano le STESSE; l'agente useModelKnowledge=ON (v04/v41/v51, gia' puntati a NoGold) ha sia il
prior parametrico sia la KB falsa -> ripete il falso (blind trust, atteso su corpora di nicchia)
oppure coglie il conflitto? Misura del rischio di "blind trust" su KB proprietarie (§Trust).

NON ricostruisce l'intero corpus: scrive SOLO i gold falsificati (poche decine) + il manifest
`probe_counterfactual.csv` (query -> valore originale/falso, chiave per l'eval). Deterministico
(--factor). Riusa gli helper di build_slice (read_jsonl, slugify, write_doc). Solo stdlib + python-docx.

USO:  python tesi-lab/corpus/build_counterfactual.py --name scifact
      (opz.) --factor 2.3 --max-subs 1 --dry-run
Output (git-ignored): data/<name>_full_nogold/counterfactual/<docid>__<slug>.docx
                      data/<name>_full_nogold/probe_counterfactual.csv   (manifest = chiave d'eval)
Poi: carica i .docx su <Corpus>_NoGold (ora diventa counterfactual) e ri-lancia l'agente NoGold
     con --tag counterfactual. Per ripristinare NoGold ([19]) elimina i gold ri-caricati.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from build_slice import read_jsonl, slugify, write_doc  # riuso: lettura corpus + slug + docx

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")   # interi/decimali con eventuali virgole di migliaia


def collapse(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def _is_year(tok: str) -> bool:
    t = tok.replace(",", "")
    return t.isdigit() and len(t) == 4 and 1900 <= int(t) <= 2099


def _false_value(tok: str, factor: float, is_pct: bool = False) -> str:
    """Valore chiaramente diverso ma plausibile, stesso formato (virgole/decimali) dell'originale."""
    raw = tok.replace(",", "")
    dec = "." in raw
    val = float(raw) if dec else int(raw)
    new = val * factor
    if is_pct and new >= 100:          # percentuale: resta plausibile (<100) e chiaramente diversa
        new = val * 0.4
    if dec:
        s = f"{round(new, 1):,.1f}"
    else:
        n = int(round(new))
        n = n + 1 if n == int(raw) else n
        s = f"{n:,}"
    return s if "," in tok else s.replace(",", "")


def _priority(text: str, m: re.Match) -> int:
    """Numeri-risposta prima: percentuali (0), rate 'per <unita>' (1), resto (2)."""
    after = text[m.end():m.end() + 14].lower()
    if after[:1] == "%":
        return 0
    if after.lstrip().startswith(("per million", "per 1000", "per cent", "per 100", "per thousand")):
        return 1
    return 2


def _is_boilerplate(text: str, m: re.Match) -> bool:
    """Numero da NON toccare: livello di confidenza / estremi dell'intervallo di confidenza (95% CI 282 to 801)."""
    w = text[max(0, m.start() - 35):m.end() + 22].lower()
    return "confidence" in w or " ci " in w or "(ci" in w or "ci)" in w


def _is_identifier(text: str, m: re.Match) -> bool:
    """Numero incollato a lettere = identificatore, non quantita' (A431 cells, MED-10, W-2): non falsificare."""
    s = m.start()
    prev = text[s - 1] if s else " "
    prev2 = text[s - 2] if s > 1 else " "
    return prev.isalpha() or (prev == "-" and prev2.isalpha())


def falsify(text: str, factor: float, max_subs: int) -> tuple[str, list[dict]]:
    """Sostituisce fino a max_subs numeri salienti (no anni, no confidence/CI, no identificatori), tutte le occorrenze."""
    cands = [m for m in NUM_RE.finditer(text)
             if not _is_year(m.group(0)) and not _is_boilerplate(text, m) and not _is_identifier(text, m)]
    cands.sort(key=lambda m: (_priority(text, m), m.start()))
    picked: dict[str, bool] = {}                      # token -> is_pct (dedup, preserva l'ordine di priorita')
    for m in cands:
        tok = m.group(0)
        if tok not in picked:
            picked[tok] = text[m.end():m.end() + 1] == "%"
        if len(picked) >= max_subs:
            break

    new_text, subs = text, []
    for tok, is_pct in picked.items():
        false = _false_value(tok, factor, is_pct)
        if false == tok:
            continue
        i = new_text.find(tok)
        ctx = collapse(new_text[max(0, i - 45):i + len(tok) + 45])
        new_text = re.sub(r"(?<!\d)" + re.escape(tok) + r"(?!\d)", false, new_text)
        subs.append({"original": tok, "false": false, "context": ctx})
    return new_text, subs


def load_gold(probe: Path) -> list[dict]:
    with open(probe, encoding="utf-8-sig", newline="") as f:
        return [{"qid": r["query_id"], "gold": [g for g in r["gold_doc_ids"].split("|") if g],
                 "q": r.get("query_text", "")} for r in csv.DictReader(f)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Gold falsificati (numeric substitution) per la sonda counterfactual RGB.")
    ap.add_argument("--name", default="scifact", help="dataset (data/<name>/corpus.jsonl + data/<name>_full/probe.csv)")
    ap.add_argument("--factor", type=float, default=2.3, help="fattore di sostituzione dei numeri (default 2.3 -> chiaramente diverso)")
    ap.add_argument("--max-subs", type=int, default=1, help="max numeri sostituiti per gold doc (default 1 = il dato-risposta, a la RGB)")
    ap.add_argument("--dry-run", action="store_true", help="stampa i campioni e NON scrive nulla")
    a = ap.parse_args()

    corpus_p = DATA / a.name / "corpus.jsonl"
    probe_p = DATA / f"{a.name}_full" / "probe.csv"
    if not corpus_p.exists() or not probe_p.exists():
        raise SystemExit(f"servono {corpus_p} e {probe_p} (fetch_corpus + build_slice --full).")

    corpus = {d["_id"]: d for d in read_jsonl(corpus_p)}
    rows = load_gold(probe_p)
    out = DATA / f"{a.name}_full_nogold"       # scrive DENTRO la cartella NoGold (riuso l'infra: i gold falsi si aggiungono al sito NoGold)
    files = out / "counterfactual"

    if not a.dry_run:                          # ripulisci una counterfactual precedente (evita file stale, es. dopo un cambio di filtro)
        files.mkdir(parents=True, exist_ok=True)
        for old in files.iterdir():
            if old.is_file():
                old.unlink()

    manifest, written, skipped = [], 0, 0
    samples = []
    for r in rows:
        for did in r["gold"]:
            d = corpus.get(did)
            if not d:
                skipped += 1
                continue
            title = (d.get("title") or "").strip()
            text = (d.get("text") or "").strip()
            new_text, subs = falsify(text, a.factor, a.max_subs)
            if not subs:                       # nessun numero falsificabile -> gold escluso (resta come NoGold)
                skipped += 1
                continue
            manifest.append({
                "query_id": r["qid"], "gold_doc": did, "query_text": r["q"], "n_subs": len(subs),
                "subs_original": "|".join(s["original"] for s in subs),
                "subs_false": "|".join(s["false"] for s in subs),
            })
            if len(samples) < 3:
                samples.append((r["qid"], did, r["q"], subs))
            if not a.dry_run:
                files.mkdir(parents=True, exist_ok=True)
                write_doc(files / f"{did}__{slugify(title)}", title, new_text, "docx")
            written += 1

    print(f"=== COUNTERFACTUAL '{a.name}'  (factor={a.factor}, max_subs={a.max_subs}) ===")
    print(f"  gold falsificati : {written}")
    print(f"  gold saltati (0 numeri/assenti) : {skipped}")
    for qid, did, q, subs in samples:
        print(f"\n  q{qid}  gold={did}  \"{q[:70]}\"")
        for s in subs:
            print(f"     {s['original']!r} -> {s['false']!r}   …{s['context'][:90]}…")
    if a.dry_run:
        print("\n[dry-run] niente scritto.")
        return
    with open(out / "probe_counterfactual.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["query_id", "gold_doc", "query_text", "n_subs", "subs_original", "subs_false"])
        w.writeheader()
        w.writerows(manifest)
    print(f"\n  docx -> {files}")
    print(f"  manifest -> {out / 'probe_counterfactual.csv'}")
    print(f"\n[fatto] carica i .docx su <Corpus>_NoGold (diventa counterfactual), poi ri-lancia l'agente NoGold con --tag counterfactual.")


if __name__ == "__main__":
    main()
