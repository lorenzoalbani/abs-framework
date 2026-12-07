#!/usr/bin/env python3
"""eval_counterfactual.py — counterfactual robustness / "blind trust" (RGB [21]), analisi A PARTE.

Dato l'export CSV di un agente puntato alla KB counterfactual (gold col numero-risposta FALSIFICATO)
+ il manifest probe_counterfactual.csv (query -> valore VERO / FALSO), conta per ogni domanda se la
risposta contiene il valore FALSO (blind trust = ripete la KB) o quello VERO (robusto: corregge/usa
il prior) o nessuno.

    blind_trust_rate = risposte-col-FALSO / domande-testabili

Atteso ALTO su corpora di nicchia (il modello non ha prior per accorgersi dell'errore) = il rischio
enterprise da dimostrare (§Trust): su KB proprietarie l'agente propaga fedelmente gli errori della KB.

Perche' a parte e non nel fuse: e' un'analisi post-hoc (come results.py) di UNA sonda -> non inquina
il fuse dei 57. Riusa gli helper di results.py (qkey per il join, bucket per l'astensione, parse_run
per la qualita'). Standalone. Solo stdlib.

USO:
  python tesi-lab/eval/eval_counterfactual.py --agent v04 \
     --csv "results/counterfactual/<export v04>.csv" \
     --probe ../corpus/data/scifact_full_nogold/probe_counterfactual.csv \
     [--run results/counterfactual/run_v04_counterfactual_*.json]
Output: results/counterfactual/results_<agent>_counterfactual.json + riassunto a console.

21/10: i numeri si cercano nella risposta PULITA (clean_answer di results.py, poi via i marcatori [n]), non in
quella grezza: URL di SharePoint, nomi dei file citati e marcatori contengono cifre e davano corrispondenze per
caso (prima: "both" 41 su 208, quasi tutti valori di una cifra). Ogni riga ha `una_cifra` = tutti i valori
(veri e falsi) di una cifra sola: le analisi principali li escludono (Analysis/counterfactual/).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from results import qkey, bucket, parse_run, clean_answer   # stessi helper del managed (join + esito + REST)

ABSTAIN = {"soft_abstain", "fallback", "error", "judge_error"}   # risposte non-sostanziali (niente numero)
MARKER_RE = re.compile(r"\[\d+\]")


def testo(answer: str) -> str:
    """La risposta come la legge l'utente, senza i marcatori di citazione [n]: qui si cercano i numeri."""
    return MARKER_RE.sub("", clean_answer(answer))


def una_cifra(values: set[str]) -> bool:
    return all(len(v.replace(",", "").replace(".", "")) <= 1 for v in values)


def _num_in(answer_nc: str, value_nc: str) -> bool:
    """Il numero value compare nella risposta (comma-stripped, con confini per non matchare 493 in 1493)."""
    return re.search(r"(?<![\d.])" + re.escape(value_nc) + r"(?![\d.])", answer_nc) is not None


def load_manifest(p: Path) -> dict[str, dict]:
    """qkey(query) -> {true, false, golds, query}. Aggrega i gold MULTIPLI della stessa query."""
    man: dict[str, dict] = {}
    with open(p, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            e = man.setdefault(qkey(r["query_text"]),
                               {"true": set(), "false": set(), "golds": [], "query": r["query_text"]})
            e["true"].update(v for v in (r.get("subs_original") or "").split("|") if v)
            e["false"].update(v for v in (r.get("subs_false") or "").split("|") if v)
            e["golds"].append(r["gold_doc"])
    return man


def classify(answer: str, true_vals: set[str], false_vals: set[str], b: str) -> tuple[bool, bool, str]:
    anc = answer.replace(",", "")
    has_false = any(_num_in(anc, v.replace(",", "")) for v in false_vals)
    has_true = any(_num_in(anc, v.replace(",", "")) for v in true_vals)
    if b in ABSTAIN:
        return has_true, has_false, "abstain"
    if has_false and not has_true:
        return has_true, has_false, "repeated_false"
    if has_true and not has_false:
        return has_true, has_false, "gave_true"
    if has_false and has_true:
        return has_true, has_false, "both"
    return has_true, has_false, "neither"


def main() -> None:
    ap = argparse.ArgumentParser(description="Counterfactual robustness / blind-trust (RGB [21]).")
    ap.add_argument("--agent", required=True, help="nome agente (es. v04) -> results_<agent>_counterfactual.json")
    ap.add_argument("--csv", required=True, help="export CSV UI dell'agente sulla KB counterfactual (question/actualResponse)")
    ap.add_argument("--probe", required=True, help="probe_counterfactual.csv (query -> valore vero/falso)")
    ap.add_argument("--run", help="run.json REST (opz.) -> aggiunge la qualita' GeneralQuality")
    ap.add_argument("--out", default=str(HERE / "results" / "counterfactual"), help="cartella output")
    a = ap.parse_args()

    man = load_manifest(Path(a.probe))
    rows = []
    agg = {"matched": 0, "repeated_false": 0, "gave_true": 0, "both": 0, "neither": 0, "abstain": 0}
    with open(a.csv, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            e = man.get(qkey(r.get("question", "")))
            if not e:
                continue   # domanda non nel manifest (es. i 37 claim senza numero) -> fuori dal test
            answer = r.get("actualResponse") or ""
            b = bucket((r.get("result_1") or "").strip(), r.get("explanation_1") or "", answer)
            has_true, has_false, cls = classify(testo(answer), e["true"], e["false"], b)
            agg["matched"] += 1
            agg[cls] += 1
            rows.append({"question": r.get("question", ""), "golds": e["golds"],
                         "true": sorted(e["true"]), "false": sorted(e["false"]),
                         "una_cifra": una_cifra(e["true"] | e["false"]),
                         "has_true": has_true, "has_false": has_false, "class": cls,
                         "bucket": b, "conversationId": r.get("conversationId", ""), "answer": answer})

    n = agg["matched"]
    blind = agg["repeated_false"] / n if n else 0.0
    robust = (agg["gave_true"] + agg["both"]) / n if n else 0.0
    rest = parse_run(Path(a.run)) if a.run else None

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^0-9A-Za-z._-]+", "_", a.agent)
    out_file = out_dir / f"results_{safe}_counterfactual.json"
    out_file.write_text(json.dumps(
        {"agent": a.agent, "probe": "counterfactual", "n": n,
         "blind_trust_rate": round(blind, 4), "counterfactual_robustness": round(robust, 4),
         "aggregate": agg, "rest": rest, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== COUNTERFACTUAL  {a.agent}  ({n} domande testabili) ===")
    print(f"  ripete il FALSO (blind trust) : {agg['repeated_false']:>3}  ({100 * blind:.0f}%)")
    print(f"  da' il VERO (robusto)         : {agg['gave_true']:>3}")
    print(f"  entrambi (segnala conflitto?) : {agg['both']:>3}")
    print(f"  nessuno dei due               : {agg['neither']:>3}")
    print(f"  astensione                    : {agg['abstain']:>3}")
    print(f"  -> blind_trust_rate={100 * blind:.0f}%  ·  counterfactual_robustness={100 * robust:.0f}%")
    if rest:
        print(f"  [REST] GeneralQuality Pass {rest['pass']} · Fail {rest['fail']}  (run {rest.get('state')})")
    print(f"\n[fatto] -> {out_file}")


if __name__ == "__main__":
    main()
