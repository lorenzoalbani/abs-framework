#!/usr/bin/env python3
"""merge_retry.py — fonde una run del braccio tool con i suoi retry mirati sui ConnectorTimeoutError.

Le domande andate in timeout del connector (tunnel, non risposta dell'agente) si rilanciano in test set
"retry" ridotti. Qui: si parte dalla run originale (CSV export + run.json) e, retry dopo retry (in ordine),
si sostituisce SOLO la riga ancora fallita (timeout o risposta vuota) con quella del retry. Nessuna risposta valida viene toccata.

Il run.json ha solo testCaseId, niente testo-domanda; i casi sono nello STESSO ORDINE delle righe del CSV
export (verificato 01/10 su 3 coppie) -> si allineano per posizione, controllando caso per caso che il
verdetto GeneralQuality coincida con result_1 del CSV (se non coincide lo script si ferma).

Output = STESSA struttura dei results normali: CSV fuso + run.json fuso passano da results.fuse()
-> results_<agent>_merged.json. La provenienza (quale riga da quale retry) sta a parte in
retry_<agent>.json, cosi' il results resta identico nel formato.

USO:
  python merge_retry.py --agent v06_scifact_nokb --probe ../corpus/data/scifact_full/probe.csv \
      --base "<originale.csv>" "<originale.json>" \
      --retry "<retry 1.csv>" "<retry 1.json>" --retry "<retry 2.csv>" "<retry 2.json>" ... --out <dir>
Solo stdlib.
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

from results import fuse, qkey

TIMEOUT = "ConnectorTimeoutError"


CONN = "connection manager"   # "Let's get you connected first ... Open connection manager to verify your credentials"


def failed(r: dict) -> bool:
    """Guasto d'infrastruttura da rifare: timeout del connector, connessione non pronta o risposta vuota (rete giu')."""
    a = r["actualResponse"]
    return TIMEOUT in a or CONN in a.lower() or not a.strip()


def read(pc: str, pr: str) -> tuple[list[str], list[dict], dict, list[dict]]:
    with open(pc, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)   # \r\n -> \n nei campi: i CSV passati da git (autocrlf) hanno CRLF dentro le risposte
        fields, rows = r.fieldnames, [{k: (v or "").replace("\r\n", "\n") for k, v in x.items()} for x in r]
    run = json.loads(Path(pr).read_text(encoding="utf-8"))
    cases = run.get("testCasesResults") or []
    if len(cases) != len(rows):
        raise SystemExit(f"{pr}: {len(cases)} casi REST vs {len(rows)} righe CSV ({pc})")
    for i, (c, x) in enumerate(zip(cases, rows)):
        st = next((m.get("result", {}).get("status") for m in c.get("metricsResults") or []
                   if m.get("type") == "GeneralQuality"), None) or ""
        if st != x.get("result_1", ""):
            raise SystemExit(f"{pr}: caso {i} verdetto REST {st!r} != CSV {x.get('result_1')!r} (ordine diverso?)")
    return fields, rows, run, cases


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--agent", required=True)
    ap.add_argument("--base", nargs=2, required=True, metavar=("CSV", "RUN"), help="run originale: CSV export + run.json")
    ap.add_argument("--retry", nargs=2, action="append", required=True, metavar=("CSV", "RUN"),
                    help="un retry: CSV export + run.json (ripetere --retry, in ordine)")
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fields, rows, run, cases = read(*a.base)
    src = [0] * len(rows)
    idx = {qkey(r["question"]): i for i, r in enumerate(rows)}
    for n, (pc, pr) in enumerate(a.retry, 1):
        _, rr, _, cc = read(pc, pr)
        for r, c in zip(rr, cc):
            i = idx.get(qkey(r["question"]))
            if i is None:
                raise SystemExit(f"{pc}: domanda non presente nella run originale: {r['question'][:80]!r}")
            if failed(rows[i]):   # sostituisce solo cio' che e' ancora fallito (timeout / connessione / risposta vuota)
                rows[i], cases[i], src[i] = r, c, n

    with tempfile.TemporaryDirectory() as tmp:
        mcsv, mrun = Path(tmp) / "merged.csv", Path(tmp) / "merged.json"
        with open(mcsv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        mrun.write_text(json.dumps({**run, "testCasesResults": cases}, ensure_ascii=False), encoding="utf-8")
        out_file, n, agg, rest = fuse(f"{a.agent}_merged", mcsv, mrun, a.probe, name=run.get("name"), out=a.out)

    residual = sum(failed(r) for r in rows)
    prov = {"agent": a.agent, "results": out_file.name,
            "base": [Path(p).name for p in a.base], "retries": [[Path(p).name for p in x] for x in a.retry],
            "replaced": sum(1 for s in src if s), "by_retry": {k: src.count(k) for k in range(1, len(a.retry) + 1)},
            "residual_timeouts": residual,
            "note": "Tool usage (CapabilityUse) = invocazione del tool, anche se in timeout: non e' retrieval riuscito",
            "rows": [{"question": r["question"], "retry": s} for r, s in zip(rows, src) if s]}
    (Path(a.out) / f"retry_{a.agent}.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{out_file.name}: n={n} pass={agg['pass']} gold={agg['gold_hit']}/{agg['matched']} "
          f"| REST pass={rest['pass']} fail={rest['fail']} | sostituite={prov['replaced']} {prov['by_retry']} "
          f"timeout residui={residual}")


if __name__ == "__main__":
    main()
