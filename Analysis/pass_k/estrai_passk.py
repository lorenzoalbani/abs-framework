#!/usr/bin/env python3
"""estrai_passk.py — input del giudice esterno (posizione) sulle risposte di pass^k (pass-k-project §4.4).

Legge in sola lettura gli export CSV di Agent Evaluation (results/100/*_pass_k) con risposte_passk() di
d3_sample.py (stessa numerazione delle prove del campione del rumore) e scrive due JSONL, uno per backend:
  posizione_pass_k_native.jsonl  (v01 v02 v03)
  posizione_pass_k_azure.jsonl   (v08 v16 v24)
Una riga per risposta: id, agente, prova, query_id, domanda, risposta (pulita con clean_answer, come in D3).

  python Analysis/pass_k/estrai_passk.py
  python tesi-lab/judge/judge.py posizione Analysis/pass_k/posizione_pass_k_native.jsonl --out Analysis/pass_k/giudizi_posizione_pass_k.jsonl
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tesi-lab" / "judge"))
import d3_sample as S  # noqa: E402

var = S.varianti()
pr = S.probe("scifact")
righe = []
for r in S.risposte_passk(var):
    qid = pr[r["q"]][0]
    righe.append({"id": f"{r['agente']}_p{r['prova']}_q{qid}", "agente": r["agente"], "prova": r["prova"],
                  "query_id": qid, "domanda": r["domanda"], "risposta": S.clean_answer(r["grezza"])})
assert len({x["id"] for x in righe}) == len(righe), "id duplicati"
for nome, agenti in (("native", ("v01", "v02", "v03")), ("azure", ("v08", "v16", "v24"))):
    sel = [x for x in righe if x["agente"] in agenti]
    with open(HERE / f"posizione_pass_k_{nome}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in sel)
    print(nome, len(sel), dict(Counter((x["agente"], x["prova"]) for x in sel)))
