#!/usr/bin/env python3
"""d2_nugget.py — punteggi dei nugget su FiQA per risposta: A_strict (Y primaria) e V_strict (secondaria), §4.2, dec. 2.

Nessuna chiamata: si ricalcola dagli output gia' salvati. A_strict viene dall'assegnazione (judge.py nugget_assegna);
V_strict = la stessa quota sui soli nugget vital, con l'importanza congelata nella chiave (judge.py nugget_crea, stesso
ordine della lista assegnata). Solo le righe OK; INVALID ed ERRORE restano senza punteggio e si contano. Le risposte
senza nugget vital hanno v_strict null (mai un default) e si contano.

  python tesi-lab/judge/d2_nugget.py tesi-lab/judge/d2/giudizi/giudizi_nugget_crea.jsonl tesi-lab/judge/d2/giudizi/giudizi_nugget_assegna.jsonl --out tesi-lab/judge/d2/giudizi/punteggi_nugget.jsonl
  (sensibilita') ... tesi-lab/judge/d2/giudizi/mistral/giudizi_nugget_assegna_h1.jsonl --out tesi-lab/judge/d2/giudizi/mistral/punteggi_nugget_h1.jsonl

Solo stdlib.
"""
import argparse
import json
from collections import Counter

from judge import v_strict


def main() -> None:
    ap = argparse.ArgumentParser(description="A_strict e V_strict per risposta, dagli output salvati (§4.2).")
    ap.add_argument("crea", help="uscita di judge.py nugget_crea (la chiave: nugget e importanza)")
    ap.add_argument("assegna", help="uscita di judge.py nugget_assegna (id agente_lotto_qid, assegnazione)")
    ap.add_argument("--out", required=True, help="JSONL d'uscita (riscritto: il calcolo e' deterministico)")
    a = ap.parse_args()

    chiave = {x["id"]: x for x in map(json.loads, open(a.crea, encoding="utf-8"))
              if x["http"] == 200 and x["etichetta"] == "OK"}
    giu = {}
    for x in map(json.loads, open(a.assegna, encoding="utf-8")):
        if x["http"] == 200 or x["id"] not in giu:  # vale la riga riuscita
            giu[x["id"]] = x
    conta, vital = Counter(), Counter()
    with open(a.out, "w", encoding="utf-8") as f:
        for x in giu.values():
            k = chiave.get("fiqa_q" + x["id"].rsplit("_q", 1)[1])
            if x["etichetta"] != "OK" or k is None:
                conta[x["etichetta"] if x["etichetta"] != "OK" else "senza chiave"] += 1
                continue
            v = v_strict(x["assegnazione"], k["importanza"])
            conta["senza vital (v_strict null)" if v is None else "con punteggio"] += 1
            vital[k["importanza"].count("vital")] += 1
            f.write(json.dumps({"id": x["id"], "a_strict": x["a_strict"], "v_strict": v,
                                "nugget": len(k["importanza"]), "vital": k["importanza"].count("vital"),
                                "prompt": x["prompt"], "chiave": k["prompt"]}) + "\n")
    print(f"{len(chiave)} domande con chiave | {len(giu)} giudizi | {dict(conta)}")
    print("vital per risposta (n: risposte):", dict(sorted(vital.items())))


if __name__ == "__main__":
    main()
