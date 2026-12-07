#!/usr/bin/env python3
"""d2_input.py — input del giudice esterno per D2 sull'esperimento principale (giudice-project §6.1, §8).

Legge in sola lettura le risposte dei 57 agenti (lotti 100/200/300) con risposte() di d3_sample.py, la stessa
popolazione di D3, e scrive un JSONL per blocco in d2/. Una riga per risposta: id (agente_lotto_qid), agente,
lotto, query_id, domanda, risposta (pulita con clean_answer, come in D3). Le risposte vuote restano fuori.

Blocchi:
  - per risposta: posizione_azure (i 27 agenti azure, SciFact), posizione_managed_scifact (i 10 managed SciFact, v06 in
    KB+tool, 08/10), astensione (i 20 managed FiQA e NFCorpus), faithfulness (i 30 managed, solo risposte con citazioni,
    con il testo dei documenti citati; 10/10), posizione_h1 (i SciFact di H1, per il giudice di sensibilita'; 12/10);
  - per coppia (domanda, documento citato), dedotta tra gli agenti: rilevanza (UMBRELA, FiQA e NFCorpus), rilevanza_h1
    (le coppie citate dagli agenti NFCorpus di H1; stessi id di rilevanza);
  - nugget (12/10): nugget_crea (le 300 domande FiQA con il testo delle risposte gold), nugget_assegna (le risposte dei
    managed FiQA con i nugget congelati di d2/giudizi/giudizi_nugget_crea.jsonl), nugget_assegna_h1 (solo gli agenti
    FiQA di H1);
  - answer_relevance (14/10): le risposte dei 57 agenti, astensioni escluse a monte (dec. 6) con le etichette di D2:
    NO_POSITION su SciFact, ABSTAINS su FiQA e NFCorpus; le risposte senza etichetta valida (filtro) escluse e contate;
  - solo tool (22/10, Analysis/tool/tool-project.md §4): v06/v43/v53 senza KB, dai results _nokb (i _merged dove ci sono
    i retry) al posto della popolazione di D3; solo Y primarie e astensione: solo_tool_posizione (SciFact),
    solo_tool_astensione (FiQA e NFCorpus), solo_tool_nugget_assegna (FiQA, stessa chiave congelata), solo_tool_rilevanza
    (UMBRELA, solo le coppie non ancora in giudizi_rilevanza.jsonl). Giudizi in d2/giudizi/solo_tool/.

  python tesi-lab/judge/d2_input.py posizione_azure
  python tesi-lab/judge/judge.py posizione tesi-lab/judge/d2/posizione_azure.jsonl --out tesi-lab/judge/d2/giudizi/giudizi_azure.jsonl

Solo stdlib.
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d3_sample as S  # noqa: E402

# H1 (giudice-project §5.3): managed v01-03, v38-40, v48-50; azure v08-31; dal 19/10 anche le ancore
# (v32-37, v45-47, v55-57), che entrano in H1 per stimare la variabilita' tra agenti (piano_statistico §8, B e C)
H1 = {"v01", "v02", "v03", "v38", "v39", "v40", "v48", "v49", "v50", *(f"v{i:02d}" for i in range(8, 32)),
      *(f"v{i:02d}" for i in (*range(32, 38), 45, 46, 47, 55, 56, 57))}

BLOCCHI = {  # blocco -> filtro sulla riga di variants.csv dell'agente (con il campo 'agente')
    "posizione_azure": lambda v: v["retrieval_config"] == "azure_index" and v["corpus"] == "scifact",
    "posizione_managed_scifact": lambda v: v["retrieval_config"] == "managed_url" and v["corpus"] == "scifact",
    "astensione": lambda v: v["corpus"] in ("fiqa", "nfcorpus"),  # tutti managed, sonde NoGold v41/v51 comprese
    # faithfulness: tutti i managed, solo risposte con citazioni (le altre escluse, dec. 5); contesto = documenti citati
    "faithfulness": lambda v: v["retrieval_config"] == "managed_url",
    "posizione_h1": lambda v: v["corpus"] == "scifact" and v["agente"] in H1,
    "nugget_assegna": lambda v: v["corpus"] == "fiqa",  # tutti managed
    "nugget_assegna_h1": lambda v: v["corpus"] == "fiqa" and v["agente"] in H1,
    "answer_relevance": lambda v: True,  # tutti; astensioni escluse dopo (RISPONDE)
    # solo tool: la popolazione e' gia' solo v06/v43/v53 senza KB (file_solo_tool), qui si sceglie il corpus
    "solo_tool_posizione": lambda v: v["corpus"] == "scifact",
    "solo_tool_astensione": lambda v: v["corpus"] in ("fiqa", "nfcorpus"),
    "solo_tool_nugget_assegna": lambda v: v["corpus"] == "fiqa",
}
# rilevanza (UMBRELA): una riga per coppia (corpus, domanda, documento citato) dedotta tra gli agenti, come in D3:
# il giudice vede solo domanda e documento (giudice-project §4.5, §6.2). Da qui si risale alle risposte con i 'citati'.
COPPIE = {"rilevanza": (("fiqa", "nfcorpus"), None), "rilevanza_h1": (("nfcorpus",), H1),
          "solo_tool_rilevanza": (("fiqa", "nfcorpus"), None)}
NUGGET = HERE / "d2" / "giudizi" / "giudizi_nugget_crea.jsonl"  # la chiave congelata di FiQA (§4.2)
RILEVANZA = HERE / "d2" / "giudizi" / "giudizi_rilevanza.jsonl"  # coppie gia' giudicate: il solo tool giudica le altre


def file_solo_tool(lotto: str) -> list[Path]:
    """Come d3_sample.file_principali, ma i results del solo tool (_nokb), i _merged dove ci sono i retry."""
    fs = sorted((S.RES / lotto / "tool").glob("results_v*_nokb*.json"))
    return [p for p in fs if "_merged" in p.name or p.with_name(p.stem + "_merged.json") not in fs]
# answer relevance: le etichette di astensione gia' in D2 (posizione su SciFact, classificatore su FiQA e NFCorpus)
ASTENSIONI = [HERE / "d2" / "giudizi" / f for f in
              ("giudizi_azure.jsonl", "giudizi_managed_scifact.jsonl", "giudizi_astensione.jsonl")]
RISPONDE = {"SUPPORTS", "REFUTES", "ANSWERS"}

if __name__ == "__main__":
    blocco = sys.argv[1] if len(sys.argv) > 1 else ""
    if blocco not in BLOCCHI and blocco not in COPPIE and blocco != "nugget_crea":
        raise SystemExit(f"blocco sconosciuto: scegli tra {', '.join([*BLOCCHI, *COPPIE, 'nugget_crea'])}")
    if blocco.startswith("solo_tool"):  # risposte() legge i file del solo tool invece di quelli di D3
        S.file_principali = file_solo_tool
    chiave = {}
    if "nugget_assegna" in blocco:
        if not NUGGET.exists():
            raise SystemExit(f"manca {NUGGET.name}: prima la creazione (judge.py nugget_crea)")
        chiave = {x["id"]: x["nugget"] for x in map(json.loads, NUGGET.open(encoding="utf-8"))
                  if x["http"] == 200 and x["etichetta"] == "OK"}
    var = S.varianti()
    righe = []
    for r in S.risposte(var)[0]:
        if blocco in COPPIE:
            corpora, agenti = COPPIE[blocco]
            if r["corpus"] in corpora and (agenti is None or r["agente"] in agenti):
                qid = S.probe(r["corpus"])[r["q"]][0]
                righe += [{"id": f"{r['corpus']}_q{qid}_{d}", "corpus": r["corpus"], "query_id": qid, "doc_id": d,
                           "domanda": r["domanda"]} for d in r["citati"]]
        elif blocco == "nugget_crea":
            if r["corpus"] == "fiqa":
                qid, gold = S.probe("fiqa")[r["q"]]
                righe.append({"id": f"fiqa_q{qid}", "query_id": qid, "domanda": r["domanda"],
                              "documenti_gold": [S.documenti("fiqa")[g] for g in sorted(gold)]})
        elif BLOCCHI[blocco]({**var[r["agente"]], "agente": r["agente"]}) and (blocco != "faithfulness" or r["citati"]):
            qid = S.probe(var[r["agente"]]["corpus"])[r["q"]][0]
            righe.append({"id": f"{r['agente']}_{r['lotto']}_q{qid}", "agente": r["agente"], "lotto": r["lotto"],
                          "query_id": qid, "domanda": r["domanda"], "risposta": S.clean_answer(r["grezza"])})
            if blocco == "faithfulness":  # stesso formato dei fogli D3 (d3_sample.py)
                righe[-1]["documenti"] = "\n\n".join(f"[{d}] {S.documenti(r['corpus'])[d]}" for d in r["citati"])
            if "nugget_assegna" in blocco:
                righe[-1]["nugget"] = chiave.get(f"fiqa_q{qid}")
    if blocco in COPPIE or blocco == "nugget_crea":
        righe = list({x["id"]: x for x in righe}.values())
    if blocco == "solo_tool_rilevanza":
        gia = {x["id"] for x in map(json.loads, RILEVANZA.open(encoding="utf-8")) if x["http"] == 200}
        print(f"coppie del solo tool: {len(righe)}, gia' giudicate: {sum(x['id'] in gia for x in righe)}")
        righe = [x for x in righe if x["id"] not in gia]
    if blocco in COPPIE:
        for x in righe:
            x["documento"] = S.documenti(x["corpus"])[x["doc_id"]]  # testo intero, senza tagli (§4.5)
    senza = [x["id"] for x in righe if "nugget_assegna" in blocco and not x["nugget"]]
    if senza:  # una domanda senza chiave valida (creazione INVALID o bloccata): resta fuori, si conta
        print(f"risposte senza nugget (creazione non valida): {len(senza)}, escluse")
        righe = [x for x in righe if x["id"] not in set(senza)]
    if blocco == "answer_relevance":  # astensioni escluse a monte (dec. 6, regola del 05/10)
        lab = {}
        for p in ASTENSIONI:
            for x in map(json.loads, p.open(encoding="utf-8")):
                if x["http"] == 200 or x["id"] not in lab:  # vale la riga riuscita
                    lab[x["id"]] = x["etichetta"]
        print("escluse:", dict(Counter(lab.get(x["id"], "senza giudizio") for x in righe if lab.get(x["id"]) not in RISPONDE)))
        righe = [x for x in righe if lab.get(x["id"]) in RISPONDE]
    assert len({x["id"] for x in righe}) == len(righe), "id duplicati"
    out = HERE / "d2" / f"{blocco}.jsonl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in righe)
    if blocco in COPPIE:
        print(out.name, len(righe), "coppie (domanda, documento) |", dict(Counter(x["corpus"] for x in righe)))
    elif blocco == "nugget_crea":
        print(out.name, len(righe), "domande | risposte gold per domanda: max", max(len(x["documenti_gold"]) for x in righe))
    else:
        print(out.name, len(righe), "risposte |", len({x["agente"] for x in righe}), "agenti |",
              dict(Counter(x["lotto"] for x in righe)))
