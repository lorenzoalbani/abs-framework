#!/usr/bin/env python3
"""d3_sample.py — campioni di D3 (validazione del giudice esterno), estratti UNA volta con seme fisso.

Disegno: giudice-project.md §6.2 (riparto, decisione 9) e §6.3 (soglie O1/O2).
Si lancia prima di vedere qualsiasi giudizio; l'uscita non si rigenera senza --force.

Popolazione = le risposte che il giudice esterno valutera' in D2: esperimento principale, lotti 100/200/300,
57 agenti, con v06/v43/v53 nella configurazione KB+tool (quella di H13; i _merged dove ci sono i retry).
Fuori: solo-tool, pass^k (salvo il campione di rumore), counterfactual. Escluse le risposte vuote.

Compiti (§6.2):
  posizione     90  (claim, risposta) SciFact, etichetta x modello, 10 per cella
  rilevanza     80  (domanda, documento citato) FiQA e NFCorpus x in/fuori qrels, 20 per cella
  astensione    40  (domanda, risposta) v41, v51 (NoGold) e v38, v48 (baseline), 10 per agente
  faithfulness  40  (risposta, documenti citati) risposte managed con citazioni, per modello
  nugget         8  domande FiQA, risposte di v38/v39/v40 (un agente per modello)
  rumore       100  risposte di posizione dal set di pass^k + 100 coppie UMBRELA (solo giudice, k = 3)
Regole: in ogni strato 1/3 calibrazione (pilota) e 2/3 validazione, a caso; un claim o una domanda compare
una volta sola per compito; la riannotazione (15% di posizione e rilevanza) si estrae dagli item di validazione.

Uscita in judge/d3/:
  <compito>_cal.csv, <compito>_val.csv, <compito>_riannotazione.csv  fogli CIECHI: id, input, etichetta vuota
  chiave.csv          agente, modello, strato e split di ogni id: NON aprirla prima di aver annotato
  nugget_domande.csv  le 8 domande (i nugget si creano col giudice, poi si rivedono)
  rumore_*.jsonl      input del rigiudizio
  manifest.json       seme, popolazioni per strato, quote

  python tesi-lab/judge/d3_sample.py --dry-run   # popolazioni e controlli, non scrive nulla
  python tesi-lab/judge/d3_sample.py

Solo stdlib.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from datetime import date
from functools import cache
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "eval"))
from results import qkey, clean_answer  # helper della pipeline sperimentale

RES = LAB / "eval" / "results"
DATA = LAB / "corpus" / "data"
OUT = Path(__file__).with_name("d3")
SEED = 20261006
LOTTI = ("100", "200", "300")
PROBE = {"scifact": "scifact_full", "fiqa": "fiqa_slice", "nfcorpus": "nfcorpus_full"}
MODELLI = ("GPT41", "GPT5Chat", "Sonnet46")
ETICHETTE = ("SUPPORT", "CONTRADICT", "NOINFO")
PASSK = {"v01": "v01_pass_k", "v02": "v02_pass_k", "v03": "v03_pass_k",
         "v08": "azure/v08_pass_k", "v16": "azure/v16_pass_k", "v24": "azure/v24_pass_k"}
RUMORE_SOLO_EVIDENZA = True  # rumore sui claim con evidenza: quelli della Y primaria e del terzo criterio di pass^k
EXCEL_MAX = 32767  # caratteri per cella

FOGLI = {  # compito -> (prefisso id, colonne del foglio cieco)
    "posizione": ("P", ["id", "claim", "risposta", "etichetta (SUPPORTS|REFUTES|NO_POSITION)", "nota"]),
    "rilevanza": ("R", ["id", "domanda", "documento", "punteggio (0|1|2|3)", "nota"]),
    "astensione": ("A", ["id", "domanda", "risposta", "etichetta (ANSWERS|ABSTAINS)", "nota"]),
    "faithfulness": ("F", ["id", "domanda", "risposta", "documenti", "giudizio", "nota"]),
}
CHIAVE = ["id", "compito", "split", "strato", "id_riannotazione", "agente", "modello", "corpus", "lotto",
          "prova", "query_id", "conversationId", "etichetta_scifact", "doc_id", "in_qrels", "livello_qrels",
          "n_agenti_citanti"]


# ---------- dati ----------

def varianti() -> dict[str, dict]:
    with open(LAB / "matrix" / "variants.csv", encoding="utf-8") as f:
        return {r["variant_id"]: r for r in csv.DictReader(f)}


def file_principali(lotto: str) -> list[Path]:
    d = RES / lotto
    kb = sorted((d / "tool").glob("results_v*_kbtool*.json"))
    kb = [p for p in kb if "_merged" in p.name or p.with_name(p.stem + "_merged.json") not in kb]
    return sorted(d.glob("results_v*.json")) + sorted((d / "azure").glob("results_v*_azure.json")) + kb


def risposte(var: dict) -> tuple[list[dict], int]:
    out, vuote = [], 0
    for lotto in LOTTI:
        for p in file_principali(lotto):
            ag = re.match(r"results_(v\d\d)", p.name).group(1)
            for r in json.loads(p.read_text(encoding="utf-8"))["rows"]:
                if not (r.get("answer") or "").strip():
                    vuote += 1
                    continue
                out.append({"agente": ag, "modello": var[ag]["primary_model"], "corpus": var[ag]["corpus"],
                            "lotto": lotto, "q": qkey(r["question"]), "domanda": r["question"],
                            "grezza": r["answer"], "citati": r.get("cited") or [],
                            "conversationId": r.get("conversationId", "")})
    return out, vuote


def leggi_export(path: Path) -> list[dict]:
    # export UI di Agent Evaluation: salta l'eventuale preambolo '#' (come pass_k.ipynb)
    lines = path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    s = 0
    while s < len(lines) and lines[s].lstrip().lstrip('"').startswith("#"):
        s += 1
    return list(csv.DictReader(lines[s:]))


def risposte_passk(var: dict) -> list[dict]:
    out = []
    for ag, sub in PASSK.items():
        for prova, p in enumerate(sorted((RES / "100" / sub).glob("*.csv*")), 1):
            for r in leggi_export(p):
                if (r.get("actualResponse") or "").strip():
                    out.append({"agente": ag, "modello": var[ag]["primary_model"], "corpus": "scifact",
                                "lotto": "100", "prova": prova, "q": qkey(r["question"]),
                                "domanda": r["question"], "grezza": r["actualResponse"],
                                "conversationId": r.get("conversationId", "")})
    return out


def etichette_scifact() -> dict[str, str]:
    # come pass_k.ipynb: NOINFO = metadata vuoto, altrimenti SUPPORT o CONTRADICT (corpus-project §3)
    lab = {}
    for riga in (DATA / "scifact" / "queries.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(riga)
        s = {e["label"] for ev in (d.get("metadata") or {}).values() for e in ev}
        lab[qkey(d["text"])] = "NOINFO" if not s else "CONTRADICT" if "CONTRADICT" in s else "SUPPORT"
    return lab


def probe(corpus: str) -> dict[str, tuple[str, set[str]]]:
    with open(DATA / PROBE[corpus] / "probe.csv", encoding="utf-8") as f:
        return {qkey(r["query_text"]): (r["query_id"], {g for g in r["gold_doc_ids"].split("|") if g})
                for r in csv.DictReader(f)}


def livelli_nfcorpus() -> dict[tuple[str, str], str]:
    with open(DATA / "nfcorpus" / "qrels" / "test.tsv", encoding="utf-8") as f:
        return {(r["query-id"], r["corpus-id"]): r["score"] for r in csv.DictReader(f, delimiter="\t")}


@cache
def documenti(corpus: str) -> dict[str, str]:
    out = {}
    with open(DATA / corpus / "corpus.jsonl", encoding="utf-8") as f:
        for riga in f:
            d = json.loads(riga)
            out[d["_id"]] = f"{d['title']}\n\n{d['text']}" if d.get("title") else d["text"]
    return out


# ---------- estrazione ----------

def estrai(pop: list[dict], n: int, rng: random.Random, chiave, usati: set) -> list[dict]:
    """n elementi a caso da pop, saltando quelli con chiave gia' usata nel compito."""
    pop = pop[:]
    rng.shuffle(pop)
    scelti = []
    for x in pop:
        if len(scelti) == n:
            break
        if chiave(x) not in usati:
            usati.add(chiave(x))
            scelti.append(x)
    if len(scelti) < n:
        raise SystemExit(f"popolazione insufficiente: {len(scelti)} su {n}")
    return scelti


def stratificato(pop: list[dict], strato, quote: dict, rng: random.Random, chiave) -> list[dict]:
    """Quote per strato; dentro lo strato i primi round(n/3) estratti (ordine casuale) vanno in calibrazione."""
    usati: set = set()
    items = []
    for s, n in quote.items():
        sel = estrai([x for x in pop if strato(x) == s], n, rng, chiave, usati)
        items += [{**x, "strato": "|".join(s) if isinstance(s, tuple) else s,
                   "split": "cal" if i < round(n / 3) else "val"} for i, x in enumerate(sel)]
    return items


def popolazione(pop: list[dict], strato) -> dict:
    return {"|".join(k) if isinstance(k, tuple) else k: v for k, v in sorted(Counter(map(strato, pop)).items())}


# ---------- main ----------

def main() -> None:
    ap = argparse.ArgumentParser(description="Campioni di D3 con seme fisso (giudice-project.md §6.2).")
    ap.add_argument("--dry-run", action="store_true", help="solo popolazioni e controlli, non scrive nulla")
    ap.add_argument("--force", action="store_true", help="sovrascrive judge/d3/ (solo se nessun giudizio e' stato visto)")
    a = ap.parse_args()
    if OUT.exists() and not (a.dry_run or a.force):
        raise SystemExit(f"{OUT} esiste gia': il campione e' fissato. --force solo se nessun giudizio e' stato visto.")

    var = varianti()
    rows, vuote = risposte(var)
    agenti = Counter((r["agente"], r["lotto"]) for r in rows)
    assert len({ag for ag, _ in agenti}) == 57, "attesi 57 agenti"
    assert all(n >= 99 for n in agenti.values()), "un (agente, lotto) con meno di 99 risposte"
    for r in rows:
        r["risposta"] = clean_answer(r["grezza"])
    sporche = [r for r in rows if "sharepoint.com" in r["risposta"] or re.search("[-]", r["risposta"])]
    assert not sporche, f"{len(sporche)} risposte con URL SharePoint o marcatori dopo la pulizia"

    lab = etichette_scifact()
    pr = {c: probe(c) for c in PROBE}
    liv = livelli_nfcorpus()
    for r in rows:
        r["query_id"], gold = pr[r["corpus"]][r["q"]]
        r["gold"] = gold
        if r["corpus"] == "scifact":
            r["etichetta_scifact"] = lab[r["q"]]

    # coppie (domanda, documento citato) su FiQA e NFCorpus, dedotte: e' l'unita' che UMBRELA giudica
    coppie: dict[tuple, dict] = {}
    for r in rows:
        if r["corpus"] in ("fiqa", "nfcorpus"):
            for d in r["citati"]:
                c = coppie.setdefault((r["corpus"], r["q"], d), {
                    "corpus": r["corpus"], "q": r["q"], "domanda": r["domanda"], "query_id": r["query_id"],
                    "doc_id": d, "in_qrels": "in" if d in r["gold"] else "fuori",
                    "livello_qrels": liv.get((r["query_id"], d), "") if r["corpus"] == "nfcorpus" else "",
                    "agenti": set()})
                c["agenti"].add(r["agente"])
    coppie_l = list(coppie.values())
    for c in coppie_l:
        c["n_agenti_citanti"] = len(c["agenti"])
        assert c["doc_id"] in documenti(c["corpus"]), f"documento citato assente dal corpus: {c['doc_id']}"

    def rng(compito: str) -> random.Random:  # un generatore per compito: aggiungerne uno non cambia gli altri
        return random.Random(f"{SEED}:{compito}")

    domanda = lambda x: (x["corpus"], x["q"])
    sci = [r for r in rows if r["corpus"] == "scifact"]
    pop_ast = [r for r in rows if r["agente"] in ("v41", "v51", "v38", "v48")]
    pop_fai = [r for r in rows if r["citati"]]  # solo managed: su azure le citazioni sono anonime
    passk = [{**r, "risposta": clean_answer(r["grezza"]), "query_id": pr["scifact"][r["q"]][0]}
             for r in risposte_passk(var) if not RUMORE_SOLO_EVIDENZA or lab[r["q"]] != "NOINFO"]

    spec = {  # compito -> (popolazione, strato, quote, chiave di unicita')
        "posizione": (sci, lambda x: (x["etichetta_scifact"], x["modello"]),
                      {(e, m): 10 for e in ETICHETTE for m in MODELLI}, domanda),
        "rilevanza": (coppie_l, lambda x: (x["corpus"], x["in_qrels"]),
                      {(c, s): 20 for c in ("fiqa", "nfcorpus") for s in ("in", "fuori")}, domanda),
        "astensione": (pop_ast, lambda x: x["agente"], {"v41": 10, "v51": 10, "v38": 10, "v48": 10}, domanda),
        "faithfulness": (pop_fai, lambda x: x["modello"], {"GPT41": 14, "GPT5Chat": 13, "Sonnet46": 13}, domanda),
        "rumore_posizione": (passk, lambda x: x["agente"],
                             dict(zip(PASSK, (17, 17, 17, 17, 16, 16))), lambda x: (x["agente"], x["q"])),
        "rumore_umbrela": (coppie_l, lambda x: x["corpus"], {"fiqa": 50, "nfcorpus": 50},
                           lambda x: (x["corpus"], x["q"], x["doc_id"])),
    }

    print(f"risposte: {len(rows)} (vuote escluse: {vuote}) - pass^k per il rumore: {len(passk)} - "
          f"coppie citate FiQA+NFCorpus: {len(coppie_l)}")
    pops = {}
    for compito, (pop, strato, quote, _) in spec.items():
        pops[compito] = popolazione(pop, strato)
        print(f"\n[{compito}] popolazione per strato (quota):")
        for s, n in pops[compito].items():
            q = quote.get(tuple(s.split("|")) if "|" in s else s)
            print(f"  {s:<22} {n:>6}" + (f"   ({q})" if q else ""))

    nug_pool = sorted({r["q"] for r in rows if r["agente"] == "v38"}
                      & {r["q"] for r in rows if r["agente"] == "v39"}
                      & {r["q"] for r in rows if r["agente"] == "v40"})
    print(f"\n[nugget] domande FiQA con risposta di v38, v39 e v40: {len(nug_pool)} (quota 8)")
    if a.dry_run:
        return

    OUT.mkdir(exist_ok=True)
    chiave, manifest = [], {"seme": SEED, "data": date.today().isoformat(), "script": "tesi-lab/judge/d3_sample.py",
                           "risposte": len(rows), "vuote_escluse": vuote, "popolazioni": pops, "compiti": {}}

    for compito, (pop, strato, quote, uniq) in spec.items():
        r_ = rng(compito)
        items = stratificato(pop, strato, quote, r_, uniq)
        if compito.startswith("rumore"):
            with open(OUT / f"{compito}.jsonl", "w", encoding="utf-8") as f:
                for i, x in enumerate(items, 1):
                    rec = {"id": f"{'Z' if compito == 'rumore_posizione' else 'U'}{i:03d}", "agente": x.get("agente"),
                           "prova": x.get("prova"), "corpus": x["corpus"], "query_id": x.get("query_id"),
                           "doc_id": x.get("doc_id"), "domanda": x["domanda"]}
                    rec["risposta" if compito == "rumore_posizione" else "documento"] = (
                        x["risposta"] if compito == "rumore_posizione" else documenti(x["corpus"])[x["doc_id"]])
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            manifest["compiti"][compito] = {"n": len(items), "quote": {str(k): v for k, v in quote.items()}}
            continue

        pref, campi = FOGLI[compito]
        r_.shuffle(items)  # gli id non rivelano lo strato
        for i, x in enumerate(items, 1):
            x["id"] = f"{pref}{i:03d}"
            x["claim"] = x["domanda"]
            if compito == "rilevanza":
                x["documento"] = documenti(x["corpus"])[x["doc_id"]]
            if compito == "faithfulness":
                x["documenti"] = "\n\n".join(f"[{d}] {documenti(x['corpus'])[d]}" for d in x["citati"])
        ri = []
        if compito in ("posizione", "rilevanza"):
            ri = r_.sample([x for x in items if x["split"] == "val"], round(0.15 * len(items)))
            for i, x in enumerate(ri, 1):
                x["id_riannotazione"] = f"{pref}R{i:02d}"
        for split in ("cal", "val"):
            scrivi(OUT / f"{compito}_{split}.csv", campi, sorted((x for x in items if x["split"] == split),
                                                                  key=lambda x: x["id"]))
        if ri:
            scrivi(OUT / f"{compito}_riannotazione.csv", campi, [{**x, "id": x["id_riannotazione"]} for x in ri])
        chiave += [{**x, "compito": compito} for x in items]
        manifest["compiti"][compito] = {"n": len(items), "cal": sum(x["split"] == "cal" for x in items),
                                        "val": sum(x["split"] == "val" for x in items), "riannotazione": len(ri),
                                        "quote": {"|".join(k) if isinstance(k, tuple) else k: v
                                                  for k, v in quote.items()}}

    nug = rng("nugget").sample(nug_pool, 8)
    per_ag = {(r["agente"], r["q"]): r for r in rows if r["agente"] in ("v38", "v39", "v40")}
    scrivi(OUT / "nugget_domande.csv",
           ["id", "split", "query_id", "domanda", "gold_doc_ids", "conv_v38", "conv_v39", "conv_v40"],
           [{"id": f"N{i}", "split": "cal" if i <= 3 else "val", "query_id": per_ag[("v38", q)]["query_id"],
             "domanda": per_ag[("v38", q)]["domanda"], "gold_doc_ids": "|".join(sorted(per_ag[("v38", q)]["gold"])),
             **{f"conv_{ag}": per_ag[(ag, q)]["conversationId"] for ag in ("v38", "v39", "v40")}}
            for i, q in enumerate(nug, 1)])
    manifest["compiti"]["nugget"] = {"n": 8, "cal": 3, "val": 5}

    scrivi(OUT / "chiave.csv", CHIAVE, sorted(chiave, key=lambda x: x["id"]))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[fatto] -> {OUT}")
    for c, m in manifest["compiti"].items():
        print(f"  {c:<17} " + " - ".join(f"{k} {v}" for k, v in m.items() if k != "quote"))


def scrivi(path: Path, campi: list[str], righe: list[dict]) -> None:
    lunghe = [x["id"] for x in righe for c in campi if len(str(x.get(c, ""))) > EXCEL_MAX]
    if lunghe:
        print(f"  [attenzione] {path.name}: celle oltre il limite di Excel in {sorted(set(lunghe))}")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # BOM: Excel la apre in UTF-8
        w = csv.DictWriter(f, fieldnames=campi, restval="", extrasaction="ignore", quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(righe)


if __name__ == "__main__":
    main()
