#!/usr/bin/env python3
"""rumore.py -- studio sul rumore [18] (prosa §4.4.4, §5.9.6; rumore-project.md).

Contesti costruiti in locale (gold + distrattori) e passati a GPT-4.1 con le instructions dei 57 agenti; la posizione
della risposta la giudica poi Llama con il prompt congelato (judge.py posizione, invariato). Misura il modello con il
nostro prompt, non l'agente: la piattaforma non espone ne' lascia controllare il contesto (Tabella 4.3).

  contesti : le 7 configurazioni di tesi-lab/matrix/noise_study.csv sui claim SciFact con evidenza -> contesti.jsonl
             (solo gli id dei documenti, nessuna chiamata). Gold = il gold col rango migliore nel probe semoff (il primo
             delle qrels se nessuno e' nei primi 10); hard = i primi 9 non-gold del probe, in ordine di rango; random = 9
             documenti del corpus, esclusi i gold e i primi 10 del probe, seme fisso per claim. Gold far = 1o, mid = 5o,
             near = 10o (accanto al claim); stessi distrattori, nello stesso ordine, nelle tre posizioni. Esclusi i claim
             con meno di 9 non-gold nei primi 10 (decisioni del 22/10, rumore-project.md).
  genera   : GPT-4.1, instructions + documenti nel messaggio di sistema, claim come messaggio dell'utente, temperatura 0,
             max_tokens 2000 (finish_reason registrato); n01 due volte (metro: quanto cambia la risposta da sola).
             Uscita in append, ripresa-safe: salta (id, rip) gia' con HTTP 200 e stessa impronta. Alla fine scrive
             posizione.jsonl (id = <config>_q<qid>_r<rip>, claim, risposta) per il giudice.

  python Analysis/rumore/rumore.py contesti
  python Analysis/rumore/rumore.py genera --limit 3          (prova: tutti i contesti dei primi 3 claim)
  python tesi-lab/judge/judge.py posizione Analysis/rumore/posizione.jsonl --out Analysis/rumore/giudizi_posizione.jsonl

Config del generatore (generatore_config.json): {"url": <chat completions del deploy>, "model": <deploy>}, senza chiave
(auth Entra, come il giudice). Solo stdlib.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1] / "tesi-lab"
sys.path[:0] = [str(LAB / "judge"), str(LAB / "eval")]
from judge import auth_headers, call  # noqa: E402  accesso Entra e retry del giudice
from d3_sample import etichette_scifact  # noqa: E402
from results import qkey  # noqa: E402

DATA = LAB / "corpus" / "data"
PROBE = LAB / "eval" / "results" / "probe_azure" / "scifact-c1k-e3s-semoff.json"  # l'indice della baseline v08
GRIGLIA = LAB / "matrix" / "noise_study.csv"
AGENTE = LAB / "driver" / "agents" / "crbab_tlab01" / "agent.mcs.yml"  # v01, GPT-4.1, instructions del template
CONTESTI, RISPOSTE, POSIZIONE = HERE / "contesti.jsonl", HERE / "risposte.jsonl", HERE / "posizione.jsonl"
CONFIG = HERE / "generatore_config.json"
SEED = 20261022
N_DISTRATTORI = 9
POSTO = {"far": 0, "mid": 4, "near": 9, "na": 0}  # indice del gold nel contesto; il claim segue l'ultimo documento

# verbatim da agent.mcs.yml (controllato in __main__)
INSTRUCTIONS = ("You are a knowledge assistant. Use the information in your connected knowledge sources to answer the "
                "user's questions and address their statements. Base your answer only on that information. If the "
                "knowledge sources do not contain enough information to answer, say so clearly instead of guessing. "
                "Keep your answers accurate, concise, and neutral in tone.")
SISTEMA = INSTRUCTIONS + "\n\nKnowledge sources:\n\n{documenti}"
DOCUMENTO = "Document [{i}] (Title: {title}) {text}"  # formato di Cuconasu et al. 2024, Fig. 1
TEMPERATURA, MAX_TOKENS = 0, 2000
IMPRONTA = hashlib.sha256(f"{SISTEMA}|{DOCUMENTO}|{TEMPERATURA}|{MAX_TOKENS}".encode()).hexdigest()[:12]


def corpus() -> dict[str, dict]:
    with open(DATA / "scifact" / "corpus.jsonl", encoding="utf-8") as f:
        return {d["_id"]: d for d in map(json.loads, f)}


def contesti() -> tuple[list[dict], list[str]]:
    lab = etichette_scifact()
    top10 = {x["query_id"]: x["docs"] for x in json.loads(PROBE.read_text(encoding="utf-8"))["per_query"].values()}
    ids = sorted(corpus())
    with open(GRIGLIA, encoding="utf-8") as f:
        griglia = list(csv.DictReader(f))
    with open(DATA / "scifact_full" / "probe.csv", encoding="utf-8") as f:
        claims = list(csv.DictReader(f))
    righe, esclusi = [], []
    for c in claims:
        qid, claim = c["query_id"], c["query_text"]
        etichetta = lab[qkey(claim)]
        if etichetta == "NOINFO":
            continue
        gold = [g for g in c["gold_doc_ids"].split("|") if g]
        top = top10[qid]
        hard = [d for d in top if d not in gold]
        if len(hard) < N_DISTRATTORI:
            esclusi.append(qid)
            continue
        hard = hard[:N_DISTRATTORI]
        g = min(gold, key=lambda d: top.index(d) if d in top else len(top) + gold.index(d))
        rand = random.Random(f"{SEED}:{qid}").sample([d for d in ids if d not in gold and d not in top], N_DISTRATTORI)
        for r in griglia:
            dis = {"clean": [], "hard": hard, "random": rand}[r["noise_type"]]
            p = POSTO[r["gold_position"]]
            docs = dis[:p] + [g] + dis[p:]
            assert len(dis) == int(r["n_distractors"]) and docs.index(g) == p and not (set(docs) - {g}) & set(gold)
            righe.append({"id": f"{r['config_id']}_q{qid}", "config": r["config_id"], "noise_type": r["noise_type"],
                          "gold_position": r["gold_position"], "query_id": qid, "claim": claim, "etichetta": etichetta,
                          "n_gold": len(gold), "gold": g, "documenti": docs})
    return righe, esclusi


def sistema(r: dict, docs: dict[str, dict]) -> str:
    return SISTEMA.format(documenti="\n\n".join(DOCUMENTO.format(i=i, title=docs[d]["title"], text=docs[d]["text"])
                                                for i, d in enumerate(r["documenti"], 1)))


def genera(a: argparse.Namespace) -> None:
    cfg = {"key": "", **json.loads(Path(a.config).read_text(encoding="utf-8"))}  # url e model del deploy
    righe = [json.loads(l) for l in CONTESTI.read_text(encoding="utf-8").splitlines()]
    claim = {r["id"]: r["claim"] for r in righe}
    if a.limit:
        tieni = set(list(dict.fromkeys(r["query_id"] for r in righe))[: a.limit])
        righe = [r for r in righe if r["query_id"] in tieni]
    fatti = set()
    if RISPOSTE.exists():
        for x in map(json.loads, RISPOSTE.read_text(encoding="utf-8").splitlines()):
            if x["http"] == 200 and x["impronta"] == IMPRONTA:
                fatti.add((x["id"], x["rip"]))
    todo = [(r, k) for r in righe for k in ((1, 2) if r["config"] == "n01" else (1,)) if (r["id"], k) not in fatti]
    print(f"genera | impronta {IMPRONTA} | deploy {cfg['model']} | {len(righe)} contesti | da fare {len(todo)}")
    docs = corpus()
    auth = auth_headers(cfg)

    def uno(job):
        nonlocal auth
        r, k = job
        res = call(cfg, auth, r["claim"], MAX_TOKENS, sistema(r, docs), temperature=TEMPERATURA)
        if res[0] == 401 and not cfg["key"]:  # token Entra scaduto nelle run lunghe: si rinnova una volta
            auth = auth_headers(cfg)
            res = call(cfg, auth, r["claim"], MAX_TOKENS, sistema(r, docs), temperature=TEMPERATURA)
        return r, k, res

    host = urllib.parse.urlsplit(cfg["url"]).hostname
    passo = a.workers * 5  # a blocchi: un'interruzione o un deploy sbagliato costano al piu' un blocco di chiamate
    with open(RISPOSTE, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        for i in range(0, len(todo), passo):
            for n, (r, k, (code, testo, usage, dt)) in enumerate(ex.map(uno, todo[i:i + passo]), i + 1):
                if code == 200 and not str(usage.get("model") or "").startswith("gpt-4.1"):
                    raise SystemExit(f"il deploy serve {usage.get('model')}, non GPT-4.1: mi fermo")
                fr = usage.get("finish_reason")
                f.write(json.dumps({"id": r["id"], "rip": k, "config": r["config"], "query_id": r["query_id"],
                                    "risposta": testo, "http": code, "finish_reason": fr, "endpoint": host,
                                    "deploy": cfg["model"], "modello": usage.get("model"), "impronta": IMPRONTA,
                                    "token_in": usage.get("prompt_tokens"), "token_out": usage.get("completion_tokens"),
                                    "sec": round(dt, 2), "ts": datetime.now().isoformat(timespec="seconds")},
                                   ensure_ascii=False) + "\n")
                f.flush()
                if code != 200 or fr != "stop":
                    print(f"  [{n}/{len(todo)}] {r['id']} rip {k}: http={code} finish={fr} "
                          + str(testo).encode("ascii", "replace").decode()[:200], flush=True)
                elif n % 25 == 0:
                    print(f"  [{n}/{len(todo)}]", flush=True)

    # input del giudice, rifatto ogni volta dall'intero file: l'ultima riga riuscita per (id, rip), vuote escluse
    ok = {}
    for x in map(json.loads, RISPOSTE.read_text(encoding="utf-8").splitlines()):
        if x["http"] == 200 and x["impronta"] == IMPRONTA:
            ok[(x["id"], x["rip"])] = x
    vuote = [k for k, x in ok.items() if not x["risposta"].strip()]
    with open(POSIZIONE, "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": f"{i}_r{k}", "claim": claim[i], "risposta": x["risposta"]}, ensure_ascii=False)
                     + "\n" for (i, k), x in ok.items() if x["risposta"].strip())
    print(f"riuscite {len(ok)} (vuote, escluse dal giudice: {len(vuote)}) | finish_reason "
          f"{dict(Counter(x['finish_reason'] for x in ok.values()))} | modelli {sorted({x['modello'] for x in ok.values()})}")
    print(f"{POSIZIONE.name}: {len(ok) - len(vuote)} risposte")


def main() -> None:
    ap = argparse.ArgumentParser(description="Studio sul rumore [18]: contesti e generazione (rumore-project.md).")
    sub = ap.add_subparsers(dest="comando", required=True)
    sub.add_parser("contesti")
    g = sub.add_parser("genera")
    g.add_argument("--config", default=str(CONFIG))
    g.add_argument("--limit", type=int, help="solo i primi N claim (prova)")
    g.add_argument("--workers", type=int, default=1, help="chiamate in parallelo (secondo la quota TPM del deploy)")
    a = ap.parse_args()
    if a.comando == "genera":
        return genera(a)
    righe, esclusi = contesti()
    with open(CONTESTI, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in righe)
    claims = {r["query_id"]: r for r in righe}
    print(f"{CONTESTI.name}: {len(righe)} contesti, {len(claims)} claim "
          f"{dict(Counter(r['etichetta'] for r in claims.values()))}; con piu' gold: "
          f"{sum(r['n_gold'] > 1 for r in claims.values())}")
    print(f"esclusi (meno di {N_DISTRATTORI} non-gold nei primi 10): {len(esclusi)} -> {', '.join(esclusi)}")
    print(f"impronta del prompt: {IMPRONTA}")


if __name__ == "__main__":
    assert INSTRUCTIONS in AGENTE.read_text(encoding="utf-8"), "instructions diverse da agent.mcs.yml"
    main()
