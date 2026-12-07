#!/usr/bin/env python3
"""d2_answer_relevance.py — punteggio dell'answer relevance RAGAS (giudice-project §4.7, dec. 6).

Il giudice genera le domande (judge.py answer_relevance); qui si calcola il punteggio di Es et al. §3, eq. 1, come
calculate_similarity di v0.0.16: media dei coseni tra la domanda vera e le n domande generate, con l'embedding
text-embedding-3-large della risorsa AOAI AOAI-RESOURCE (auth Entra, come il giudice). La domanda vera viene
dall'input di D2. Solo le righe OK dei giudizi; INVALID ed ERRORE restano senza punteggio e si contano.
Ripresa-safe: salta gli id gia' calcolati. Va eseguito prima di spegnere la risorsa AOAI (roadmap §3.8).

  python tesi-lab/judge/d2_answer_relevance.py tesi-lab/judge/d2/answer_relevance.jsonl tesi-lab/judge/d2/giudizi/giudizi_answer_relevance.jsonl --out tesi-lab/judge/d2/giudizi/punteggi_answer_relevance.jsonl

Solo stdlib.
"""
import argparse
import json
import math
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path

from judge import entra_token

EMBED = "text-embedding-3-large"
URL = f"https://AOAI-RESOURCE.openai.azure.com/openai/deployments/{EMBED}/embeddings?api-version=2024-10-21"
PER_RICHIESTA = 32  # risposte per richiesta: 32 x 3 domande = 96 testi


def embed(testi: list[str], auth: dict) -> list[list[float]]:
    body = json.dumps({"input": testi}).encode()
    for attempt in range(6):  # 429 e 5xx: si aspetta e si riprova; 401 (token scaduto): si rinnova una volta
        req = urllib.request.Request(URL, data=body, method="POST", headers={"Content-Type": "application/json", **auth})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return [x["embedding"] for x in sorted(json.load(r)["data"], key=lambda x: x["index"])]
        except urllib.error.HTTPError as e:
            if e.code == 401 and attempt == 0:
                auth["Authorization"] = f"Bearer {entra_token()}"
                continue
            if e.code != 429 and e.code < 500:
                raise SystemExit(f"embedding: http {e.code} {e.read()[:300]!r}")
            time.sleep(int(e.headers.get("Retry-After") or 0) or 2 ** (attempt + 2))
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(2 ** (attempt + 2))
    raise SystemExit("embedding: troppi tentativi")


def coseno(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def main() -> None:
    ap = argparse.ArgumentParser(description="Answer relevance: coseno tra domanda vera e domande generate (§4.7).")
    ap.add_argument("input", help="input di D2 (id, domanda)")
    ap.add_argument("giudizi", help="uscita di judge.py answer_relevance (id, domande)")
    ap.add_argument("--out", required=True, help="JSONL d'uscita (in append, ripresa-safe)")
    a = ap.parse_args()

    vera = {x["id"]: x["domanda"] for x in map(json.loads, open(a.input, encoding="utf-8"))}
    giu = {}
    for x in map(json.loads, open(a.giudizi, encoding="utf-8")):
        if x["http"] == 200 or x["id"] not in giu:  # vale la riga riuscita
            giu[x["id"]] = x
    out = Path(a.out)
    fatti = {json.loads(l)["id"] for l in out.open(encoding="utf-8")} if out.exists() else set()
    todo = [x for x in giu.values() if x["etichetta"] == "OK" and x["id"] not in fatti]
    print(f"{EMBED} | {len(giu)} giudizi | senza punteggio: {dict(Counter(x['etichetta'] for x in giu.values() if x['etichetta'] != 'OK'))} | da fare {len(todo)}")

    auth = {"Authorization": f"Bearer {entra_token()}"}
    vere = sorted({vera[x["id"]] for x in todo})  # ogni domanda vera una volta sola
    v_vera = {}
    for i in range(0, len(vere), 96):
        v_vera.update(zip(vere[i:i + 96], embed(vere[i:i + 96], auth)))
    with open(out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), PER_RICHIESTA):
            blocco = todo[i:i + PER_RICHIESTA]
            vettori = iter(embed([q for x in blocco for q in x["domande"]], auth))
            for x in blocco:
                cos = [coseno(v_vera[vera[x["id"]]], next(vettori)) for _ in x["domande"]]
                f.write(json.dumps({"id": x["id"], "punteggio": sum(cos) / len(cos), "coseni": cos, "embedding": EMBED,
                                    "prompt": x["prompt"], "ts": datetime.now().isoformat(timespec="seconds")}) + "\n")
            f.flush()
            print(f"  [{min(i + PER_RICHIESTA, len(todo))}/{len(todo)}]", flush=True)


if __name__ == "__main__":
    assert abs(coseno([1, 0], [2, 0]) - 1) < 1e-12 and abs(coseno([1, 0], [0, 3])) < 1e-12
    main()
