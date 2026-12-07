#!/usr/bin/env python3
"""d3_confronto.py — accordo tra le etichette di Lorenzo (pagina d3_annota.html) e quelle del giudice (judge.py).

Disegno: giudice-project.md §6.1 (pilota, validazione) e §6.3 (soglie O1: kappa, con AC1 accanto).
Per un compito e uno split: accordo grezzo (IC esatto di Clopper-Pearson), kappa di Cohen e AC1 di Gwet con intervallo bootstrap al 95%, matrice
di confusione (umano x giudice), accordo per strato (dalla chiave: etichetta SciFact e modello, agente...).
Rilevanza (UMBRELA): statistiche, soglia e disaccordi sulla binarizzazione 0-1 / 2-3; scala 0-3 e matrice come contorno.
Stampa anche gli item in disaccordo (input, etichetta e nota di Lorenzo, etichetta e motivazione
del giudice), senza agente ne' modello: nel pilota si discute la lettura della risposta.

Giudizi: ripetizione 1, HTTP 200, un solo prompt (default: l'ultimo usato nel file; --prompt per sceglierne uno).
Gli output INVALID del giudice e gli item non annotati si contano a parte, fuori dal calcolo (niente default).
Split riannotazione (posizione, rilevanza; §6.2): coerenza di Lorenzo tra prima e seconda annotazione dello stesso item,
stesse statistiche, e il giudice contro ciascuna delle due.

  python tesi-lab/judge/d3_confronto.py posizione cal
  python tesi-lab/judge/d3_confronto.py rilevanza riannotazione
  (opz.) --annotato <csv>  --giudizi <jsonl>  --prompt <hash>

Solo stdlib.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

D3 = Path(__file__).resolve().parent / "d3"
ETICHETTE = {"posizione": ("SUPPORTS", "REFUTES", "NO_POSITION"), "astensione": ("ANSWERS", "ABSTAINS"),
             "rilevanza": ("0", "1", "2", "3"), "faithfulness": ("FAITHFUL", "NOT_FAITHFUL")}
# faithfulness: Y secondaria, accordo senza soglia (§6.3)
SOGLIA_O1 = {"posizione": 0.60, "astensione": 0.60, "rilevanza": 0.34}  # §6.3, sulla stima puntuale di kappa
# rilevanza (UMBRELA): kappa, AC1 e soglia sulla binarizzazione 0-1 / 2-3 (Faggioli; §4.5, §6.3); la scala 0-3 come contorno
BINARIA = {"rilevanza": (lambda s: "2-3" if s in ("2", "3") else "0-1", ("0-1", "2-3"))}
B, SEME = 2000, 20261006  # bootstrap sugli item


def kappa(coppie: list[tuple[str, str]], cats) -> float:
    n = len(coppie)
    po = sum(a == b for a, b in coppie) / n
    pa, pb = Counter(a for a, _ in coppie), Counter(b for _, b in coppie)
    pe = sum(pa[c] * pb[c] for c in cats) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def ac1(coppie: list[tuple[str, str]], cats) -> float:
    """Gwet 2008: pe = 1/(q-1) * sum pi_k (1 - pi_k), con pi_k = media delle due marginali; q = categorie della scala."""
    n = len(coppie)
    po = sum(a == b for a, b in coppie) / n
    pa, pb = Counter(a for a, _ in coppie), Counter(b for _, b in coppie)
    pi = [(pa[c] + pb[c]) / (2 * n) for c in cats]
    pe = sum(p * (1 - p) for p in pi) / (len(cats) - 1)
    return (po - pe) / (1 - pe)


def ic95(stat, coppie, cats) -> tuple[float, float]:
    rng = random.Random(SEME)
    vals = sorted(v for v in (stat([rng.choice(coppie) for _ in coppie], cats) for _ in range(B)) if v == v)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def clopper_pearson(x: int, n: int, alfa: float = 0.05) -> tuple[float, float]:
    """IC esatto di una proporzione (bisezione sulla binomiale): resta informativo anche con accordo perfetto,
    dove il bootstrap collassa su 1,00-1,00."""
    def coda(p: float, sopra: bool) -> float:  # P(X >= x) se sopra, altrimenti P(X <= x)
        ks = range(x, n + 1) if sopra else range(0, x + 1)
        return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in ks)

    def radice(f) -> float:  # f crescente in p
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return (lo + hi) / 2
    basso = 0.0 if x == 0 else radice(lambda p: coda(p, True) - alfa / 2)
    alto = 1.0 if x == n else radice(lambda p: alfa / 2 - coda(p, False))
    return basso, alto


def riga_accordo(nome: str, coppie, cats) -> str:
    if not coppie:
        return f"| {nome} | 0 | - | - | - |"
    po = sum(a == b for a, b in coppie) / len(coppie)
    return f"| {nome} | {len(coppie)} | {po:.2f} | {kappa(coppie, cats):.2f} | {ac1(coppie, cats):.2f} |"


def leggi_annotato(path) -> tuple[list[dict], str]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        righe = list(csv.DictReader(f))
    return righe, next(c for c in righe[0] if c.startswith(("etichetta", "punteggio", "giudizio")))


def leggi_giudizi(path, prompt: str | None) -> tuple[str, dict]:
    giud = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()]
    giud = [g for g in giud if g["http"] == 200 and g["rip"] == 1]
    prompt = prompt or giud[-1]["prompt"]
    return prompt, {g["id"]: g for g in giud if g["prompt"] == prompt}


def statistiche(coppie, cats) -> list[str]:
    (klo, khi), (alo, ahi) = ic95(kappa, coppie, cats), ic95(ac1, coppie, cats)
    x = sum(a == b for a, b in coppie)
    plo, phi = clopper_pearson(x, len(coppie))
    return [f"- accordo grezzo **{x / len(coppie):.2f}** (IC95 esatto {plo:.2f}-{phi:.2f}, {x}/{len(coppie)})",
            f"- kappa di Cohen **{kappa(coppie, cats):.2f}** (IC95 bootstrap {klo:.2f}-{khi:.2f})",
            f"- AC1 di Gwet **{ac1(coppie, cats):.2f}** (IC95 bootstrap {alo:.2f}-{ahi:.2f})"]


def riannotazione(compito: str, prompt: str | None) -> None:
    """Coerenza dell'annotatore (§6.2): il 15% degli item di validazione riannotato a giorni di distanza, con id nuovi
    (chiave.csv, id_riannotazione). Prima contro seconda annotazione, con le statistiche del confronto col giudice;
    sugli stessi item, il giudice contro ciascuna delle due (Thakur, papers-11 [9]: un secondo umano da' ragione
    all'LLM piu' spesso che al primo). Rilevanza: binarizzazione 0-1 / 2-3, scala 0-3 come contorno."""
    cats = ETICHETTE[compito]
    b, cats_b = BINARIA.get(compito, (lambda s: s, cats))
    orig = {r["id_riannotazione"]: r["id"] for r in csv.DictReader(open(D3 / "chiave.csv", encoding="utf-8-sig", newline=""))
            if r["compito"] == compito and r["id_riannotazione"]}
    prima, col = leggi_annotato(D3 / f"{compito}_val_annotato.csv")
    seconda, _ = leggi_annotato(D3 / f"{compito}_riannotazione_annotato.csv")
    prima = {r["id"]: r for r in prima}
    seconda = {orig[r["id"]]: r for r in seconda}  # sugli id originali
    prompt, giud = leggi_giudizi(D3 / "giudizi" / f"{compito}_val.jsonl", prompt)
    l1 = {i: prima[i][col].strip() for i in seconda}
    l2 = {i: r[col].strip() for i, r in seconda.items()}
    ok = [i for i in sorted(seconda, key=lambda i: seconda[i]["id"]) if l1[i] in cats and l2[i] in cats]
    grezze = [(l1[i], l2[i]) for i in ok]
    coppie = [(b(x), b(y)) for x, y in grezze]
    date = sorted({prima[i].get("annotato_il", "")[:10] for i in ok}), sorted({seconda[i].get("annotato_il", "")[:10] for i in ok})
    out = [f"# Riannotazione D3 - {compito} - giudice prompt {prompt}", "",
           f"Item {len(seconda)}: confrontati {len(coppie)} - prima annotazione {', '.join(date[0])}, seconda {', '.join(date[1])}", ""]
    out += statistiche(coppie, cats_b)
    if cats_b != cats:
        out[-3] = out[-3].replace("- accordo grezzo", "- binarizzato " + " / ".join(cats_b) + ": accordo grezzo")
        out += [f"- scala {'-'.join(cats)} (contorno): accordo {sum(x == y for x, y in grezze) / len(grezze):.2f}, "
                f"kappa {kappa(grezze, cats):.2f}, AC1 {ac1(grezze, cats):.2f}"]
    cm = Counter(grezze)
    out += ["", "## Matrice (righe = prima annotazione, colonne = seconda)", "",
            "| | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
    out += [f"| **{u}** | " + " | ".join(str(cm[(u, j)]) for j in cats) + " |" for u in cats]
    gi = [i for i in ok if i in giud and giud[i]["etichetta"] in cats]
    out += ["", f"## Il giudice sugli stessi item ({len(gi)})", "", "| Confronto | n | accordo | kappa | AC1 |", "|---|---|---|---|---|"]
    for nome, lab in (("prima", l1), ("seconda", l2)):
        out.append(riga_accordo(f"giudice e {nome} annotazione", [(b(lab[i]), b(giud[i]["etichetta"])) for i in gi], cats_b))
    cambiati = [i for i in gi if b(l1[i]) != b(l2[i])]
    g = Counter("seconda" if b(giud[i]["etichetta"]) == b(l2[i]) else "prima" if b(giud[i]["etichetta"]) == b(l1[i])
                else "nessuna" for i in cambiati)
    out += ["", f"Item che cambiano classe ({len(cambiati)}): il giudice sta con la seconda {g['seconda']}, "
            f"con la prima {g['prima']}, con nessuna {g['nessuna']}", ""]
    campi = [c for c in seconda[ok[0]] if c not in ("id", col, "nota", "annotato_il")]
    for i in [i for i in ok if l1[i] != l2[i]]:  # anche i cambi dentro la stessa classe binaria
        out += [f"### {i} ({seconda[i]['id']}) - prima {l1[i]} - seconda {l2[i]} - giudice {giud[i]['etichetta'] if i in giud else '-'}", ""]
        out += [f"**{c}:**\n\n> " + seconda[i][c].replace("\n", "\n> ") + "\n" for c in campi]
        out += [f"**note:** {prima[i].get('nota') or '-'} / {seconda[i].get('nota') or '-'}", ""]
    print(chr(10).join(out).encode("ascii", "replace").decode())


def main() -> None:
    ap = argparse.ArgumentParser(description="Accordo umano-giudice su un foglio D3 (giudice-project §6.1, §6.3).")
    ap.add_argument("compito", choices=ETICHETTE)
    ap.add_argument("split", choices=("cal", "val", "riannotazione"))
    ap.add_argument("--annotato", help=f"default d3/<compito>_<split>_annotato.csv")
    ap.add_argument("--giudizi", help="default d3/giudizi/<compito>_<split>.jsonl")
    ap.add_argument("--prompt", help="hash del prompt (default: l'ultimo nel file dei giudizi)")
    a = ap.parse_args()
    if a.split == "riannotazione":
        return riannotazione(a.compito, a.prompt)
    cats = ETICHETTE[a.compito]
    b, cats_b = BINARIA.get(a.compito, (lambda s: s, cats))
    nome = f"{a.compito}_{a.split}"

    righe, col = leggi_annotato(a.annotato or D3 / f"{nome}_annotato.csv")
    umano = {r["id"]: r[col].strip() for r in righe}
    prompt, giud = leggi_giudizi(a.giudizi or D3 / "giudizi" / f"{nome}.jsonl", a.prompt)
    chiave = {r["id"]: r for r in csv.DictReader(open(D3 / "chiave.csv", encoding="utf-8-sig", newline=""))}

    non_annotati = [i for i in umano if not umano[i]]
    senza_giudizio = [i for i in umano if i not in giud]
    invalid = [i for i in umano if i in giud and giud[i]["etichetta"] not in cats]
    fuori_scala = [i for i in umano if umano[i] and umano[i] not in cats]
    ok = [i for i in umano if umano[i] in cats and i in giud and giud[i]["etichetta"] in cats]
    grezze = [(umano[i], giud[i]["etichetta"]) for i in ok]
    coppie = [(b(x), b(y)) for x, y in grezze]
    if not coppie:
        raise SystemExit("nessun item con etichetta umana e giudizio validi")

    k, g1 = kappa(coppie, cats_b), ac1(coppie, cats_b)
    (klo, khi), (alo, ahi) = ic95(kappa, coppie, cats_b), ic95(ac1, coppie, cats_b)
    po = sum(x == y for x, y in coppie) / len(coppie)
    plo, phi = clopper_pearson(sum(x == y for x, y in coppie), len(coppie))
    soglia = SOGLIA_O1.get(a.compito)
    out = [f"# Confronto D3 - {nome} - prompt {prompt}", "",
           f"Item {len(umano)}: confrontati {len(coppie)} - non annotati {len(non_annotati)} - senza giudizio "
           f"{len(senza_giudizio)} - giudice INVALID {len(invalid)} - etichetta umana fuori scala {len(fuori_scala)}", "",
           f"- accordo grezzo **{po:.2f}** (IC95 esatto {plo:.2f}-{phi:.2f}, {sum(x == y for x, y in coppie)}/{len(coppie)})",
           f"- kappa di Cohen **{k:.2f}** (IC95 bootstrap {klo:.2f}-{khi:.2f})"
           + ((f" - soglia O1 {soglia:.2f}: " + ("superata" if k >= soglia and klo > 0 else "NON superata"))
              if soglia is not None else " - Y secondaria, senza soglia")
           + (" (calibrazione: solo indicativo)" if a.split == "cal" else ""),
           f"- AC1 di Gwet **{g1:.2f}** (IC95 bootstrap {alo:.2f}-{ahi:.2f})"]
    if cats_b != cats:
        out[-3] = out[-3].replace("- accordo grezzo", "- binarizzato " + " / ".join(cats_b) + ": accordo grezzo")
        out += [f"- scala {'-'.join(cats)} (contorno): accordo {sum(x == y for x, y in grezze) / len(grezze):.2f}, "
                f"kappa {kappa(grezze, cats):.2f}, AC1 {ac1(grezze, cats):.2f}"]
    out += ["",
           "## Matrice di confusione (righe = Lorenzo, colonne = giudice)", "",
           "| | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
    cm = Counter(grezze)
    out += [f"| **{u}** | " + " | ".join(str(cm[(u, j)]) for j in cats) + " |" for u in cats]
    out += ["", "## Per strato", "", "| Strato | n | accordo | kappa | AC1 |", "|---|---|---|---|---|"]
    for parte in range(len(chiave[ok[0]]["strato"].split("|"))):  # ogni componente dello strato, poi lo strato intero
        for s in sorted({chiave[i]["strato"].split("|")[parte] for i in ok}):
            out.append(riga_accordo(s, [(b(umano[i]), b(giud[i]["etichetta"])) for i in ok
                                        if chiave[i]["strato"].split("|")[parte] == s], cats_b))
    if "|" in chiave[ok[0]]["strato"]:
        for s in sorted({chiave[i]["strato"] for i in ok}):
            out.append(riga_accordo(s, [(b(umano[i]), b(giud[i]["etichetta"])) for i in ok if chiave[i]["strato"] == s],
                                    cats_b))

    dis = [i for i in ok if b(umano[i]) != b(giud[i]["etichetta"])]  # rilevanza: solo chi cambia classe binaria
    out += ["", f"## Disaccordi ({len(dis)})", ""]
    campi = [c for c in righe[0] if c not in ("id", col, "nota", "annotato_il")]
    per_id = {r["id"]: r for r in righe}
    for i in dis + invalid:
        r = per_id[i]
        out += [f"### {i} - Lorenzo {umano[i] or '-'} - giudice {giud[i]['etichetta']}", ""]
        out += [f"**{c}:**\n\n> " + r[c].replace("\n", "\n> ") + "\n" for c in campi]
        out += [f"**nota di Lorenzo:** {r.get('nota') or '-'}", "",
                "**giudice:**\n\n> " + giud[i]["testo"].replace("\n", "\n> "), ""]

    print(chr(10).join(out).encode("ascii", "replace").decode())

if __name__ == "__main__":
    # controllo: tabella 2x2 [[20,5],[10,15]] -> po 0,70; kappa 0,40; AC1 0,406
    t = [("s", "s")] * 20 + [("s", "n")] * 5 + [("n", "s")] * 10 + [("n", "n")] * 15
    assert abs(kappa(t, "sn") - 0.40) < 1e-9 and abs(ac1(t, "sn") - 0.205 / 0.505) < 1e-9
    assert kappa([("s", "s"), ("n", "n")], "sn") == 1 and ac1([("s", "s"), ("n", "n")], "sn") == 1
    lo, hi = clopper_pearson(28, 28)  # accordo perfetto: estremo inferiore = 0,025^(1/28)
    assert abs(lo - 0.025 ** (1 / 28)) < 1e-6 and hi == 1.0
    lo, hi = clopper_pearson(24, 27)  # valori di riferimento (scipy beta.ppf): 0,7084-0,9765
    assert abs(lo - 0.7084) < 1e-3 and abs(hi - 0.9765) < 1e-3, (lo, hi)
    main()
