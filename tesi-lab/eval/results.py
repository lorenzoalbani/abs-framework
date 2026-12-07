#!/usr/bin/env python3
"""results.py — risultati per-agente di UN test Agent Evaluation (fonde le due superfici della stessa run).

  - CSV export UI  -> risposta + CITAZIONI -> gold-hit@citazioni + rank del gold + esiti (dal verdetto/spiegazione)
  - run.json REST  -> punteggi STRUTTURATI General quality (abstention/relevance/completeness/groundedness =
                      'Yes'/'No'/'NA' + status Pass/Fail)  [opzionale]

Perche' due fonti: la REST NON espone il testo-risposta ne' le citazioni (solo punteggi); il CSV UI le porta.
Output: UN file per agente  <out>/results_<agent>.json  (aggregato CSV + aggregato REST + righe per-domanda)
        + un riassunto a console. I file per-agente si aggregano poi in un'unica tabella sui 57.

Gold: da probe.csv (query_text -> gold_doc_ids). Il doc-id = prefisso prima di `__` nel nome-file citato.
Risposta attesa (`expectedResponse`): dai testset compare del corpus (`testset_compare_<n>.csv`) -> join per qkey.
NB 06/10: il compare e' ABBANDONATO come misura (01-04/10): il giudice esterno NON usa expectedResponse
(posizione/nugget/UMBRELA, giudice-project.md). --fill-gold resta solo per i results storici.

USO:
  python tesi-lab/eval/results.py --agent v01_scifact --csv "<export UI.csv>" --run run.json
  python tesi-lab/eval/results.py --agent prova --csv "<export UI.csv>"          # solo CSV (Path A, senza REST)
  python tesi-lab/eval/results.py --fill-gold tesi-lab/eval/results/100          # aggiunge expectedResponse ai results gia' fusi
  (opz.) --probe <probe.csv>  --out <dir>  --name <testset>

Solo stdlib.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PROBE = HERE.parent / "corpus" / "data" / "scifact_full" / "probe.csv"
DEFAULT_OUT = HERE / "results"

# docid = prefisso prima di `__` (num. o alfanum. tipo MED-10/PLAIN-3). Due formati di link nell'export:
# luglio  .../Shared%20Documents/<docid>__slug.docx  ·  settembre  .../_layouts/15/Doc.aspx?sourcedoc=...&file=<docid>__slug.docx
DOCID_RE = re.compile(r"(?:/Shared%20Documents/|[?&]file=)([^/&?]+?)__", re.IGNORECASE)
CITE_RE = re.compile(r"cite([A-Za-z]{0,6}-?\d{2,})", re.IGNORECASE)  # citazione del TOOL: docid reso come "cite<docid>" (dopo lo strip dei marcatori PUA)
PUA_RE = re.compile(r"[\ue000-\uf8ff]")  # caratteri private-use = marcatori di citazione inline di Copilot Studio (avvolgono il docid: \ue200cite\ue202<docid>\ue201)
TOOLCITE_RE = re.compile("\ue200cite\ue202(.*?)\ue201")  # citazione del tool -> [docid]
NOTE_RE = re.compile(r"^[ \t]*\[\d+\]:[ \t].*\n?", re.MULTILINE)  # definizioni markdown `[n]: <url> "titolo"`: il titolo del file puo' suggerire la posizione
LINK_RE = re.compile(r"\[([^\]]*)\]\(https?://[^)\s]*(?:\s+\"[^\"]*\")?\)")  # link inline -> solo il testo visibile
BAREDOC_RE = re.compile(r"\[https?://[^\]\s]*?([^/=\]\s]+?)__[^\]\s]*\]")  # URL nudo di un documento tra [] (tool) -> [docid]
MAXQ = 500  # build_testset tronca la domanda a 500 char
QUALITY_FIELDS = ("abstention", "relevance", "completeness", "groundedness")
COMPARE_GLOB = "corpus/data/*/testsets/testset_compare_*.csv"
NO_EXPECTED = ("nfcorpus",)  # gold = ~38 abstract concatenati (~62k car.): non e' una risposta attesa, compare escluso (panoramica §6.3)


def collapse(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def qkey(s: str) -> str:
    return collapse(s)[:MAXQ]


def cited_ids(response: str) -> list[str]:
    """doc-id citati, in ordine di apparizione, deduplicati (preserva il rank).
    Riconosce sia le citazioni SharePoint (URL, grounding passivo) sia quelle del tool (`cite<docid>`).
    Prima strippa i marcatori di citazione private-use (avvolgono il docid del tool)."""
    resp = PUA_RE.sub("", response or "")
    seen, out = set(), []
    for m in list(DOCID_RE.finditer(resp)) + list(CITE_RE.finditer(resp)):
        did = m.group(1)
        if did not in seen:
            seen.add(did)
            out.append(did)
    return out


def clean_answer(response: str) -> str:
    """Risposta come la legge un utente (markdown reso): via le note `[n]: url`, link inline ridotti al testo,
    citazioni del tool rese `[docid]`; i marcatori `[n]` nel testo restano. Input del giudice esterno e dei
    fogli D3 (giudice-project.md §4.3)."""
    s = TOOLCITE_RE.sub(lambda m: f"[{m.group(1)}]", response or "")
    s = BAREDOC_RE.sub(r"[\1]", LINK_RE.sub(r"\1", PUA_RE.sub("", s)))
    return NOTE_RE.sub("", s).strip()


def load_gold(probe: Path) -> dict[str, set[str]]:
    if not probe.exists():
        return {}
    with open(probe, encoding="utf-8") as f:
        return {qkey(r["query_text"]): {g for g in r["gold_doc_ids"].split("|") if g}
                for r in csv.DictReader(f)}


def load_expected() -> dict[str, str]:
    """qkey -> expectedResponse da tutti i testset compare (domande uniche tra set e tra corpus, verificato 01/10)."""
    out: dict[str, str] = {}
    for p in sorted(HERE.parent.glob(COMPARE_GLOB)):
        if p.parts[-3].startswith(NO_EXPECTED):
            continue
        with open(p, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                out[qkey(r["question"])] = r["expectedResponse"]
    return out


def bucket(result: str, expl: str, response: str) -> str:
    """Esito per-domanda dal verdetto UI (result_1) + spiegazione (explanation_1) + risposta."""
    e = (expl or "").lower()
    r = (response or "").lower()
    if result == "Pass":
        return "pass"
    if result == "Error":
        return "judge_error"   # verdetto MANCANTE: il giudice non ha valutato (di norma throttling); la risposta agente e' spesso valida -> ricandidabile al re-run mirato
    if e.startswith("nessuna risposta"):
        if "verificato un errore" in r:
            return "error"
        if "non so come posso aiutarti" in r:
            return "fallback"
        return "soft_abstain"
    if "non basat" in e and "sulle fonti" in e:   # "non basato/basate sulle fonti" = ungrounded (il verbatim del giudice varia)
        return "ungrounded"
    if "incompleta" in e:
        return "incomplete"
    return "other_fail"


def parse_csv(csv_path: Path, gold_by_q: dict[str, set[str]],
              expected: dict[str, str] | None = None) -> tuple[list[dict], dict]:
    """Righe per-domanda + aggregato dal CSV UI (citazioni -> gold-hit; risposta attesa dai compare)."""
    expected = expected or {}
    rows: list[dict] = []
    agg = {"pass": 0, "fail": 0, "buckets": {}, "matched": 0, "gold_hit": 0, "gold_rank1": 0,
           "near_miss": 0, "no_source": 0, "abstain_with_gold": 0, "n_citations": 0}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            resp = r.get("actualResponse") or ""
            result = (r.get("result_1") or "").strip()
            b = bucket(result, r.get("explanation_1") or "", resp)
            cids = cited_ids(resp)
            agg["n_citations"] += len(cids)
            agg["pass" if b == "pass" else "fail"] += 1
            agg["buckets"][b] = agg["buckets"].get(b, 0) + 1

            gold = sorted(gold_by_q.get(qkey(r.get("question", "")), set()))
            ranks = [i + 1 for i, c in enumerate(cids) if c in set(gold)]
            hit = bool(ranks)
            gold_rank = min(ranks) if ranks else None
            if gold:
                agg["matched"] += 1
                if hit:
                    agg["gold_hit"] += 1
                    if gold_rank == 1:
                        agg["gold_rank1"] += 1
                    if b in ("soft_abstain", "fallback", "error"):
                        agg["abstain_with_gold"] += 1
                elif cids:
                    agg["near_miss"] += 1
                else:
                    agg["no_source"] += 1
            rows.append({
                "conversationId": r.get("conversationId", ""),
                "question": r.get("question", ""),
                "expectedResponse": r.get("expectedResponse") or expected.get(qkey(r.get("question", "")), ""),
                "answer": resp,
                "explanation": r.get("explanation_1", ""),
                "status": result or ("Pass" if b == "pass" else "Fail"),
                "bucket": b, "cited": cids, "gold": gold, "gold_hit": hit, "gold_rank": gold_rank,
                "n_citations": len(cids),
            })
    return rows, agg


def parse_run(run_path: Path) -> dict:
    """Aggregato + per-case dei punteggi strutturati dal run.json REST.
    Con PIU' metodi di eval sullo stesso run (es. General quality + Tool usage = tipo `CapabilityUse`)
    ogni caso ha piu' metriche: pass/fail/fields di riga contano SOLO la metrica di *qualita'*
    (GeneralQuality, quella coi campi Yes/No/NA) -> n = n. test case, NON n×metodi. Gli altri
    metodi restano aggregati per-tipo in `by_metric` (es. la tool-usage rate)."""
    d = json.loads(run_path.read_text(encoding="utf-8"))
    cases = d.get("testCasesResults") or []
    out = {"run_id": d.get("id"), "name": d.get("name"), "state": d.get("state"),
           "total": d.get("totalTestCases") or len(cases), "pass": 0, "fail": 0, "errors": 0,
           "fields": {k: {} for k in QUALITY_FIELDS}, "by_metric": {}, "scores": {}, "cases": []}
    saw_quality = False
    for c in cases:
        case = {"testCaseId": c.get("testCaseId"), "state": c.get("state"), "metrics": []}
        for m in c.get("metricsResults") or []:
            res = m.get("result") or {}
            st = str(res.get("status") or "").lower()
            data = res.get("data") or {}
            bucket = "pass" if st == "pass" else "fail" if st == "fail" else \
                     ("errors" if (st == "error" or res.get("errorReason")) else None)
            bm = out["by_metric"].setdefault(m.get("type") or "?", {"pass": 0, "fail": 0, "errors": 0})
            if bucket:
                bm[bucket] += 1
            if "score" in data:   # score PER METODO (CompareMeaning 0-100 ordinale · TextSimilarity 0-1): scale diverse -> mai mescolarli
                try:
                    out["scores"].setdefault(m.get("type") or "?", []).append(float(data["score"]))
                except (TypeError, ValueError):
                    pass
            if any(k in QUALITY_FIELDS for k in data):   # metrica di QUALITA' (GeneralQuality) = il conteggio di riga
                saw_quality = True
                if bucket:
                    out[bucket] += 1
                for k, v in data.items():
                    if k in out["fields"]:
                        out["fields"][k][str(v)] = out["fields"][k].get(str(v), 0) + 1
            case["metrics"].append({"type": m.get("type"), "status": res.get("status"),
                                    "data": res.get("data"), "aiResultReason": res.get("aiResultReason")})
        out["cases"].append(case)
    out["primary_metric"] = "GeneralQuality" if saw_quality else next(iter(out["by_metric"]), None)
    if out["pass"] + out["fail"] + out["errors"] == 0 and out["by_metric"]:  # nessuna metrica di qualita' (es. solo CompareMeaning) -> 1° tipo
        first = next(iter(out["by_metric"].values()))
        out["pass"], out["fail"], out["errors"] = first["pass"], first["fail"], first["errors"]
    return out


def print_summary(agent: str, n: int, csv_agg: dict, rest: dict | None) -> None:
    def pct(x, tot):
        return f"{100 * x / tot:.0f}%" if tot else "-"

    print(f"\n=== {agent}  ({n} domande) ===")
    if csv_agg:
        print(f"[CSV] Pass {csv_agg['pass']} · Fail {csv_agg['fail']}  ({pct(csv_agg['pass'], n)} pass)")
        if csv_agg["buckets"]:
            print("      esiti: " + " · ".join(f"{k}={v}" for k, v in sorted(csv_agg["buckets"].items())))
        m = csv_agg["matched"]
        if m:
            print(f"[gold] citato {csv_agg['gold_hit']}/{m} ({pct(csv_agg['gold_hit'], m)}) · "
                  f"rank-1 {csv_agg['gold_rank1']} · near-miss {csv_agg['near_miss']} · no-source {csv_agg['no_source']} · "
                  f"astensioni-con-gold {csv_agg['abstain_with_gold']}")
        print(f"      citazioni medie/risposta {csv_agg['n_citations'] / n:.2f}" if n else "")
    else:
        print("[CSV] (assente — solo REST; gold-hit da aggiungere con l'export CSV UI)")
    if rest:
        extra = f" · error {rest['errors']}" if rest.get("errors") else ""
        print(f"[REST] Pass {rest['pass']} · Fail {rest['fail']}{extra}   (run {rest.get('state')}, {rest.get('total')} casi)")
        for k in QUALITY_FIELDS:
            if rest["fields"][k]:
                print(f"       {k}: " + " · ".join(f"{val}={c}" for val, c in sorted(rest['fields'][k].items())))
        if rest.get("scores"):   # score PER METODO: CompareMeaning 0-100 (ordinale) · TextSimilarity 0-1 (mai mediare insieme)
            for mt, vals in rest["scores"].items():
                if not vals:
                    continue
                mean = sum(vals) / len(vals)
                uniq = sorted(set(vals))
                detail = ("dist " + " · ".join(f"{v:g}={vals.count(v)}" for v in uniq)) if len(uniq) <= 6 \
                    else f"range {min(vals):g}–{max(vals):g}"
                scale = "/100" if max(vals) > 1 else ""
                print(f"       [{mt}] score medio {mean:.3g}{scale} (n={len(vals)}) · {detail}")
        primary = rest.get("primary_metric")
        for mt, mv in (rest.get("by_metric") or {}).items():   # altri metodi (es. CapabilityUse = Tool usage); salta il primario (gia' in [REST])
            if mt != primary and (mv["pass"] or mv["fail"] or mv["errors"]):
                pct = f"{100 * mv['pass'] / (mv['pass'] + mv['fail']):.0f}%" if (mv['pass'] + mv['fail']) else "-"
                print(f"       [{mt}] Pass {mv['pass']} · Fail {mv['fail']} ({pct})" + (f" · error {mv['errors']}" if mv['errors'] else ""))


def fuse(agent, csv, run, probe, name=None, out=DEFAULT_OUT):
    """Fonde CSV export UI + run.json REST -> <out>/results_<agent>.json.
    Con `csv=None` scrive il record SOLO-REST (gold-hit assente, da aggiungere poi con l'export CSV).
    Ritorna (out_file, n, csv_agg, rest). Riusata da run_eval.py/run_batch.py per l'automazione."""
    rows: list[dict] = []
    csv_agg = None
    if csv:
        csv_path = Path(csv)
        if not csv_path.exists():
            raise SystemExit(f"CSV non trovato: {csv_path}")
        probe_path = Path(probe)
        if not probe_path.exists():
            print(f"[ATTENZIONE] probe NON trovato: {probe_path}\n"
                  f"             -> gold-hit sara' 0 (matched=0). Dalla cartella eval/ passa un path valido,\n"
                  f"             es.: --probe ../corpus/data/fiqa_slice/probe.csv", flush=True)
        gold_by_q = load_gold(probe_path)
        rows, csv_agg = parse_csv(csv_path, gold_by_q, load_expected())
    rest = parse_run(Path(run)) if run else None
    n = len(rows) if rows else ((rest.get("total") or rest["pass"] + rest["fail"]) if rest else 0)
    if csv_agg and rest and rest["fail"] + rest["pass"] and rest["fail"] + rest["pass"] != len(rows):
        print(f"[warn] CSV ({len(rows)}) e run.json ({rest['pass'] + rest['fail']}) hanno n° test case diversi "
              "(stessa run?). Le righe per-domanda vengono dal CSV; i punteggi REST restano aggregati.")
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^0-9A-Za-z._-]+", "_", agent)
    out_file = out_dir / f"results_{safe}.json"
    result = {"agent": agent, "testset": name or (rest or {}).get("name"), "n": n,
              "csv": csv_agg, "rest": rest, "rows": rows}
    out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_file, n, csv_agg, rest


def fill_gold(results_dir: Path) -> None:
    """Aggiunge expectedResponse (dai compare) alle righe dei results_*.json gia' fusi. Tocca solo i campi vuoti."""
    expected = load_expected()
    for p in sorted(Path(results_dir).glob("results_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        rows = d.get("rows") or []
        n = 0
        for r in rows:
            if not r.get("expectedResponse"):
                g = expected.get(qkey(r.get("question", "")))
                if g:
                    r["expectedResponse"] = g
                    n += 1
        if n:
            p.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{p.name}: expectedResponse inseriti {n}/{len(rows)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Risultati per-agente di un test Agent Evaluation (CSV UI + run.json REST).")
    ap.add_argument("--fill-gold", metavar="DIR", help="solo: aggiunge expectedResponse ai results_*.json gia' fusi in DIR")
    ap.add_argument("--agent", help="nome agente/variante (es. v01_scifact) — nel nome file di output")
    ap.add_argument("--csv", help="CSV export UI (question/actualResponse/result_1/explanation_1)")
    ap.add_argument("--run", help="run.json della REST (opzionale, aggiunge i punteggi strutturati)")
    ap.add_argument("--probe", default=str(DEFAULT_PROBE), help="probe.csv (query_text + gold_doc_ids)")
    ap.add_argument("--name", help="nome del test set (default: da run.json se presente)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="cartella di output (default tesi-lab/eval/results)")
    a = ap.parse_args()
    if a.fill_gold:
        fill_gold(Path(a.fill_gold))
        return
    if not (a.agent and a.csv):
        ap.error("servono --agent e --csv (oppure --fill-gold DIR)")
    out_file, n, csv_agg, rest = fuse(a.agent, a.csv, a.run, a.probe, name=a.name, out=a.out)
    print_summary(a.agent, n, csv_agg, rest)
    print(f"\n[fatto] -> {out_file}")


if __name__ == "__main__":
    main()
