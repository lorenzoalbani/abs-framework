#!/usr/bin/env python3
"""azure_fuse.py — risultati per-agente dell'arm AZURE (fonde qualita' + gold-hit da probe_azure).

Perche' separato da results.py: sull'arm azure le citazioni escono ANONIME ("Citation-1"/"[1]") ->
il gold-hit NON viene dalle citazioni (come nel managed, §7.3) ma da probe_azure (re-query dell'indice,
§7.3-ter). La QUALITA' (punteggi REST + verdetti/esiti dal CSV) e' IDENTICA al managed -> si riusano
gli helper di results.py (parse_run, bucket, qkey) senza toccare il path managed che funziona.

  gold-hit AZURE = probe_azure/<index>.json (recall@10 dell'indice sulla domanda) = per-INDICE, non
  per-agente -> i 3 modelli sullo stesso indice condividono lo stesso gold-hit; la differenza tra modelli
  sta nella qualita' della risposta e in `astensioni-con-gold` (astiene pur avendo il gold recuperato?).

Pipeline per agente:
  variants.csv (variant -> index_id)  +  results/probe_azure/<index>.json (gold-hit, key=qkey)
  +  run_<v>_<tag>_*.json (REST)  +  Valuta_<v>_<tag>_*.csv (risposta+verdetto)
  ->  results/<tag>/results_<v>_<tag>.json   (schema compatibile col managed: agent/testset/n/csv/rest/rows)

Output-locale (nessuna chiamata Azure/tenant). Solo stdlib.

USO:
  python eval/azure_fuse.py --all --tag 100/azure                 # tutti gli agenti azure del passaggio
  python eval/azure_fuse.py --agent v08 --tag 100/azure           # 1 agente (trova run+csv+indice da soli)
  (opz.) --csv <file> --run <file> --index <id> --dir <cartella>
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent / "matrix" / "variants.csv"
RESULTS_DIR = HERE / "results"
PROBE_DIR = RESULTS_DIR / "probe_azure"

sys.path.insert(0, str(HERE))
from results import qkey, bucket, parse_run, load_expected, QUALITY_FIELDS   # stessi helper del managed (join + verdetti + REST + risposta attesa)

ABSTAIN_BUCKETS = {"soft_abstain", "fallback", "error"}   # come il managed: esiti di astensione/errore-agente
ANON_CITE_RE = re.compile(r"\[\d+\]")   # marcatori di citazione anonimi azure ([1],[2]…) — solo per conteggio


# --- mappe da variants.csv ----------------------------------------------------
def variant_index_map() -> dict[str, str]:
    """variant_id -> index_id (solo righe azure con index_id)."""
    m = {}
    with VARIANTS.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("retrieval_config") == "azure_index" and r.get("index_id"):
                m[r["variant_id"]] = r["index_id"]
    return m


def load_probe_index(index_id: str) -> dict:
    """per_query del probe (qkey -> {gold, gold_rank, hit@k, docs}) per un indice."""
    p = PROBE_DIR / f"{index_id}.json"
    if not p.exists():
        raise SystemExit(f"[ERRORE] manca il probe: {p}\n  lancia prima:  python probe_azure.py --only {index_id}")
    return json.loads(p.read_text(encoding="utf-8")).get("per_query", {})


# --- localizzazione file (robusta ai vari naming dell'export UI) --------------
# La cartella results/<tag>/ E' gia' lo scope del passaggio -> basta agganciare la VARIANTE.
# Gestisce: run_<v>_<tag>_<hex>.json (batch) · run_<v>_<tag>.json (fetch) ·
#           Valuta_<v>_<tag>_<hex>.csv  e  "Valuta tlab<v> <tag> ... .csv[.csv]" (export UI).
VAR_RE = re.compile(r"(?:tlab)?(v\d{2})(?![0-9])", re.I)   # v08 o tlabv08 (2 cifre), non seguito da altra cifra


def _variant_of(name: str) -> str | None:
    m = VAR_RE.search(name)
    return m.group(1).lower() if m else None


def find_run(variant: str, wd: Path) -> Path | None:
    c = [p for p in wd.glob("run_*.json") if _variant_of(p.name) == variant]
    return max(c, key=lambda p: p.stat().st_mtime) if c else None


def find_csv(variant: str, wd: Path) -> Path | None:
    c = [p for p in wd.glob("*.csv") if _variant_of(p.name) == variant]
    return max(c, key=lambda p: p.stat().st_mtime) if c else None


def discover_variants(wd: Path) -> list[str]:
    vs = {v for p in (list(wd.glob("*.csv")) + list(wd.glob("run_*.json")))
          if (v := _variant_of(p.name))}
    return sorted(vs, key=lambda x: int(x[1:]))


# --- fusione di un agente -----------------------------------------------------
def parse_csv_azure(csv_path: Path, per_q: dict) -> tuple[list[dict], dict]:
    """Righe per-domanda dal CSV (risposta+verdetto) + gold-hit AGGANCIATO da probe_azure (per qkey)."""
    rows: list[dict] = []
    agg = {"pass": 0, "fail": 0, "buckets": {}, "matched": 0, "gold_hit": 0, "gold_rank1": 0,
           "retr_miss": 0, "abstain_with_gold": 0, "n_anon_cite": 0, "no_probe": 0,
           "gold_source": "probe_azure"}
    expected = load_expected()
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        lines = f.readlines()
    start = 0   # salta il preambolo ("# Test set name:" / "# Test methods:") che alcuni export mettono prima dell'header
    while start < len(lines) and lines[start].lstrip().lstrip('"').startswith("#"):
        start += 1
    reader = csv.DictReader(lines[start:])   # NB: filtro solo le righe di TESTA (i `#` interni al markdown delle risposte restano)
    if not reader.fieldnames or "result_1" not in reader.fieldnames or "actualResponse" not in reader.fieldnames:
        print(f"      [warn] {csv_path.name}: header {reader.fieldnames} - non e' un export di RISULTATI "
              f"(manca result_1/actualResponse; sembra un test set) -> CSV ignorato, solo-REST")
        return [], None
    for r in reader:
        resp = r.get("actualResponse") or ""
        result = (r.get("result_1") or "").strip()
        b = bucket(result, r.get("explanation_1") or "", resp)
        agg["pass" if b == "pass" else "fail"] += 1
        agg["buckets"][b] = agg["buckets"].get(b, 0) + 1
        n_anon = len(ANON_CITE_RE.findall(resp))
        agg["n_anon_cite"] += n_anon

        pq = per_q.get(qkey(r.get("question", "")))
        if pq is None:
            agg["no_probe"] += 1
            pq = {}
        gold = pq.get("gold", [])
        gold_rank = pq.get("gold_rank")
        hit = bool(pq.get("hit@10"))   # gold nei top-10 doc recuperati dall'indice (recall@10)
        if gold:
            agg["matched"] += 1
            if hit:
                agg["gold_hit"] += 1
                if gold_rank == 1:
                    agg["gold_rank1"] += 1
                if b in ABSTAIN_BUCKETS:
                    agg["abstain_with_gold"] += 1
            else:
                agg["retr_miss"] += 1
        rows.append({
            "conversationId": r.get("conversationId", ""),
            "question": r.get("question", ""),
            "expectedResponse": r.get("expectedResponse") or expected.get(qkey(r.get("question", "")), ""),
            "answer": resp,
            "explanation": r.get("explanation_1", ""),
            "status": result or ("Pass" if b == "pass" else "Fail"),
            "bucket": b, "gold": gold, "gold_hit": hit, "gold_rank": gold_rank,
            "retrieved": pq.get("docs", []), "n_anon_cite": n_anon, "gold_source": "probe_azure",
        })
    return rows, agg


def fuse_azure(v, csv_path, run_path, index_id, per_q, out_dir: Path, tag: str):
    rows, csv_agg = (parse_csv_azure(csv_path, per_q) if csv_path else ([], None))
    rest = parse_run(run_path) if run_path else None
    n = len(rows) if rows else ((rest.get("total") or rest["pass"] + rest["fail"]) if rest else 0)
    tagsuf = re.sub(r"[\\/]+", "_", tag) if tag else ""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"results_{v}_{tagsuf}.json"
    result = {"agent": v, "arm": "azure", "index": index_id, "corpus": "scifact",
              "testset": (rest or {}).get("name"), "n": n,
              "csv": csv_agg, "rest": rest, "rows": rows}
    out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_file, n, csv_agg, rest


def print_summary_azure(v, index_id, n, csv_agg, rest):
    pc = lambda x, t: f"{100 * x / t:.0f}%" if t else "-"   # noqa: E731
    print(f"\n=== {v}  [{index_id}]  ({n} domande) ===")
    if csv_agg:
        print(f"[CSV] Pass {csv_agg['pass']} · Fail {csv_agg['fail']}  ({pc(csv_agg['pass'], n)} pass)")
        if csv_agg["buckets"]:
            print("      esiti: " + " · ".join(f"{k}={c}" for k, c in sorted(csv_agg["buckets"].items())))
        m = csv_agg["matched"]
        if m:
            print(f"[gold@probe] recuperato {csv_agg['gold_hit']}/{m} ({pc(csv_agg['gold_hit'], m)}) · "
                  f"rank-1 {csv_agg['gold_rank1']} · retr-miss {csv_agg['retr_miss']} · "
                  f"astensioni-con-gold {csv_agg['abstain_with_gold']}")
        if csv_agg["no_probe"]:
            print(f"      [warn] {csv_agg['no_probe']} domande senza match nel probe (join qkey?)")
    else:
        print("[CSV] (assente — solo REST; gold-hit non agganciabile senza le domande)")
    if rest:
        extra = f" · error {rest['errors']}" if rest.get("errors") else ""
        print(f"[REST] Pass {rest['pass']} · Fail {rest['fail']}{extra}  (run {rest.get('state')}, {rest.get('total')} casi)")
        for k in QUALITY_FIELDS:
            if rest["fields"][k]:
                print(f"       {k}: " + " · ".join(f"{val}={c}" for val, c in sorted(rest["fields"][k].items())))
    else:
        print("[REST] (assente)")


# --- main ---------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Fusione risultati arm AZURE (qualita' + gold-hit da probe_azure).")
    ap.add_argument("--agent", help="una variante (es. v08)")
    ap.add_argument("--all", action="store_true", help="tutte le varianti azure trovate nella cartella del passaggio")
    ap.add_argument("--tag", default="100/azure", help="passaggio (default 100/azure) -> cartella results/<tag>/")
    ap.add_argument("--dir", help="cartella dei run/CSV (default results/<tag>)")
    ap.add_argument("--csv", help="override: CSV di UN agente")
    ap.add_argument("--run", help="override: run.json di UN agente")
    ap.add_argument("--index", help="override: index_id (default da variants.csv)")
    a = ap.parse_args()

    tag = a.tag
    wd = Path(a.dir) if a.dir else RESULTS_DIR / tag
    if not wd.exists():
        sys.exit(f"[ERRORE] cartella non trovata: {wd}")
    vmap = variant_index_map()

    if a.all:
        variants = discover_variants(wd)
    elif a.agent:
        variants = [a.agent]
    else:
        sys.exit("Specifica --agent <v> oppure --all.")
    if not variants:
        sys.exit(f"[ERRORE] nessuna variante azure trovata in {wd} per il tag '{tag}'.")

    print(f"[i] {len(variants)} agenti · tag '{tag}' · cartella {wd}")
    probe_cache: dict[str, dict] = {}
    summary = []
    for v in variants:
        index_id = a.index or vmap.get(v)
        if not index_id:
            print(f"[skip] {v}: nessun index_id in variants.csv (non azure?)")
            continue
        per_q = probe_cache.get(index_id) or probe_cache.setdefault(index_id, load_probe_index(index_id))
        csv_path = Path(a.csv) if a.csv else find_csv(v, wd)
        run_path = Path(a.run) if a.run else find_run(v, wd)
        if not csv_path and not run_path:
            print(f"[skip] {v}: né CSV né run in {wd}")
            continue
        out_file, n, csv_agg, rest = fuse_azure(v, csv_path, run_path, index_id, per_q, wd, tag)
        print_summary_azure(v, index_id, n, csv_agg, rest)
        print(f"[fuso] -> {out_file.name}  (csv={'sì' if csv_agg else 'no'}, rest={'sì' if rest else 'no'})")
        summary.append((v, index_id, n, csv_agg, rest))

    if len(summary) > 1:
        print(f"\n{'agente':6} {'indice':26} {'pass%':>6} {'gold@probe':>11} {'astGold':>8}")
        for v, idx, n, cs, rs in summary:
            passp = f"{100 * cs['pass'] / n:.0f}%" if (cs and n) else (f"{100 * rs['pass'] / (rs['pass'] + rs['fail']):.0f}%" if rs and (rs['pass'] + rs['fail']) else "-")
            goldp = f"{cs['gold_hit']}/{cs['matched']}" if cs and cs["matched"] else "-"
            astg = str(cs["abstain_with_gold"]) if cs else "-"
            print(f"{v:6} {idx:26} {passp:>6} {goldp:>11} {astg:>8}")
    print(f"\n[FATTO] {len(summary)} results in {wd}")


if __name__ == "__main__":
    main()
