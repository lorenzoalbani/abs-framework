#!/usr/bin/env python3
"""run_batch.py — orchestratore NOTTURNO degli Agent Evaluation (managed) via Power Platform REST.

Scopo: lanciare/pescare gli eval in sequenza SENZA babysitting (sfruttare la notte). Per ogni
agente managed decide da solo:
  - REUSE   se esiste gia' una run completa server-side (backfill REST, zero quota);
  - ATTACH  se una run e' in corso (la segue fino a fine);
  - LAUNCH  se non c'e' nessuna run (POST testsets/{id}/run) — testset auto-risolto (1 per bot).
Poi salva run.json e FONDE col CSV (gold-hit) se l'export e' gia' in results/, altrimenti scrive
il record SOLO-REST (gold-hit da aggiungere la mattina con l'export CSV UI). Ledger JSONL = ripresa.

Sequenziale di proposito: la quota env (Developer 200 RPH) e' il collo di bottiglia — il parallelo
non aiuta e scatena i judge-error a freddo (F7). Auth = device-code CACHATO (prompt 1 volta, poi
refresh silenzioso: run_eval.get_token) → gira unattended per ore.

INPUT (nessun ID a mano):
  - eval/eval_config.json   env / connection / client_id / tenant  (git-ignored)
  - driver/run-log.csv      botId per variante = ultimo `bind ok  guid=…`
  - matrix/variants.csv     agenti managed (retrieval_config=managed_url) + corpus
  - results/*.csv           export UI (per il gold-hit, se gia' scaricato)

USO tipico (di notte, in un terminale che resta aperto):
  python tesi-lab/eval/run_batch.py                 # tutti i managed non ancora completi (REST)
  python tesi-lab/eval/run_batch.py --dry-run       # mostra il piano, non tocca il tenant
  python tesi-lab/eval/run_batch.py --only v43,v44  # sottoinsieme
  python tesi-lab/eval/run_batch.py --corpus nfcorpus --max 8
  python tesi-lab/eval/run_batch.py --backfill      # SOLO pesca REST per i results con rest=null
  python tesi-lab/eval/run_batch.py --force-run     # lancia run NUOVE anche se ne esiste una completa
  python tesi-lab/eval/run_batch.py --only v01,v44 --testset 200      # 2o passaggio (100 domande "200") -> results/200/
  python tesi-lab/eval/run_batch.py --only v04,v41,v51 --list-testsets # elenca i testset reali (displayName) + botId ed esce

MODALITA' GUIDA: lo lanci TU (tocca il tenant). Solo stdlib. Il primo giro puo' chiedere UNA volta
l'accesso Entra (device-code); dopo e' silenzioso finche' il refresh-token e' valido (~90gg).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import results
import run_eval as R

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
RUNLOG = LAB / "driver" / "run-log.csv"
VARIANTS = LAB / "matrix" / "variants.csv"
DATA = LAB / "corpus" / "data"
RESULTS_DIR = R.RESULTS_DIR
LEDGER = RESULTS_DIR / "batch_ledger.jsonl"

GUID_RE = re.compile(r"guid=([0-9a-fA-F-]{36})")
DONE_STATES = {"completed", "succeeded"}
FAIL_STATES = {"failed", "error", "canceled", "cancelled"}


def bot_map() -> dict[str, str]:
    """variant -> botId, dall'ultimo `bind ok  guid=…` in run-log.csv (l'ultimo vince = quello vivo)."""
    out: dict[str, str] = {}
    if not RUNLOG.exists():
        return out
    with open(RUNLOG, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("stage") == "bind" and r.get("status") == "ok":
                m = GUID_RE.search(r.get("detail", ""))
                if m:
                    out[r["variant"]] = m.group(1)
    return out


def select_variants(corpus_filter: str | None = None, phase: str = "native") -> list[dict]:
    """Righe da variants.csv per phase (native=managed_url · azure=azure_index · all=entrambi), opz. per corpus."""
    want = {"native": {"managed_url"}, "azure": {"azure_index"},
            "all": {"managed_url", "azure_index"}}[phase]
    rows: list[dict] = []
    with open(VARIANTS, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("retrieval_config") not in want:
                continue
            if corpus_filter and r.get("corpus") != corpus_filter:
                continue
            rows.append(r)
    return rows


def run_done(variant: str, tag: str | None, out_dir: Path) -> bool:
    """--run-only: un run_<variant>[_<tag>]_*.json in out_dir = agente gia' fatto (resume senza results)."""
    suf = f"_{re.sub(r'[\\/]+', '_', tag)}" if tag else ""
    return any(out_dir.glob(f"run_{variant}{suf}_*.json"))


def probe_for(corpus: str) -> str:
    """probe.csv del corpus: prova <c>_full, poi <c>_slice, poi <c>."""
    for name in (f"{corpus}_full", f"{corpus}_slice", corpus):
        p = DATA / name / "probe.csv"
        if p.exists():
            return str(p)
    return str(DATA / f"{corpus}_full" / "probe.csv")  # fallback (fuse avvisa se manca)


def find_csv(variant: str) -> Path | None:
    """L'export CSV UI piu' recente per la variante (match su 'tlabvNN' / 'tlab vNN'; NN zero-padded)."""
    n = variant.lstrip("v")
    keys = (f"tlabv{n}", f"tlab v{n}")
    cands = [p for p in RESULTS_DIR.glob("*.csv") if any(k in p.name.lower() for k in keys)]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def is_complete(variant: str, out_dir: Path = RESULTS_DIR) -> bool:
    """Un results_<variant>*.json con campo REST valorizzato in out_dir = agente gia' fatto (skip).
    out_dir = results/<tag>/ per un passaggio taggato -> resumabilita' del singolo passaggio (es. compare)."""
    for p in list(out_dir.glob(f"results_{variant}_*.json")) + [out_dir / f"results_{variant}.json"]:
        if p.exists():
            try:
                if json.loads(p.read_text(encoding="utf-8")).get("rest"):
                    return True
            except (OSError, ValueError):
                pass
    return False


def has_null_rest(variant: str, out_dir: Path = RESULTS_DIR) -> bool:
    """Esiste un results_<variant>*.json col campo REST = null in out_dir (candidato al backfill)."""
    for p in list(out_dir.glob(f"results_{variant}_*.json")) + [out_dir / f"results_{variant}.json"]:
        if p.exists():
            try:
                if json.loads(p.read_text(encoding="utf-8")).get("rest") is None:
                    return True
            except (OSError, ValueError):
                pass
    return False


def pick_testset(sets: list[dict], variant: str) -> dict | None:
    n = variant.lstrip("v")
    for s in sets:
        dn = (s.get("displayName") or "").lower()
        if f"tlabv{n}" in dn or f"tlab v{n}" in dn:
            return s
    return None


def log_ledger(variant: str, bot: str, action: str, run_id, state, n, errors=None) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "variant": variant, "bot": bot,
           "action": action, "runId": run_id, "state": state, "n": n, "errors": errors}
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def count_errors(d: dict) -> int:
    """Verdetti 'error' del giudice nel run.json REST (case.state='Error' / result.status='Error' / errorReason).
    NON sono Fail di qualita' (cold-start del giudice, F7) → base per la soglia di ri-lancio a caldo."""
    n = 0
    for c in d.get("testCasesResults") or []:
        if str(c.get("state") or "").lower() == "error" or any(
                str((m.get("result") or {}).get("status") or "").lower() == "error"
                or (m.get("result") or {}).get("errorReason")
                for m in c.get("metricsResults") or []):
            n += 1
    return n


def resolve_testset(env: str, bot: str, ver: str, tok: str, variant: str, testset_name):
    """Il test set del bot (1 per bot). Ritorna (ts|None, motivo_errore|None)."""
    sets = [s for s in R.list_testsets(env, bot, ver, tok) if s.get("state") in (None, "Active")]
    if testset_name:
        key = testset_name.lower()  # match per SOTTOSTRINGA: un solo --testset (es. '200') seleziona il set giusto di OGNI agente
        matched = [s for s in sets if key in (s.get("displayName") or "").lower()]
        if not matched:  # NIENTE fallback silenzioso al set1: se manca il '200', SKIP esplicito (non mischiare i passaggi)
            names = ", ".join(s.get("displayName", "?") for s in sets) or "nessuno"
            return None, f"nessun test set con '{testset_name}' nel displayName (presenti: {names})"
        sets = matched
    if not sets:
        return None, "nessun test set importato per il bot"
    if len(sets) == 1:
        return sets[0], None
    ts = pick_testset(sets, variant)
    if ts:
        return ts, None
    return None, f"{len(sets)} test set ambigui ({', '.join(s.get('displayName', '?') for s in sets)}) — passa --testset"


def launch_run(env: str, bot: str, ver: str, tokfn, connection: str, variant: str, a):
    """Risolve il testset e fa POST run. Ritorna (runId|None, motivo_errore|None)."""
    ts, err = resolve_testset(env, bot, ver, tokfn(), variant, a.testset)
    if not ts:
        return None, err
    run_id = R.start_run(env, bot, ver, tokfn(), ts["id"], connection)
    print(f"[launch] nuova run {run_id} su testset '{ts.get('displayName')}'")
    return run_id, None


def process(v: str, corpus: str, bot: str, env: str, connection: str, ver: str,
            tokfn, a) -> None:
    """Un agente: reuse / attach / launch → poll → [ri-lancio se troppi error] → run.json → fuse → ledger."""
    runs = R.list_runs(env, bot, ver, tokfn())
    latest = R.latest_run(runs)
    state = str((latest or {}).get("state") or "").lower()

    # con --testset (passaggio dedicato, es. compare/200) la "latest run" puo' essere di un ALTRO testset
    # (reuse/attach guardano solo la piu' recente, non il testset) -> si LANCIA il testset richiesto invece di
    # riusare per errore la run di un altro passaggio. --force-run ha lo stesso effetto. (Il backfill resta un fetch.)
    force_launch = (a.force_run or bool(a.testset)) and not a.backfill

    if latest and state in DONE_STATES and not force_launch:
        run_id, action = latest.get("id"), "reuse"
        print(f"[reuse] run completa {run_id} ({str(latest.get('startTime'))[:19]}) — zero quota")
    elif latest and state and state not in FAIL_STATES and not force_launch:
        run_id, action = latest.get("id"), "attach"
        print(f"[attach] run in corso {run_id} (stato={state}) — la seguo")
    elif a.backfill:
        print(f"[skip] {v}: nessuna run da pescare (backfill) — serve un LAUNCH")
        return log_ledger(v, bot, "skip-backfill-norun", None, None, None)
    else:
        run_id, err = launch_run(env, bot, ver, tokfn, connection, v, a)
        if not run_id:
            print(f"[skip] {v}: {err}")
            return log_ledger(v, bot, "skip-no-testset", None, None, None)
        action = "launch"

    print("[polling] …", flush=True)
    d = R.poll(env, bot, ver, tokfn(), run_id, a.poll, a.timeout, token_fn=tokfn)

    # soglia judge-error (F7 cold-start): se una run (pescata o appena finita) ha troppi 'error' → ri-lancio a caldo
    errs = count_errors(d)
    attempts = 0
    while errs > a.max_errors and attempts < a.error_retries and not a.backfill:
        attempts += 1
        print(f"[re-run] {v}: {errs} verdetti 'error' > {a.max_errors} → rilancio a caldo ({attempts}/{a.error_retries})", flush=True)
        new_id, err = launch_run(env, bot, ver, tokfn, connection, v, a)
        if not new_id:
            print(f"[re-run] {v}: impossibile rilanciare ({err}) — tengo la run precedente")
            break
        run_id, action = new_id, "relaunch"
        d = R.poll(env, bot, ver, tokfn(), run_id, a.poll, a.timeout, token_fn=tokfn)
        errs = count_errors(d)
    if errs > a.max_errors:
        print(f"[warn] {v}: ancora {errs} 'error' dopo {attempts} ri-lanci — tengo l'ultima run", flush=True)

    tagsuf = re.sub(r"[\\/]+", "_", a.tag) if a.tag else ""   # nel NOME FILE niente separatori di path
    tag = f"_{tagsuf}" if tagsuf else ""
    out_dir = RESULTS_DIR / a.tag if a.tag else RESULTS_DIR  # nella CARTELLA il path completo (es. '100/azure' -> results/100/azure/)
    if getattr(a, "n", 1) > 1:      # --n (pass^k): una sottocartella per agente -> results/<tag>/<v>_pass_k/ (tiene le N prove insieme)
        out_dir = out_dir / f"{v}_pass_k"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_path = out_dir / f"run_{v}{tag}_{str(d.get('id') or run_id)[:8]}.json"
    run_path.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")

    if a.run_only:   # azure: solo il run.json (REST); il gold-hit lo mette probe_azure -> niente fuse qui
        print(f"[run-only] -> {run_path}  (niente results; gold-hit via probe_azure)", flush=True)
        return log_ledger(v, bot, action, str(d.get("id") or run_id), str(d.get("state")), None, errs)

    # dopo un ri-lancio (o su un passaggio taggato, es. 200) il CSV in results/ e' quello del set1 (stale/mismatch)
    # → solo-REST ora; il gold-hit lo rifondi la mattina con l'export CSV del set giusto
    csvf = None if (action == "relaunch" or a.tag) else find_csv(v)
    agent = f"{v}_{corpus}{tag}"
    out_file, n, csv_agg, rest = results.fuse(
        agent, str(csvf) if csvf else None, run_path, probe_for(corpus), name=d.get("name"), out=out_dir)
    results.print_summary(agent, n, csv_agg, rest)
    print(f"[fuso] -> {out_file}  (csv={'sì' if csvf else 'no → solo REST'}, error={errs})", flush=True)
    log_ledger(v, bot, action, str(d.get("id") or run_id), str(d.get("state")), n, errs)


def main() -> None:
    ap = argparse.ArgumentParser(description="Orchestratore notturno degli Agent Evaluation managed (REST).")
    ap.add_argument("--only", help="sottoinsieme di varianti (es. v43,v44,v48)")
    ap.add_argument("--corpus", choices=("scifact", "fiqa", "nfcorpus"), help="filtra per corpus")
    ap.add_argument("--max", type=int, help="processa al massimo N agenti (budget quota della notte)")
    ap.add_argument("--n", type=int, default=1, help="ripeti l'INTERO batch N volte (pass^k: N prove ripetute per agente). "
                    "Con N>1 l'output di ogni agente va in una sottocartella dedicata results/<tag>/<variant>/ "
                    "(le N prove tenute insieme). Da usare con --only.")
    ap.add_argument("--force", action="store_true", help="riprocessa anche gli agenti gia' completi (REST presente)")
    ap.add_argument("--force-run", action="store_true", help="lancia una run NUOVA anche se ne esiste una completa (usa quota)")
    ap.add_argument("--backfill", action="store_true", help="SOLO pesca REST per i results con rest=null (nessun launch, zero quota)")
    ap.add_argument("--max-errors", type=int, default=4, help="se una run finisce con PIU' di N verdetti 'error' "
                    "(judge cold-start, F7) -> ri-lancio a caldo (default 4)")
    ap.add_argument("--error-retries", type=int, default=2, help="ri-lanci massimi per la soglia --max-errors (default 2)")
    ap.add_argument("--dry-run", action="store_true", help="mostra il piano ed esci (nessuna chiamata al tenant)")
    ap.add_argument("--reauth", action="store_true", help="forza il device-code ignorando la cache (dopo l'admin consent)")
    ap.add_argument("--testset", help="seleziona il test set per SOTTOSTRINGA del displayName (es. '200') se il bot ne ha piu' d'uno")
    ap.add_argument("--tag", help="suffisso dei file di output: results_<v>_<corpus>_<tag>.json e run_<v>_<tag>_*.json (evita di sovrascrivere il set1)")
    ap.add_argument("--phase", choices=("native", "azure", "all"), default="native", help="quali agenti processare: native=managed_url (default) · azure=azure_index · all")
    ap.add_argument("--run-only", action="store_true", help="scrive SOLO il run.json (niente fuse/results) — per gli agenti azure (gold-hit via probe_azure)")
    ap.add_argument("--list-testsets", action="store_true", help="elenca i test set (displayName REALE) di ogni agente selezionato ed esci — per verificare cosa matcha --testset")
    ap.add_argument("--poll", type=int, default=15, help="intervallo di polling (s)")
    ap.add_argument("--timeout", type=int, default=5400, help="timeout di polling per agente (s, default 90 min)")
    ap.add_argument("--env")
    ap.add_argument("--connection")
    ap.add_argument("--client-id")
    ap.add_argument("--tenant")
    ap.add_argument("--api-version", default="2024-10-01")
    a = ap.parse_args()

    if a.tag is None and a.testset:
        a.tag = a.testset  # un solo token (es. '200') seleziona il testset E nomina l'output -> nessun mismatch
    if a.tag:
        global LEDGER
        LEDGER = RESULTS_DIR / a.tag / "batch_ledger.jsonl"  # tutto il passaggio taggato in results/<tag>/
        print(f"[i] passaggio taggato '{a.tag}': run + results + ledger in results/{a.tag}/ "
              f"(results_<v>_<corpus>_{a.tag}.json). Il set1 in results/ resta intatto.")

    results_dir = RESULTS_DIR / a.tag if a.tag else RESULTS_DIR  # is_complete/backfill guardano la cartella del passaggio (resumabilita' del tag)
    cfg = R.load_config()
    env = a.env or cfg.get("env")
    connection = a.connection or cfg.get("connection")
    client_id = a.client_id or cfg.get("client_id")
    tenant = a.tenant or cfg.get("tenant")
    if not (env and client_id and tenant):
        sys.exit("mancano env / client-id / tenant — passali o mettili in eval/eval_config.json.")
    if not connection:
        print("[warn] nessuna 'connection' (mcsConnectionId): i LAUNCH su knowledge SharePoint andranno in astensione.", file=sys.stderr)
    ver = a.api_version

    bots = bot_map()
    only = {x.strip() for x in a.only.split(",")} if a.only else None
    if only and not a.backfill and not a.force_run:
        a.force_run = True   # nominare agenti con --only = volerli RUNNARE (niente reuse di run vecchie/stale)
        print("[i] --only: forzo run NUOVE (evito il reuse di run gia' esistenti/stale).", flush=True)
    targets: list[tuple[str, str, str]] = []
    for r in select_variants(a.corpus, a.phase):
        v = r["variant_id"]
        if only and v not in only:
            continue
        bot = bots.get(v)
        if not bot:
            print(f"[skip] {v}: nessun botId in run-log.csv (build/bind mancante)")
            continue
        if a.backfill and not has_null_rest(v, results_dir):
            continue  # backfill: solo chi ha un results con rest=null
        complete = run_done(v, a.tag, results_dir) if a.run_only else is_complete(v, results_dir)
        if not a.force and not a.backfill and not only and complete:
            print(f"[skip] {v}: gia' fatto")
            continue
        targets.append((v, r["corpus"], bot))

    if a.max:
        targets = targets[:a.max]
    reps = f" x {a.n} prove = {len(targets) * a.n} run" if a.n > 1 else ""
    print(f"\n[batch] {len(targets)} agenti{reps}: {', '.join(t[0] for t in targets) or '(nessuno)'}\n")

    if a.dry_run:
        for v, corpus, bot in targets:
            csvf = find_csv(v)
            print(f"  {v:4} {corpus:9} bot={bot}  csv={'sì' if csvf else 'no'}  probe={Path(probe_for(corpus)).parent.name}")
        return
    if not targets:
        return

    tokfn = lambda: R.get_token(client_id, tenant, reauth=a.reauth)  # noqa: E731 — cache-first, refresh silenzioso
    tokfn()  # auth up-front (device-code UNA volta, se serve) + check scope
    a.reauth = False  # non ri-forzare a ogni agente

    if a.list_testsets:  # verifica: mostra i displayName REALI dei testset (cosa matcha --testset), poi esci
        for v, corpus, bot in targets:
            sets = R.list_testsets(env, bot, ver, tokfn())
            print(f"\n{v} ({corpus})  bot={bot}:")
            for s in sorted(sets, key=lambda x: str(x.get("displayName") or "")):
                print(f"    [{str(s.get('state') or '?'):6}] {s.get('displayName') or ''}")
        return

    for rep in range(1, a.n + 1):
        if a.n > 1:
            print(f"\n########## PROVA {rep}/{a.n} (pass^k) ##########", flush=True)
        for i, (v, corpus, bot) in enumerate(targets, 1):
            print(f"\n===== [{i}/{len(targets)}] {v} ({corpus})  bot={bot} =====", flush=True)
            try:
                process(v, corpus, bot, env, connection, ver, tokfn, a)
            except SystemExit as e:  # _req/start_run abortiscono con sys.exit: non fermare il batch
                print(f"[errore] {v}: {e}", flush=True)
                log_ledger(v, bot, "error", None, str(e)[:200], None)
            except Exception as e:  # noqa: BLE001 — robustezza notturna: un agente non blocca gli altri
                print(f"[errore] {v}: {type(e).__name__}: {e}", flush=True)
                log_ledger(v, bot, "error", None, str(e)[:200], None)

    print("\n[batch] fine. Ledger:", LEDGER)


if __name__ == "__main__":
    main()
