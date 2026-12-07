#!/usr/bin/env python3
"""run_eval.py — lancia una Agent Evaluation via Power Platform REST e polla i risultati.

Flusso (Learn: analytics-agent-evaluation-rest-api):
  token (az CLI) -> GET testsets (trova l'id per displayName) -> POST testsets/{id}/run
  -> poll GET testruns/{runId} finche' completo -> salva JSON + riassume.

  mcsConnectionId = "user profile" della run: RICHIESTO se la knowledge e' SharePoint
  (senza, la run gira *senza auth* e non accede al sito -> tutte astensioni).
  Per 'General quality' ogni test case ha result.data.{abstention, relevance, completeness}
  + aiResultReason.

PREREQUISITI:
  - `az login` sul tenant del lab  (az e' SEPARATO da pac; stesso tenant dell'agente).
    Token: `az account get-access-token --resource https://api.powerplatform.com`.
  - Un test set gia' IMPORTATO in Agent Evaluation (da build_testset.py -> import UI).
  - EnvironmentId (Tesi-Lab) . BotId (agente) . mcsConnectionId
    (Power Automate > Connections > Microsoft Copilot Studio; GUID nell'URL
     .../connections/shared_microsoftcopilotstudio/{id}/details).

USO:
  python tesi-lab/eval/run_eval.py --env <EnvironmentId> --bot <BotId> \
         --testset "testset_general_1" --connection <mcsConnectionId>
  # opz.: --poll 10  --timeout 1800  --out run.json  --api-version 2024-10-01  --no-auth

  # FETCH di un run GIA' esistente (es. lanciato da UI) -> scarica i punteggi senza re-run:
  python tesi-lab/eval/run_eval.py --env <EnvironmentId> --bot <BotId> --fetch-run <runId> --out run.json

MODALITA' GUIDA: lo lanci TU (tocca il tenant). Solo stdlib (urllib + subprocess per az).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HOST = "https://api.powerplatform.com"
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
CONFIG_PATH = HERE / "eval_config.json"


def load_config() -> dict:
    """Default (NON segreti) per gli ID fissi dell'eval: env / connection / client_id / tenant.
    File `eval/eval_config.json` (git-ignored). Gli argomenti CLI hanno la precedenza."""
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except ValueError:
            print(f"[warn] {CONFIG_PATH.name} non e' JSON valido -> ignorato.", file=sys.stderr)
    return {}


def az_token(tenant: str | None = None) -> str:
    """Access token per la Power Platform API via Azure CLI.
    `tenant` = tenant dell'AGENTE (del lab, dove vivono Tesi-Lab/provolone); se None usa il contesto az attivo.
    ⚠️ NON è il tenant del tuo account Azure personale (quello serve per Azure AI Search).
    NB Windows: `az` è `az.cmd` → subprocess SENZA shell dà FileNotFoundError (sembra 'az non
    installato' ma non lo è) → qui si usa shell=True su Windows."""
    args = ["account", "get-access-token", "--resource", HOST, "--query", "accessToken", "-o", "tsv"]
    if tenant:
        args += ["--tenant", tenant]
    win = os.name == "nt"
    try:
        out = subprocess.run(
            ("az " + " ".join(args)) if win else ["az", *args],
            capture_output=True, text=True, shell=win,
        )
    except FileNotFoundError:
        sys.exit("az (Azure CLI) non risolto. ⚠️ NON è un pacchetto pip.\n"
                 "  - apri un NUOVO terminale e prova: az version\n"
                 "  - se manca davvero: winget install -e --id Microsoft.AzureCLI  (o https://aka.ms/installazurecliwindows)\n"
                 "  - bypass senza az: passa --token <ACCESS_TOKEN> (quello già ottenuto per il tenant del lab).")
    if out.returncode != 0:
        sys.exit("az get-access-token fallito. Serve il tenant dell'AGENTE (lab), non il personale:\n"
                 "  az login --tenant <TENANT_ID> --allow-no-subscriptions\n"
                 f"{out.stderr.strip()}")
    tok = out.stdout.strip()
    if not tok:
        sys.exit("token vuoto da az — verifica `az login` sul tenant del lab e l'accesso alla Power Platform API.")
    return tok


# ── token per makerevaluation: device-code + cache/refresh (l'az CLI NON ha lo scope) ───
SCOPE = "https://api.powerplatform.com/.default offline_access"
MAKER_SCOPE = "CopilotStudio.MakerOperations"


def _cache_path() -> Path:
    """Cache del token FUORI dal repo (il refresh-token e' una credenziale): %LOCALAPPDATA%/tesi-eval/token.json."""
    base_dir = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or str(Path.home())
    return Path(base_dir) / "tesi-eval" / "token.json"


def _b64url_json(seg: str) -> dict:
    seg += "=" * (-len(seg) % 4)
    try:
        return json.loads(base64.urlsafe_b64decode(seg.encode()).decode("utf-8", "replace"))
    except (ValueError, json.JSONDecodeError):
        return {}


def token_scopes(access_token: str) -> list[str]:
    """Scope (`scp`) dentro il JWT → per verificare che ci sia CopilotStudio.MakerOperations."""
    parts = access_token.split(".")
    return str(_b64url_json(parts[1]).get("scp", "")).split() if len(parts) >= 2 else []


def _warn_scope(access_token: str) -> None:
    if not any(MAKER_SCOPE in s for s in token_scopes(access_token)):
        print(f"[! auth] il token NON contiene lo scope '{MAKER_SCOPE}' -> makerevaluation dara' 403.\n"
              "         Verifica l'admin consent: portal.azure.com -> Entra ID -> App registrations -> (Tesi Eval) ->\n"
              "         API permissions -> Power Platform API -> CopilotStudio.MakerOperations.Read/ReadWrite -> 'Grant admin consent'.",
              file=sys.stderr, flush=True)


def _oauth_post(tenant: str, path: str, form: dict) -> tuple[int, dict]:
    url = f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/{path}"
    req = urllib.request.Request(url, data=urllib.parse.urlencode(form).encode(),
                                 headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


def _save_cache(client_id: str, tenant: str, tok: dict) -> None:
    p = _cache_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "client_id": client_id, "tenant": tenant,
        "access_token": tok.get("access_token"), "refresh_token": tok.get("refresh_token"),
        "expires_at": time.time() + int(tok.get("expires_in", 3600)),
    }), encoding="utf-8")
    try:
        os.chmod(p, 0o600)  # best-effort (POSIX; su Windows e' quasi no-op)
    except OSError:
        pass


def _load_cache(client_id: str, tenant: str) -> dict | None:
    p = _cache_path()
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if d.get("client_id") == client_id and d.get("tenant") == tenant else None


def device_code_token(client_id: str, tenant: str) -> dict:
    """Device-code flow (solo stdlib) → dict token (con refresh_token via offline_access) + cache.
    Serve un'APP REGISTRATION nel tenant del lab con permesso delegato
    Power Platform API → CopilotStudio.MakerOperations.Read (+ ReadWrite), admin consent,
    e 'Allow public client flows' = Yes. `client_id` = Application (client) ID di quell'app.
    (l'az CLI non puo' ottenere questo scope → vedi HTTP 403 InsufficientDelegatedPermissions.)"""
    _, dc = _oauth_post(tenant, "devicecode", {"client_id": client_id, "scope": SCOPE})
    if "user_code" not in dc:
        sys.exit(f"device code non avviato: {json.dumps(dc)[:400]}\n"
                 "(app registration + 'Allow public client flows'=Yes + client-id giusto?)")
    print("\n== ACCEDI PER L'EVAL ==")
    print(dc.get("message", f"Vai su {dc.get('verification_uri')} e inserisci {dc['user_code']}"))
    print("(in attesa dell'accesso…)\n", flush=True)

    interval = int(dc.get("interval", 5))
    deadline = time.time() + int(dc.get("expires_in", 900))
    form = {"grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            "client_id": client_id, "device_code": dc["device_code"]}
    while time.time() < deadline:
        time.sleep(interval)
        st, tok = _oauth_post(tenant, "token", form)
        if st == 200 and tok.get("access_token"):
            _save_cache(client_id, tenant, tok)
            _warn_scope(tok["access_token"])
            return tok
        err = tok.get("error")
        if err == "authorization_pending":
            continue
        if err == "slow_down":
            interval += 5
            continue
        sys.exit(f"device code fallito: {err} — {tok.get('error_description', '')[:300]}")
    sys.exit("device code scaduto — rilancia e completa l'accesso piu' in fretta.")


def _refresh(client_id: str, tenant: str, refresh_token: str) -> dict | None:
    st, tok = _oauth_post(tenant, "token", {"grant_type": "refresh_token", "client_id": client_id,
                                            "refresh_token": refresh_token, "scope": SCOPE})
    if st == 200 and tok.get("access_token"):
        _save_cache(client_id, tenant, tok)
        _warn_scope(tok["access_token"])
        return tok
    return None


def get_token(client_id: str, tenant: str, reauth: bool = False) -> str:
    """Token per makerevaluation, cache-first: access valido → refresh silenzioso → device-code (1 prompt).
    Il refresh-token vive in %LOCALAPPDATA%/tesi-eval/token.json (FUORI dal repo). `reauth` bypassa la cache."""
    if not reauth:
        c = _load_cache(client_id, tenant)
        if c and c.get("access_token") and time.time() < float(c.get("expires_at", 0)) - 120:
            return c["access_token"]
        if c and c.get("refresh_token"):
            r = _refresh(client_id, tenant, c["refresh_token"])
            if r:
                return r["access_token"]
            print("[auth] refresh scaduto -> rifaccio il device-code (accesso richiesto).", file=sys.stderr)
    return device_code_token(client_id, tenant)["access_token"]


def base(env: str, bot: str) -> str:
    return f"{HOST}/copilotstudio/environments/{env}/bots/{bot}/api/makerevaluation"


def _req(method: str, url: str, token: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/json")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code} su {method} {url}\n{e.read().decode(errors='replace')[:800]}")


def list_testsets(env, bot, ver, token) -> list:
    """Elenca i test set del bot (bot-scoped: di norma UNO per agente)."""
    data = _req("GET", f"{base(env, bot)}/testsets?api-version={ver}", token)
    return data.get("value", data if isinstance(data, list) else [])


def find_testset(env, bot, ver, token, name) -> str:
    sets = list_testsets(env, bot, ver, token)
    match = [s for s in sets if s.get("displayName") == name]
    if not match:
        avail = ", ".join(sorted(s.get("displayName", "?") for s in sets)) or "(nessuno)"
        sys.exit(f"test set '{name}' non trovato. Disponibili: {avail}")
    ts = match[0]
    if ts.get("state") not in (None, "Active"):
        print(f"[warn] test set '{name}' in stato {ts.get('state')} (atteso Active)")
    return ts["id"]


def start_run(env, bot, ver, token, testset_id, connection) -> str:
    body = {"mcsConnectionId": connection} if connection else None
    data = _req("POST", f"{base(env, bot)}/testsets/{testset_id}/run?api-version={ver}", token, body)
    run_id = data.get("runId") or data.get("id")
    if not run_id:
        sys.exit(f"run non avviata (risposta inattesa): {json.dumps(data)[:400]}")
    return run_id


def list_runs(env, bot, ver, token) -> list:
    """Elenca i test run del bot (GET testruns) -> lista di dict {id, name, state, startTime, ...}."""
    data = _req("GET", f"{base(env, bot)}/testruns?api-version={ver}", token)
    return data.get("value", data if isinstance(data, list) else [])


def latest_run(runs, testset_name=None):
    """Il run piu' recente (per startTime), opz. filtrato per SOTTOSTRINGA nel `name` del run/evaluation
    (es. --testset 100 pesca l'ultima evaluation il cui nome CONTIENE '100')."""
    key = (testset_name or "").lower()
    cand = [r for r in runs if not key or key in str(r.get("name") or "").lower()]
    if not cand:
        return None
    return sorted(cand, key=lambda r: str(r.get("startTime") or r.get("endTime") or ""), reverse=True)[0]


def poll(env, bot, ver, token, run_id, interval, timeout, token_fn=None) -> dict:
    """Polla il run fino a stato terminale. `token_fn` (opz.) = callable che ritorna un token fresco
    a ogni giro (i poll lunghi superano la vita del token ~1h) → refresh silenzioso durante l'attesa."""
    url = f"{base(env, bot)}/testruns/{run_id}?api-version={ver}"
    terminal = {"completed", "succeeded", "failed", "error", "canceled", "cancelled"}
    deadline = time.time() + timeout
    while True:
        d = _req("GET", url, token_fn() if token_fn else token)
        state = str(d.get("state") or d.get("executionState") or "").lower()
        done, total = d.get("testCasesProcessed"), d.get("totalTestCases")
        print(f"  stato={state or '?'}  {done}/{total} test case", flush=True)
        if state in terminal or (total and done is not None and done >= total and state not in ("", "running", "inprogress")):
            return d
        if time.time() > deadline:
            print("[warn] timeout di polling — ritorno l'ultimo stato.")
            return d
        time.sleep(interval)


def summarize(d: dict) -> None:
    """General quality via REST: `result.status` (Pass/Fail) + `result.data` con
    abstention/relevance/completeness/groundedness = 'Yes'/'No'/'NA' (stringhe, non bool).
    NB: la REST NON espone il testo-risposta né le citazioni → gold-hit = dal CSV UI (results.py)."""
    cases = d.get("testCasesResults") or []
    print(f"\n=== RISULTATI  run={d.get('id')}  stato={d.get('state')} ===")
    print(f"test case: {len(cases)} / {d.get('totalTestCases')}")
    npass = nfail = 0
    fields = ("abstention", "relevance", "completeness", "groundedness")
    counts: dict[str, dict[str, int]] = {k: {} for k in fields}
    for c in cases:
        for m in c.get("metricsResults") or []:
            res = m.get("result") or {}
            st = str(res.get("status") or "").lower()
            if st == "pass":
                npass += 1
            elif st == "fail":
                nfail += 1
            for k, v in (res.get("data") or {}).items():
                if k in counts:
                    counts[k][str(v)] = counts[k].get(str(v), 0) + 1
    tot = npass + nfail or 1
    print(f"Pass {npass} · Fail {nfail}  ({100 * npass // tot}% pass)")
    ab = counts["abstention"].get("Yes", 0)
    print(f"astensione (abstention=Yes): {ab}  ({100 * ab // tot}%)")
    for k in ("relevance", "completeness", "groundedness"):
        if counts[k]:
            print(f"{k}: " + " · ".join(f"{val}={n}" for val, n in sorted(counts[k].items())))
    print("[i] gold-hit/citazioni NON sono nella REST -> scarica il CSV UI e usa results.py")


def main() -> None:
    ap = argparse.ArgumentParser(description="Lancia una Agent Evaluation via Power Platform REST e polla i risultati.")
    ap.add_argument("--env", help="EnvironmentId (Tesi-Lab) — o da eval_config.json")
    ap.add_argument("--bot", required=True, help="BotId (GUID agente)")
    ap.add_argument("--testset", help="displayName del test set importato (richiesto se NON usi --fetch-run)")
    ap.add_argument("--fetch-run", help="runId di un test run GIA' esistente (es. lanciato da UI): salta avvio+testset, "
                    "scarica solo i risultati -> --out (nessun re-run, nessuna quota). runId dai dettagli/URL del run in UI.")
    ap.add_argument("--latest-run", action="store_true", help="AUTO-CATCH: usa il run piu' recente del bot (invece di --fetch-run <id>); filtra per --testset se dato.")
    ap.add_argument("--list-runs", action="store_true", help="elenca i run del bot (id, nome, stato, tempo) ed esci.")
    ap.add_argument("--connection", help="mcsConnectionId (user profile; RICHIESTO per knowledge SharePoint; non serve con --fetch-run)")
    ap.add_argument("--no-auth", action="store_true", help="lancia senza user profile (SOLO test; SharePoint non risponde)")
    ap.add_argument("--poll", type=int, default=10, help="intervallo di polling (s)")
    ap.add_argument("--timeout", type=int, default=1800, help="timeout totale di polling (s)")
    ap.add_argument("--out", default="run.json", help="nome del run.json; se bare va in results/ (default: results/run_<runId>.json)")
    ap.add_argument("--csv", help="MERGE: CSV export UI; dopo il fetch fonde CSV+run.json -> results/results_<agent>.json (richiede --agent).")
    ap.add_argument("--agent", help="nome agente/variante per il file di fusione (results_<agent>.json).")
    ap.add_argument("--probe", help="probe.csv per il gold-hit nella fusione (default = quello di results.py).")
    ap.add_argument("--token", help="access token Power Platform già pronto (bypassa az; utile se az fa i capricci su Windows)")
    ap.add_argument("--client-id", help="Application (client) ID di un'app registration con lo scope "
                    "CopilotStudio.MakerOperations (device-code flow) — auth headless corretta per makerevaluation. "
                    "Richiede --tenant. Alternativa ad az (che NON ha quello scope).")
    ap.add_argument("--tenant", help="tenant ID dell'AGENTE (del lab, dove vive Tesi-Lab/provolone). "
                    "Se ometti usa il contesto az attivo. NON è il tenant Azure personale (quello = Azure AI Search).")
    ap.add_argument("--reauth", action="store_true", help="forza il device-code ignorando la cache del token "
                    "(es. dopo aver concesso l'admin consent).")
    ap.add_argument("--api-version", default="2024-10-01")
    a = ap.parse_args()

    cfg = load_config()
    a.env = a.env or cfg.get("env")
    a.connection = a.connection or cfg.get("connection")
    a.client_id = a.client_id or cfg.get("client_id")
    a.tenant = a.tenant or cfg.get("tenant")
    if not a.env:
        sys.exit("manca --env (EnvironmentId) — passalo o mettilo in eval_config.json.")

    need_start = not (a.fetch_run or a.latest_run or a.list_runs)
    if need_start:
        if not a.testset:
            sys.exit("serve --testset per avviare una run — oppure --fetch-run <id> / --latest-run / --list-runs.")
        if not a.connection and not a.no_auth:
            sys.exit("manca --connection (mcsConnectionId): richiesto per la knowledge SharePoint.\n"
                     "  (usa --no-auth solo per un test senza auth: SharePoint non risponderà)")
    if a.csv and not a.agent:
        sys.exit("--csv (merge) richiede --agent per nominare results_<agent>.json.")

    if a.client_id and not a.tenant:
        sys.exit("--client-id richiede anche --tenant (authority del device-code).")
    ver = a.api_version
    if a.token:
        token = a.token
    elif a.client_id:
        token = get_token(a.client_id, a.tenant, reauth=a.reauth)
    else:
        token = az_token(a.tenant)
    if a.list_runs:
        runs = list_runs(a.env, a.bot, ver, token)
        print(f"\n=== {len(runs)} run per il bot {a.bot} ===")
        for r in sorted(runs, key=lambda x: str(x.get("startTime") or ""), reverse=True):
            print(f"  {r.get('id')}  {str(r.get('state') or '?'):10}  {str(r.get('startTime') or '')[:19]}  {r.get('name') or ''}")
        return

    if a.fetch_run:
        run_id = a.fetch_run
        print(f"[fetch] run esistente {run_id}… (nessun re-run, nessuna quota)")
    elif a.latest_run:
        r = latest_run(list_runs(a.env, a.bot, ver, token), a.testset)
        if not r:
            sys.exit("nessun run trovato per il bot" + (f" con testset '{a.testset}'" if a.testset else "") + ".")
        run_id = r.get("id")
        print(f"[auto] run piu' recente = {run_id}  ({r.get('name') or ''}, {str(r.get('startTime') or '')[:19]})")
    else:
        print(f"[1/2] cerco il test set '{a.testset}'…")
        ts_id = find_testset(a.env, a.bot, ver, token, a.testset)
        print(f"      id = {ts_id}")
        print("[2/2] avvio la run…")
        run_id = start_run(a.env, a.bot, ver, token, ts_id, None if a.no_auth else a.connection)
        print(f"      runId = {run_id}")
    print("[polling] …")
    d = poll(a.env, a.bot, ver, token, run_id, a.poll, a.timeout)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(a.out)
    if out_path.name == "run.json" and out_path.parent == Path("."):
        out_path = RESULTS_DIR / f"run_{str(d.get('id') or run_id)[:8]}.json"
    elif out_path.parent == Path("."):
        out_path = RESULTS_DIR / out_path.name
    out_path.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    summarize(d)
    print(f"\n[fatto] run.json -> {out_path}  (in Copilot Studio per 89 giorni).")

    if a.csv:
        import results as R
        probe = a.probe or str(R.DEFAULT_PROBE)
        out_file, n, csv_agg, rest = R.fuse(a.agent, a.csv, out_path, probe, name=d.get("name"), out=RESULTS_DIR)
        R.print_summary(a.agent, n, csv_agg, rest)
        print(f"[fuso] -> {out_file}")


if __name__ == "__main__":
    main()
