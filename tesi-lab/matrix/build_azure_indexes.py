#!/usr/bin/env python3
"""build_azure_indexes.py — costruisce gli 8 indici Azure (2^3) CLONANDO il pilota.

Idea (ponytail): NON riscrive lo schema integrated-vectorization da zero (fragile),
ma prende le definizioni del **pilota** gia' funzionante — index + skillset + indexer +
datasource, create dal wizard "Import and vectorize data" — e le CLONA patchando solo
le 3 manopole del disegno:
    chunk       -> SplitSkill.maximumPageLength / pageOverlapLength
    embedding   -> deployment + modelName + dimensions (skill, vector field, vectorizer)
    semantic    -> presenza/assenza della `semantic` configuration sull'indice

Le 8 celle si leggono da matrix/variants.csv (righe azure, dedup per index_id) = single
source of truth. Il DATASOURCE (blob corpus/scifact) e' CONDIVISO: si riusa quello del
pilota, non si ricrea.

Config in matrix/azure_config.json:
    endpoint . api_version . admin_key . pilot_index . embed_{small,large}_deployment

Modalita' GUIDA: lo lanci TU (tocca Azure). Solo stdlib (urllib).

USO:
  python build_azure_indexes.py --list                         # elenca le 8 celle da variants.csv
  python build_azure_indexes.py --dump                         # salva le def del pilota (READ-ONLY) per ispezione
  python build_azure_indexes.py --only scifact-c5k-e3s-semoff --run   # 1 cella (valida) + avvia l'indexer
  python build_azure_indexes.py --all --run                    # tutte e 8 + avvia gli indexer
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "azure_config.json"
VARIANTS = HERE.parent / "matrix" / "variants.csv"
DUMP_PATH = HERE / "azure_pilot_defs.json"


# --- config ------------------------------------------------------------------
def load_config() -> dict:
    if not CONFIG.exists():
        sys.exit(f"[ERRORE] manca {CONFIG.name} — copia azure_config.example.json e metti la admin key.")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if "INCOLLA" in cfg.get("admin_key", ""):
        sys.exit("[ERRORE] admin_key non impostata in azure_config.json.")
    return cfg


# --- REST helpers (api-key auth) ---------------------------------------------
def _req(method: str, url: str, key: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"api-key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"[HTTP {e.code}] {method} {url}\n{detail}")


def _u(cfg, path):
    return f"{cfg['endpoint']}/{path}?api-version={cfg['api_version']}"


def _clean(obj: dict) -> dict:
    """Toglie i campi @odata.* di sola-lettura (context/etag) prima del PUT."""
    return {k: v for k, v in obj.items() if not k.startswith("@odata.")}


def index_exists(cfg, name) -> bool:
    try:
        _req("GET", _u(cfg, f"indexes/{name}"), cfg["admin_key"])
        return True
    except RuntimeError as e:
        if "[HTTP 404]" in str(e):
            return False
        raise


# --- celle dal manifest -------------------------------------------------------
def read_cells() -> list[dict]:
    import csv
    seen, cells = set(), []
    with VARIANTS.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("retrieval_config") != "azure_index":
                continue
            iid = row["index_id"]
            if iid in seen:
                continue
            seen.add(iid)
            large = "3-large" in row["embedding_model"]
            cells.append({
                "index": iid,
                "chunk": int(row["chunk_chars"]),
                "overlap": int(row["chunk_overlap"]),
                "model": row["embedding_model"],
                "dims": 3072 if large else 1536,
                "large": large,
                "semantic": row["semantic_ranker"] == "on",
            })
    return cells


# --- dump del pilota (discovery: indexer -> skillset + datasource) ------------
def dump_pilot(cfg) -> dict:
    key, pilot = cfg["admin_key"], cfg["pilot_index"]
    index = _req("GET", _u(cfg, f"indexes/{pilot}"), key)
    indexers = _req("GET", _u(cfg, "indexers"), key).get("value", [])
    ixr = next((x for x in indexers if x.get("targetIndexName") == pilot), None)
    if not ixr:
        raise SystemExit(f"[ERRORE] nessun indexer punta a '{pilot}'. Indexer trovati: "
                         f"{[x.get('name') for x in indexers]}")
    skillset = _req("GET", _u(cfg, f"skillsets/{ixr['skillsetName']}"), key)
    datasource = _req("GET", _u(cfg, f"datasources/{ixr['dataSourceName']}"), key)
    defs = {"index": index, "skillset": skillset, "indexer": ixr, "datasource": datasource}
    DUMP_PATH.write_text(json.dumps(defs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] definizioni pilota salvate -> {DUMP_PATH.name}")
    print(f"     index={pilot} . skillset={ixr['skillsetName']} . indexer={ixr['name']} . datasource={ixr['dataSourceName']}")
    return defs


# --- patch di una cella (clona il pilota e cambia le 3 manopole) -------------
def _find_skill(skills, suffix):
    return next((s for s in skills if str(s.get("@odata.type", "")).endswith(suffix)), None)


def patch_cell(defs: dict, cell: dict, cfg: dict) -> dict:
    idx = _clean(copy.deepcopy(defs["index"]))
    ss = _clean(copy.deepcopy(defs["skillset"]))
    ixr = _clean(copy.deepcopy(defs["indexer"]))

    iname = cell["index"]
    ss_name = f"{iname}-skillset"
    ixr_name = f"{iname}-indexer"
    deployment = cfg["embed_large_deployment"] if cell["large"] else cfg["embed_small_deployment"]

    # --- INDEX: nome, dims del vector field, deployment del vectorizer, semantic on/off
    idx["name"] = iname
    for f in idx.get("fields", []):
        if f.get("dimensions") is not None:                    # SOLO il vector field (text_vector) ha dimensions non-null
            f["dimensions"] = cell["dims"]
    for vz in idx.get("vectorSearch", {}).get("vectorizers", []):
        params = vz.get("azureOpenAIParameters") or vz.get("parameters") or {}
        if "deploymentId" in params or "modelName" in params:
            params["deploymentId"] = deployment
            params["modelName"] = cell["model"]
    if cell["semantic"]:
        pass                                                   # semon: tieni la semantic config del pilota
    else:
        idx.pop("semantic", None)                              # semoff: nessuna semantic configuration

    # --- SKILLSET: nome, chunk (SplitSkill), embedding (deployment+dims), target delle projections
    ss["name"] = ss_name
    split = _find_skill(ss.get("skills", []), "SplitSkill")
    if split:
        split["maximumPageLength"] = cell["chunk"]
        split["pageOverlapLength"] = cell["overlap"]
    emb = _find_skill(ss.get("skills", []), "AzureOpenAIEmbeddingSkill")
    if emb:
        emb["deploymentId"] = deployment
        emb["modelName"] = cell["model"]
        emb["dimensions"] = cell["dims"]
    proj = ss.get("indexProjections") or ss.get("indexProjection") or {}
    for sel in proj.get("selectors", []):
        sel["targetIndexName"] = iname

    # --- INDEXER: nome, target index, skillset (datasource CONDIVISO, invariato)
    ixr["name"] = ixr_name
    ixr["targetIndexName"] = iname
    ixr["skillsetName"] = ss_name

    return {"index": idx, "skillset": ss, "indexer": ixr}


def build_cell(cfg, defs, cell, run: bool):
    key = cfg["admin_key"]
    p = patch_cell(defs, cell, cfg)
    # ordine: index -> skillset (projections referenziano l'index) -> indexer
    _req("PUT", _u(cfg, f"indexes/{p['index']['name']}"), key, p["index"])
    _req("PUT", _u(cfg, f"skillsets/{p['skillset']['name']}"), key, p["skillset"])
    _req("PUT", _u(cfg, f"indexers/{p['indexer']['name']}"), key, p["indexer"])
    sem = "semon" if cell["semantic"] else "semoff"
    print(f"[OK] creato: {cell['index']}  (chunk={cell['chunk']}/{cell['overlap']} . "
          f"emb={cell['model']} {cell['dims']}d . {sem})")
    if run:
        _req("POST", _u(cfg, f"indexers/{p['indexer']['name']}/run"), key)
        print(f"     indexer avviato: {p['indexer']['name']}")


# --- main ---------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Costruisce gli 8 indici Azure clonando il pilota.")
    ap.add_argument("--list", action="store_true", help="elenca le celle da variants.csv ed esci")
    ap.add_argument("--dump", action="store_true", help="salva le definizioni del pilota (READ-ONLY) ed esci")
    ap.add_argument("--only", help="costruisci SOLO questa cella (index_id, es. scifact-c5k-e3s-semoff)")
    ap.add_argument("--all", action="store_true", help="costruisci tutte le celle mancanti (salta il pilota)")
    ap.add_argument("--run", action="store_true", help="avvia l'indexer dopo la creazione (o dopo il --reset)")
    ap.add_argument("--force", action="store_true", help="ricostruisci anche gli indici gia' esistenti (default: --all li salta)")
    ap.add_argument("--reset", action="store_true", help="RESET degli indexer delle celle target (azzera il change-tracking) + run se --run; niente rebuild")
    args = ap.parse_args()

    cells = read_cells()
    if args.list:
        for c in cells:
            print(f"  {c['index']:26} chunk={c['chunk']:>4}/{c['overlap']:<3} "
                  f"emb={c['model']} {c['dims']}d  semantic={'on' if c['semantic'] else 'off'}")
        return 0

    cfg = load_config()

    if args.dump:
        dump_pilot(cfg)
        return 0

    targets = cells
    if args.only:
        targets = [c for c in cells if c["index"] == args.only]
        if not targets:
            sys.exit(f"[ERRORE] cella '{args.only}' non in variants.csv. Vedi --list.")
    elif args.all:
        targets = [c for c in cells if c["index"] != cfg["pilot_index"]]   # il pilota esiste gia'
    else:
        sys.exit("Specifica --only <cella> oppure --all (o --list / --dump / --reset).")

    if args.reset:   # reset (+ run) degli indexer ESISTENTI — niente rebuild, niente dump
        key = cfg["admin_key"]
        for c in targets:
            ixr = f"{c['index']}-indexer"
            _req("POST", _u(cfg, f"indexers/{ixr}/reset"), key)
            print(f"[reset] {ixr}")
            if args.run:
                _req("POST", _u(cfg, f"indexers/{ixr}/run"), key)
                print("        run avviato")
        print(f"[FATTO] reset di {len(targets)} indexer" + (" + run" if args.run else "")
              + ". Controlla 'Docs succeeded' nel portale.")
        return 0

    defs = json.loads(DUMP_PATH.read_text(encoding="utf-8")) if DUMP_PATH.exists() else dump_pilot(cfg)
    print(f"Costruzione di {len(targets)} indici (api-version {cfg['api_version']})...")
    ok, skipped, failed = [], [], []
    for c in targets:
        name = c["index"]
        if args.all and not args.force and index_exists(cfg, name):
            print(f"[skip] {name} esiste gia' (--force per ricostruire)")
            skipped.append(name); continue
        try:
            build_cell(cfg, defs, c, args.run)
            ok.append(name)
        except RuntimeError as e:
            print(f"[FAIL] {name}: {e}")
            failed.append(name)
    print(f"\n[FATTO] creati={len(ok)} . saltati={len(skipped)} . falliti={len(failed)}"
          + (("  ->  " + ", ".join(failed)) if failed else ""))
    print("Controlla lo stato degli indexer nel portale (Docs succeeded).")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
