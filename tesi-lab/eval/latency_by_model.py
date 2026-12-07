"""Durata per domanda (endTime - startTime) / totalTestCases delle run, per modello e retrieval.

Controllo indiretto del fallback Anthropic -> OpenAI: un Sonnet46 con durate da GPT e' sospetto.
Uso: python latency_by_model.py
"""
import csv, json, glob, re, os, datetime as dt, statistics as st, collections as C

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
V = {r['variant_id']: r for r in csv.DictReader(open(os.path.join(HERE, '..', 'matrix', 'variants.csv'), encoding='utf-8'))}
p = lambda s: dt.datetime.fromisoformat(s[:19])

rows = []
for f in glob.glob(os.path.join(RESULTS, '**', 'run_*.json'), recursive=True):
    m = re.search(r'run_(v\d+)_', f)
    if not m: continue
    d = json.load(open(f, encoding='utf-8'))
    if d.get('state') != 'Completed' or not d.get('endTime'): continue
    n = d.get('totalTestCases') or 1
    v = m.group(1); r = V.get(v, {})
    s = (p(d['endTime']) - p(d['startTime'])).total_seconds() / n
    rows.append((r.get('primary_model', '?'), r.get('retrieval_config', '?'), v, n, s, os.path.relpath(f, RESULTS)))

g = C.defaultdict(list)
for mo, rc, v, n, s, f in rows: g[(mo, rc)].append(s)
print("model retrieval n_runs median_s/case min max")
for k in sorted(g):
    x = g[k]; print(k[0], k[1], len(x), round(st.median(x), 1), round(min(x), 1), round(max(x), 1))
print()
for r in sorted(rows):
    if r[0] == 'Sonnet46': print(r[2], r[1], r[3], round(r[4], 1), r[5])
