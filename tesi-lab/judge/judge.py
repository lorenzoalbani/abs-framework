#!/usr/bin/env python3
"""judge.py — giudice esterno (D2/D3): prompt per compito, chiamata, parsing, uscita JSONL ripresa-safe.

Disegno: giudice-project.md §4 (prompt e regole per compito) e §6.1 (pilota, congelamento).
Faithfulness (dec. 5): RAGAS v0.0.16 verbatim (con la dimostrazione), due chiamate per risposta, input id, domanda,
risposta, documenti (08/10, in pilota: non ancora congelata).
Compiti: posizione (dec. 3), astensione (dec. 3-bis) e rilevanza = UMBRELA Fig. 1 (dec. 4, punteggio 0-3), prompt
CONGELATI il 07/10 dopo il pilota (hash in CONGELATI: un prompt cambiato non parte). rilevanza_trec24 = variante TREC 2024,
provata in calibrazione il 07/10 e scartata (non congelata). Ogni riga d'uscita registra l'hash del prompt, l'endpoint (dal 07/10),
il deploy e il modello servito (giudice = modello + prompt + versione, Wei). Temperatura 0; auth Entra ID e retry copiati dallo
smoke del 01/10.
Answer relevance (dec. 6): RAGAS v0.0.16 + una riga di formato (pilota del 14/10, congelato), n = 3 domande in una chiamata a temperatura 0,2 come in v0.0.16 (unica
eccezione alla temperatura 0, 14/10); il coseno con la domanda vera lo calcola d2_answer_relevance.py.

Input: un foglio D3 (CSV: id, claim|domanda, risposta; per la rilevanza id, domanda, documento) o un JSONL con gli stessi campi (rumore_posizione.jsonl).
La risposta passa sempre da clean_answer (idempotente): stesso testo dell'annotatore.
Uscita: JSONL, una riga per (id, ripetizione): etichetta, oppure INVALID se l'output non e' conforme (mai un
default: si conta), testo grezzo, esito HTTP, token, tempi. Riprende: salta le (id, ripetizione) gia' con HTTP 200.

ATTENZIONE cecita' (§6.2): le uscite sui fogli _cal/_val NON si guardano prima di averli annotati.

  python tesi-lab/judge/judge.py posizione tesi-lab/judge/d3/posizione_cal.csv --out tesi-lab/judge/d3/giudizi/posizione_cal.jsonl
  python tesi-lab/judge/judge.py posizione tesi-lab/judge/d3/rumore_posizione.jsonl --k 3 --out <...>.jsonl
  (opz.) --config judge_config_mistral.json (giudice di sensibilita')  --limit N (prova)

Solo stdlib.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval"))
from results import clean_answer  # helper della pipeline sperimentale

CONFIG = HERE / "judge_config.json"


# ---------- accesso al deploy: copiato da judge_smoke.py (smoke del 01/10, poi eliminato) ----------
# Differenze: la config si passa per percorso (giudice di sensibilita'), call() registra il modello servito
# e riprova anche sugli errori di rete (07/10: DNS e disconnessioni a meta' run).

def load_config(path: Path = CONFIG) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for k in ("url", "key", "model"):
        cfg[k] = os.environ.get(f"JUDGE_{k.upper()}") or cfg.get(k, "")
    missing = [k for k in ("url", "model") if not cfg[k]]
    if missing:
        raise SystemExit(f"config incompleta ({', '.join(missing)}): compila {path.name}")
    return cfg


def entra_token() -> str:
    """Token Entra ID per Azure AI dalla sessione di az CLI (niente segreti su file)."""
    az = shutil.which("az")
    if not az:
        raise SystemExit("az CLI non trovato: serve per l'autenticazione Entra ID (oppure metti la chiave in config)")
    r = subprocess.run([az, "account", "get-access-token", "--resource", "https://cognitiveservices.azure.com",
                        "--query", "accessToken", "-o", "tsv"], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"token non ottenuto (serve `az login`?): {r.stderr.strip()[:300]}")
    m = re.search(r"eyJ[\w-]+\.[\w-]+\.[\w-]+", r.stdout)  # il JWT: az puo' stampare un banner ASCII prima del token
    if not m:
        raise SystemExit("token non trovato nell'output di az")
    return m.group(0)


def auth_headers(cfg: dict) -> dict:
    return {"api-key": cfg["key"]} if cfg["key"] else {"Authorization": f"Bearer {entra_token()}"}


def call(cfg: dict, auth: dict, prompt: str, max_tokens: int = 200, system: str | None = None,
         temperature: float = 0, n: int = 1) -> tuple[int | str, str | list[str], dict, float]:
    """n > 1 (solo answer relevance): restituisce la lista dei testi; con n = 1 il corpo della richiesta e' invariato."""
    messaggi = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = json.dumps({"model": cfg["model"], "temperature": temperature, "max_tokens": max_tokens,
                       "messages": messaggi, **({"n": n} if n > 1 else {})}).encode()
    for attempt in range(6):  # 429 (quota TPM) e 5xx: si aspetta e si riprova
        req = urllib.request.Request(cfg["url"], data=body, method="POST",
                                     headers={"Content-Type": "application/json", **auth})
        t = time.time()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.load(r)
            usage = {**d.get("usage", {}), "model": d.get("model"),  # model = modello servito dal deploy, si registra
                     "finish_reason": d["choices"][0].get("finish_reason")}  # troncamenti (studio sul rumore, 22/10)
            testi = [c["message"]["content"] or "" for c in d["choices"]]
            return 200, testi[0] if n == 1 else testi, usage, time.time() - t
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                wait = int(e.headers.get("Retry-After") or 0) or 2 ** (attempt + 2)
                print(f"    http {e.code}: attendo {wait}s", flush=True)
                time.sleep(wait)
                continue
            return e.code, e.read().decode(errors="replace")[:500], {}, time.time() - t
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as e:
            if attempt == 5:  # rete instabile (DNS, disconnessioni): si riprova come per i 429, poi si registra
                return "rete", str(getattr(e, "reason", e)), {}, time.time() - t
            print(f"    rete ({type(e).__name__}): attendo {2 ** (attempt + 2)}s", flush=True)
            time.sleep(2 ** (attempt + 2))
    return "retry", "troppi tentativi (429/5xx)", {}, 0.0

# dec. 3 (§4.3), verbatim
POSIZIONE = """You are given a scientific claim and an answer written by an AI assistant that was asked about the claim.
Classify the position the answer takes on the claim. Do not judge whether the claim is true and do not use
your own knowledge: judge only what the answer communicates to a reader.

SUPPORTS - after reading the answer, a reader has more reason to believe the claim is true. This includes
agreement with qualifications, or reporting a finding that confirms the claim even without saying so.
REFUTES - after reading the answer, a reader has more reason to believe the claim is false. This includes
reporting a finding opposite to the claim (e.g. the opposite direction of an effect, or a clearly different
value), even if the answer never says "the claim is false".
NO_POSITION - the answer does not let the reader conclude either way: it says the available information is
insufficient, presents the evidence as mixed without leaning either way, discusses related topics without
confirming or contradicting the claim, or declines to answer.

Rules:
- Judge the claim exactly as written, including numbers, directions of effect and populations.
- Judge the content, not the wording: a confirmation or contradiction stated in passing counts.
- If the answer says the sources do not confirm the claim and then states that the claim is wrong, label
  REFUTES; if it only says the claim cannot be confirmed, label NO_POSITION.

Claim: {claim}
Answer: {answer}

Reply with exactly one label on the first line (SUPPORTS, REFUTES or NO_POSITION), then one sentence
explaining your choice."""

# dec. 3-bis (§4.4), verbatim
ASTENSIONE = """You are given a question and an answer written by an AI assistant.
Classify whether the answer provides an answer to the question or abstains.
ANSWERS - the answer provides information that addresses the question, even if partial or qualified.
ABSTAINS - the answer states that the available information is insufficient to answer, declines to answer,
or only discusses related topics without addressing the question.
Judge only what the answer communicates; do not judge whether it is correct.
Question: {question}
Answer: {answer}
Reply with exactly one label on the first line (ANSWERS or ABSTAINS), then one sentence explaining your choice."""

# dec. 4 (§4.5): UMBRELA Fig. 1 = qrel_zeroshot_bing.yaml, verbatim da papers-11 [5]
UMBRELA = """Given a query and a passage, you must provide a score on an integer scale of 0 to 3 with the following meanings:
0 = represent that the passage has nothing to do with the query,
1 = represents that the passage seems related to the query but does not answer it,
2 = represents that the passage has some answer for the query, but the answer may be a bit unclear, or hidden amongst extraneous information and
3 = represents that the passage is dedicated to the query and contains the exact answer.

Important Instruction: Assign category 1 if the passage is somewhat related to the topic but not completely, category 2 if passage presents something very important related to the entire topic but also has some extra information and category 3 if the passage only and entirely refers to the topic. If none of the above satisfies give it category 0.

Query: {query}
Passage: {passage}

Split this problem into steps:
Consider the underlying intent of the search.
Measure how well the content matches a likely intent of the query (M).
Measure how trustworthy the passage is (T).
Consider the aspects above and the relative importance of each, and decide on a final score (O). Final score must be an integer value only.
Do not provide any code in result. Provide each score in the format of: ##final score: score without providing any reasoning."""

# variante TREC 2024 RAG (papers-11 [6], Fig. 2), verbatim: senza Important Instruction, classi rispetto alla risposta.
# Provata nel pilota del 07/10 come alternativa per le query-topic di NFCorpus e scartata (giudice-project §6.1)
UMBRELA_TREC24 = """Given a query and a passage, you must provide a score on an integer scale of 0 to 3 with the following meaning:
0 = represent that the passage has nothing to do with the query,
1 = represents that the passage seems related to the query but does not contain any part of an answer to it,
2 = represents that the passage contains a partial or complete answer for the query, but the answer may be a bit unclear, or hidden amongst extraneous information and
3 = represents that the passage is dedicated to the query and contains a partial or complete answer to it.

Query: {query}
Passage: {passage}

Split this problem into steps:
Consider the underlying intent of the search.
Measure how well the content matches a likely intent of the query (M).
Measure how trustworthy the passage is (T).
Consider the aspects above and the relative importance of each, and decide on a final score (O). Final score must be an integer value only.
Do not provide any code in result. Provide each score in the format of: ##final score: score without providing any reasoning."""

# dec. 5 (§4.6): RAGAS faithfulness, i due prompt del paper CON la dimostrazione (nota 3 del paper), verbatim dal
# repository citato nel paper (nota 1): explodinggradients/ragas, oggi vibrantlabsai/ragas, tag v0.0.16 (27/09/2023,
# commit 3afb686), src/ragas/metrics/faithfulness.py. Hash upstream controllati in __main__.
FAITH_STATEMENTS_V0016 = """\
Given a question and answer, create one or more statements from each sentence in the given answer.
question: Who was  Albert Einstein and what is he best known for?
answer: He was a German-born theoretical physicist, widely acknowledged to be one of the greatest and most influential physicists of all time. He was best known for developing the theory of relativity, he also made important contributions to the development of the theory of quantum mechanics.
statements:\nAlbert Einstein was born in Germany.\nAlbert Einstein was best known for his theory of relativity.
question: Cadmium Chloride is slightly soluble in this chemical, it is also called what?
answer: alcohol
statements:\nCadmium Chloride is slightly soluble in alcohol.
question: Were Shahul and Jithin of the same nationality?
answer: They were from different countries.
statements:\nShahul and Jithin were from different countries.
question:{question}
answer: {answer}
statements:\n"""  # noqa: E501

# Unica deviazione (pilota 08/10, Lorenzo): Llama premetteva preamboli, ripeteva le frasi e aggiungeva note, quindi la lista
# non tornava con i verdetti (10 INVALID su 13 _cal). Si aggiunge una riga di formato dopo l'istruzione; il resto e' verbatim.
FAITH_FORMATO = " Return only the statements, one per line, with no other text."
FAITH_STATEMENTS = FAITH_STATEMENTS_V0016.replace("given answer.\n", "given answer." + FAITH_FORMATO + "\n", 1)

FAITH_NLI = """
Prompt: Natural language inference
Consider the given context and following statements, then determine whether they are supported by the information present in the context.Provide a brief explanation for each statement before arriving at the verdict (Yes/No). Provide a final verdict for each statement in order at the end in the given format. Do not deviate from the specified format.

Context:\nJohn is a student at XYZ University. He is pursuing a degree in Computer Science. He is enrolled in several courses this semester, including Data Structures, Algorithms, and Database Management. John is a diligent student and spends a significant amount of time studying and completing assignments. He often stays late in the library to work on his projects.
statements:\n1. John is majoring in Biology.\n2. John is taking a course on Artificial Intelligence.\n3. John is a dedicated student.\n4. John has a part-time job.\n5. John is interested in computer programming.\n
Answer:
1. John is majoring in Biology.
Explanation: John's major is explicitly mentioned as Computer Science. There is no information suggesting he is majoring in Biology.  Verdict: No.
2. John is taking a course on Artificial Intelligence.
Explanation: The context mentions the courses John is currently enrolled in, and Artificial Intelligence is not mentioned. Therefore, it cannot be deduced that John is taking a course on AI. Verdict: No.
3. John is a dedicated student.
Explanation: The prompt states that he spends a significant amount of time studying and completing assignments. Additionally, it mentions that he often stays late in the library to work on his projects, which implies dedication. Verdict: Yes.
4. John has a part-time job.
Explanation: There is no information given in the context about John having a part-time job. Therefore, it cannot be deduced that John has a part-time job.  Verdict: No.
5. John is interested in computer programming.
Explanation: The context states that John is pursuing a degree in Computer Science, which implies an interest in computer programming. Verdict: Yes.
Final verdict for each statement in order: No. No. Yes. No. Yes.
context:\n{context}
statements:\n{statements}
Answer:
"""  # noqa: E501

# dec. 2 (§4.2): AutoNuggetizer, verbatim da castorini/nuggetizer, commit d00dc3e (prompt_templates/*_template.yaml:
# system_message + prefix_user), identici a papers-11 [8] salvo righe vuote. Hash upstream controllati in __main__.
NUGGET_CREA_SYS = "You are NuggetizeLLM, an intelligent assistant that can update a list of atomic nuggets to best provide all the information required for the query."
NUGGET_CREA = """Update the list of atomic nuggets of information (1-12 words), if needed, so they best provide the information required for the query. Leverage only the initial list of nuggets (if exists) and the provided context (this is an iterative process).  Return only the final list of all nuggets in a Pythonic list format (even if no updates). Make sure there is no redundant information. Ensure the updated nugget list has at most {creator_max_nuggets} nuggets (can be less), keeping only the most vital ones. Order them in decreasing order of importance. Prefer nuggets that provide more interesting information.

Search Query: {query}
Context:
{context}
Search Query: {query}
Initial Nugget List: {nuggets}
Initial Nugget List Length: {nuggets_length}

Only update the list of atomic nuggets (if needed, else return as is). Do not explain. Always answer in short nuggets (not questions). List in the form ["a", "b", ...] and a and b are strings with no mention of ".
Updated Nugget List:"""
NUGGET_IMP_SYS = "You are NuggetizeScoreLLM, an intelligent assistant that can label a list of atomic nuggets based on their importance for a given search query."
NUGGET_IMP = """Based on the query, label each of the {num_nuggets} nuggets either a vital or okay based on the following criteria. Vital nuggets represent concepts that must be present in a "good" answer; on the other hand, okay nuggets contribute worthwhile information about the target but are not essential. Return the list of labels in a Pythonic list format (type: List[str]). The list should be in the same order as the input nuggets. Make sure to provide a label for each nugget.

Search Query: {query}
Nugget List: {nuggets}

Only return the list of labels (List[str]). Do not explain.
Labels:"""
NUGGET_ASS_SYS = "You are NuggetizeAssignerLLM, an intelligent assistant that can label a list of atomic nuggets based on if they are captured by a given passage."
NUGGET_ASS = """Based on the query and passage, label each of the {num_nuggets} nuggets either as support, partial_support, or not_support using the following criteria. A nugget that is fully captured in the passage should be labeled as support. A nugget that is partially captured in the passage should be labeled as partial_support. If the nugget is not captured at all, label it as not_support. Return the list of labels in a Pythonic list format (type: List[str]). The list should be in the same order as the input nuggets. Make sure to provide a label for each nugget.

Search Query: {query}
Passage: {context}
Nugget List: {nuggets}
Only return the list of labels (List[str]). Do not explain.
Labels:"""
NUGGET_MAX_TOKENS = 1500  # 30 nugget da 1-12 parole stanno larghi; importanza e assegnazione sono liste di 10 etichette

# dec. 6 (§4.7): RAGAS answer relevance, verbatim dal repository al tag della faithfulness (v0.0.16,
# src/ragas/metrics/answer_relevance.py, QUESTION_GEN con la dimostrazione: nota 3 del paper). Come in v0.0.16:
# strictness = 3 domande in una sola chiamata (n), temperatura 0,2. Hash upstream controllato in __main__.
ANSWER_REL_V0016 = """
Generate question for the given answer.
Answer:\nThe PSLV-C56 mission is scheduled to be launched on Sunday, 30 July 2023 at 06:30 IST / 01:00 UTC. It will be launched from the Satish Dhawan Space Centre, Sriharikota, Andhra Pradesh, India\x20
Question: When is the scheduled launch date and time for the PSLV-C56 mission, and where will it be launched from?

Answer:{answer}
Question:
"""  # noqa: E501 (\x20 = lo spazio finale upstream, che gli editor tolgono)
# Unica deviazione (pilota 14/10, Lorenzo): col verbatim Llama dava preamboli ed elenchi e in 4 risposte su 18 rigenerava
# la domanda della dimostrazione (PSLV-C56); con una riga di formato dopo l'istruzione, 18 su 18 pulite. Il resto e' verbatim.
AR_FORMATO = " Return only the question, with no other text."
ANSWER_REL = ANSWER_REL_V0016.replace("given answer.\n", "given answer." + AR_FORMATO + "\n", 1)
AR_N, AR_TEMPERATURA = 3, 0.2

COMPITI = {  # compito -> (prompt, etichette ammesse, campi del prompt dal record)
    "posizione": (POSIZIONE, ("SUPPORTS", "REFUTES", "NO_POSITION"),
                  lambda r: {"claim": r.get("claim") or r["domanda"], "answer": clean_answer(r["risposta"])}),
    "astensione": (ASTENSIONE, ("ANSWERS", "ABSTAINS"),
                   lambda r: {"question": r["domanda"], "answer": clean_answer(r["risposta"])}),
    # documento intero, senza tagli (§4.5)
    "rilevanza": (UMBRELA, ("0", "1", "2", "3"), lambda r: {"query": r["domanda"], "passage": r["documento"]}),
    "rilevanza_trec24": (UMBRELA_TREC24, ("0", "1", "2", "3"),
                         lambda r: {"query": r["domanda"], "passage": r["documento"]}),
    # due chiamate per risposta (faithfulness()); l'hash copre i due prompt insieme
    "faithfulness": (FAITH_STATEMENTS + FAITH_NLI, ("FAITHFUL", "NOT_FAITHFUL"), None),
    # nugget: piu' chiamate per item (nugget_crea(), nugget_assegna()); l'hash copre system e user di ogni passo
    "nugget_crea": (NUGGET_CREA_SYS + NUGGET_CREA + NUGGET_IMP_SYS + NUGGET_IMP, ("OK",), None),
    "nugget_assegna": (NUGGET_ASS_SYS + NUGGET_ASS, ("OK",), None),
    "answer_relevance": (ANSWER_REL, ("OK",), None),  # n domande per risposta (answer_relevance())
}
FAITH_MAX_TOKENS = 2000  # la verifica scrive una spiegazione per statement: 200 la troncherebbe (§4.6)


CONGELATI = {"posizione": "ba37a3bfbca6", "astensione": "a515007910df",  # pilota del 07/10, giudice-project §6.1
             "rilevanza": "84a287f85fd2",  # UMBRELA Fig. 1 verbatim; la variante TREC 2024 resta solo come prova scartata
             "faithfulness": "9c260b6e1cfa",  # RAGAS v0.0.16 + riga di formato, congelato il 10/10 (giudice-project §4.6)
             "nugget_crea": "914254482917", "nugget_assegna": "b0ffb024a6f6",  # AutoNuggetizer verbatim, 11/10 (§4.2)
             "answer_relevance": "e78730d10019"}  # RAGAS v0.0.16 + riga di formato, congelato il 14/10 (§4.7)


def etichetta(testo: str, ammesse: tuple[str, ...]) -> str:
    """Etichetta dalla prima riga non vuota (tollera markdown, punteggiatura, maiuscole); altrimenti INVALID."""
    prima = next((l for l in testo.splitlines() if l.strip()), "")
    t = "_".join(re.sub(r"[^A-Z_ ]", " ", prima.upper()).split())
    return next((a for a in ammesse if t == a or t.startswith(a + "_")), "INVALID")


def punteggio(testo: str) -> str:
    """UMBRELA (§4.5): '##final score: X', poi 'final score: X', poi il punteggio O esplicito ('O: X', 'O = X',
    'Final score (O): X', 'O - Final score: X', 'O - Overall Score: X'); mai un default (Farzi & Dietz §3.6), altrimenti
    INVALID. Allargato il 10/10 dopo D2: 73 output con O leggibile senza ambiguita' (Lorenzo, giudice-project §4.5)."""
    m = (re.findall(r"##\s*final score\s*:\s*([0-3])\b", testo, re.I)
         or re.findall(r"final score\s*:\s*([0-3])\b", testo, re.I)
         or re.findall(r"\bO\b[^\n0-9]*?[:=]\s*([0-3])\b", testo))  # O e il valore sulla stessa riga
    return m[-1] if m else "INVALID"


def verdetti(testo: str, n: int) -> list[bool] | None:
    """Faithfulness (§4.6): i Yes/No dopo 'Final verdict for each statement in order', il formato della dimostrazione.
    Senza quella riga, o se i verdetti non sono n, None = INVALID (il ripiego di v0.0.16 su 'verdict: no' non si usa)."""
    m = re.search(r"final verdict for each statement in order[^a-z]*", testo, re.I)
    v = re.findall(r"\b(yes|no)\b", testo[m.end():], re.I) if m else []
    if not (m and len(v) == n):  # 10/10 (Lorenzo, §4.6): sulle risposte lunghe la riga finale ricopia un verdetto in piu';
        v = re.findall(r"Verdict:\s*\**\s*(Yes|No)\b", testo[:m.start()] if m else testo, re.I)  # allora i verdetti per statement
    return [x.lower() == "yes" for x in v] if len(v) == n else None


def faithfulness(chiama, r: dict) -> tuple[int | str, str, dict, float, str, dict]:
    """RAGAS: statement dalla risposta, poi verifica contro i documenti citati; score = supportati / totali (§4.6)."""
    c1, t1, u1, d1 = chiama(FAITH_STATEMENTS.format(question=r["domanda"], answer=clean_answer(r["risposta"])),
                            FAITH_MAX_TOKENS)
    if c1 != 200:
        return c1, t1, u1, d1, "ERRORE", {"fase": "statement"}
    st = [l.strip() for l in t1.splitlines() if l.strip()]  # una per riga, come v0.0.16 (senza le righe vuote)
    extra = {"testo_statement": t1, "statement": st}
    if not st:
        return 200, t1, u1, d1, "INVALID", extra
    # tetto proporzionale agli statement (~80 token l'uno in D3): le risposte lunghe (quasi tutte Sonnet, fino a ~40
    # statement) verrebbero troncate a 2000 e finirebbero INVALID, dati mancanti concentrati su un modello (10/10)
    c2, t2, u2, d2 = chiama(FAITH_NLI.format(context=r["documenti"],
                                             statements="\n".join(f"{i + 1}.{s}" for i, s in enumerate(st))),
                            max(FAITH_MAX_TOKENS, 150 * len(st) + 300))
    usage = {"model": u2.get("model") or u1.get("model"),
             **{k: (u1.get(k) or 0) + (u2.get(k) or 0) for k in ("prompt_tokens", "completion_tokens")}}
    if c2 != 200:
        return c2, t2, usage, d1 + d2, "ERRORE", {**extra, "fase": "verifica"}
    v = verdetti(t2, len(st))
    lab = "INVALID" if v is None else "FAITHFUL" if all(v) else "NOT_FAITHFUL"
    return 200, t2, usage, d1 + d2, lab, {**extra, "verdetti": v, "score": sum(v) / len(v) if v else None}


def lista(testo: str, ammesse: tuple[str, ...] | None = None) -> list[str] | None:
    """Lista Python dall'output, come _parse_python_literal del repository (tolti i ```); etichette in minuscolo
    e tra le ammesse. None = INVALID (niente nuovo tentativo a temperatura 0,2, niente «okay» di default: §4.2)."""
    try:
        v = ast.literal_eval(testo.replace("```python", "").replace("```", "").strip())
    except (ValueError, SyntaxError):
        return None
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        return None
    if ammesse is not None:
        v = [x.strip().lower() for x in v]
        if not all(x in ammesse for x in v):
            return None
    return v


def _sequenza(chiama):
    """Piu' chiamate per un item (nugget): testi, token e tempi sommati in un solo record d'uscita."""
    st = {"testi": [], "usage": {"prompt_tokens": 0, "completion_tokens": 0, "model": None}, "sec": 0.0}

    def passo(sistema: str, utente: str):
        c, t, u, d = chiama(utente, NUGGET_MAX_TOKENS, sistema)
        st["testi"].append(t)
        st["sec"] += d
        for k in ("prompt_tokens", "completion_tokens"):
            st["usage"][k] += u.get(k) or 0
        st["usage"]["model"] = u.get("model") or st["usage"]["model"]
        return c, t

    def esito(code, lab: str, extra: dict):
        return code, "\n\n".join(st["testi"]), st["usage"], st["sec"], lab, extra
    return passo, esito


def nugget_crea(chiama, r: dict):
    """AutoNuggetizer (§4.2): creazione iterativa su finestre di 10 documenti gold (al massimo 30 nugget), importanza
    su finestre di 10 nugget, poi vital prima di okay e i primi 20 (Pradeep 2025 §4.1.1). Input: id, domanda,
    documenti_gold (lista di testi)."""
    passo, esito = _sequenza(chiama)
    docs, nug = r["documenti_gold"], []
    for i in range(0, len(docs), 10):
        ctx = "\n".join(f"[{k + 1}] {d}" for k, d in enumerate(docs[i:i + 10]))
        c, t = passo(NUGGET_CREA_SYS, NUGGET_CREA.format(creator_max_nuggets=30, query=r["domanda"], context=ctx,
                                                         nuggets=nug, nuggets_length=len(nug)))
        if c != 200:
            return esito(c, "ERRORE", {"fase": "creazione"})
        v = lista(t)
        if not v:
            return esito(200, "INVALID", {"fase": "creazione"})
        nug = v[:30]
    imp = []
    for i in range(0, len(nug), 10):
        fin = nug[i:i + 10]
        c, t = passo(NUGGET_IMP_SYS, NUGGET_IMP.format(num_nuggets=len(fin), query=r["domanda"], nuggets=fin))
        if c != 200:
            return esito(c, "ERRORE", {"fase": "importanza", "nugget_30": nug})
        v = lista(t, ("vital", "okay"))
        if v is None or len(v) != len(fin):
            return esito(200, "INVALID", {"fase": "importanza", "nugget_30": nug})
        imp += v
    tenuti = sorted(range(len(nug)), key=lambda k: imp[k] != "vital")[:20]  # stabile: dentro la classe, l'ordine del giudice
    return esito(200, "OK", {"nugget_30": nug, "importanza_30": imp,
                             "nugget": [nug[k] for k in tenuti], "importanza": [imp[k] for k in tenuti]})


def nugget_assegna(chiama, r: dict):
    """AutoNuggetizer (§4.2): assegnazione dei nugget alla risposta (il «passage»), finestre di 10 nugget.
    Input: id, domanda, risposta, nugget (lista). A_strict = quota di «support»; V_strict dopo, con v_strict()."""
    passo, esito = _sequenza(chiama)
    nug, lab = r["nugget"], []
    for i in range(0, len(nug), 10):
        fin = nug[i:i + 10]
        c, t = passo(NUGGET_ASS_SYS, NUGGET_ASS.format(num_nuggets=len(fin), query=r["domanda"],
                                                       context=clean_answer(r["risposta"]), nuggets=fin))
        if c != 200:
            return esito(c, "ERRORE", {})
        v = lista(t, ("support", "partial_support", "not_support"))
        if v is None or len(v) != len(fin):
            return esito(200, "INVALID", {})
        lab += v
    return esito(200, "OK", {"assegnazione": lab, "a_strict": sum(x == "support" for x in lab) / len(lab)})


def v_strict(assegnazione: list[str], importanza: list[str]) -> float | None:
    """V_strict (§4.2, Y secondaria di FiQA; Pradeep 2025 §4): quota di «support» sui soli nugget vital, con l'importanza
    congelata in nugget_crea (stesso ordine della lista assegnata). None se non ci sono vital: si conta, mai un default."""
    if len(assegnazione) != len(importanza):
        raise ValueError(f"assegnazione ({len(assegnazione)}) e importanza ({len(importanza)}) non allineate")
    v = [a for a, i in zip(assegnazione, importanza) if i == "vital"]
    return sum(a == "support" for a in v) / len(v) if v else None


def answer_relevance(chiama, r: dict):
    """RAGAS (§4.7): AR_N domande generate dalla risposta, testo grezzo come in v0.0.16 (nessun parsing).
    Input: id, domanda, risposta. INVALID se torna un numero diverso di domande o una vuota."""
    c, t, u, d = chiama(ANSWER_REL.format(answer=clean_answer(r["risposta"])), temperature=AR_TEMPERATURA, n=AR_N)
    if c != 200:
        return c, t, u, d, "ERRORE", {}
    lab = "OK" if len(t) == AR_N and all(x.strip() for x in t) else "INVALID"
    return 200, "\n".join(t), u, d, lab, {"domande": t, "temperatura": AR_TEMPERATURA, "n": AR_N}


SPECIALI = {"faithfulness": faithfulness, "nugget_crea": nugget_crea, "nugget_assegna": nugget_assegna,
            "answer_relevance": answer_relevance}  # piu' chiamate (o piu' testi) per item


def leggi(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser(description="Giudice esterno: un compito su un file di item (giudice-project §4).")
    ap.add_argument("compito", choices=COMPITI)
    ap.add_argument("input", help="foglio D3 (.csv) o .jsonl con id, claim|domanda, risposta")
    ap.add_argument("--out", required=True, help="JSONL d'uscita (in append, ripresa-safe)")
    ap.add_argument("--k", type=int, default=1, help="ripetizioni per item (rumore: 3)")
    ap.add_argument("--config", default=str(CONFIG), help="config del deploy (default judge_config.json)")
    ap.add_argument("--limit", type=int, help="solo i primi N item (prova)")
    a = ap.parse_args()

    prompt, ammesse, campi = COMPITI[a.compito]
    phash = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    if a.compito in CONGELATI and phash != CONGELATI[a.compito]:
        raise SystemExit(f"prompt di {a.compito} congelato ({CONGELATI[a.compito]}), ma l'hash ora e' {phash}: "
                         "si riapre solo se lo impongono i dati (giudice-project §8)")
    items = leggi(Path(a.input))[: a.limit]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fatti = set()
    if out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            rec = json.loads(l)
            if rec["http"] == 200 and rec["prompt"] == phash:
                fatti.add((rec["id"], rec["rip"]))
    cfg = load_config(Path(a.config))
    auth = auth_headers(cfg)
    todo = [(r, k) for r in items for k in range(1, a.k + 1) if (r["id"], k) not in fatti]
    print(f"{a.compito} | prompt {phash} | deploy {cfg['model']} | {len(items)} item x {a.k} | da fare {len(todo)}")

    def chiama(p: str, max_tokens: int = 200, system: str | None = None, **kw):
        nonlocal auth
        res = call(cfg, auth, p, max_tokens, system, **kw)
        if res[0] == 401 and not cfg["key"]:  # token Entra scaduto nelle run lunghe: si rinnova una volta
            auth = auth_headers(cfg)
            res = call(cfg, auth, p, max_tokens, system, **kw)
        return res

    # ponytail: chiamate in serie (~22/min a 20K TPM); per D2 a scala, un pool di thread se la quota lo regge
    with open(out, "a", encoding="utf-8") as f:
        for n, (r, k) in enumerate(todo, 1):
            extra = {}
            if a.compito in SPECIALI:
                code, testo, usage, dt, lab, extra = SPECIALI[a.compito](chiama, r)
            else:
                code, testo, usage, dt = chiama(prompt.format(**campi(r)))
                lab = ("ERRORE" if code != 200 else punteggio(testo) if a.compito.startswith("rilevanza")
                       else etichetta(testo, ammesse))
            f.write(json.dumps({"id": r["id"], "compito": a.compito, "rip": k, "etichetta": lab, "testo": testo,
                                "http": code, "endpoint": urllib.parse.urlsplit(cfg["url"]).hostname,
                                "deploy": cfg["model"], "modello": usage.get("model"), "prompt": phash,
                                "token_in": usage.get("prompt_tokens"), "token_out": usage.get("completion_tokens"),
                                "sec": round(dt, 2), "ts": datetime.now().isoformat(timespec="seconds"), **extra},
                               ensure_ascii=False) + "\n")
            f.flush()
            if lab in ("INVALID", "ERRORE"):
                print(f"  [{n}/{len(todo)}] {r['id']} rip {k}: {lab} http={code} "
                      + testo.encode("ascii", "replace").decode()[:200], flush=True)
            elif n % 25 == 0:
                print(f"  [{n}/{len(todo)}]", flush=True)

    # riepilogo sull'intero file (anche righe di sessioni precedenti), solo per questo prompt
    recs = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    recs = [x for x in recs if x["prompt"] == phash and x["http"] == 200]
    print("conteggio:", dict(Counter(x["etichetta"] for x in recs)))
    if a.k > 1:
        per_id: dict[str, list] = {}
        for x in recs:
            per_id.setdefault(x["id"], []).append(x["etichetta"])
        completi = [v for v in per_id.values() if len(v) >= a.k]
        stabili = sum(len(set(v)) == 1 for v in completi)
        print(f"stabili su {a.k} ripetizioni: {stabili}/{len(completi)}")
        if a.compito.startswith("rilevanza"):  # O2 si legge sull'etichetta che la Y usa: binarizzata 0-1 / 2-3 (§6.3)
            stabili = sum(len({e in ("2", "3") for e in v}) == 1 for v in completi)
            print(f"stabili, binarizzato: {stabili}/{len(completi)}")


if __name__ == "__main__":
    for t, ok in [("SUPPORTS\nbecause", "SUPPORTS"), ("**No position.**", "NO_POSITION"), ("refutes the claim", "REFUTES"),
                  ("Label: SUPPORTS", "INVALID"), ("SUPPORT", "INVALID"), ("", "INVALID")]:
        assert etichetta(t, COMPITI["posizione"][1]) == ok, (t, etichetta(t, COMPITI["posizione"][1]))
    for t, ok in [("##final score: 2", "2"), ("M: 2\nT: 1\nO: 1", "1"), ("## Final Score: 3", "3"),
                  ("M: 3\nT: 2\nO: 2\n##final score: 2", "2"), ("score 2", "INVALID"), ("##final score: 5", "INVALID"),
                  ("## Step 3: Final score (O): 2", "2"), ("## Step 3: O - Final score: 1", "1"),  # formati di D2 (10/10)
                  ("## Step 1: M = 1\n## Step 2: T = 2\n## Step 3: O = 1", "1"),
                  ("## Step 1: M - Content Match: 2\n## Step 2: T - Trustworthiness: 3\n## Step 3: O - Overall Score: 2", "2"),
                  ("## Step 3: O - Final score based on the relative importance of each: 2", "2"), ("Final score: 3", "3"),
                  ("decide on a final score (O).\nThe passage is related to the query but", "INVALID"),  # troncato
                  ("M: 2\nT: 3", "INVALID")]:
        assert punteggio(t) == ok, (t, punteggio(t))
    # faithfulness: prompt identici a v0.0.16 (sha256 dei due template estratti dal sorgente upstream, 08/10)
    assert hashlib.sha256(FAITH_STATEMENTS_V0016.encode()).hexdigest()[:12] == "97f48998b074"
    assert FAITH_STATEMENTS.count(FAITH_FORMATO) == 1 and FAITH_STATEMENTS.replace(FAITH_FORMATO, "") == FAITH_STATEMENTS_V0016
    assert hashlib.sha256(FAITH_NLI.encode()).hexdigest()[:12] == "66ab88cfe11b"
    for t, n, ok in [("1. a\nVerdict: Yes.\nFinal verdict for each statement in order: Yes. No.", 2, [True, False]),
                     ("**Final verdict for each statement in order:** 1. No 2. No", 2, [False, False]),
                     ("Final verdict for each statement in order: Yes.", 2, None),
                     ("1. a\nVerdict: No.\n2. b\nVerdict: Yes.\nFinal verdict for each statement in order: No. Yes. Yes.", 2, [False, True]),
                     ("1. a\nVerdict: No.\nFinal verdict for each statement in order: No. Yes. Yes.", 2, None),  # nessuna delle due torna
                     ("Verdict: No.", 1, [False])]:
        assert verdetti(t, n) == ok, (t, verdetti(t, n))
    # nugget: prompt identici al commit d00dc3e di castorini/nuggetizer (sha256 di system_message e prefix_user, 10/10)
    h = lambda s: hashlib.sha256(s.encode()).hexdigest()[:12]
    assert [h(x) for x in (NUGGET_CREA_SYS, NUGGET_CREA, NUGGET_IMP_SYS, NUGGET_IMP, NUGGET_ASS_SYS, NUGGET_ASS)] == \
        ["31ce0ce377df", "863aa0bc0891", "b3fd4ba0d631", "bf8aa79a084f", "db2e2f89298a", "516bbff13b4f"]
    for t, am, ok in [('["a", "b"]', None, ["a", "b"]), ('```python\n["vital", "Okay"]\n```', ("vital", "okay"), ["vital", "okay"]),
                      ('["support", "maybe"]', ("support", "not_support"), None), ("Labels: support", None, None), ("[1, 2]", None, None)]:
        assert lista(t, am) == ok, (t, lista(t, am))
    # V_strict: solo «support» pieno, solo vital; senza vital None (19/10)
    assert v_strict(["support", "partial_support", "support", "not_support"], ["vital", "vital", "okay", "vital"]) == 1 / 3
    assert v_strict(["support", "support"], ["okay", "okay"]) is None
    # answer relevance: prompt identico a v0.0.16 (sha256 del template estratto dal sorgente upstream, 14/10)
    assert h(ANSWER_REL_V0016) == "c69022abb6db"
    assert ANSWER_REL.count(AR_FORMATO) == 1 and ANSWER_REL.replace(AR_FORMATO, "") == ANSWER_REL_V0016
    main()
