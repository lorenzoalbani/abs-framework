<p align="center">
  <img src="docs/abs-logo.png" alt="ABS framework" width="720">
</p>

<p align="center">
  <b>Agent Business Success</b>: a multidimensional framework for evaluating enterprise generative AI agents,<br>
  with a controlled experiment on Microsoft Copilot Studio
</p>

<p align="center">
  <a href="thesis.pdf">Thesis (PDF)</a> ·
  <a href="presentation/slides.pdf">Defense slides</a> ·
  <a href="#what-the-experiment-found">Findings</a> ·
  <a href="#running-it-again">Running it again</a>
</p>

This repository holds the code, the data and the results behind my master's thesis in Data Science and Business Informatics at the University of Pisa (academic year 2025–26, supervisor Prof. Patrizio Dazzi). The thesis grew out of an internship at Microsoft Italy. Everything needed to check how the numbers were obtained is here, from the scripts that built the agents to the notebooks that produced every table and figure.

## Why ABS

Enterprise platforms have made it easy to build an AI agent. Knowing whether the agent is any good, and whether it will hold up once people start relying on it, is much harder. ABS is a framework for that second question. Following DeLone and McLean's model of information systems success, it does not collapse an agent into a single score. Instead it describes the agent with a profile across four dimensions (Design, Quality, Adoption and Trust) plus a cross-cutting Ops maturity, 32 constructs in all.

<p align="center">
  <img src="docs/figures/fig-3.1-abs-framework.png" alt="The ABS framework: Design, Quality, Trust and Adoption with their constructs, and Ops maturity across all of them" width="480">
  <br><sub>Figure 3.1 of the thesis. The four dimensions with their constructs and Ops maturity across them. Solid arrows are the hypotheses tested in the experiment; dashed arrows are propositions left untested.</sub>
</p>

A framework of this kind is only useful if its measures can be trusted. So the thesis puts ABS itself to the test, on the part that can be tested in a lab: the link from design choices to the quality of the answers (hypotheses H1 to H13) and the performance side of Trust.

## The experiment

The test is a controlled experiment. Its agents were built so that their design differences were known in advance, which means the framework can be checked against differences that are known to be there. Fifty-seven agents were created in Microsoft Copilot Studio from a single frozen template and published from scripts. They answer questions with retrieval-augmented generation over three public corpora from the BEIR benchmark: SciFact, FiQA and NFCorpus. What changes from agent to agent is the language model (GPT-4.1, GPT-5 Chat or Claude Sonnet 4.6) and the way documents are retrieved, either the platform's managed SharePoint knowledge or one of eight Azure AI Search indexes. Further variants add classic orchestration, self-reflection, a search tool, or a knowledge base stripped of the documents that hold the answer. Identical copies of the baseline agents measure how much identical agents differ from each other, which becomes the resolution of the framework.

Every answer was scored twice: by the platform's own evaluator, and by an external judge from a different model family (Llama-3.3-70B-Instruct, with mistral-medium-2505 as a sensitivity check). The judge was validated against human annotations before its scores were used.

<p align="center">
  <img src="docs/figures/fig-5.1-pipeline.png" alt="The experimental pipeline: build in Copilot Studio and the Power Platform CLI, evaluation through the REST API, analysis with the external judge" width="100%">
  <br><sub>Figure 5.1 of the thesis. The experimental pipeline, from the seed agent to the external judge. Dashed boxes are the few steps done by hand in the interface; everything else runs from scripts.</sub>
</p>

| | |
|---:|:---|
| **57** | Copilot Studio agents, built and published from code |
| **17,100** | answers: 300 questions on each of the three corpora |
| **275** | evaluation runs, most of them launched overnight by a batch script |
| **90,000+** | calls to the external judge, with prompts frozen by hash |
| **550+** | items annotated blind by hand to validate the judge |
| **4,800** | repeated trials to measure run-to-run consistency (pass^k) |
| **48** | retrieval configurations in a separate mini-study on the Azure indexes |
| **~6,000** | lines of Python and PowerShell, plus 23 analysis notebooks in Python and R |

The experiment ran between July and October 2026 on the Copilot Studio standard harness.

## What the experiment found

On the part of ABS that the lab exercises, the framework meets the validity criterion that was fixed before any outcome was computed. The judge's measures measure what they claim and are repeatable. Identical agents give equivalent results within 5 percentage points, the resolution ABS declares. And ABS sees the differences the design is meant to produce, most clearly when the knowledge base does not contain the documents with the answer.

As for design, only one effect is clearly seen: the choice of model on FiQA, with 8.9 points between the best and the worst model. The other effects are small or null, and none of the agentic factors, each changed one at a time, makes a visible difference. On these agents, quality is decided in generation more than in retrieval. The two directional hypotheses, H4 and H6, go in the expected direction.

<p align="center">
  <img src="docs/figures/fig-6.16-hypotheses.png" alt="Effects of hypotheses H1 to H13 in points with 95% intervals, by corpus, against a resolution band of plus or minus 5 points" width="760">
  <br><sub>Figure 6.16 of the thesis. The effect behind each hypothesis, in points with its 95% interval, against the ±5-point resolution band. Filled black markers are effects that are seen; the NoGold probe (H6) runs off the scale on SciFact and NFCorpus.</sub>
</p>

The complementary analyses show where the real risk is: agents answering without evidence, far more than agents refusing to answer when they could. The platform's native evaluator does not catch this. It fails correct abstentions, and it passes answers that repeat a false value planted in the knowledge base.

<p align="center">
  <img src="docs/figures/fig-6.19-counterfactual.png" alt="Answers on a falsified knowledge base by class, and the share of each class passed by the native evaluator" width="620">
  <br><sub>Figure 6.19 of the thesis. Answers on a knowledge base in which a key number was falsified. Where the model does not already know the true value, 19 answers repeat the false one, and the native evaluator passes every one of them, while it passes none of the abstentions.</sub>
</p>

The constructs that need real users and a real organization (Adoption, the process side of Trust and Ops maturity) are outside what a lab can test. For these the thesis brings qualitative evidence from interviews with practitioners and a written Q&A with the CEO of Microsoft Italy: twelve of the thirteen constructs the interviews cover are reflected in practice.

## What is in the repository

<p align="center">
  <img src="docs/repo-map.svg" alt="Map of the repository: nested circles for folders, file circles sized by bytes and coloured by type" width="100%">
</p>

The map shows where the weight of the repository sits. Most of it is evidence: the raw evaluation runs and the judge's verdicts in `tesi-lab/`, and the analysis datasets in `Analysis/`. The code that produced them is small by comparison.

[`tesi-lab/`](tesi-lab/) is the experimental pipeline. It prepares the corpora, generates the matrix of the 57 agents, creates and publishes them through the Power Platform CLI, runs their evaluations through the Copilot Studio REST API and sends every answer to the external judge. It also keeps everything those steps produced: the agent definitions, every evaluation run, the judge's inputs and verdicts, and the human annotations used to validate the judge.

[`Analysis/`](Analysis/) contains the notebooks that turn those results into the numbers, tables and figures of the thesis, one folder per analysis. The three notebooks with mixed models are in R; the others are in Python.

[`presentation/`](presentation/) contains the slides of the thesis defense, as a PDF and as the original animated HTML deck, which you can open locally in a browser.

If you are reading the thesis and want to find the code or data behind a section, this table points to it.

| Thesis | Where to look |
|---|---|
| 5.2 Preparation of the corpora | `tesi-lab/corpus/` |
| 5.3 Factors and matrix of the 57 agents, App. A | `tesi-lab/matrix/` (`variants.csv`, `gen_variants.py`, `build_azure_indexes.py`) |
| App. A.3 The frozen template | `tesi-lab/seed/semino/`, `tesi-lab/semino-template.yaml` |
| 5.5 Implementation and execution, App. B | `tesi-lab/driver/`, `tesi-lab/eval/`, `tesi-lab/tool/` |
| 5.6–5.7 Measures and validation of the judge, App. C | `tesi-lab/judge/` |
| 5.8 The validity criterion | `Analysis/general/fattibilita_margine_ancore.ipynb` |
| 6.1 The judged data | `Analysis/general/conteggi_d2.ipynb`, `Analysis/general/dataset_d5.ipynb` |
| 6.2 Level 1: validity of the measure | `tesi-lab/judge/d3_confronto.py`, `Analysis/giudice/figure_d3.ipynb`, `Analysis/general/gruppi_noti.ipynb` |
| 6.3 Level 2: validity of the framework | `Analysis/general/`: `criterio_livello2.ipynb`, `struttura_a.ipynb`, `o4_convergenza.ipynb`, `ordine_modelli.ipynb` |
| 6.4 Hypotheses H1–H13 | `Analysis/general/`: `struttura_a.ipynb` (H2–H4, H7–H9), `struttura_b.ipynb` (H1, H5, H10), `criterio_livello2.ipynb` (H6), `struttura_c.ipynb` (H11–H13), `secondarie.ipynb` |
| 6.5 Complementary analyses | `Analysis/`: `pass_k/`, `counterfactual/`, `tool/`, `scomposizione/`, `info_integration/`, `policy_adherence/`, `intent_task/`, `rest_study/`, `rumore/` |
| App. E Statistics | `Analysis/general/gruppi_noti.ipynb` (parametric bootstrap) |

If you only want the data, start from [`Analysis/general/dataset_d5.csv`](Analysis/general/dataset_d5.csv). It has one row per answer (17,100 rows and 83 columns) with the agent and its design factors, the native scores, the measures computed on the citations, the retrieval probe of the Azure indexes and the external judge's labels. The texts of questions and answers are in `dataset_d5_testi.csv`, with the same keys.

## Running it again

The analyses can be rerun on any machine. The agents cannot, at least not exactly as they were. On 12 November 2026 GPT-4.1 and GPT-5 Chat were retired from the Copilot Studio standard harness, so the agent runs are a record of the platform at that time. Everything downstream of the saved answers, from the judge to the statistics, can be repeated. The judge is an open-weights model, so it does not depend on any one provider.

### The analyses

You need Python 3.13 with Jupyter, pandas, NumPy, SciPy, statsmodels, matplotlib, `python-docx` and `pytrec-eval-terrier`. For the three R notebooks (`struttura_a`, `struttura_b`, `gruppi_noti`) you also need R with IRkernel and `lme4`.

The BEIR corpora are not redistributed here, and several notebooks read their labels. Rebuild them first, from the repository root, with the same parameters as the experiment (about 1 GB in `tesi-lab/corpus/data/`):

```bash
python tesi-lab/corpus/fetch_corpus.py --name scifact
python tesi-lab/corpus/fetch_corpus.py --name fiqa
python tesi-lab/corpus/fetch_corpus.py --name nfcorpus
python tesi-lab/corpus/build_slice.py --name scifact --full
python tesi-lab/corpus/build_slice.py --name nfcorpus --full
python tesi-lab/corpus/build_slice.py --name fiqa --queries 300 --distractors 4500
python tesi-lab/corpus/build_nogold.py --src data/scifact_full
python tesi-lab/corpus/build_nogold.py --src data/fiqa_slice
python tesi-lab/corpus/build_nogold.py --src data/nfcorpus_full
python tesi-lab/corpus/build_counterfactual.py --name scifact
```

<details>
<summary>The BEIR snapshot used in the experiment</summary>

The three archives were downloaded in July 2026 from the BEIR hosting (`public.ukp.informatik.tu-darmstadt.de`). You can check that `fetch_corpus.py` gives you the same files:

| Corpus | Archive | Size (bytes) | SHA-256 |
|---|---|---:|---|
| SciFact | `scifact.zip` | 2,816,079 | `d2edca2180a430f03c0c447c03412727db813f017abf1024a1afafa9ec64f1e5` |
| FiQA | `fiqa.zip` | 17,948,027 | `8e1e74f8f7a5dd061fa2b639f3963aa744988bf29fe9ff1e4034d5717db12466` |
| NFCorpus | `nfcorpus.zip` | 2,448,432 | `75bdd26d2e903a655dd684a1f4e8074d1249f4fb6a4969304427fcef6fdc94d4` |

</details>

Then open the notebooks from their own folder, which is Jupyter's default, and run them top to bottom. Each one reads `tesi-lab/` without writing to it. `dataset_d5.ipynb` rebuilds the analysis dataset, which is already included, and the notebooks of the hypotheses save the data for their figures in `Analysis/general/figure_dati/`. The figure cells write PDFs to `Capitoli/generazione/Figure/`, the figure folder of the thesis sources, so create it first with `mkdir -p Capitoli/generazione/Figure`. The notebooks were written to run from scratch but have not been rerun inside this repository.

### The pipeline

Running the pipeline again needs:

- a Copilot Studio environment, with the Power Platform CLI (`pac`) and PowerShell 7;
- an Entra app registration with the delegated permission `CopilotStudio.MakerOperations`, for the evaluation API;
- Azure AI Search, an Azure OpenAI resource with the two `text-embedding-3` models, and Azure deployments of the judges.

Configuration lives in three files that are not in the repository. Copy each `*.example.json` (in `tesi-lab/eval/`, `tesi-lab/matrix/` and `tesi-lab/judge/`) to the same name without `.example` and fill in your values. The judge format also serves `tesi-lab/judge/judge_config mistral.json` and `Analysis/rumore/judge_config_gpt.json`; with an empty `key` the judges authenticate with an Entra token from `az`. A few addresses of the original lab are written in the code as placeholders: replace `TENANT` in `tesi-lab/matrix/gen_variants.py` and `tesi-lab/tool/search_service.py`, and `AOAI-RESOURCE` in `tesi-lab/matrix/azure_pilot_defs.json` and `tesi-lab/judge/d2_answer_relevance.py`.

<details>
<summary>The stages, in order</summary>

Paths are relative to `tesi-lab/`.

1. **Corpora.** Rebuild them as above, then upload the `.docx` files of each knowledge base to a SharePoint site: one site per corpus, plus one per NoGold corpus.
2. **Matrix.** `matrix/gen_variants.py` writes `variants.csv`, `matrix/gen_rest_study.py` the grids of the mini-study and of the noise study, and `matrix/build_azure_indexes.py` builds the eight indexes.
3. **Agents.** `driver/Invoke-FaseB.ps1` reads `variants.csv` and, for each agent, runs create, bind, author, push and publish with `pac copilot`, starting from `semino-template.yaml`. The few settings the CLI does not propagate are set once per agent in the interface (Section 5.5.2 and Appendix A.3 of the thesis); their values can be read in each agent's `settings.mcs.yml`.
4. **Test sets.** `corpus/build_testset.py` writes the CSV files, imported into Agent Evaluation in the UI (at most 100 questions each).
5. **Runs.** `eval/run_batch.py` takes the agents through their runs one after the other, unattended (`--phase azure` for the Azure arm, `--n` for pass^k); `eval/run_eval.py` does the same for a single agent. The CSV export of each run, which carries the citations, is downloaded from the UI, and `eval/results.py` merges it with the run.
6. **Judge.** `judge/d2_input.py` prepares the inputs and `judge/judge.py <task> <input> --out <file>` judges them; the tasks are `posizione`, `astensione`, `rilevanza`, `faithfulness`, `nugget_crea`, `nugget_assegna` and `answer_relevance`. The validation goes through `judge/d3_sample.py`, the annotation page `judge/d3_annota.html` and `judge/d3_confronto.py`.
7. **Tool and noise study.** `tool/search_service.py` serves the frozen BM25 search behind the tool, through a dev tunnel and a custom connector (`tool/openapi.json`). `Analysis/rumore/rumore.py` builds the contexts of the noise study and generates the answers with GPT-4.1.

</details>

## About the data

The results quote questions, answers and documents from the three corpora, for research purposes. SciFact is distributed under CC BY 4.0 (claims) and ODC-By (abstracts). FiQA and NFCorpus do not declare a license, and their text remains under the terms of the original datasets.

The identifiers of the lab tenant and of its Azure resources have been replaced with placeholders (`TENANT`, `TENANT-ID`, `ENV-ID`, `CONNECTION-ID`, `OWNER-ID`, `SEARCH-SERVICE`, `JUDGE-RESOURCE`, `AOAI-RESOURCE`, `TUNNEL`), and the local paths in the driver log are relative to the repository root. Nothing else in the results has been changed. The raw material of the interviews is not included; the interview guide is in Appendix D of the thesis.

The work was done in Italian, so code comments, notebook text and many file and column names are in Italian. The terms that recur most are *agente* (agent), *lotto* (batch), *domanda* and *risposta* (question and answer), *giudice* and *giudizi* (judge and judgments), *posizione* (position on a SciFact claim), *astensione* (abstention), *rilevanza* (relevance), *àncore* (anchors, the identical copies of a baseline agent) and *sonda* (probe). The notebooks also keep the working notes written while the analyses were designed, and some of them refer to internal documents that are not part of this repository.

## License

The code and the data produced in this work are released under the MIT license (see [`LICENSE`](LICENSE)). The judge prompts taken from RAGAS, AutoNuggetizer and UMBRELA are under the Apache License 2.0, the fonts under the SIL Open Font License, and the corpus text under the terms of the original datasets: see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@mastersthesis{albani2026abs,
  author = {Albani, Lorenzo},
  title  = {{ABS}: A multidimensional framework for evaluating enterprise generative {AI} agents, with a controlled experiment on {Microsoft Copilot Studio}},
  school = {University of Pisa},
  year   = {2026},
  url    = {https://github.com/lorenzoalbani/abs-framework}
}
```
