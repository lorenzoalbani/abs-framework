# tesi-lab

The experimental pipeline of the thesis: it prepares the corpora, builds the 57 Copilot Studio agents from a factorial matrix, runs their evaluations and scores the answers with the external judge. It also holds everything those steps produced. How the stages fit together, and how to run them, is explained in the [main README](../README.md#the-pipeline).

| Folder | Contents |
|---|---|
| `corpus/` | `fetch_corpus.py` downloads a BEIR corpus; `build_slice.py` turns it into one document per file plus the list of test questions (`probe.csv`); `build_nogold.py` and `build_counterfactual.py` derive the knowledge bases of the two probes; `build_testset.py` writes the test sets for Agent Evaluation. |
| `matrix/` | The factorial design. `gen_variants.py` writes `variants.csv`, one row per agent; `gen_rest_study.py` writes the grids of the retrieval mini-study and of the noise study; `build_azure_indexes.py` builds the eight Azure AI Search indexes. |
| `seed/`, `semino-template.yaml` | The seed agent built once in the UI, and the frozen template extracted from it. |
| `driver/` | Headless provisioning with the Power Platform CLI. `Invoke-FaseB.ps1` creates, binds, authors, pushes and publishes each agent; `Invoke-Pull.ps1` pulls the configurations back. `agents/` holds the 57 agent definitions as pulled at the end of the experiment, and `run-log.csv` logs every driver action. |
| `eval/` | Evaluation through the Copilot Studio REST API: `run_batch.py` takes all the agents through their runs, unattended, and `run_eval.py` handles a single agent. `results.py` merges each run with its CSV export. `results/` holds every run: one folder per batch of 100 questions (`100`, `200`, `300`, parts of one test set of 300), plus the probes and the mini-study. |
| `judge/` | The external judge. `judge.py` runs one frozen prompt per task, and `d2_input.py` prepares its inputs. `d2/` holds the inputs and judgments of the whole experiment. `d3/` holds the validation against human annotations, built with `d3_sample.py`, annotated blind with `d3_annota.html` and compared with `d3_confronto.py`. |
| `tool/` | The frozen BM25 search service behind the tool of hypothesis H13, its OpenAPI description and its call log. |

Comments and notes in this folder are in Italian.
