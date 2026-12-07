# Third-party notices

Most of this repository is original work released under the MIT license (see [`LICENSE`](LICENSE)). The parts listed below come from other projects and keep their own licenses.

## Judge prompts in `tesi-lab/judge/judge.py`

The external judge uses published prompts copied verbatim from their authors' repositories, so that each measure stays identical to the published method. All three sources are released under the Apache License 2.0; a copy of the license is in [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt).

| Prompt | Source | Changes |
|---|---|---|
| Faithfulness (statement extraction and verdicts) | [RAGAS](https://github.com/explodinggradients/ragas), tag v0.0.16 (commit `3afb686`), `src/ragas/metrics/faithfulness.py` | One format line added after the extraction instruction |
| Answer relevance (question generation) | RAGAS, tag v0.0.16, `src/ragas/metrics/answer_relevance.py` | One format line added after the instruction |
| Nugget creation, importance and assignment | [AutoNuggetizer](https://github.com/castorini/nuggetizer) (`castorini/nuggetizer`, commit `d00dc3e`), `prompt_templates/*_template.yaml` | None |
| Context relevance | [UMBRELA](https://github.com/castorini/umbrela) (`castorini/umbrela`), `qrel_zeroshot_bing.yaml` | None. The UMBRELA license file carries the notice "Copyright 2019-2021 Pyserini authors" |

`judge.py` also keeps, as a discarded calibration variant (`rilevanza_trec24`), the version of the UMBRELA prompt reported in Figure 2 of Upadhyay et al. (2025), *A large-scale study of relevance assessments with large language models using UMBRELA*, ICTIR '25.

## Fonts

Figtree (`Analysis/general/font/`, `presentation/fonts/`) and Quicksand (`presentation/fonts/`) are licensed under the SIL Open Font License 1.1. The license texts sit next to the font files.

## Corpus text

The evaluation results quote questions, answers and documents from three BEIR corpora, for research purposes. SciFact is distributed under CC BY 4.0 (claims) and ODC-By (abstracts). FiQA and NFCorpus do not declare a license, and their text remains under the terms of the original datasets. The corpora themselves are not redistributed: `tesi-lab/corpus/fetch_corpus.py` downloads them from the BEIR hosting.

## Copilot Studio agent definitions

The agent definitions in `tesi-lab/driver/agents/` and `tesi-lab/seed/` were generated with Microsoft Copilot Studio and the Power Platform CLI, and include the default system topics that Copilot Studio creates for every agent.
