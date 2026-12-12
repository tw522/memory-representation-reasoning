# Memory Representation × Reasoning Type

**Temple University · Master’s Computer Science Capstone**

How much does the way an LLM stores a conversation matter when it later answers questions about facts, time, or connections across turns?

This study compares three ways to represent the same conversation under a common retrieval strategy and memory budget. Across **1,428 questions and 4,284 responses**, Atomic Facts had the highest mean LoCoMo F1 in every category. Its advantage over Event Memory was largest on factual questions and just **0.0026 F1** on multi-hop questions. The overall interaction test was inconclusive (*p* = 0.0742).

[Results](#results) · [Statistical analysis](#statistical-analysis) · [Memory and retrieval](#memory-and-retrieval) · [Reproducibility](#reproducibility) · [Data and redistribution](#data-and-redistribution)

> **Post-experiment evaluation amendment.** The original plan designated human-scored Binary Semantic Accuracy as primary. After formal generation and inspection of the secondary Mechanical F1 results, the researcher adopted original LoCoMo Mechanical F1 as the main reported quantitative measure because large-scale human annotation was infeasible. Neither full human evaluation nor the proposed LLM-assisted alternative was completed. The original questions, answers, references, generation settings and F1 values were retained. All inferential results are exploratory. The archived `secondary` field records the analysis’s original designation.

## Motivation and research questions

A short fact can fit alongside many other entries. A longer event or summary can keep related details together but leave less room for other entries. Under a fixed token budget, both the information retained and the information retrieved may affect the answer.

- **Main question.** How does memory representation affect LLM performance across reasoning types?
- **Exploratory question.** Can information preservation and retrieval effectiveness help explain the observed differences?

| Original hypothesis | What the experiment showed |
| --- | --- |
| H1. The effectiveness of each representation varies by reasoning type. | Differences varied descriptively. The omnibus test did not establish an interaction. |
| H2. Event Memory may perform better on temporal reasoning. | Atomic had the highest temporal mean. No temporal pair passed the adjusted 0.05 threshold. |
| H3. Summary Memory may reduce storage costs while losing supporting information. | Summary had the fewest entries and lowest source-ID coverage. Event used the fewest content tokens. ID coverage cannot establish semantic loss. |

## System architecture

```mermaid
flowchart TD
    D[LoCoMo10 dialogue and session times] --> G[Session-level generation]
    G --> A[Atomic Facts]
    G --> E[Event Memory]
    G --> S[Summary Memory]
    A --> R[Same-conversation keyword ranking]
    E --> R
    S --> R
    Q[Question] --> R
    R --> B[Whole entries with dates within 256 tokens]
    B --> L[Common QA prompt and local Qwen model]
    Q --> L
    L --> F[Original LoCoMo Mechanical F1]
    T[Original gold answer] --> F
    F --> P[Paired analysis by conversation]
```

Each branch runs separately for the same question. The diagram shows shared processing steps. Memories from different branches are never pooled.

| Representation | Unit stored | Entries |
| --- | --- | ---: |
| [Atomic Facts](src/generate_atomic.py) | An explicit, independently verifiable proposition | 2,373 |
| [Event Memory](src/generate_event.py) | Related actions, participants and circumstances grouped into an event | 709 |
| [Summary Memory](src/generate_summary.py) | One narrative summary per session | 272 |

## Experimental design

The [frozen configuration](config/formal-v1.json) records the formal selection, exclusions, model options, dataset fingerprint and approval digest.

| Setting | Formal experiment |
| --- | --- |
| Dataset | LoCoMo10, 10 conversations and 272 sessions |
| Conditions | Three representations × factual (4), temporal (2) and multi-hop (1) questions |
| Selection | 1,444 target questions minus 15 calibration items and one exposed smoke-test item, `conv-30:0` |
| Pairing | Same 1,428 questions in each condition, identified by conversation and zero-based QA index |
| Inference | Local Ollama 0.33.3, `qwen2.5:7b`, temperature 0, context 4,096 tokens, generation reserve 128 tokens |
| Hardware | Apple MacBook Air M3, 16 GB RAM |
| Retrieval | Stable descending count of shared unique lowercase words within one conversation |
| Budget | 256 tokens including ISO session dates and separators. Selected by entry sizes and capacity before formal QA |
| Answering | [Common prompt](src/answer.py) with a short answer or an explicit abstention when memory is insufficient |

[Retrieval](src/retrieve_budget.py) considers complete entries in ranked order and skips any that do not fit. The three representations use the same serialization and budget. The original run committed 808 of 816 session records. Seven Atomic records used bounded source-ID validation feedback. One Event record required deterministic removal of duplicate evidence IDs. All eight passed the original structural checks and were exported separately with the original records. No manual semantic rewriting was applied.

## Results

**Mean Mechanical F1** on a 0–1 scale. The overall column weights questions equally. It is not the simple mean of the three category columns.

| Representation | Factual (836) | Temporal (315) | Multi-hop (277) | Overall (1,428) |
| --- | ---: | ---: | ---: | ---: |
| Atomic Facts | **0.2427** | **0.0857** | **0.1060** | **0.1816** |
| Event Memory | 0.1698 | 0.0548 | 0.1034 | 0.1316 |
| Summary Memory | 0.1287 | 0.0375 | 0.0583 | 0.0949 |

![Mechanical F1 by reasoning type with 95% conversation jackknife intervals](evaluation/final-report-v1/f1.png)

[Vector figure](evaluation/final-report-v1/f1.pdf) · [Cell estimates and intervals](evaluation/final-report-v1/cells.csv) · [Overall and sensitivity tables](evaluation/final-report-v1/summary.csv)

The [scoring wrapper](src/locomo_f1.py) loads the original LoCoMo functions. Factual and temporal answers use token-multiset F1 after normalization and Porter stemming. Multi-hop scoring splits answers on commas and averages the best predicted match for each gold segment. Per-answer scores are rounded to three decimals before averaging. All 4,284 scores were checked against the original evaluator. A lexical score of 1 can still miss semantic problems.

### Diagnostic findings

- **Temporal.** Even when all annotated evidence IDs were retrieved, F1 was zero in 125/186 Atomic, 127/174 Event and 90/105 Summary cases. A memory can preserve a session timestamp while dropping the relative time of the event.
- **Multi-hop.** Atomic outscored Event on 71 questions and trailed on 60. Of 146 ties, 135 were joint zeros. The small mean gap does not establish equivalence.
- **Summary.** Exact abstentions occurred in 955 answers, compared with 701 for Atomic and 817 for Event. This co-occurred with lower ID recall and fewer retrieved entries. The design cannot isolate a causal mechanism.

The local qualitative review inspected nine matched question triplets across five conversations. Within each reasoning category, valid-ID cases were grouped into all-one, all-zero and mixed zero/one outcomes. Each group contributed the first question in ascending SHA-256 order of `42:<conversation>:<index>`. No temporal triplet had three perfect scores, so a supplemental temporal question beginning with “When” with at least one perfect answer was selected by the same ordering. These deliberately contrasting examples do not estimate population error rates. [Aggregate diagnostics](evaluation/final-report-v1/diagnostics.csv)

## Statistical analysis

Pointwise 95% intervals for question-weighted means and paired raw F1 differences use a delete-one-conversation jackknife and a *t* critical value with *G* − 1 degrees of freedom. Tests instead weight each conversation equally. For example, Atomic minus Event on multi-hop changes from +0.0026 pooled to −0.0110 under equal conversation weights.

For each reasoning type, two-sided paired tests enumerate all 1,024 conversation sign patterns. This assumes independent conversations and joint sign symmetry of the null contrasts. The global interaction statistic uses the maximum standardized absolute sum across nine differences of differences. Holm adjustment is applied separately to nine pairwise tests and nine interaction contrasts per analysis scope.

| Contrast | Factual Δ / adjusted p | Temporal Δ / adjusted p | Multi-hop Δ / adjusted p |
| --- | ---: | ---: | ---: |
| Atomic − Event | +0.0729 / 0.0293 | +0.0309 / 0.1758 | +0.0026 / 0.6914 |
| Atomic − Summary | +0.1140 / 0.0176 | +0.0482 / 0.0625 | +0.0477 / 0.0234 |
| Event − Summary | +0.0411 / 0.0176 | +0.0173 / 0.3477 | +0.0451 / 0.0176 |

Δ reports the question-weighted difference. The adjusted p-values test the equal-conversation contrasts. Five pairs passed 0.05. The full omnibus interaction p-value was 0.0742.

**Recovery sensitivity.** Removing conversations 26, 30, 47, 48 and 50 in every condition left 755 questions and 2,265 answers. Overall F1 was 0.1913 for Atomic, 0.1263 for Event and 0.0937 for Summary. The interaction p-value was 0.5000. Only 32 sign patterns remain, so the smallest attainable two-sided p-value is 0.0625. This comparison also changes the conversation mix.

[Paired effects](evaluation/final-report-v1/paired.csv) · [Interaction contrasts](evaluation/final-report-v1/interaction.csv) · [Omnibus tests](evaluation/final-report-v1/tests.json)

## Memory and retrieval

| Metric | Atomic | Event | Summary |
| --- | ---: | ---: | ---: |
| Content words | 27,054 | 21,971 | 26,050 |
| Content tokens | 32,706 | 25,467 | 30,812 |
| Mean tokens per entry | 13.78 | 35.92 | 113.28 |
| Stored evidence ID coverage | 85.89% | 82.71% | 60.76% |
| Retrieved evidence ID recall | 49.96% | 43.08% | 24.17% |
| Mean entries per answer | 6.89 | 3.79 | 1.78 |
| Mean serialized tokens per answer | 246.27 | 243.13 | 229.05 |
| Budget utilization | 96.20% | 94.97% | 89.47% |

![Storage cost, stored ID coverage, retrieved ID recall and context utilization](evaluation/final-report-v1/memory_and_retrieval.png)

[Vector figure](evaluation/final-report-v1/memory_and_retrieval.pdf) · [Storage statistics](evaluation/final-report-v1/storage.csv)

Storage counts only the text of each memory. Context utilization includes dates and separators. Each ID metric averages the fraction of distinct gold IDs covered per question, using either the complete conversation pool or the retrieved entries. Six questions with unresolved evidence IDs were excluded from ID metrics only, leaving 1,422 questions per representation. All six remain in F1.

## Limitations

- The retrospective metric choice and lack of large-scale human semantic validation limit interpretation. No semantic accuracy, judge agreement or human reliability estimates are reported.
- Lexical F1 can penalize paraphrases and date formatting or reward answers containing extra claims. ID overlap alone cannot establish that evidence is sufficient or that an answer is supported.
- Some original annotations have missing or conflicting evidence, repeated questions or unavailable visual context. No original reference was silently corrected.
- Keyword matching, whole-entry packing and differing entry lengths can shape retrieval. Feedback recovery introduced different generation histories.
- Ten conversations limit precision and generalization. Results apply to this dataset, model and retrieval configuration.

## Reproducibility

### Check the public results

Use Python **3.12.4** on macOS or Linux. The checkpoint code uses POSIX file locking. Run commands from the repository root. This path requires neither LoCoMo nor a model server.

```bash
python3.12 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install -r requirements.txt
.venv-analysis/bin/python -m pip check
.venv-analysis/bin/python -B -m unittest discover -s tests -v
```

The public tests check table denominators, pooled means, Holm adjustments, sign-test behavior and synthetic pipeline examples. Tests that depend on unavailable data or archived checkpoints are skipped explicitly. These checks do not reconstruct individual predictions from aggregate tables.

### Optional dataset verification

Read the [upstream terms](#data-and-redistribution) first. For a new clone, obtain the original data and scoring implementation directly from the authors at the revision used here.

```bash
git clone https://github.com/snap-research/locomo.git data/locomo
git -C data/locomo checkout --detach 3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376
.venv-analysis/bin/python -B src/prepare_dataset.py
.venv-analysis/bin/python -B src/prepare_dataset.py --check
.venv-analysis/bin/python -B -m unittest discover -s tests -v
```

This also tests the 1,428-question selection fingerprint from the original QA indices and frozen exclusions. It does not generate memories or answers.

### Historical inference environment

The research run used a separate Python 3.12.4 environment for Ollama and tokenization. Both requirements files pin observed direct dependencies, not the complete transitive environment. Keep them separate.

```bash
python3.12 -m venv .venv-inference
.venv-inference/bin/python -m pip install -r requirements-inference.txt
.venv-inference/bin/python -m pip check
.venv-inference/bin/python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B-Instruct', revision='a09a35458c702b33eeacc393d103063234e8bc28')"
```

The tokenizer setup downloads tokenizer files once. The pipeline loads them from the local cache. Historical inference also requires the separate [Ollama runtime](https://ollama.com/) and model. The recorded model digest was `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`. A current tag alone does not guarantee that digest or identical outputs.

### Restricted archive replay

The public repository contains the implementation and aggregate results. Full replay requires authorized local access to the frozen pilot, conversation exports, original and recovery checkpoints, approval receipt, formal manifest, answer archive and per-response metrics. The frozen run checks input hashes. A newly generated run would have different provenance. Do not point new runs at the archived run IDs.

For an archive holder with the original directory layout, the following commands verify existing inputs and write audits to new directories without calling Ollama. The statistics command reads the original validated `evaluation/formal-v1/` metrics.

```bash
.venv-inference/bin/python -B src/formal_audit.py evaluation/audit-replay
.venv-analysis/bin/python -B src/formal_metrics.py evaluation/audit-replay
.venv-analysis/bin/python -B src/secondary_f1.py evaluation/statistics-replay
```

## Repository structure

| Path | Purpose |
| --- | --- |
| [config/formal-v1.json](config/formal-v1.json) | Frozen settings and selection fingerprints |
| [src/](src/) | Preparation, generation prompts, recovery, retrieval, QA, validation and analysis |
| [tests/](tests/) | Public checks and conditional archive tests |
| [evaluation/final-report-v1/](evaluation/final-report-v1/) | Aggregate CSV and JSON results, PNG and vector PDF figures |
| [requirements.txt](requirements.txt) · [requirements-inference.txt](requirements-inference.txt) | Separate analysis and inference environments |
| `data/`, `results/`, `snapshots/` | Local inputs and protected research artifacts, excluded from version control |

## Data and redistribution

LoCoMo was created by Maharana et al. The [upstream repository license](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/LICENSE.txt) specifies [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). For covered material, comply with attribution, noncommercial use, license notice and change disclosure requirements. Third-party material may have additional rights. This project reports aggregate analyses of the original dataset. It omits the upstream checkout, images, dialogue excerpts, individual QA records, generated memories, review workbooks and case reports. The dataset license does not assign a license to the original capstone code.

## References

- Maharana, A., Lee, D.-H., Tulyakov, S., Bansal, M., Barbieri, F., & Fang, Y. (2024). [Evaluating Very Long-Term Conversational Memory of LLM Agents](https://arxiv.org/abs/2402.17753). [LoCoMo repository](https://github.com/snap-research/locomo) · [Scoring source](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/task_eval/evaluation.py).
- Qwen Team. [Qwen2.5-7B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct). [Ollama model](https://ollama.com/library/qwen2.5:7b).
- Holm, S. (1979). [A Simple Sequentially Rejective Multiple Test Procedure](https://www.jstor.org/stable/4615733). *Scandinavian Journal of Statistics, 6*(2), 65–70.
