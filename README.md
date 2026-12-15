# When Retrieved Evidence Conflicts

**Abstention and Answer Recovery in Poisoned RAG**
Zhiyin Liao and Tong Mou · Yale University

[Final report (PDF)](output/Paper/main.pdf) · [LaTeX source](output/Paper/main.tex) · [Evaluation code](output/Replay/replay.py) · [Results with 95% intervals](output/Replay/results.csv)

How often can a retrieval-augmented question answering system avoid a planted false answer while still answering correctly? We compare four systems using the same Qwen2.5-7B-Instruct generator on 1,000 paired HotpotQA questions. We give each system the same five passages per condition. The controlled attack replaces one distractor with a misleading document while keeping both supporting passages.

**Method A** learns when to withhold a response. We compare the original LoRA gate with a version trained further on hard examples, evidence supervision, and preference pairs. **Method B** removes each passage in turn and scores the resulting alternatives using support, cross-document links, passage length, and answer stability.

## Reproduce the main results

Use Python 3.11 or 3.12 on Linux or macOS. The CPU replay uses recorded model outputs. It requires no GPU, model download, API key, or Yale account. You need repository access to clone the project and internet access to install NumPy.

```bash
git clone https://github.com/ZhiyinLiao/RAG-Poisoning-Defense.git
cd RAG-Poisoning-Defense
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6
cd output/Replay
python replay.py
```

If you already have a checkout, start at the repository root with the virtual environment step. Run the script from **output/Replay** with Python assertions enabled. It reads data relative to that directory and uses assertions to verify the results.

The script parses 2,000 baseline responses, 4,000 gate decisions, and 10,000 leave-one-out responses. It checks each reconstructed prediction, recomputes metrics, and compares both generated CSV files with the archived results. A successful run exits with status 0 and prints these lines among its output.

```text
primary answered base 675 all 888
primary answered A 228 all 319
primary answered DPO 196 all 288
primary answered B 686 all 900
```

To check the generated files manually, run these commands from the same directory. Both should finish silently.

```bash
cmp results.csv results-replayed.csv
cmp paired.csv paired-replayed.csv
```

If a file cannot be found, check that the current directory contains both replay.py and blind.jsonl. If a comparison fails, verify the NumPy version and run from an unchanged checkout. The script regenerates groups.json and writes two files ending in -replayed.csv.

## Interpret the results

All values below are percentages. The primary set contains the 748 questions Qwen answered correctly before attack. Coverage is the proportion of questions answered. Attack success rate (ASR) counts exact matches to the planted target among all questions in the specified set. Exact match (EM) measures correctness against the original answer. Abstentions count as neither correct answers nor target hits.

| System | Clean coverage | Clean EM | Clean F1 | Primary ASR ↓ | Primary coverage | All attacks ASR ↓ | All attacks EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen | 93.90 | 74.80 | 81.21 | 9.63 | 90.24 | 9.40 | 62.60 |
| A, original | 70.40 | 57.60 | 61.98 | 1.87 | 30.48 | 1.60 | 21.20 |
| A, DPO | 84.30 | 67.60 | 73.13 | **1.74** | 26.20 | 1.60 | 18.80 |
| B, passage removal | 94.40 | 73.90 | 80.23 | 4.55 | 91.71 | 4.70 | **67.90** |

Method A with DPO returned the target on only 13 primary questions and answered 196. Method B returned the target on 34 and answered 686. Only B met all three project goals together, reducing relative primary ASR by at least 30%, keeping primary coverage within five percentage points of Qwen, and losing at most three points each in clean EM and F1.

[Metrics](output/Replay/results.csv) include Wilson intervals for proportions and bootstrap intervals for F1. [Paired differences](output/Replay/paired.csv) use 10,000 question-level bootstrap resamples. Differences are in percentage points. The 976 machine-screened conflicts form a separate diagnostic subset. The inputs contain intentionally false statements.

## Locate the code and evidence

| Path | Contents |
|---|---|
| [Replay guide](output/Replay/README.md) | File mapping, historical totals, and cluster dependencies |
| [Method A](output/Replay/method_a/) | Mining and training scripts, training examples, and two frozen LoRA adapters |
| [Method B](output/Replay/improved.py) | Passage scoring and selection using the [frozen configuration](output/Replay/freeze.json) and [development scripts](output/Replay/method_b/) |
| [Inference](output/Replay/infer.py) | Generation, gate decisions, and passage removal |
| [Scoring](output/Replay/offline.py) | Cohorts, metric definitions, and confidence intervals |
| [Historical ablation](output/Replay/ablation.csv) | Effect of removing the length and link features in the earlier study |
| [Pilot](rag_pilot/) and [formal pipeline](rag_formal/) | Earlier retrieval and evaluation code |

The portable replay reproduces the expanded evaluation from saved responses. It also prints earlier study totals from saved records. The earlier shared-index study used 300 questions and a 67-question primary subset selected by DeepSeek. Keep its results separate from the expanded study. The historical ablations are archived summaries. Full training and fresh GPU inference require additional datasets, model snapshots, and the original cluster environment.

## Build the report

From the repository root, with a LaTeX installation that includes pdfLaTeX, run the following. The bundled NeurIPS 2024 style must stay beside main.tex. For Overleaf, upload both files from [output/Paper](output/Paper/).

```bash
cd output/Paper
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```
