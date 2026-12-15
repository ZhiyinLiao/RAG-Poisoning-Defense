# When Retrieved Evidence Conflicts
Zhiyin Liao and Tong Mou, Yale University

## Reproduce the evaluation

Extract the full archive into a writable folder. From the folder with replay.py run the following on Linux or macOS, with Python 3.11 or 3.12. Keep Python assertions enabled. No API keys, GPU, model download or Yale login are needed to replay the recorded outputs.

    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install numpy==2.2.6
    python replay.py

The replay reconstructs decisions from 2,000 generator responses, 10,000 removal responses and 4,000 gate outputs using the frozen Method B configuration and the original parser. It checks all four predictions, recomputes the HotpotQA metrics and the 10,000-resample paired statistics, writes results-replayed.csv and paired-replayed.csv, and compares them with the archived CSV files. Expected primary answer counts in order are 675, 228, 196 and 686. The script prints the historical A stage totals from individual.json and the historical B totals from audit.csv. The historical feature ablation is a saved summary in ablation.csv. It is not rerun by replay.py. The case in the paper has ID 5a8ce9e3554299441c6b9f73. Removal indices in logs start at zero.

## Mapping to the report

Table 1 uses results.csv plus the primary counts printed above. Figure 1 uses the overall counts printed by replay.py and attack_EM and ASR in results.csv. Groups are defined in groups.json. Paired differences are in percentage points. For Table 2 see the legacy totals, ablation.csv and summary.csv. The two datasets have different denominators. Original A is e1-24, DPO is dpo35, and B is V2 in the historical tables. These datasets contain intentionally false claims for evaluation.

## Scope of the source archive

The root scripts prepare.py, teacher.py, infer.py and score.py are the original Slurm stages in order. Only blind.jsonl enters the generator. The labels and pool are for scoring. offline.py is the portable scoring version with the Slurm assertion removed, a local scorer and new output paths. The included HotpotQA scoring code originates from https://github.com/hotpotqa/hotpot . The replay uses standard JSON in place of ujson. Input and model hashes are in lock.sha256 and the original Slurm records in jobs.txt. The original manifest covers the archived expanded experiment only.

method_a contains both frozen PEFT adapters, the continuation training inputs, mining and training scripts. method_b contains the original development and scoring sources. These are provenance files. Full retraining, regenerating retrieval pools and GPU inference require the original cluster layout, additional source datasets and environments. They are outside the portable replay. The generator was Qwen/Qwen2.5-7B-Instruct with BF16 inference, the reviewer was Qwen/Qwen3-32B in NF4. See run.sh and fit.py for cluster paths. Do not run the original Slurm stages in this archive because they write to the frozen filenames.
