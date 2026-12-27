# Graph-directed verification under shared errors

[Read the report and code appendix](Graph-directed-verification.pdf)

A synthetic study of recursive copying on three alternating network nodes. No learned model is trained. The experiments distinguish the fraction of rounds below 70% accuracy from the probability of ever crossing that threshold.

## Reproduce the study

Use a fresh working copy of this directory. Tested with Python 3.12.16 on Linux. The scripts write local files in the current directory, including 32 compressed NumPy histories. The reference summaries under results/ stay unchanged.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verifier.py > verifier.log
python hidden.py > hidden.log
python wide.py > wide.log
MPLBACKEND=Agg python analysis.py > summary.log
python check.py
```

The check compares five reference files byte for byte (use LF for logs and the original CSV line endings), recalculates key metrics, verifies budgets and shock pairing, and prints paired Monte Carlo intervals. Changes in libraries, formatting or platform may affect exact equality. See Verification.png after running analysis.py. The two shock experiments have separate seeds. All experiments run locally.

## File guide

- experiment.py contains the original alternating graph definitions extracted from the broader experiment module.
- verifier.py runs 23 fixed-change configurations. Here adaptive mixes verifier types. The stored risk diagnostic does not drive decisions.
- hidden.py and wide.py run the narrow and wide hidden-change experiments. Here adaptive varies the number of external checks. The shock array uses zero-based indices. Each output row is one generation and each column one run.
- analysis.py regenerates the summary and figure. check.py adds verification and paired comparisons.
- results/ contains the original summary files. The CSV field below measures post-change time in breach. The logs hidden.log and wide.log use ever for post-change events, while summary.log reports whole-run events.

Prepared with AI assistance from the original Graph-verification.zip experiment scripts. The manuscript and checks are new. The numerical assumptions are hypothetical. No claim of novelty or real recursive self-improvement is made.
