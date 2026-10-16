# gpualert-eval

Evaluation code and dataset for gpualert (https://github.com/Parv-01/gpualert).

```
corpus/     labelled fault logs (labels.jsonl) and reference captures
inject/     fault injectors and the on-node capture script
baselines/  exit-code, traceback and grep classifiers
eval/       experiments 1-5 and metrics
results/    generated tables and figures
```

```
pip install -r requirements.txt
pip install -e ../gpualert      # must be gpualert 0.1.6 or newer
python eval/run_all.py
```

The harness refuses to run against gpualert older than 0.1.6. Every
experiment writes `results/<name>_receipt.json` with the gpualert version,
source commit, rule-file hash, corpus hash, Python, platform and GPU, so each
reported number traces back to one run. `results/v1/` keeps the Experiment 2
output behind arXiv v1 and explains why its `redirect` baseline was renamed.

## Paper

[GPUAlert: A Zero-Instrumentation Process-Boundary Monitor for Diagnosing GPU Training-Job Failures](https://arxiv.org/abs/2607.01409)
(Agarwal and Ekbal, IIT Patna, 2026).

```bibtex
@misc{agarwal2026gpualert,
  title         = {GPUAlert: A Zero-Instrumentation Process-Boundary Monitor for Diagnosing GPU Training-Job Failures},
  author        = {Agarwal, Parv and Ekbal, Asif},
  year          = {2026},
  eprint        = {2607.01409},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2607.01409}
}
```
