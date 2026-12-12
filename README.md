# Precise but Uncoupled: Reviewer Precision Does Not Guarantee Critique Uptake in Multi-Agent Math Reasoning

[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152264) · [Paper PDF](https://chihhsuan-yang.github.io/NeurIPS26_Precise-but-Uncoupled/paper.pdf) · [Project website](https://chihhsuan-yang.github.io/NeurIPS26_Precise-but-Uncoupled/) · [Hugging Face dataset](https://huggingface.co/datasets/AgentsSci/NeurIPS26_Precise-but-Uncoupled)

How should agents collaborate on math and science problems? We compare a dedicated reviewer with peer discussion and trace whether agents change a wrong answer after feedback. On 4,181 Omni-MATH problems with GPT-OSS actors, final accuracy was 85.2% with a planner–executor–reviewer team and 89.2% with broadcast peer discussion. The ordering varies by setting.

## What to measure

A reviewer can correctly flag an error even if the next answer is still wrong. On Omni-MATH, 1,992 of 2,663 revision requests from the dedicated reviewer targeted wrong answers. Among 362 eligible next actor answers with correctness labels, 13 were correct. The paper also studies changes to the shared candidate. A system update and a reply from an agent are different events.

## Reproduce the process table

From a clone of this repository, install the Python requirements and run the offline analysis. The input is included. The script compares the resulting table to its published SHA-256 digest.

```bash
pip install -r requirements.txt
make reproduce-analysis
```

See [how to evaluate a reviewer agent](https://chihhsuan-yang.github.io/NeurIPS26_Precise-but-Uncoupled/#reviewer-agent) for the measured example. Use the [metric definitions](docs/METRICS.md) to apply the measures to other agent traces. The [reproduction guide](docs/REPRODUCIBILITY.md) covers offline results and new model runs. The [artifact map](docs/PAPER_TO_ARTIFACT_MAP.md) identifies the inputs behind the reported analyses.

The [dataset](https://huggingface.co/datasets/AgentsSci/NeurIPS26_Precise-but-Uncoupled) contains outcomes and review transitions for math and science reasoning benchmarks. Use the stated transition, denominator and label coverage when comparing results. Missing cost values are unavailable. Legacy absolute token and call totals and the dependent cost thresholds are withdrawn. See [measurement limits](docs/LIMITATIONS.md).

## Citation and licensing

Chih-Hsuan Yang, Jingyan Jiang, Vikram Vasudevan, Cheng-Hau Yang, Huihuo Zheng, Benoit Cote, Le Chen, Eliu A. Huerta, Venkatram Vishwanath, Ian T. Foster, Rajeev Thakur. *Precise but Uncoupled: Reviewer Precision Does Not Guarantee Critique Uptake in Multi-Agent Math Reasoning*. NeurIPS 2026. [BibTeX](https://chihhsuan-yang.github.io/NeurIPS26_Precise-but-Uncoupled/static/citation.bib) · [Conference record](https://neurips.cc/virtual/2026/poster/152264) · [Earlier arXiv preprint](https://arxiv.org/abs/2607.15388).

Code uses [Apache-2.0](LICENSE). Data inherit the [source terms](NOTICE), including MaScQA’s noncommercial restriction and LAB-Bench’s ShareAlike terms and do-not-train request.

This research used resources of the Argonne Leadership Computing Facility, a U.S. DOE Office of Science user facility at Argonne National Laboratory, operated under Contract No. DE-AC02-06CH11357.
