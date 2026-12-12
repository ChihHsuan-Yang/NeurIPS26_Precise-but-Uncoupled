# Reproduction provenance

The included transition table is the input to `make reproduce-analysis`. The command regenerates the five-benchmark, two-actor process table and checks its SHA-256 against the released reference. The data digests are in [the artifact map](PAPER_TO_ARTIFACT_MAP.md).

The protocol runtime derives from [AgentVerse](https://github.com/OpenBMB/AgentVerse). The analysis modules match experiment revision `be9c47c9`; the released runtime is based on `b4a2db6e`. New model runs use the published protocol designs and may produce different trajectories. See [reproducibility](REPRODUCIBILITY.md) for environment and model settings.
