# Measurement limits

## Resource use in the July preprint

Legacy per-problem token and model-call totals were cumulative within workers. Withdrawn results include the preprint’s token averages, cost per solve, tokens per extra solve, cost-frontier and verifier thresholds, and analyses matched using these values. Accuracy and transition labels are unaffected. PER token and call values are missing. Read the per-row availability flags before using cost fields. Wall times depend on hardware. The PER-inner6 comparison measures accuracy under additional rounds.

## Scope

The primary experiment compares four protocols on 4,181 Omni-MATH problems with GPT-OSS actors. The NeurIPS paper also compares GPT-OSS and Gemma 4 across five math and science benchmarks. The Gemma 3 actor run in the earlier preprint uses a separate sample. Reviewer precision measures whether a revision request targets a wrong answer. It does not evaluate the explanation in the critique. The observational protocol comparison does not isolate the effect of an approval gate.

## Reproducing preprint figures and the released process table

### 3.1 Figure 4's coupling panel is not reproducible

Preprint Figure 4 shows CouplingRate **0.175** (ACK) and **0.227** (EMB).
Appendix Table 14 shows **0.200** and **0.247** for the same quantities.

The saved aggregate CSV matches the **Table 14** values exactly. The Figure 4 values
**do not appear in any released aggregate**. The correctness-based tensors are
internally consistent and reproduce the repair column exactly, but CouplingRate is a
change/incorporation metric and cannot be rebuilt from a correctness tensor — so the
0.025 gap is consistent with different denominator logic in the two generators, and
the exact Figure 4 logic has not been recovered.

**This release quotes 0.200 / 0.247** and marks the Figure 4 panel as *not
reproducible from released aggregates*. The two definitions are not averaged and
neither is silently preferred in a regenerated figure.

### 3.2 Figure regeneration is not byte-exact

The bundled plotting script emits only 14 of the 20 figures; the complete variant
lives outside the analysis repository, and even it is a near, not exact, regenerator
— four of its own outputs differ in byte size from the published PDFs. This release
therefore publishes the **figure input data**, which is exactly reproducible and
checksummed, rather than a pipeline that would quietly disagree with the paper.

### 3.3 Layer 1 of the Track A chain was verified from one revision

The end-to-end regeneration was run against the current public data revision, where
it reproduced all ten table rows cell-for-cell. The earlier revision's link rests on
the byte-identical archived intermediate rather than on a fresh aggregate run from
that revision.

### 3.4 Two marginal cells

In the 2x5 audit, two repair comparisons differ only in the fourth decimal place
(0.035912 vs 0.035955; 0.076923 vs 0.075377). They should not be presented as clean
separations. They do not affect the precision counts that carry the paper's claim.

### 3.5 Sparse cells

The audit flags cells with too few strict observations, and one — JEEBench/Gemma-4,
with **n=2** evaluable follow-ups — is the single exception to the within-PER 9/10
count. Quote the denominator whenever quoting that cell.
