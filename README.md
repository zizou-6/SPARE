# SPARE

**S**eam-constrained **P**arent-bank **A**llocation with **R**outing and **E**vent-level selection.
A pipeline that repairs dropouts in wearable surface electromyography (sEMG) without training on the target recordings.

Wearable sEMG loses samples whenever an electrode lifts. SPARE repairs the dropout in place, on the recorded window itself.

## Idea

A gap relocates information rather than destroying it: repair is an allocation over the information that remains, not a fresh measurement problem. Short runs keep their local context and interpolation is right. Long runs lose it, but the other leads record the same contraction at the same instant.

## Pipeline

1. **Routing.** Each window is routed by its longest contiguous run L, with a threshold theta that is measured rather than assumed. Anchored runs with L at or below theta are filled by linear interpolation. Longer anchored runs enter the reconstruction path. A missing anchor on either side triggers zero filling and a fallback flag.
2. **Parents.** Four forecasts read the same gap: a bidirectional foundation-model forecast, the synchronous conditional mean of the other eleven leads, its rank-mapped counterpart, and a per-lead statistical forecast.
3. **Candidate bank.** Four parents, one spectral splice, twelve pairwise blends and seventeen rescalings give 34 candidates.
4. **Selection.** Three rank scores, point proximity, synchronous agreement and event mismatch, are summed; the candidate with the lowest rank sum advances.
5. **Seam.** A C1 seam constraint continues the observed step at both boundaries, so the repaired segment joins the recorded flanks without a shoulder.

![Figure 1](docs/fig1_method.png)

## Status

The reference implementation and a demonstration example are added after submission. The repository will host:

- the pipeline itself: routing, the four parents, the candidate bank, the rank-sum selector and the seam operator,
- the frozen configuration needed to run it,
- one demonstration example: a few recorded traces and the script that runs them end to end.

The repository is a reference for the method, not a benchmark release. Until the code is in, this README is the fixed entry point.

## Data

Experiments use the public NinaPro databases DB2 and DB4 (http://ninapro.hevs.ch/). No new human data were collected for this work.

## Citation

QI Zumin, ZHANG Zhao, CHEN Zixiang, XI Jianing, SHI Wen.
Length-adaptive reconstruction of wearable sEMG gaps: cheap interpolation where it suffices, event-level foundation-model repair where it does not.
Manuscript in preparation for submission to *IEEE Sensors Journal*, 2026.

## License

Code: MIT. Documentation and figures: CC BY 4.0.

## Contact

xjn@gzhmu.edu.cn
