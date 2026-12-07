# SPARE

**S**eam-constrained **P**arent-bank **A**llocation with **R**outing and **E**vent-level selection.
A pipeline that repairs dropouts in wearable surface electromyography (sEMG) without training on the target recordings.

Wearable sEMG loses samples whenever an electrode lifts. SPARE repairs the dropout in place, on the recorded window itself.

## Idea

A gap relocates information rather than destroying it: repair is an allocation over the information that remains, not a fresh measurement problem. Short runs keep their local context and interpolation is right. Long runs lose it, but the other leads record the same contraction at the same instant.

## Pipeline

1. **Routing.** Each window is routed by its longest contiguous run L, with a threshold theta that is measured rather than assumed. Anchored runs with L at or below theta are filled by linear interpolation. Longer anchored runs enter the reconstruction path. A missing anchor on either side triggers zero filling and a fallback flag.
2. **Parents.** Four forecasts read the same gap: a bidirectional foundation-model forecast, the synchronous conditional mean of the other eleven leads, its rank-mapped counterpart, and a per-lead statistical forecast.
3. **Candidate bank.** SPARE builds a bank of candidate waveforms for the missing segment.
4. **Selection.** Three rank scores, point proximity, synchronous agreement and event mismatch, are summed; the candidate with the lowest rank sum advances.
5. **Seam.** A C1 seam constraint continues the observed step at both boundaries, so the repaired segment joins the recorded flanks without a shoulder.

## Code availability

After manuscript submission, we plan to release the SPARE inference code, the minimal configuration for running it, and two or three small examples with instructions.

## Data

The experiments reported in the manuscript use the public [NinaPro DB2 dataset](https://ninapro.hevs.ch/instructions/DB2.html). No new human data were collected for this study.

## Citation

```bibtex
@unpublished{qi2026spare,
  author = {Qi, Zumin and Zhang, Zhao and Chen, Zixiang and Kong, Yuanyuan and Li, Tingxu and Shi, Wen and Xi, Jianing},
  title  = {{SPARE}: Seam-Constrained Parent-Bank Allocation for Length-Adaptive {sEMG} Gap Reconstruction},
  year   = {2026},
  note   = {Manuscript prepared for IEEE Sensors Journal}
}
```

## License

Code: MIT. Documentation and figures: CC BY 4.0.

## Contact

- Jianing Xi: <xjn@gzhmu.edu.cn>
- Zumin Qi: <2024161082@stu.gzhmu.edu.cn>
