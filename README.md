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

## Run the examples

Use Python 3.11 in a fresh environment. The commands run on a CPU. The first long-gap run downloads the public Chronos-2 checkpoint (about 478 MB) to the Hugging Face cache.

```sh
git clone https://github.com/zizou-6/SPARE.git
cd SPARE
python -m pip install -r requirements.txt && python spare.py --demo
```

In Windows PowerShell 5, run the two commands on the last line separately. For offline use, pass `--model-dir PATH` pointing to a local copy of [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) at revision `29ec3766d36d6f73f0696f85560a422f50e8498c`. The short-gap route uses NumPy and SciPy alone.

```mermaid
flowchart LR
    A["12-channel recording with a gap"] --> B{"Observed anchors?"}
    B -->|No| Z["Zero fill and flag"]
    B -->|Yes| C{"Gap length"}
    C -->|"1–4 samples"| D["Interpolate"]
    C -->|"5+ samples"| E{"Extended context available?"}
    E -->|Yes| F["Four parents → candidate selection → seam correction"]
    E -->|No| G["Local AR bridge"]
```

## Inputs and outputs

Supply a NumPy `.npy` array of normalized sEMG sampled at 2 kHz, with shape `(time, 12)`. Represent missing samples with `NaN`. Set `--start` to the zero-based start of the 240-sample output window. Observed values are preserved. Each route record identifies the channel, window-relative start, exclusive end, and operation.

```sh
python spare.py recording.npy --start 480 --output repaired.npy
```

The long branch uses 516 samples on each side of the gap, including four for lagged covariates. It needs visible target context and at least one other lead observed throughout the gap. The example interface supports long-branch gaps up to 180 samples, leaving room for both spectral flanks. A stable `--key` determines the phase used by the spectral parent.

Both examples are synthetic mixtures of sinusoids. Each archive contains the input recording (`observed`), the window offset (`start`), and the corresponding repaired samples (`expected_gap`). The example runner reads only the recording and window offset. Channel and sample indices below are zero-based.

| Input | Channel | Missing samples in window | Route | First three output values |
| --- | ---: | --- | --- | --- |
| [Short gap](examples/short.npz) | 2 | 119–121 | Linear | −0.26522, −0.12320, 0.01883 |
| [Long gap](examples/long.npz) | 5 | 96–143 | Candidate bank and seam | −0.20434, 0.20565, 0.51547 |

The examples use analytical coefficients defined in `example_parameters()`. The paper used fold-specific calibration. To use your own coefficients, pass `--parameters path/to/parameters.npz` with the same array names and shapes. The examples demonstrate inference on individual windows.

## Data

The experiments reported in the manuscript use the public [NinaPro DB2 dataset](https://ninapro.hevs.ch/instructions/DB2.html). No new human data were collected for this study.

## Citation

```bibtex
@unpublished{qi2026spare,
  author = {Qi, Zumin and Zhang, Zhao and Chen, Zixiang and Kong, Yuanyuan and Li, Tingxu and Shi, Wen and Xi, Jianing},
  title  = {{SPARE}: Seam-Constrained Parent-Bank Allocation for Length-Adaptive {sEMG} Gap Reconstruction},
  year   = {2026},
  note   = {Manuscript submitted to IEEE Sensors Journal}
}
```

## License

Code: MIT. Documentation and figures: CC BY 4.0.

## Contact

- Jianing Xi: <xjn@gzhmu.edu.cn>
- Zumin Qi: <2024161082@stu.gzhmu.edu.cn>
