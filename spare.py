"""SPARE inference on normalized, time-major 12-channel sEMG at 2 kHz."""

import argparse
from pathlib import Path

import numpy as np

from operators import (
    EPS,
    _runs,
    apply_c1,
    ar1_bridge,
    band_energy,
    features,
    local_rho,
    make_parent,
    select,
    tapered,
    template,
)

WINDOW = 240
FLANK = 516
THRESHOLD = 4
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"


def example_parameters():
    """Analytical defaults for the synthetic examples, in normalized signal units."""
    acf = np.tile(0.85 ** np.arange(WINDOW + 64), (12, 1))
    mean = np.zeros((12, 55))
    mean[:, 22:33] = 1 / 11
    beta = np.zeros((14, 3))
    beta[:3] = beta[3:6] = np.eye(3) / 2
    return dict(
        ownacf=acf,
        resacf=acf.copy(),
        mean=mean,
        precision=np.tile(np.eye(55), (12, 1, 1)),
        sigma=np.ones(12),
        rho=np.full(12, 0.85),
        prom=np.full(12, 0.25),
        S2_own_mu=np.zeros(14),
        S2_own_sd=np.ones(14),
        S2_own_beta=beta,
        S2_own_ym=np.zeros(3),
        S2_own_min=np.full(3, -23.0),
        S2_own_max=np.full(3, 10.0),
    )


def load_foundation(directory=None):
    from chronos import Chronos2Pipeline
    import torch

    if directory is None:
        from huggingface_hub import snapshot_download

        directory = snapshot_download(
            "amazon/chronos-2",
            revision=REVISION,
            allow_patterns=["config.json", "model.safetensors"],
        )
    pipe = Chronos2Pipeline.from_pretrained(
        str(directory),
        local_files_only=True,
        device_map="cpu",
        torch_dtype=torch.float32,
    )
    pipe.model.eval()
    return pipe


def forecast(pipe, x, ch, others, length):
    queries = []
    for seq in (x, x[::-1]):
        past = seq[4:FLANK]
        future = seq[FLANK : FLANK + length]
        queries.append(
            dict(
                target=past[:, ch].copy(),
                past_covariates={
                    f"c{k:02}": past[:, q].copy() for k, q in enumerate(others)
                },
                future_covariates={
                    f"c{k:02}": future[:, q].copy() for k, q in enumerate(others)
                },
            )
        )
    quantiles, _ = pipe.predict_quantiles(
        inputs=queries,
        prediction_length=length,
        context_length=512,
        quantile_levels=[0.5],
        batch_size=96,
        cross_learning=False,
    )
    forward, backward = [
        q.detach().cpu().numpy().reshape(length).astype(float) for q in quantiles
    ]
    weight = (length - np.arange(length)) / (length + 1.0)
    return weight * forward + (1 - weight) * backward[::-1]


def spectral_parent(x, ch, length, key, model):
    mid = FLANK + length // 2
    y = x[mid - 120 : mid + 120, ch]
    parts = template(y, np.isnan(y), ch, key, 20261119)
    base = np.linspace(x[FLANK - 1, ch], x[FLANK + length, ch], length + 2)[1:-1]
    if parts is None:
        return base
    _, _, left, right, sigma, base, bands, proxy, _ = parts
    residual = tapered(proxy, length)
    if residual.std() < 1e-12:
        return base
    z = (features(left, right, base) - model["S2_own_mu"]) / model["S2_own_sd"]
    log_energy = np.clip(
        z @ model["S2_own_beta"] + model["S2_own_ym"],
        model["S2_own_min"],
        model["S2_own_max"],
    )
    target = np.maximum(0.0, np.exp(log_energy) - EPS)
    scale = 0.5 * sigma / residual.std()
    estimated = band_energy(base + scale * residual)
    gain = np.clip(np.sqrt((target + EPS) / (estimated + EPS)), 0.5, 2.0)
    return base + scale * tapered(proxy * gain[bands], length)


def repair_window(
    recording, start, model=None, *, key="example", pipe=None, model_dir=None
):
    """Return a repaired 240 by 12 window and the route taken for each gap."""
    signal = np.asarray(recording)
    if signal.ndim != 2 or signal.shape[1] != 12 or np.isinf(signal).any():
        raise ValueError(
            "Expected a time by 12 array of normalized samples with NaN gaps"
        )
    if not 0 <= start <= len(signal) - WINDOW:
        raise ValueError("The input must contain the complete target window")
    if model is None:
        model = example_parameters()
    win = signal[start : start + WINDOW]
    out = win.astype(float, copy=True)
    parent = make_parent(model)
    routes = []
    for ch in range(12):
        y = win[:, ch].astype(float)
        missing = np.isnan(y)
        runs = _runs(missing)
        for a, b in runs:
            length = b - a
            if a == 0 or b == WINDOW:
                values, route = 0.0, "missing anchor"
            elif length <= THRESHOLD:
                values = np.interp(np.arange(a, b), [a - 1, b], y[[a - 1, b]])
                route = "linear"
            else:
                first = start + a
                x = signal[max(0, first - FLANK) : first + length + FLANK]
                usable = (
                    len(x) == 2 * FLANK + length
                    and np.isfinite(x[4:FLANK, ch]).all()
                    and np.isfinite(x[FLANK + length : -4, ch]).all()
                )
                others = (
                    sorted(
                        np.flatnonzero(np.isfinite(x[FLANK : FLANK + length]).all(0)),
                        key=str,
                    )
                    if usable
                    else []
                )
                if others:
                    if length > 180:
                        raise ValueError(
                            "The spectral parent requires 30 flank samples per side in the 240-sample window"
                        )
                    if pipe is None:
                        pipe = load_foundation(model_dir)
                    c = forecast(pipe, x, ch, others, length)
                    xd = x.astype(float)
                    g, r, _ = parent(xd, ch, length, len(others))
                    w = spectral_parent(xd, ch, length, key, model)
                    raw, _ = select(c, g, r, w, model["prom"][ch])
                    anchors = xd[[514, 515, FLANK + length, FLANK + length + 1], ch]
                    epsilon = 3 * np.nanmedian(np.abs(np.diff(y)))
                    values = apply_c1(raw[None], anchors[None], np.array([epsilon]))[0]
                    route = "bank + seam"
                else:
                    rho = local_rho(y, missing)
                    prior = model["rho"][ch]
                    values = ar1_bridge(
                        y, missing, prior if rho is None else (rho + prior) / 2
                    )[a:b]
                    route = "AR bridge"
            out[a:b, ch] = values
            routes.append((ch, a, b, route))
    return out, routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", help="Normalized recording as a time by 12 .npy array"
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--output", help="Destination .npy file for a repaired window")
    parser.add_argument(
        "--model-dir", help="Local Chronos-2 checkpoint directory for offline use"
    )
    parser.add_argument(
        "--parameters", help="Optional local .npz with the keys in example_parameters()"
    )
    parser.add_argument(
        "--key", default="example", help="Stable identifier used for spectral phase"
    )
    parser.add_argument(
        "--demo", action="store_true", help="Run both bundled synthetic examples"
    )
    args = parser.parse_args()
    if args.demo == bool(args.input):
        parser.error("Choose --demo or supply an input recording")
    if args.demo and args.output:
        parser.error("--output is for a single recording")
    model = None
    if args.parameters:
        with np.load(args.parameters, allow_pickle=False) as archive:
            model = {k: archive[k] for k in example_parameters()}
    if args.demo:
        for path in sorted((Path(__file__).parent / "examples").glob("*.npz")):
            with np.load(path, allow_pickle=False) as example:
                out, routes = repair_window(
                    example["observed"],
                    int(example["start"]),
                    model,
                    key=path.stem,
                    model_dir=args.model_dir,
                )
            for ch, a, b, route in routes:
                print(f"{path.stem}: {route}; channel {ch}, samples [{a}, {b})")
                print(np.array2string(out[a:b, ch], precision=5))
    else:
        recording = np.load(args.input, allow_pickle=False)
        out, routes = repair_window(
            recording, args.start, model, key=args.key, model_dir=args.model_dir
        )
        if args.output:
            np.save(args.output, out, allow_pickle=False)
        print(routes)


if __name__ == "__main__":
    main()
