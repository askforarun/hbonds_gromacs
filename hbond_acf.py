#!/usr/bin/env python3
"""Standalone hydrogen-bond existence autocorrelation function (ACF) calculator.

Computes intermittent or continuous hydrogen-bond existence ACFs directly
from a frame-resolved ``gmx hbond -pf`` index file, using GROMACS's own
frame-by-frame bonded/unbonded record with no independent geometric
(distance/angle) re-evaluation. Implements the Luzar-Chandler intermittent
and continuous conventions:

* Intermittent: a donor-hydrogen-acceptor triplet counts as "present" at
  lag time t if it is bonded at that later frame, regardless of any
  breaking events at intermediate frames.
* Continuous: a triplet only counts as "present" at lag time t if it has
  remained bonded at every frame from the time origin up to that lag
  (continuity resets independently at each time origin).

Has no dependencies beyond the Python standard library and NumPy, so it can
be dropped into any project that runs `gmx hbond -pf` and wants existence
ACFs.

Typical workflow
-----------------
1. Run `gmx hbond` with the `-pf` flag to produce a frame-resolved index
   file listing donor-hydrogen-acceptor triplets bonded at each frame:

       gmx hbond -f traj.xtc -s topol.tpr -pf hbond_frames.ndx \\
           -num hbond_num.xvg

2. Run this script against that index file:

       python hbond_acf.py \\
           --hbond-index hbond_frames.ndx \\
           --dt-ps 0.008 \\
           --bond-type intermittent \\
           --total-lag-window-ps 50 \\
           --output hbond_acf_intermittent.txt

   Sampling is specified directly in ps with `--origin-spacing-ps` and
   `--lag-spacing-ps`. If either is omitted, it defaults to `--dt-ps`,
   meaning every valid origin and every lag frame are used.

Output format
-------------
A plain two-column text file: lag time in ps, ACF value, one row per
sampled lag.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

FRAME_SECTION_PATTERN = re.compile(r"^hbonds_.+_frame_(?P<frame>\d+)$")


def parse_hbond_frames(index_file: str | Path) -> list[tuple[str, list[tuple[int, int, int]]]]:
    """Return frame-labeled hydrogen-bond triplets from a frame-resolved hbond index.

    Parses the sections written by `gmx hbond -pf`, each ending in
    ``_frame_<n>`` and containing a flat list of integers that are grouped
    in triplets of (donor, hydrogen, acceptor) atom indices.
    Sections are ordered by their numeric frame suffix, and duplicate frame
    numbers are rejected as malformed input.
    """
    frames: list[tuple[int, str, list[tuple[int, int, int]]]] = []
    current_label: str | None = None
    current_tokens: list[int] = []
    current_frame: int | None = None

    def flush_current() -> None:
        nonlocal current_label, current_tokens, current_frame
        if current_label is None:
            return
        if len(current_tokens) % 3 != 0:
            raise ValueError(
                f"Section '{current_label}' in '{index_file}' does not contain triplets."
            )
        triplets = [
            (current_tokens[i], current_tokens[i + 1], current_tokens[i + 2])
            for i in range(0, len(current_tokens), 3)
        ]
        frames.append((current_frame, current_label, triplets))
        current_label = None
        current_tokens = []
        current_frame = None

    for raw_line in Path(index_file).read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            flush_current()
            section_name = line[1:-1].strip()
            match = FRAME_SECTION_PATTERN.match(section_name)
            if match:
                current_label = section_name
                current_frame = int(match.group("frame"))
            continue
        if current_label is not None:
            current_tokens.extend(int(token) for token in line.split())

    flush_current()
    if not frames:
        raise ValueError(
            f"No frame-resolved hydrogen-bond sections found in '{index_file}'. "
            "Did you run gmx hbond with -pf?"
        )

    frames.sort(key=lambda item: item[0])
    frame_numbers = [frame_number for frame_number, _label, _triplets in frames]
    if len(frame_numbers) != len(set(frame_numbers)):
        seen: set[int] = set()
        duplicates: set[int] = set()
        for frame_number in frame_numbers:
            if frame_number in seen:
                duplicates.add(frame_number)
            else:
                seen.add(frame_number)
        duplicate_text = ", ".join(str(frame_number) for frame_number in duplicates)
        raise ValueError(
            f"Duplicate frame numbers found in '{index_file}': {duplicate_text}."
        )

    return [(label, triplets) for _frame_number, label, triplets in frames]


def union_hbond_triplets(
    frames: list[tuple[str, list[tuple[int, int, int]]]],
) -> list[tuple[int, int, int]]:
    """Return the sorted union of all donor-hydrogen-acceptor triplets across frames.

    GROMACS's frame-resolved hbond output only lists pairs that are bonded in a
    given frame, and this set changes frame to frame. An intermittent-ACF
    analysis needs one fixed candidate pool of triplets to track presence/absence
    of over the whole window, so this returns every triplet observed as bonded in
    at least one frame.
    """
    seen: set[tuple[int, int, int]] = set()
    for _label, triplets in frames:
        seen.update(triplets)
    return sorted(seen)


def calculate_triplet_occupancies(
    frames: list[tuple[str, list[tuple[int, int, int]]]],
    *,
    triplets: list[tuple[int, int, int]] | None = None,
) -> dict[str, object]:
    """Calculate per-triplet occupancy and the intermittent uncorrelated baseline.

    For each triplet, ``p_i`` is its fraction of bonded frames in the analysis
    window. The baseline is ``mean(p_i**2) / mean(p_i)`` over the fixed pool of
    triplets observed in that window.
    """
    if not frames:
        raise ValueError("No frames supplied for occupancy calculation.")
    if triplets is None:
        triplets = union_hbond_triplets(frames)
    if not triplets:
        raise ValueError("No hydrogen-bond triplets found for occupancy calculation.")

    counts = {triplet: 0 for triplet in triplets}
    for _label, frame_triplets in frames:
        for triplet in set(frame_triplets):
            if triplet in counts:
                counts[triplet] += 1

    occupancies = {
        triplet: count / len(frames) for triplet, count in counts.items()
    }
    values = np.asarray(list(occupancies.values()), dtype=float)
    mean_p = float(np.mean(values))
    mean_p2 = float(np.mean(values**2))
    if mean_p <= 0.0:
        raise ValueError("Mean triplet occupancy is zero; cannot calculate baseline.")
    return {
        "counts": counts,
        "occupancies": occupancies,
        "mean_p": mean_p,
        "mean_p2": mean_p2,
        "C_uncorr": mean_p2 / mean_p,
    }


def write_occupancy_baseline_tsv(
    output_file: str | Path,
    *,
    n_frames: int,
    n_triplets: int,
    sample_time_ps: float,
    measured_lag_ps: float,
    mean_p: float,
    mean_p2: float,
    c_uncorr: float,
    c_int: float,
) -> None:
    """Write the occupancy-derived baseline and endpoint comparison as TSV."""
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "n_frames", "n_triplets", "sample_time_ps", "measured_lag_ps",
        "mean_p_i", "mean_p_i_squared", "C_uncorr", "C_int_at_endpoint",
        "excess_at_endpoint",
    )
    row = {
        "n_frames": n_frames,
        "n_triplets": n_triplets,
        "sample_time_ps": f"{sample_time_ps:.12g}",
        "measured_lag_ps": f"{measured_lag_ps:.12g}",
        "mean_p_i": f"{mean_p:.12g}",
        "mean_p_i_squared": f"{mean_p2:.12g}",
        "C_uncorr": f"{c_uncorr:.12g}",
        "C_int_at_endpoint": f"{c_int:.12g}",
        "excess_at_endpoint": f"{c_int - c_uncorr:.12g}",
    }
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerow(row)


def write_triplet_occupancies_tsv(
    output_file: str | Path,
    occupancy_data: dict[str, object],
) -> None:
    """Write the observed triplet pool and per-triplet frame occupancies."""
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "donor_atom", "hydrogen_atom", "acceptor_atom", "frames_present", "p_i"
    )
    counts = occupancy_data["counts"]
    occupancies = occupancy_data["occupancies"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for triplet in sorted(counts):
            writer.writerow({
                "donor_atom": triplet[0],
                "hydrogen_atom": triplet[1],
                "acceptor_atom": triplet[2],
                "frames_present": counts[triplet],
                "p_i": f"{occupancies[triplet]:.12g}",
            })


def _select_time_origins(
    eligible_origins: np.ndarray,
    *,
    dt_ps: float,
    origin_spacing_ps: float,
) -> np.ndarray:
    """Return frame indices to use as time origins.

    ``origin_spacing_ps`` is rounded to the nearest whole frame and clamped to
    a minimum of one frame. The final eligible origin is appended if needed so
    the full valid-origin range is covered.
    """
    if origin_spacing_ps <= 0:
        raise ValueError(
            f"origin_spacing_ps must be positive, got {origin_spacing_ps!r}."
        )
    spacing_frames = max(1, int(round(origin_spacing_ps / dt_ps)))
    starts = eligible_origins[::spacing_frames]
    if starts.size == 0:
        starts = np.array([int(eligible_origins[0])], dtype=int)
    elif starts[-1] != eligible_origins[-1]:
        starts = np.concatenate([starts, eligible_origins[-1:]])
    return starts


def _select_lag_steps(
    req_lag_steps: int,
    *,
    dt_ps: float,
    lag_spacing_ps: float,
) -> np.ndarray:
    """Return lag steps in frames to sample within each run.

    ``lag_spacing_ps`` is rounded to the nearest whole frame and clamped to a
    minimum of one frame. The final requested lag step is appended if needed
    so the requested lag window is covered to its endpoint.
    """
    if lag_spacing_ps <= 0:
        raise ValueError(f"lag_spacing_ps must be positive, got {lag_spacing_ps!r}.")
    spacing_frames = max(1, int(round(lag_spacing_ps / dt_ps)))
    lag_steps = np.arange(0, req_lag_steps + 1, spacing_frames, dtype=int)
    if lag_steps.size == 0:
        lag_steps = np.array([0], dtype=int)
    elif lag_steps[-1] != req_lag_steps:
        lag_steps = np.concatenate([lag_steps, np.array([req_lag_steps], dtype=int)])
    return lag_steps


def compute_hbond_acf_from_frames(
    frames: list[tuple[str, list[tuple[int, int, int]]]],
    *,
    triplets: list[tuple[int, int, int]],
    dt_ps: float,
    sample_time_ps: float,
    origin_spacing_ps: float | None = None,
    lag_spacing_ps: float | None = None,
    bond_type: str = "intermittent",
) -> dict[str, np.ndarray]:
    """Compute the H-bond existence ACF directly from gmx hbond -pf's frame-resolved record.

    Unlike a geometric-recheck approach, this performs no independent
    distance/angle re-evaluation: a triplet is bonded at a frame if and only
    if it appears in that frame's ``gmx hbond -pf`` triplet list. This keeps
    the ACF fully consistent with GROMACS's own bonded/unbonded determination
    for the candidate ``triplets`` pool (typically the output of
    :func:`union_hbond_triplets` over the same frames).

    ``bond_type`` selects the Luzar-Chandler convention: ``"intermittent"``
    (a triplet counts as present at a lag if it is bonded at that later frame,
    regardless of intervening breaks) or ``"continuous"`` (a triplet only
    counts as present if it has remained bonded at every frame from the time
    origin up to that lag).

    ``req_lag_steps = round(sample_time_ps / dt_ps)`` sets the maximum lag in
    frame steps, inclusive of the requested endpoint. Following the
    fixed-origin-range estimator described in the GROMACS manual, this
    implementation requires ``2 * req_lag_steps <= N`` so all reported lag
    points are averaged over the same origin range with equal statistical
    weight.

    Time origins are sampled approximately every ``origin_spacing_ps`` ps and
    lag points are sampled approximately every ``lag_spacing_ps`` ps. Both are
    rounded to the nearest whole frame, with a minimum of one frame. If either
    is omitted, it defaults to ``dt_ps`` so the exact GROMACS-style estimator
    is used by default.

    Returns a dict with keys ``time_ps`` and ``acf`` (both 1-D arrays).
    """
    if not triplets:
        raise ValueError("No hydrogen-bond triplets supplied for the ACF.")
    if bond_type not in ("intermittent", "continuous"):
        raise ValueError(f"bond_type must be 'intermittent' or 'continuous', got {bond_type!r}")
    if not frames:
        raise ValueError("No frames supplied for the ACF.")
    if dt_ps <= 0:
        raise ValueError(f"dt_ps must be positive, got {dt_ps!r}.")
    if sample_time_ps <= 0:
        raise ValueError(f"sample_time_ps must be positive, got {sample_time_ps!r}.")
    if origin_spacing_ps is None:
        origin_spacing_ps = dt_ps
    if origin_spacing_ps <= 0:
        raise ValueError(
            f"origin_spacing_ps must be positive, got {origin_spacing_ps!r}."
        )
    if lag_spacing_ps is None:
        lag_spacing_ps = dt_ps
    if lag_spacing_ps <= 0:
        raise ValueError(f"lag_spacing_ps must be positive, got {lag_spacing_ps!r}.")

    # A sample_time_ps shorter than half a frame rounds req_lag_steps to zero,
    # which would otherwise index past the end of the window further down.
    if int(round(sample_time_ps / dt_ps)) < 1:
        raise ValueError(
            f"sample_time_ps ({sample_time_ps} ps) is shorter than one frame "
            f"at dt_ps={dt_ps} ps, so no lag window can be sampled. Use a "
            f"sample_time_ps of at least {dt_ps} ps."
        )

    triplet_index = {triplet: index for index, triplet in enumerate(triplets)}
    n_frames = len(frames)
    n_triplets = len(triplets)

    bonded = np.zeros((n_frames, n_triplets), dtype=bool)
    for frame_index, (_label, frame_triplets) in enumerate(frames):
        for triplet in frame_triplets:
            column = triplet_index.get(triplet)
            if column is not None:
                bonded[frame_index, column] = True

    req_lag_steps = int(round(sample_time_ps / dt_ps))
    if 2 * req_lag_steps > n_frames:
        total_trajectory_ps = n_frames * dt_ps
        max_equal_accuracy_ps = (n_frames // 2) * dt_ps
        raise ValueError(
            "The fixed-origin-range GROMACS estimator requires the total lag "
            "window to be no more than half the trajectory length. "
            f"Got sample_time_ps={sample_time_ps} ps for an approximately "
            f"{total_trajectory_ps:.8g} ps trajectory; use at most "
            f"{max_equal_accuracy_ps:.8g} ps."
        )
    max_start = n_frames - req_lag_steps - 1
    if max_start < 0:
        max_start = 0

    eligible_origins = np.arange(max_start + 1, dtype=int)
    if eligible_origins.size == 0:
        eligible_origins = np.array([0], dtype=int)

    starts = _select_time_origins(
        eligible_origins, dt_ps=dt_ps, origin_spacing_ps=origin_spacing_ps
    )
    stops = starts + req_lag_steps + 1

    lag_steps = _select_lag_steps(
        req_lag_steps, dt_ps=dt_ps, lag_spacing_ps=lag_spacing_ps
    )
    sums = np.zeros(len(lag_steps), dtype=float)
    counts = np.zeros(len(lag_steps), dtype=float)

    for start, stop in zip(starts, stops):
        origin_bonded = bonded[start, :]
        if not origin_bonded.any():
            continue
        if bond_type == "continuous":
            # Continuity is reset at each time origin: a triplet counts as
            # present at this origin's lag only if it has remained bonded at
            # every frame from `start` up to that lag, not from frame 0.
            window_presence = np.cumprod(
                bonded[start:stop, origin_bonded], axis=0, dtype=bool
            )
        else:
            window_presence = bonded[start:stop, origin_bonded]
        for lag_index, lag_step in enumerate(lag_steps):
            values = window_presence[lag_step, :]
            sums[lag_index] += values.sum()
            counts[lag_index] += values.size

    if not np.any(counts):
        raise ValueError(
            "No eligible time origins contain a bonded triplet; cannot calculate the ACF."
        )

    with np.errstate(invalid="ignore"):
        acf = np.where(counts > 0, sums / counts, np.nan)
    time_ps = lag_steps.astype(float) * dt_ps

    valid = ~np.isnan(acf)
    return {"time_ps": time_ps[valid], "acf": acf[valid]}


def write_hbond_acf_txt(
    output_file: str | Path,
    time_ps: np.ndarray,
    acf: np.ndarray,
    *,
    title: str,
) -> None:
    """Write a plain two-column text table of lag time vs ACF value."""
    if len(time_ps) != len(acf):
        raise ValueError(
            f"Time/ACF length mismatch when writing '{output_file}': "
            f"{len(time_ps)} times vs {len(acf)} values."
        )
    lines = [
        f"# {title}",
        "# lag_time_ps acf",
    ]
    lines.extend(f"{t:.8e} {a:.8e}" for t, a in zip(time_ps, acf))
    Path(output_file).write_text("\n".join(lines) + "\n")


def _positive_float(value: str) -> float:
    """argparse type for a strictly positive float."""
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive number, got {value!r}")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute a hydrogen-bond existence ACF from a frame-resolved "
            "gmx hbond -pf index file."
        )
    )
    parser.add_argument(
        "--hbond-index",
        required=True,
        help="Frame-resolved hbond.ndx file produced by gmx hbond -pf over the analysis window.",
    )
    parser.add_argument(
        "--dt-ps",
        type=_positive_float,
        required=True,
        help="Frame spacing in ps between consecutive gmx hbond -pf frames (the -dt value used).",
    )
    parser.add_argument(
        "--bond-type",
        choices=["continuous", "intermittent"],
        required=True,
        help="Luzar-Chandler H-bond lifetime convention.",
    )
    parser.add_argument(
        "--total-lag-window-ps",
        dest="sample_time_ps",
        type=_positive_float,
        required=True,
        help="Total lag window (ps).",
    )
    parser.add_argument(
        "--origin-spacing-ps",
        dest="origin_spacing_ps",
        type=_positive_float,
        default=None,
        help=(
            "Time-origin spacing in ps. Defaults to --dt-ps if omitted, which "
            "uses every valid origin."
        ),
    )
    parser.add_argument(
        "--lag-spacing-ps",
        dest="lag_spacing_ps",
        type=_positive_float,
        default=None,
        help=(
            "Lag spacing in ps. Defaults to --dt-ps if omitted, which uses "
            "every lag frame."
        ),
    )
    parser.add_argument("--output", required=True, help="Output text file for the raw ACF.")
    parser.add_argument(
        "--occupancy-baseline-output",
        help=(
            "Optional TSV summary of the intermittent uncorrelated occupancy "
            "baseline, measured endpoint, and excess above baseline."
        ),
    )
    parser.add_argument(
        "--triplet-occupancy-output",
        help=(
            "Optional TSV of each observed triplet's bonded-frame count and "
            "occupancy; requires --occupancy-baseline-output."
        ),
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    # Caught here rather than by an argparse type, which sees only one
    # argument at a time and so cannot compare the two.
    if int(round(args.sample_time_ps / args.dt_ps)) < 1:
        parser.error(
            f"--total-lag-window-ps ({args.sample_time_ps} ps) is shorter than "
            f"one frame at --dt-ps {args.dt_ps} ps, so no lag window can be "
            f"sampled. Use at least {args.dt_ps} ps."
        )
    if args.triplet_occupancy_output and not args.occupancy_baseline_output:
        parser.error(
            "--triplet-occupancy-output requires --occupancy-baseline-output."
        )
    if args.occupancy_baseline_output and args.bond_type != "intermittent":
        parser.error(
            "--occupancy-baseline-output is defined for the intermittent ACF only."
        )

    try:
        frames = parse_hbond_frames(args.hbond_index)
        triplets = union_hbond_triplets(frames)

        result = compute_hbond_acf_from_frames(
            frames,
            triplets=triplets,
            dt_ps=args.dt_ps,
            sample_time_ps=args.sample_time_ps,
            origin_spacing_ps=args.origin_spacing_ps,
            lag_spacing_ps=args.lag_spacing_ps,
            bond_type=args.bond_type,
        )
        if args.occupancy_baseline_output:
            occupancy_data = calculate_triplet_occupancies(frames, triplets=triplets)
            measured_lag_ps = float(result["time_ps"][-1])
            c_int = float(result["acf"][-1])
            write_occupancy_baseline_tsv(
                args.occupancy_baseline_output,
                n_frames=len(frames),
                n_triplets=len(triplets),
                sample_time_ps=args.sample_time_ps,
                measured_lag_ps=measured_lag_ps,
                mean_p=occupancy_data["mean_p"],
                mean_p2=occupancy_data["mean_p2"],
                c_uncorr=occupancy_data["C_uncorr"],
                c_int=c_int,
            )
            if args.triplet_occupancy_output:
                write_triplet_occupancies_tsv(
                    args.triplet_occupancy_output, occupancy_data
                )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    write_hbond_acf_txt(
        args.output,
        result["time_ps"],
        result["acf"],
        title=f"hydrogen-bond {args.bond_type} existence ACF",
    )


if __name__ == "__main__":
    main()
