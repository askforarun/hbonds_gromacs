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

Extracted, without modification to the underlying algorithm, from a larger
hydrogel-network hydrogen-bond dynamics analysis pipeline. Has no
dependencies beyond the Python standard library and NumPy, so it can be
dropped into any project that runs `gmx hbond -pf` and wants existence ACFs.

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
           --sample-time-ps 50 \\
           --nruns 101 \\
           --nsamples 250 \\
           --output hbond_acf_intermittent.txt

   Add `--gro topol.gro --population intra` (or `inter`) to restrict the
   ACF to intramolecular-only or intermolecular-only hydrogen bonds
   (classified by whether the donor and acceptor atoms belong to the same
   residue in the supplied `.gro` file); omit `--population` (or pass
   `total`, the default) to use the full triplet pool.

Output format
-------------
A plain two-column text file: lag time in ps, ACF value, one row per
sampled lag.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

FRAME_SECTION_PATTERN = re.compile(r"^hbonds_(?P<group>.+)_frame_(?P<frame>\d+)$")


def parse_hbond_frames(index_file: str | Path) -> list[tuple[str, list[tuple[int, int, int]]]]:
    """Return frame-labeled hydrogen-bond triplets from a frame-resolved hbond index.

    Parses the sections written by `gmx hbond -pf`, each named
    `hbonds_<group>_frame_<n>` and containing a flat list of integers that
    are grouped in triplets of (donor, hydrogen, acceptor) atom indices.
    """
    frames: list[tuple[str, list[tuple[int, int, int]]]] = []
    current_label: str | None = None
    current_tokens: list[int] = []

    def flush_current() -> None:
        nonlocal current_label, current_tokens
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
        frames.append((current_label, triplets))
        current_label = None
        current_tokens = []

    for raw_line in Path(index_file).read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            flush_current()
            section_name = line[1:-1].strip()
            if FRAME_SECTION_PATTERN.match(section_name):
                current_label = section_name
            continue
        if current_label is not None:
            current_tokens.extend(int(token) for token in line.split())

    flush_current()
    if not frames:
        raise ValueError(
            f"No frame-resolved hydrogen-bond sections found in '{index_file}'. "
            "Did you run gmx hbond with -pf?"
        )
    return frames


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


def load_atom_to_residue_map(gro_file: str | Path) -> dict[int, tuple[int, str]]:
    """Return a mapping from atom index to ``(resnr, resname)`` from a GRO file."""
    lines = Path(gro_file).read_text().splitlines()
    if len(lines) < 3:
        raise ValueError(f"GRO file '{gro_file}' is too short to parse.")

    try:
        n_atoms = int(lines[1].strip())
    except ValueError as exc:
        raise ValueError(f"Invalid GRO atom count line in '{gro_file}'.") from exc

    atom_lines = lines[2 : 2 + n_atoms]
    if len(atom_lines) != n_atoms:
        raise ValueError(
            f"GRO file '{gro_file}' ended before all {n_atoms} atom lines were read."
        )

    mapping: dict[int, tuple[int, str]] = {}
    for line in atom_lines:
        if len(line) < 20:
            raise ValueError(f"Malformed GRO atom line: {line!r}")
        try:
            resnr = int(line[0:5])
            atomnr = int(line[15:20])
        except ValueError as exc:
            raise ValueError(
                f"Failed to parse residue/atom index from GRO line: {line!r}"
            ) from exc
        resname = line[5:10].strip()
        mapping[atomnr] = (resnr, resname)
    return mapping


def split_hbond_triplets_by_locality(
    triplets: list[tuple[int, int, int]],
    atom_to_residue: dict[int, tuple[int, str]],
    *,
    residue_name: str = "PVA",
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """Split a donor-hydrogen-acceptor triplet pool into intramolecular/intermolecular subsets.

    A triplet is intramolecular if its donor and acceptor belong to the same
    residue, and intermolecular otherwise. Triplets whose donor or acceptor
    is not a residue named ``residue_name`` are dropped.
    """
    intra_triplets: list[tuple[int, int, int]] = []
    inter_triplets: list[tuple[int, int, int]] = []
    for donor, hydrogen, acceptor in triplets:
        donor_residue = atom_to_residue.get(donor)
        acceptor_residue = atom_to_residue.get(acceptor)
        if donor_residue is None or acceptor_residue is None:
            raise ValueError(
                "Atom indices in an H-bond triplet are missing from the GRO mapping: "
                f"donor={donor}, hydrogen={hydrogen}, acceptor={acceptor}."
            )
        donor_resnr, donor_resname = donor_residue
        acceptor_resnr, acceptor_resname = acceptor_residue
        if donor_resname != residue_name or acceptor_resname != residue_name:
            continue
        same_residue = donor_resnr == acceptor_resnr and donor_resname == acceptor_resname
        if same_residue:
            intra_triplets.append((donor, hydrogen, acceptor))
        else:
            inter_triplets.append((donor, hydrogen, acceptor))
    return intra_triplets, inter_triplets


def compute_hbond_acf_from_frames(
    frames: list[tuple[str, list[tuple[int, int, int]]]],
    *,
    triplets: list[tuple[int, int, int]],
    dt_ps: float,
    sample_time_ps: float,
    nruns: int,
    nsamples: int,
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

    ``req_frames = round(sample_time_ps / dt_ps)`` sets the maximum lag window
    in frames. Time origins are then chosen only from frames that have the full
    ``req_frames`` of remaining trajectory available, so every sampled lag is
    averaged over the same set of restart times. ``nruns`` origins are spaced
    across this eligible-origin range, and ``skip = max(1, req_frames //
    nsamples)`` frames sets the spacing between sampled lags within each run.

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
    if nruns < 1:
        raise ValueError(f"nruns must be at least 1, got {nruns!r}.")
    if nsamples < 1:
        raise ValueError(f"nsamples must be at least 1, got {nsamples!r}.")

    # A sample_time_ps shorter than half a frame rounds req_frames to zero,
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

    req_frames = int(round(sample_time_ps / dt_ps))
    if req_frames > n_frames:
        req_frames = n_frames
    max_start = n_frames - req_frames
    if max_start < 0:
        max_start = 0

    eligible_origins = np.arange(max_start + 1, dtype=int)
    if eligible_origins.size == 0:
        eligible_origins = np.array([0], dtype=int)

    numruns = min(nruns, int(eligible_origins.size))
    if numruns <= 0:
        raise ValueError("No valid time origins are available for the requested H-bond ACF.")

    if numruns == 1:
        starts = np.array([0], dtype=int)
    else:
        origin_indices = np.linspace(0, eligible_origins.size - 1, numruns)
        starts = eligible_origins[np.rint(origin_indices).astype(int)]
        starts = np.unique(starts)
        if starts.size == 0:
            starts = np.array([0], dtype=int)
    stops = starts + req_frames

    skip = req_frames // nsamples
    if skip == 0:
        skip = 1

    lag_steps = np.arange(0, req_frames, skip, dtype=int)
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


def _positive_int(value: str) -> int:
    """argparse type for a strictly positive int."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value!r}")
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
        "--gro",
        default=None,
        help="GRO topology file (required only for --population intra/inter).",
    )
    parser.add_argument(
        "--population",
        choices=["total", "intra", "inter"],
        default="total",
        help=(
            "Hydrogen-bond population to compute the ACF over: the full triplet "
            "pool ('total', default), intramolecular-only ('intra'), or "
            "intermolecular-only ('inter'). 'intra'/'inter' require --gro."
        ),
    )
    parser.add_argument(
        "--residue-name",
        default="PVA",
        help="Residue name used for intra/inter classification (default: PVA).",
    )
    parser.add_argument(
        "--sample-time-ps",
        type=_positive_float,
        required=True,
        help="Maximum ACF lag time in ps.",
    )
    parser.add_argument("--nruns", type=_positive_int, required=True, help="Number of time origins to average over.")
    parser.add_argument(
        "--nsamples",
        type=_positive_int,
        required=True,
        help="Number of lag points sampled within each run's sample_time window.",
    )
    parser.add_argument("--output", required=True, help="Output text file for the raw ACF.")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.population != "total" and args.gro is None:
        parser.error("--gro is required when --population is 'intra' or 'inter'.")

    # Caught here rather than by an argparse type, which sees only one
    # argument at a time and so cannot compare the two.
    if int(round(args.sample_time_ps / args.dt_ps)) < 1:
        parser.error(
            f"--sample-time-ps ({args.sample_time_ps} ps) is shorter than one "
            f"frame at --dt-ps {args.dt_ps} ps, so no lag window can be "
            f"sampled. Use at least {args.dt_ps} ps."
        )

    try:
        frames = parse_hbond_frames(args.hbond_index)
        triplets = union_hbond_triplets(frames)

        if args.population != "total":
            atom_to_residue = load_atom_to_residue_map(args.gro)
            intra_triplets, inter_triplets = split_hbond_triplets_by_locality(
                triplets, atom_to_residue, residue_name=args.residue_name
            )
            triplets = intra_triplets if args.population == "intra" else inter_triplets
            if not triplets:
                parser.error(
                    f"No {args.population}molecular hydrogen bonds found for residue "
                    f"'{args.residue_name}'. Check --residue-name against the GRO file."
                )

        result = compute_hbond_acf_from_frames(
            frames,
            triplets=triplets,
            dt_ps=args.dt_ps,
            sample_time_ps=args.sample_time_ps,
            nruns=args.nruns,
            nsamples=args.nsamples,
            bond_type=args.bond_type,
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    write_hbond_acf_txt(
        args.output,
        result["time_ps"],
        result["acf"],
        title=f"{args.population} hydrogen-bond {args.bond_type} existence ACF",
    )


if __name__ == "__main__":
    main()
