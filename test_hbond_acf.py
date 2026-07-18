#!/usr/bin/env python3
"""Tests for hbond_acf.

Runs under pytest, or standalone with `python test_hbond_acf.py`.

The regression test pins the shipped example output, so any unintended
change to the ACF numerics is caught. The remaining tests cover the
parsing, GRO, and intra/inter classification paths, which the example
alone does not exercise.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np

from hbond_acf import (
    compute_hbond_acf_from_frames,
    load_atom_to_residue_map,
    parse_hbond_frames,
    split_hbond_triplets_by_locality,
    union_hbond_triplets,
    write_hbond_acf_txt,
)

REPO_ROOT = Path(__file__).resolve().parent
EXAMPLE_INDEX = REPO_ROOT / "example_hbond_frames.ndx"
EXAMPLE_OUTPUT = REPO_ROOT / "example_output_intermittent.txt"

# The exact parameters documented in README.md for the shipped example.
EXAMPLE_ARGS = dict(dt_ps=0.008, sample_time_ps=0.2, nruns=10, nsamples=20)


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(textwrap.dedent(text).lstrip())
    return path


def test_example_output_is_reproduced_exactly(tmp_path: Path) -> None:
    """The README example command must reproduce the tracked output byte for byte."""
    frames = parse_hbond_frames(EXAMPLE_INDEX)
    triplets = union_hbond_triplets(frames)
    result = compute_hbond_acf_from_frames(
        frames, triplets=triplets, bond_type="intermittent", **EXAMPLE_ARGS
    )

    produced = tmp_path / "produced.txt"
    write_hbond_acf_txt(
        produced,
        result["time_ps"],
        result["acf"],
        title="total hydrogen-bond intermittent existence ACF",
    )
    assert produced.read_text() == EXAMPLE_OUTPUT.read_text()


def test_example_uses_all_ten_time_origins() -> None:
    """The example parameters must exercise multi-origin averaging, not a single origin.

    req_frames = round(0.2 / 0.008) = 25 against a 50-frame file leaves 26
    eligible origins, so all 10 requested runs are honored. A regression to
    sample_time_ps=0.4 would silently collapse this to one origin.
    """
    frames = parse_hbond_frames(EXAMPLE_INDEX)
    n_frames = len(frames)
    req_frames = int(round(EXAMPLE_ARGS["sample_time_ps"] / EXAMPLE_ARGS["dt_ps"]))

    assert req_frames < n_frames
    n_eligible = n_frames - req_frames + 1
    assert n_eligible >= EXAMPLE_ARGS["nruns"]


def test_continuous_never_exceeds_intermittent() -> None:
    """Continuous is the stricter criterion, so it must decay no slower."""
    frames = parse_hbond_frames(EXAMPLE_INDEX)
    triplets = union_hbond_triplets(frames)

    intermittent = compute_hbond_acf_from_frames(
        frames, triplets=triplets, bond_type="intermittent", **EXAMPLE_ARGS
    )
    continuous = compute_hbond_acf_from_frames(
        frames, triplets=triplets, bond_type="continuous", **EXAMPLE_ARGS
    )

    assert np.all(continuous["acf"] <= intermittent["acf"] + 1e-12)
    # Both conventions are normalized to 1 at zero lag.
    assert continuous["acf"][0] == 1.0
    assert intermittent["acf"][0] == 1.0
    # Continuous presence is monotonically non-increasing by construction.
    assert np.all(np.diff(continuous["acf"]) <= 1e-12)


def test_parse_hbond_frames_reads_triplets(tmp_path: Path) -> None:
    index = _write(
        tmp_path,
        "frames.ndx",
        """
        [ hbonds_PVA_frame_0 ]
           1   2   3
           4   5   6
        [ hbonds_PVA_frame_1 ]
           1   2   3
        """,
    )
    frames = parse_hbond_frames(index)

    assert [label for label, _ in frames] == [
        "hbonds_PVA_frame_0",
        "hbonds_PVA_frame_1",
    ]
    assert frames[0][1] == [(1, 2, 3), (4, 5, 6)]
    assert union_hbond_triplets(frames) == [(1, 2, 3), (4, 5, 6)]


def test_parse_hbond_frames_rejects_ragged_section(tmp_path: Path) -> None:
    index = _write(
        tmp_path,
        "ragged.ndx",
        """
        [ hbonds_PVA_frame_0 ]
           1   2   3   4
        """,
    )
    try:
        parse_hbond_frames(index)
    except ValueError as exc:
        assert "triplet" in str(exc).lower()
    else:
        raise AssertionError("expected ValueError for a non-triplet section")


def test_parse_hbond_frames_rejects_file_without_frame_sections(tmp_path: Path) -> None:
    index = _write(
        tmp_path,
        "plain.ndx",
        """
        [ System ]
           1   2   3
        """,
    )
    try:
        parse_hbond_frames(index)
    except ValueError as exc:
        assert "-pf" in str(exc)
    else:
        raise AssertionError("expected ValueError when no frame sections are present")


def _example_gro() -> str:
    # Columns are fixed-width per the GRO format: resnr(5) resname(5)
    # atomname(5) atomnr(5), then coordinates.
    return """
    test system
    4
        1PVA     C1    1   0.000   0.000   0.000
        1PVA     O2    2   0.100   0.000   0.000
        2PVA     C3    3   0.200   0.000   0.000
        3SOL     OW    4   0.300   0.000   0.000
    """


def test_load_atom_to_residue_map(tmp_path: Path) -> None:
    gro = _write(tmp_path, "topol.gro", _example_gro())
    mapping = load_atom_to_residue_map(gro)

    assert mapping == {
        1: (1, "PVA"),
        2: (1, "PVA"),
        3: (2, "PVA"),
        4: (3, "SOL"),
    }


def test_split_triplets_by_locality_and_residue_filter(tmp_path: Path) -> None:
    gro = _write(tmp_path, "topol.gro", _example_gro())
    mapping = load_atom_to_residue_map(gro)

    intra, inter = split_hbond_triplets_by_locality(
        [
            (1, 2, 2),  # donor and acceptor both residue 1 -> intramolecular
            (1, 2, 3),  # residue 1 -> residue 2 -> intermolecular
            (1, 2, 4),  # acceptor is SOL -> dropped by the residue filter
        ],
        mapping,
        residue_name="PVA",
    )

    assert intra == [(1, 2, 2)]
    assert inter == [(1, 2, 3)]


def test_split_triplets_rejects_unknown_atom_index(tmp_path: Path) -> None:
    gro = _write(tmp_path, "topol.gro", _example_gro())
    mapping = load_atom_to_residue_map(gro)

    try:
        split_hbond_triplets_by_locality([(1, 2, 999)], mapping, residue_name="PVA")
    except ValueError as exc:
        assert "999" in str(exc)
    else:
        raise AssertionError("expected ValueError for an atom missing from the GRO map")


def test_compute_acf_rejects_empty_triplet_pool() -> None:
    frames = [("hbonds_PVA_frame_0", [(1, 2, 3)])]
    try:
        compute_hbond_acf_from_frames(
            frames, triplets=[], dt_ps=0.008, sample_time_ps=0.008,
            nruns=1, nsamples=1, bond_type="intermittent",
        )
    except ValueError as exc:
        assert "triplet" in str(exc).lower()
    else:
        raise AssertionError("expected ValueError for an empty triplet pool")


def test_compute_acf_rejects_unknown_bond_type() -> None:
    frames = [("hbonds_PVA_frame_0", [(1, 2, 3)])]
    try:
        compute_hbond_acf_from_frames(
            frames, triplets=[(1, 2, 3)], dt_ps=0.008, sample_time_ps=0.008,
            nruns=1, nsamples=1, bond_type="sporadic",
        )
    except ValueError as exc:
        assert "intermittent" in str(exc)
    else:
        raise AssertionError("expected ValueError for an unknown bond_type")


def test_acf_on_a_hand_checked_toy_trajectory() -> None:
    """Two triplets with known bonding patterns give an ACF we can verify by hand.

    Triplet A is bonded at every frame; triplet B is bonded at frames 0 and 2
    but broken at frame 1. From the single origin at frame 0, both are bonded,
    so intermittent presence is 2/2, 1/2, 2/2 across lags 0, 1, 2 while
    continuous presence is 2/2, 1/2, 1/2 because B's break is permanent.
    """
    a, b = (1, 2, 3), (4, 5, 6)
    frames = [
        ("hbonds_PVA_frame_0", [a, b]),
        ("hbonds_PVA_frame_1", [a]),
        ("hbonds_PVA_frame_2", [a, b]),
    ]
    kwargs = dict(
        triplets=[a, b], dt_ps=1.0, sample_time_ps=3.0, nruns=1, nsamples=3
    )

    intermittent = compute_hbond_acf_from_frames(frames, bond_type="intermittent", **kwargs)
    continuous = compute_hbond_acf_from_frames(frames, bond_type="continuous", **kwargs)

    np.testing.assert_allclose(intermittent["time_ps"], [0.0, 1.0, 2.0])
    np.testing.assert_allclose(intermittent["acf"], [1.0, 0.5, 1.0])
    np.testing.assert_allclose(continuous["acf"], [1.0, 0.5, 0.5])


def _toy_frames() -> list[tuple[str, list[tuple[int, int, int]]]]:
    return [("hbonds_PVA_frame_0", [(1, 2, 3)]), ("hbonds_PVA_frame_1", [(1, 2, 3)])]


def test_compute_acf_rejects_nonpositive_windowing_parameters() -> None:
    """Invalid windowing must raise ValueError, not ZeroDivisionError/IndexError.

    These previously crashed with raw tracebacks: dt_ps=0 divided by zero,
    nsamples=0 hit a modulo by zero, and a sample_time_ps under one frame
    rounded req_frames to zero and then indexed past the window.
    """
    base = dict(
        triplets=[(1, 2, 3)], dt_ps=0.008, sample_time_ps=0.016,
        nruns=1, nsamples=1, bond_type="intermittent",
    )
    bad_cases = [
        ("dt_ps", 0.0),
        ("dt_ps", -0.008),
        ("sample_time_ps", 0.0),
        ("sample_time_ps", -1.0),
        ("nruns", 0),
        ("nsamples", 0),
        # Positive, but under half a frame, so req_frames rounds to zero.
        ("sample_time_ps", 0.001),
    ]
    for name, value in bad_cases:
        kwargs = {**base, name: value}
        try:
            compute_hbond_acf_from_frames(_toy_frames(), **kwargs)
        except ValueError:
            pass
        except Exception as exc:  # noqa: BLE001 - the point is to reject these
            raise AssertionError(
                f"{name}={value!r} raised {type(exc).__name__}, expected ValueError"
            ) from exc
        else:
            raise AssertionError(f"{name}={value!r} was accepted, expected ValueError")


def test_cli_rejects_invalid_windowing_without_traceback(tmp_path: Path) -> None:
    """The CLI must exit with a message, never a traceback, on bad arguments."""
    import subprocess
    import sys

    bad_argsets = [
        ["--dt-ps", "0", "--sample-time-ps", "0.2", "--nruns", "10", "--nsamples", "20"],
        ["--dt-ps", "-0.008", "--sample-time-ps", "0.2", "--nruns", "10", "--nsamples", "20"],
        ["--dt-ps", "0.008", "--sample-time-ps", "0.2", "--nruns", "0", "--nsamples", "20"],
        ["--dt-ps", "0.008", "--sample-time-ps", "0.2", "--nruns", "10", "--nsamples", "0"],
        ["--dt-ps", "0.008", "--sample-time-ps", "0.001", "--nruns", "10", "--nsamples", "20"],
    ]
    for extra in bad_argsets:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "hbond_acf.py"),
             "--hbond-index", str(EXAMPLE_INDEX), "--bond-type", "intermittent",
             "--output", str(tmp_path / "out.txt"), *extra],
            capture_output=True, text=True,
        )
        combined = proc.stdout + proc.stderr
        assert proc.returncode != 0, f"{extra} unexpectedly succeeded"
        assert "Traceback" not in combined, f"{extra} produced a traceback:\n{combined}"
        assert "error" in combined.lower(), f"{extra} gave no error message:\n{combined}"


def test_write_hbond_acf_txt_rejects_length_mismatch(tmp_path: Path) -> None:
    try:
        write_hbond_acf_txt(
            tmp_path / "out.txt",
            np.array([0.0, 1.0]),
            np.array([1.0]),
            title="mismatched",
        )
    except ValueError as exc:
        assert "mismatch" in str(exc).lower()
    else:
        raise AssertionError("expected ValueError when times and values differ in length")


def _run_standalone() -> int:
    """Minimal runner so the suite works without pytest installed."""
    import inspect
    import tempfile

    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]

    failures = 0
    for name, fn in tests:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                if "tmp_path" in inspect.signature(fn).parameters:
                    fn(Path(tmp))
                else:
                    fn()
            except Exception as exc:  # noqa: BLE001 - report and keep going
                failures += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
            else:
                print(f"ok   {name}")

    print(f"\n{len(tests) - failures} passed, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
