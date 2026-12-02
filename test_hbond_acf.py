#!/usr/bin/env python3
"""Tests for hbond_acf.

Runs under pytest, or standalone with `python test_hbond_acf.py`.

The regression test pins the shipped example output, so any unintended
change to the ACF numerics is caught. The remaining tests cover parsing,
sampling, and estimator behavior beyond the shipped example.
"""

from __future__ import annotations

import csv
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

from hbond_acf import (
    _select_lag_steps,
    _select_time_origins,
    calculate_triplet_occupancies,
    compute_hbond_acf_from_frames,
    parse_hbond_frames,
    union_hbond_triplets,
    write_hbond_acf_txt,
)

REPO_ROOT = Path(__file__).resolve().parent
EXAMPLE_INDEX = REPO_ROOT / "example_hbond_frames.ndx"
EXAMPLE_OUTPUT = REPO_ROOT / "example_output_intermittent.txt"

# The exact parameters documented in README.md for the shipped example.
EXAMPLE_ARGS = dict(
    dt_ps=0.008,
    sample_time_ps=0.2,
)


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
        title="hydrogen-bond intermittent existence ACF",
    )
    assert produced.read_text() == EXAMPLE_OUTPUT.read_text()


def test_triplet_occupancies_give_hand_checked_uncorrelated_baseline() -> None:
    a, b = (1, 2, 3), (4, 5, 6)
    frames = [
        ("frame_0", [a]),
        ("frame_1", [a, b, b]),
    ]

    occupancy = calculate_triplet_occupancies(frames)

    assert occupancy["counts"] == {a: 2, b: 1}
    assert occupancy["occupancies"] == {a: 1.0, b: 0.5}
    assert occupancy["mean_p"] == 0.75
    assert occupancy["mean_p2"] == 0.625
    assert occupancy["C_uncorr"] == 5.0 / 6.0


def test_cli_writes_occupancy_baseline_and_triplet_table(tmp_path: Path) -> None:
    acf_path = tmp_path / "acf.txt"
    baseline_path = tmp_path / "baseline.tsv"
    triplets_path = tmp_path / "triplets.tsv"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "hbond_acf.py"),
            "--hbond-index", str(EXAMPLE_INDEX),
            "--dt-ps", "0.008",
            "--bond-type", "intermittent",
            "--total-lag-window-ps", "0.2",
            "--output", str(acf_path),
            "--occupancy-baseline-output", str(baseline_path),
            "--triplet-occupancy-output", str(triplets_path),
        ],
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0, proc.stderr
    with baseline_path.open(newline="") as handle:
        summary = next(csv.DictReader(handle, delimiter="\t"))
    frames = parse_hbond_frames(EXAMPLE_INDEX)
    occupancy = calculate_triplet_occupancies(frames)
    acf = np.loadtxt(acf_path, comments="#")
    assert int(summary["n_frames"]) == len(frames)
    assert int(summary["n_triplets"]) == len(occupancy["occupancies"])
    assert np.isclose(float(summary["C_uncorr"]), occupancy["C_uncorr"])
    assert np.isclose(float(summary["C_int_at_endpoint"]), acf[-1, 1])
    assert np.isclose(
        float(summary["excess_at_endpoint"]),
        acf[-1, 1] - occupancy["C_uncorr"],
    )
    with triplets_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == len(occupancy["occupancies"])


def test_cli_rejects_occupancy_baseline_for_continuous_acf(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "hbond_acf.py"),
            "--hbond-index", str(EXAMPLE_INDEX),
            "--dt-ps", "0.008",
            "--bond-type", "continuous",
            "--total-lag-window-ps", "0.2",
            "--output", str(tmp_path / "acf.txt"),
            "--occupancy-baseline-output", str(tmp_path / "baseline.tsv"),
        ],
        capture_output=True,
        text=True,
    )

    assert proc.returncode != 0
    assert "intermittent ACF only" in (proc.stdout + proc.stderr)


def test_cli_reports_empty_acf_cleanly_with_baseline_requested(tmp_path: Path) -> None:
    index_path = tmp_path / "last_frame_only.ndx"
    sections = []
    for frame in range(10):
        section = f"[ hbonds_PVA_frame_{frame} ]"
        atoms = "1 2 3" if frame == 9 else ""
        sections.append(f"{section}\n{atoms}")
    index_path.write_text("\n".join(sections))

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "hbond_acf.py"),
            "--hbond-index", str(index_path),
            "--dt-ps", "1",
            "--bond-type", "intermittent",
            "--total-lag-window-ps", "5",
            "--output", str(tmp_path / "acf.txt"),
            "--occupancy-baseline-output", str(tmp_path / "baseline.tsv"),
        ],
        capture_output=True,
        text=True,
    )

    combined = proc.stdout + proc.stderr
    assert proc.returncode != 0
    assert "No eligible time origins contain a bonded triplet" in combined
    assert "Traceback" not in combined
    assert not (tmp_path / "baseline.tsv").exists()


def test_example_uses_multiple_time_origins() -> None:
    """The example parameters must exercise multi-origin averaging, not a single origin."""
    frames = parse_hbond_frames(EXAMPLE_INDEX)
    n_frames = len(frames)
    req_lag_steps = int(round(EXAMPLE_ARGS["sample_time_ps"] / EXAMPLE_ARGS["dt_ps"]))
    starts = _select_time_origins(
        np.arange(n_frames - req_lag_steps, dtype=int),
        dt_ps=EXAMPLE_ARGS["dt_ps"],
        origin_spacing_ps=EXAMPLE_ARGS["dt_ps"],
    )

    assert req_lag_steps < n_frames
    assert starts.size > 1
    np.testing.assert_array_equal(starts, np.arange(25, dtype=int))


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


def test_parse_hbond_frames_sorts_by_numeric_frame_suffix(tmp_path: Path) -> None:
    index = _write(
        tmp_path,
        "shuffled.ndx",
        """
        [ hbonds_PVA_frame_2 ]
           7   8   9
        [ hbonds_PVA_frame_0 ]
           1   2   3
        [ hbonds_PVA_frame_1 ]
           4   5   6
        """,
    )
    frames = parse_hbond_frames(index)

    assert [label for label, _ in frames] == [
        "hbonds_PVA_frame_0",
        "hbonds_PVA_frame_1",
        "hbonds_PVA_frame_2",
    ]
    assert frames[0][1] == [(1, 2, 3)]
    assert frames[1][1] == [(4, 5, 6)]
    assert frames[2][1] == [(7, 8, 9)]


def test_parse_hbond_frames_rejects_duplicate_frame_numbers(tmp_path: Path) -> None:
    index = _write(
        tmp_path,
        "duplicate_frames.ndx",
        """
        [ hbonds_PVA_frame_0 ]
           1   2   3
        [ hbonds_PVA_frame_1 ]
           4   5   6
        [ hbonds_PVA_frame_0 ]
           7   8   9
        """,
    )
    try:
        parse_hbond_frames(index)
    except ValueError as exc:
        assert "duplicate frame numbers" in str(exc).lower()
    else:
        raise AssertionError("expected ValueError for duplicate frame numbers")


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

def test_compute_acf_rejects_empty_triplet_pool() -> None:
    frames = [("hbonds_PVA_frame_0", [(1, 2, 3)])]
    try:
        compute_hbond_acf_from_frames(
            frames,
            triplets=[],
            dt_ps=0.008,
            sample_time_ps=0.008,
            origin_spacing_ps=0.008,
            lag_spacing_ps=0.008,
            bond_type="intermittent",
        )
    except ValueError as exc:
        assert "triplet" in str(exc).lower()
    else:
        raise AssertionError("expected ValueError for an empty triplet pool")


def test_compute_acf_rejects_unknown_bond_type() -> None:
    frames = [("hbonds_PVA_frame_0", [(1, 2, 3)])]
    try:
        compute_hbond_acf_from_frames(
            frames,
            triplets=[(1, 2, 3)],
            dt_ps=0.008,
            sample_time_ps=0.008,
            origin_spacing_ps=0.008,
            lag_spacing_ps=0.008,
            bond_type="sporadic",
        )
    except ValueError as exc:
        assert "intermittent" in str(exc)
    else:
        raise AssertionError("expected ValueError for an unknown bond_type")


def test_acf_on_a_hand_checked_toy_trajectory() -> None:
    """A six-frame toy trajectory gives hand-checkable multi-origin ACF values.

    Triplet A is bonded at every frame. Triplet B follows the pattern
    1, 1, 0, 1, 1, 0. With a three-frame lag window, the exact fixed-origin
    estimator uses four time origins (frames 0-3) for every lag. This gives
    intermittent values 1, 4/5, 4/5, 1 and continuous values 1, 4/5, 3/5, 3/5.
    """
    a, b = (1, 2, 3), (4, 5, 6)
    frames = [
        ("hbonds_PVA_frame_0", [a, b]),
        ("hbonds_PVA_frame_1", [a, b]),
        ("hbonds_PVA_frame_2", [a]),
        ("hbonds_PVA_frame_3", [a, b]),
        ("hbonds_PVA_frame_4", [a, b]),
        ("hbonds_PVA_frame_5", [a]),
    ]
    kwargs = dict(
        triplets=[a, b], dt_ps=1.0, sample_time_ps=3.0
    )

    intermittent = compute_hbond_acf_from_frames(frames, bond_type="intermittent", **kwargs)
    continuous = compute_hbond_acf_from_frames(frames, bond_type="continuous", **kwargs)

    np.testing.assert_allclose(intermittent["time_ps"], [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(intermittent["acf"], [1.0, 4.0 / 5.0, 4.0 / 5.0, 1.0])
    np.testing.assert_allclose(continuous["acf"], [1.0, 4.0 / 5.0, 3.0 / 5.0, 3.0 / 5.0])


def _toy_frames() -> list[tuple[str, list[tuple[int, int, int]]]]:
    return [("hbonds_PVA_frame_0", [(1, 2, 3)]), ("hbonds_PVA_frame_1", [(1, 2, 3)])]


def test_compute_acf_rejects_nonpositive_windowing_parameters() -> None:
    """Invalid windowing must raise ValueError, not low-level runtime errors."""
    base = dict(
        triplets=[(1, 2, 3)],
        dt_ps=0.008,
        sample_time_ps=0.016,
        bond_type="intermittent",
    )
    bad_cases = [
        ("dt_ps", 0.0),
        ("dt_ps", -0.008),
        ("sample_time_ps", 0.0),
        ("sample_time_ps", -1.0),
        ("origin_spacing_ps", 0.0),
        ("origin_spacing_ps", -0.008),
        ("lag_spacing_ps", 0.0),
        ("lag_spacing_ps", -0.008),
        # Positive, but under half a frame, so req_lag_steps rounds to zero.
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


def test_compute_acf_accepts_time_based_sampling_controls() -> None:
    """Time-based origin and lag spacing are the primary sampling controls."""
    a, b = (1, 2, 3), (4, 5, 6)
    frames = [
        ("hbonds_PVA_frame_0", [a, b]),
        ("hbonds_PVA_frame_1", [a]),
        ("hbonds_PVA_frame_2", [a, b]),
        ("hbonds_PVA_frame_3", [a]),
    ]

    intermittent = compute_hbond_acf_from_frames(
        frames,
        triplets=[a, b],
        dt_ps=1.0,
        sample_time_ps=2.0,
        origin_spacing_ps=1.0,
        lag_spacing_ps=1.0,
        bond_type="intermittent",
    )

    np.testing.assert_allclose(intermittent["time_ps"], [0.0, 1.0, 2.0])
    np.testing.assert_allclose(intermittent["acf"], [1.0, 2.0 / 3.0, 1.0])


def test_compute_acf_defaults_lag_spacing_to_dt_ps() -> None:
    a, b = (1, 2, 3), (4, 5, 6)
    frames = [
        ("hbonds_PVA_frame_0", [a, b]),
        ("hbonds_PVA_frame_1", [a]),
        ("hbonds_PVA_frame_2", [a, b]),
        ("hbonds_PVA_frame_3", [a]),
    ]

    defaulted = compute_hbond_acf_from_frames(
        frames,
        triplets=[a, b],
        dt_ps=1.0,
        sample_time_ps=2.0,
        origin_spacing_ps=1.0,
        bond_type="intermittent",
    )
    explicit = compute_hbond_acf_from_frames(
        frames,
        triplets=[a, b],
        dt_ps=1.0,
        sample_time_ps=2.0,
        origin_spacing_ps=1.0,
        lag_spacing_ps=1.0,
        bond_type="intermittent",
    )

    np.testing.assert_allclose(defaulted["time_ps"], explicit["time_ps"])
    np.testing.assert_allclose(defaulted["acf"], explicit["acf"])


def test_compute_acf_defaults_origin_spacing_to_dt_ps() -> None:
    a, b = (1, 2, 3), (4, 5, 6)
    frames = [
        ("hbonds_PVA_frame_0", [a, b]),
        ("hbonds_PVA_frame_1", [a, b]),
        ("hbonds_PVA_frame_2", [a]),
        ("hbonds_PVA_frame_3", [a, b]),
    ]

    defaulted = compute_hbond_acf_from_frames(
        frames,
        triplets=[a, b],
        dt_ps=1.0,
        sample_time_ps=2.0,
        bond_type="intermittent",
    )
    explicit = compute_hbond_acf_from_frames(
        frames,
        triplets=[a, b],
        dt_ps=1.0,
        sample_time_ps=2.0,
        origin_spacing_ps=1.0,
        bond_type="intermittent",
    )

    np.testing.assert_allclose(defaulted["time_ps"], explicit["time_ps"])
    np.testing.assert_allclose(defaulted["acf"], explicit["acf"])


def test_compute_acf_rejects_lag_window_longer_than_half_trajectory() -> None:
    frames = [
        ("hbonds_PVA_frame_0", [(1, 2, 3)]),
        ("hbonds_PVA_frame_1", [(1, 2, 3)]),
        ("hbonds_PVA_frame_2", [(1, 2, 3)]),
    ]
    try:
        compute_hbond_acf_from_frames(
            frames,
            triplets=[(1, 2, 3)],
            dt_ps=1.0,
            sample_time_ps=2.0,
            bond_type="intermittent",
        )
    except ValueError as exc:
        assert "half the trajectory length" in str(exc)
    else:
        raise AssertionError("expected ValueError when sample_time_ps exceeds N/2")


def test_time_based_sampling_helpers_cover_last_origin_and_last_lag() -> None:
    eligible_origins = np.arange(25, dtype=int)
    starts = _select_time_origins(eligible_origins, dt_ps=0.008, origin_spacing_ps=0.056)
    lag_steps = _select_lag_steps(25, dt_ps=0.008, lag_spacing_ps=0.056)

    np.testing.assert_array_equal(starts, [0, 7, 14, 21, 24])
    np.testing.assert_array_equal(lag_steps, [0, 7, 14, 21, 25])


def test_cli_rejects_invalid_windowing_without_traceback(tmp_path: Path) -> None:
    """The CLI must exit with a message, never a traceback, on bad arguments."""
    import subprocess
    import sys

    bad_argsets = [
        ["--dt-ps", "0", "--total-lag-window-ps", "0.2", "--origin-spacing-ps", "0.024", "--lag-spacing-ps", "0.008"],
        ["--dt-ps", "-0.008", "--total-lag-window-ps", "0.2", "--origin-spacing-ps", "0.024", "--lag-spacing-ps", "0.008"],
        ["--dt-ps", "0.008", "--total-lag-window-ps", "0.2", "--origin-spacing-ps", "0", "--lag-spacing-ps", "0.008"],
        ["--dt-ps", "0.008", "--total-lag-window-ps", "0.2", "--origin-spacing-ps", "0.024", "--lag-spacing-ps", "0"],
        ["--dt-ps", "0.008", "--total-lag-window-ps", "0.001", "--origin-spacing-ps", "0.024", "--lag-spacing-ps", "0.008"],
        ["--dt-ps", "0.008", "--total-lag-window-ps", "0.208"],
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


def test_cli_accepts_time_based_sampling_arguments(tmp_path: Path) -> None:
    import subprocess
    import sys

    output = tmp_path / "out.txt"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "hbond_acf.py"),
            "--hbond-index",
            str(EXAMPLE_INDEX),
            "--dt-ps",
            "0.008",
            "--bond-type",
            "intermittent",
            "--total-lag-window-ps",
            "0.2",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert output.exists()
    lines = output.read_text().splitlines()
    assert lines[0] == "# hydrogen-bond intermittent existence ACF"
    assert lines[1] == "# lag_time_ps acf"


def test_cli_rejects_removed_nruns_and_nsamples_flags(tmp_path: Path) -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "hbond_acf.py"),
            "--hbond-index",
            str(EXAMPLE_INDEX),
            "--dt-ps",
            "0.008",
            "--bond-type",
            "intermittent",
            "--total-lag-window-ps",
            "0.2",
            "--nruns",
            "10",
            "--nsamples",
            "20",
            "--output",
            str(tmp_path / "out.txt"),
        ],
        capture_output=True,
        text=True,
    )

    combined = proc.stdout + proc.stderr
    assert proc.returncode != 0
    assert "--nruns" in combined
    assert "--nsamples" in combined
    assert "unrecognized arguments" in combined.lower()


def test_cli_rejects_removed_sample_time_flag(tmp_path: Path) -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "hbond_acf.py"),
            "--hbond-index",
            str(EXAMPLE_INDEX),
            "--dt-ps",
            "0.008",
            "--bond-type",
            "intermittent",
            "--total-lag-window-ps",
            "0.2",
            "--sample-time-ps",
            "0.2",
            "--output",
            str(tmp_path / "out.txt"),
        ],
        capture_output=True,
        text=True,
    )

    combined = proc.stdout + proc.stderr
    assert proc.returncode != 0
    assert "--sample-time-ps" in combined
    assert "unrecognized arguments" in combined.lower()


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
