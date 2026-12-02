# hbond_acf

A standalone Python script that computes hydrogen-bond existence
autocorrelation functions (ACFs) directly from `gmx hbond -pf` output, using
GROMACS's own frame-by-frame bonded/unbonded record with no independent
geometric (distance/angle) re-evaluation.

Implements the Luzar-Chandler intermittent and continuous conventions:

- **Intermittent**: a donor-hydrogen-acceptor triplet counts as "present" at
  lag time *t* if it is bonded at that later frame, regardless of any
  breaking events at intermediate frames.
- **Continuous**: a triplet only counts as "present" at lag time *t* if it
  has remained bonded at every frame from the time origin up to that lag
  (continuity resets independently at each time origin).

## Dependencies

Standard library plus NumPy. No GROMACS Python bindings, no MDAnalysis, no
other project-specific dependencies.

```
pip install -r requirements.txt
```

## Usage

1. Run `gmx hbond` with the `-pf` flag to produce a frame-resolved index
   file listing donor-hydrogen-acceptor triplets bonded at each frame:

   ```
   gmx hbond -f traj.xtc -s topol.tpr -pf hbond_frames.ndx -num hbond_num.xvg
   ```

2. Run this script against that index file:

   ```
   python hbond_acf.py \
       --hbond-index hbond_frames.ndx \
       --dt-ps 0.008 \
       --bond-type intermittent \
       --total-lag-window-ps 50 \
       --output hbond_acf_intermittent.txt
   ```

   The sampling controls are specified directly in ps:

   - `--origin-spacing-ps` for time-origin spacing
   - `--lag-spacing-ps` for lag spacing

   If either is omitted, it defaults to `--dt-ps`, so every valid origin and
   every lag frame are used.

### Arguments

| Argument | Required | Description |
|---|---|---|
| `--hbond-index` | yes | Frame-resolved `hbond.ndx` file from `gmx hbond -pf` |
| `--dt-ps` | yes | Frame spacing in ps between consecutive `gmx hbond -pf` frames |
| `--bond-type` | yes | `intermittent` or `continuous` |
| `--total-lag-window-ps` | yes | Total lag window (ps) |
| `--origin-spacing-ps` | no (default `dt_ps`) | Time-origin spacing (ps) |
| `--lag-spacing-ps` | no (default `dt_ps`) | Lag spacing (ps) |
| `--output` | yes | Output text file for the raw ACF |
| `--occupancy-baseline-output` | no | Optional TSV with the intermittent uncorrelated baseline and endpoint comparison |
| `--triplet-occupancy-output` | no | Optional per-triplet occupancy TSV; requires `--occupancy-baseline-output` |

### Sampling controls

- `--total-lag-window-ps` is the total lag window in ps.
- `--origin-spacing-ps` samples time origins every approximately this many ps across the
  valid-origin range. If omitted, it defaults to `dt_ps`.
- `--lag-spacing-ps` outputs the ACF every approximately this many ps within the lag
  window. If omitted, it defaults to `dt_ps`.

The spacing-based controls are rounded to the nearest whole frame, with a
minimum of one frame.

By default, the script follows the fixed-origin-range estimator described in
the GROMACS correlation-function reference: every valid time origin and every
lag frame are used, and the total lag window must be no more than half the
trajectory length.

### Occupancy-derived intermittent baseline

The intermittent ACF pools its numerator and denominator over all eligible
triplet/time-origin pairs: at each lag, the total number of pairs bonded at
both `t_0` and `t_0 + t` is divided by the total number bonded at `t_0`. It is
not an equal-weight average of separately normalized per-origin fractions.
Under statistical independence of the two times, the corresponding reference
is obtained from each observed triplet's occupancy over all frames in the
supplied index file (the analysis interval), `p_i = N_i / N_frames`, where
`N_i` is the number of frames in which it is bonded:

```
C_uncorr = <p_i**2>_i / <p_i>_i
```

The averages are unweighted arithmetic means over the observed triplet pool.
`C_uncorr` is one scalar for the chosen analysis interval, not a time-dependent
ACF; the excess at a finite lag need not be zero unless the dynamics have
decorrelated by that lag. The endpoint excess `C_int(t_end) - C_uncorr` reports
the measured intermittent ACF's difference from the independent-state
reference at the final sampled lag. This reference is defined for the
intermittent convention only and does not apply to the continuous ACF.

To write the baseline summary and a per-triplet occupancy table alongside the
usual ACF, add these options to an intermittent run:

```
python hbond_acf.py \
    --hbond-index hbond_frames.ndx \
    --dt-ps 0.008 \
    --bond-type intermittent \
    --total-lag-window-ps 50 \
    --output hbond_acf_intermittent.txt \
    --occupancy-baseline-output hbond_occupancy_baseline.tsv \
    --triplet-occupancy-output hbond_triplet_occupancies.tsv
```

The summary TSV contains one row with the frame and triplet counts, mean `p_i`,
mean `p_i**2`, `C_uncorr`, the ACF at the final sampled lag, and the excess
above baseline. `measured_lag_ps` records the actual endpoint after rounding
the requested lag window to a whole frame. The optional per-triplet TSV lists
donor, hydrogen, acceptor atom indices, bonded-frame count, and `p_i`. Triplet
atom indices follow the indexing convention used in the input `-pf` index.
The existing two-column ACF output is unchanged. Requesting the occupancy
baseline with `--bond-type continuous` is rejected, as is requesting the
per-triplet table without the summary output.

## Example

`example_hbond_frames.ndx` is a real, unmodified 50-frame excerpt of a
`gmx hbond -pf` index file from a PVA-PVA hydrogen-bond dynamics trajectory
(0.008 ps frame spacing), included so the script can be tried immediately
without needing a GROMACS run first. Reproduce `example_output_intermittent.txt`
with:

```
python hbond_acf.py \
    --hbond-index example_hbond_frames.ndx \
    --dt-ps 0.008 \
    --bond-type intermittent \
    --total-lag-window-ps 0.2 \
    --output example_output_intermittent.txt
```

(`--total-lag-window-ps` is scaled down from typical production values to fit the
short 50-frame example. `--origin-spacing-ps` and `--lag-spacing-ps` are both omitted here, so
they default to `--dt-ps = 0.008 ps`, using every valid origin and every lag
frame.
`--total-lag-window-ps 0.2` is deliberately chosen so that
`req_lag_steps = round(0.2 / 0.008) = 25`, which is exactly half of the
50-frame example trajectory. That satisfies the equal-accuracy GROMACS
estimator, prints a final lag of exactly `0.2 ps`, and leaves 25 valid time
origins. A value like `0.208` would exceed half the trajectory and is
rejected.)

The same example can also generate the intermittent occupancy baseline by
adding `--occupancy-baseline-output baseline.tsv`. To inspect individual
occupancies as well, add `--triplet-occupancy-output triplets.tsv`.

### Choosing the total lag window, origins, and lag spacing

If you have a `100 ps` trajectory and want lags out to `50 ps`:

- set `--total-lag-window-ps 50`
- choose a trajectory at least `100 ps` long, because the equal-accuracy
  estimator requires the lag window to be at most half the trajectory
- only the first `50 ps` can serve as time origins, because each origin needs
  `50 ps` of future trajectory behind it
- the full `100 ps` trajectory is still used overall, because those valid
  origin windows extend into the second half of the run

In that situation:

- omit `--origin-spacing-ps` to use every valid origin if your frame spacing is `0.008 ps`
- use a larger `--origin-spacing-ps` such as `0.1` or `0.2` if you want fewer origins and
  faster execution
- omit `--lag-spacing-ps` to write every frame on the lag axis
- use `--lag-spacing-ps` to request a coarser lag spacing directly in ps

For example, with `--total-lag-window-ps 50` and `--lag-spacing-ps 0.2`, the ACF
is written roughly every `0.2 ps` from `0` to exactly `50 ps`.

## Tests

```
python test_hbond_acf.py     # no dependencies beyond NumPy
pytest                       # if pytest is installed
```

Twenty-six tests covering:

- **Regression**: the shipped `example_output_intermittent.txt` is
  reproduced byte for byte, so any unintended change to the numerics fails
  the suite.
- **Example integrity**: `--total-lag-window-ps 0.2` is exactly half of the
  50-frame example trajectory, so the documented example exercises the
  equal-accuracy estimator with multiple time origins.
- **Sampling controls**: the ps-based spacing arguments are covered, including
  their defaults, endpoint handling for the last eligible origin and last lag,
  the half-trajectory lag-window restriction, and rejection of removed
  legacy flags.
- **Physics invariants**: the continuous ACF never exceeds the intermittent
  one, both start at 1.0, and continuous presence is monotonically
  non-increasing.
- **Hand-checked numerics**: a six-frame, two-triplet toy trajectory whose
  ACF is derived by hand in the test docstring.
- **Occupancy baseline**: a hand-calculated `C_uncorr` example, command-line
  output validation against the measured ACF endpoint, and rejection of a
  baseline request for the continuous convention.
- **Parsing and error handling**: including ragged sections, index files with
  no `-pf` output, duplicate frame numbers, frame-order normalization, and
  invalid windowing choices, including windows with no bonded eligible origins.

## Output format

A plain two-column text file: lag time in ps, ACF value, one row per sampled
lag.

```
# hydrogen-bond <bond_type> existence ACF
# lag_time_ps acf
0.00000000e+00 1.00000000e+00
2.00000000e-02 9.87654321e-01
...
```

## Algorithm notes

- The candidate triplet pool tracked by the ACF is the union of every
  donor-hydrogen-acceptor triplet observed as bonded in at least one frame
  of the window (see `union_hbond_triplets`), not the full set of possible
  donor-acceptor pairs — this matches what `gmx hbond -pf` actually reports.
- The implementation follows the fixed-origin-range estimator discussed in the
  GROMACS correlation-function manual: the total lag window must be no more
  than half the trajectory length, so every reported lag point is averaged
  over the same origin range.
- Time origins are specified by approximate spacing in ps
  (`--origin-spacing-ps`) across that valid-origin range; if omitted, every
  valid origin is used.
- Lag points are specified by approximate spacing in ps (`--lag-spacing-ps`)
  within the lag window; if omitted, every frame in the lag window is written.
- For the continuous convention, presence at a given lag is computed via a
  cumulative product (`numpy.cumprod`) of the bonded/unbonded record from
  each time origin — continuity is reset independently at every origin, not
  chained from a single global start frame.
- The occupancy-derived intermittent baseline uses the same observed triplet
  pool as the ACF and counts each triplet at most once per frame. Its value
  depends on the analysis interval and is a scalar expected independent-state
  reference, not the ACF of an independently generated trajectory.
- The ACF pools pair counts across all valid time origins before division;
  it does not calculate and equally average a normalized ACF separately at
  each origin.

## Memory

The occupancy record is held as a dense boolean array of shape
`(n_frames, n_triplets)`, one byte per element, even though the input is
naturally sparse. Peak usage is therefore roughly:

```
memory ≈ n_frames × n_triplets bytes
```

| Frames | Triplets | Approx. array size |
|---|---|---|
| 12,501 | 4,280 | 0.05 GB |
| 100,000 | 5,000 | 0.5 GB |
| 100,000 | 50,000 | 5 GB |

The continuous convention allocates a second array of the window size on
top of this. The dense layout is what keeps the inner loop simple and fast,
and it is comfortable for the trajectory sizes this was written for, but it
is the limiting factor on very long or very bond-rich runs. If you exceed
available memory, the practical options are to subsample frames when
generating the index (`gmx hbond -dt`) or split the trajectory into windows
and average the resulting ACFs. Converting the occupancy record to a sparse
representation would lift the ceiling but has not been needed so far.

## License

MIT — see [LICENSE](LICENSE).
