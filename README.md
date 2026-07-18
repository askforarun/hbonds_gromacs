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

Extracted, without modification to the underlying algorithm, from a larger
hydrogel-network hydrogen-bond dynamics analysis pipeline. Verified to
produce byte-identical output to the original project code on a real
12,501-frame test dataset.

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
       --sample-time-ps 50 \
       --nruns 101 \
       --nsamples 250 \
       --output hbond_acf_intermittent.txt
   ```

   Add `--gro topol.gro --population intra` (or `inter`) to restrict the ACF
   to intramolecular-only or intermolecular-only hydrogen bonds (classified
   by whether the donor and acceptor atoms belong to the same residue in the
   supplied `.gro` file, using `--residue-name` to select which residue,
   default `PVA`). Omit `--population` (or pass `total`, the default) to use
   the full triplet pool.

### Arguments

| Argument | Required | Description |
|---|---|---|
| `--hbond-index` | yes | Frame-resolved `hbond.ndx` file from `gmx hbond -pf` |
| `--dt-ps` | yes | Frame spacing in ps between consecutive `gmx hbond -pf` frames |
| `--bond-type` | yes | `intermittent` or `continuous` |
| `--sample-time-ps` | yes | Maximum ACF lag time in ps |
| `--nruns` | yes | Number of time origins to average over |
| `--nsamples` | yes | Number of lag points sampled within each run's window |
| `--output` | yes | Output text file for the raw ACF |
| `--gro` | only for `--population intra`/`inter` | GRO topology file, for donor/acceptor residue classification |
| `--population` | no (default `total`) | `total`, `intra`, or `inter` |
| `--residue-name` | no (default `PVA`) | Residue name used for intra/inter classification |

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
    --sample-time-ps 0.2 \
    --nruns 10 \
    --nsamples 20 \
    --output example_output_intermittent.txt
```

(`--sample-time-ps`, `--nruns`, and `--nsamples` are scaled down from typical
production values, such as `--sample-time-ps 50 --nruns 101 --nsamples 250`,
to fit the short 50-frame example. `--sample-time-ps 0.2` is deliberately
chosen so that `req_frames = round(0.2 / 0.008) = 25` is well under the
50-frame file length, leaving 26 eligible time origins so the requested
`--nruns 10` is honored in full and the multi-origin averaging path is
actually exercised. A value like `0.4` would make `req_frames` equal the
full frame count, leaving only one eligible origin and silently reducing
`--nruns` to 1 regardless of what was requested — correct, but a much
weaker check of the tool.)

No `.gro` file ships with the repository, so the `--population intra`/`inter`
classification path has no runnable *example*; it is covered by the test
suite instead, using a small synthetic GRO fixture.

## Tests

```
python test_hbond_acf.py     # no dependencies beyond NumPy
pytest                       # if pytest is installed
```

Thirteen tests covering:

- **Regression**: the shipped `example_output_intermittent.txt` is
  reproduced byte for byte, so any unintended change to the numerics fails
  the suite.
- **Example integrity**: `--sample-time-ps 0.2` still leaves enough eligible
  time origins to honor `--nruns 10` in full, guarding against a regression
  to a single-origin example.
- **Physics invariants**: the continuous ACF never exceeds the intermittent
  one, both start at 1.0, and continuous presence is monotonically
  non-increasing.
- **Hand-checked numerics**: a three-frame, two-triplet toy trajectory whose
  ACF is derived by hand in the test docstring.
- **Parsing, GRO, and classification**: including the intra/inter split and
  the residue-name filter, plus the error paths for ragged sections, index
  files with no `-pf` output, and unknown atom indices.

## Output format

A plain two-column text file: lag time in ps, ACF value, one row per sampled
lag.

```
# <population> hydrogen-bond <bond_type> existence ACF
# lag_time_ps acf
0.00000000e+00 1.00000000e+00
2.00000000e-02 9.87654321e-01
...
```

## Algorithm notes

- The candidate triplet pool tracked by the ACF is the union of every
  donor-hydrogen-acceptor triplet observed as bonded in at least one frame
  of the window (see `union_hbond_triplets`), not the full set of possible
  donor-acceptor pairs — this matches the population that `gmx hbond -pf`
  actually reports on.
- Time origins are spaced evenly across the range of frames that have a
  full `sample_time_ps` window of trajectory remaining, so every sampled
  lag time is averaged over the same set of origins.
- For the continuous convention, presence at a given lag is computed via a
  cumulative product (`numpy.cumprod`) of the bonded/unbonded record from
  each time origin — continuity is reset independently at every origin, not
  chained from a single global start frame.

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
generating the index (`gmx hbond -dt`), split the trajectory into windows
and average the resulting ACFs, or narrow the triplet pool with
`--population intra`/`inter`. Converting the occupancy record to a sparse
representation would lift the ceiling but has not been needed so far.
