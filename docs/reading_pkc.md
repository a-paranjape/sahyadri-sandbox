# Reading Sahyadri `.pkc` snapshots (standalone)

`pkcreader.py` is one file. It needs only `numpy` and `zstandard`; no other part of this repository.

## Install (pick one)

```bash
pip install numpy zstandard

# A. one file, from the run-manager branch (no clone)
curl -O https://raw.githubusercontent.com/a-paranjape/sahyadri-sandbox/run-manager/scripts/post-process/pkcreader.py

# B. or clone and add the folder to the path
git clone -b run-manager https://github.com/a-paranjape/sahyadri-sandbox.git
export PYTHONPATH=$PWD/sahyadri-sandbox/scripts/post-process:$PYTHONPATH
```

Put `pkcreader.py` next to your script, or anywhere on `PYTHONPATH`. Check: `python -c "import pkcreader"`.

## Read a snapshot

A snapshot is a set of files `snap.<step>.s<pct>.<writer>.pkc` (one per subsample percent and writer). Give the
prefix `snap.<step>`; the reader finds all files of that step in the directory.

```python
from pkcreader import PkcSnapshot

s = PkcSnapshot("compressed/snap.02126")      # prefix: directory + snap.<step>
print(s.redshift, s.scale, s.Lbox, s.npart, s.mpart, s.Om, s.Olam, s.hubble, s.percents)

d = s.read(subsamples=[1])                    # the 1 % subsample only
pos, vel, ids = d["pos"], d["vel"], d["ids"]  # (n,3) Mpc/h in [0,L); (n,3) km/s peculiar; (n,)
d = s.read(fields=("pos", "pot"))             # peculiar potential (km/s)^2, if stored (z <= 0.5)
print(s.has_potential)

for pos, vel, ids in s.iter_blocks():         # streaming, <= 65536 particles at a time
    ...
```

- A set with only some subsamples (e.g. the published 1 % files) needs `PkcSnapshot(prefix, partial=True)`;
  without it the reader stops with "files hold N particles, header says M". Then `s.count()` is the number of
  particles present and `s.npart` stays the full count.
- **Archived runs are partial too.** The archive keeps every snapshot's halo tables but, of the particles, only the
  full snapshots at `KEEP_FULL_Z` (all subsamples) and `KEEP_SUBSAMPLE_PCT` (e.g. 9 %: subsamples 1, 3, 5) of every
  other snapshot. `PkcSnapshot(prefix, partial=True)` opens those. The analysis readers (`scripts/post-process/readers.py`,
  `SnapshotReader` and `HaloReader`) take the same switch as `partial_pkc=True`:

  ```python
  from readers import HaloReader
  hr = HaloReader(sim_stem="Sahyadri_L200N2048/default2048", real=15, snap=30, partial_pkc=True)
  hr.npart, hr.npart_this      # all particles of the snapshot, particles present in the files
  pos = hr.read_block("pos")   # the particles present (all the subsamples that were kept)
  ```

  It is off by default on purpose: in a working directory a missing file must stop the job (vahc with `PP_DOWN_TO=0`
  needs every particle), and `verify_run.py` stays strict. Only switch it on when reading archived or published data.
- Velocities are **peculiar velocities in km/s** (not Gadget's v/sqrt(a)).
- A particle belongs to the same subsample in every snapshot, so subsamples can be followed between snapshots by ID.
- Particles come out in file order; `read_block("pos")` and `read_block("ids")` line up.
- Subsample percents available: 1, 3, 5, 9, 10, 12, 15, 20, 25 (a snapshot may hold only some of them).

## Which step is halo snapshot N, or redshift z?

Halo catalogs are numbered 0..100; the `.pkc` files carry the pkdgrav3 step number.

- `snapnames.txt` in the run directory: line N (0-based) is the zero-padded step of halo snapshot N.
  `sed -n $((N+1))p snapnames.txt` prints it.
- `output_steps.txt`: the planned output steps with a and z.
- `s.redshift` and `s.scale` in the header of the file itself always tell you the redshift of what you opened.

The file format (header, blocks, coders) is specified in the pkdgrav3 repository (`docs/snapcomp_format.md`);
`pkcreader.py` was written from that specification. The API of all functions is in
`docs/api/scripts/post-process/pkcreader.md`.
