# Reading Sahyadri `.pkc` particle files

The particle files of the pkdgrav3 (covariance) runs are `.pkc` files. They are read with `pkcreader.py`: one
Python file that needs only `numpy` and `zstandard`.

## Set up

```bash
pip install numpy zstandard
curl -O https://sahyadri.tifr.res.in/resources/pkcreader.py     # put it next to your script, or on PYTHONPATH
python -c "import pkcreader"                                    # check
```

(Also in the repository: `scripts/post-process/pkcreader.py` in
[sahyadri-sandbox](https://github.com/a-paranjape/sahyadri-sandbox).)

## Download an example file

One snapshot of the 1 % subsample (realisation r3, snapshot 82, z = 0.2013 in the file header; about 0.9 GB):

```bash
wget -c -x -nH --cut-dirs=1 \
  http://sahyadri.tifr.res.in/data/sahyadri_sims/sims/sahyadri/default2048/r3/pkc/snap.082.s01.0.pkc
# -> sahyadri_sims/sims/sahyadri/default2048/r3/pkc/snap.082.s01.0.pkc
```

## Read it

Files are named `snap.<NNN>.s<PP>.0.pkc`: `NNN` is the snapshot number (000-100, the same as in the halo catalogs),
`PP` the subsample in per cent. Pass the prefix `.../snap.<NNN>` and the reader finds the files of that snapshot.

```python
from pkcreader import PkcSnapshot

# partial=True: only the 1% subsample is public, not all subsamples of the snapshot
s = PkcSnapshot("sahyadri_sims/sims/sahyadri/default2048/r3/pkc/snap.082", partial=True)
print(s.redshift, s.Lbox, s.npart, s.count())      # z, box [Mpc/h], particles in the full run, particles in the files

d = s.read(subsamples=[1])                          # dict with pos (n,3) Mpc/h, vel (n,3) km/s, ids (n,)
d = s.read(fields=("pos", "pot"))                   # pot: peculiar potential (km/s)^2, stored at z <= 0.5 (snapshots 64-100)
for pos, vel, ids in s.iter_blocks():               # streaming: at most 65536 particles at a time
    ...
```

- Positions are comoving Mpc/h in [0, L). Velocities are **peculiar** velocities in km/s (not Gadget's v/sqrt(a)).
- A particle is in the same subsample in every snapshot, so the 1 % particles can be followed between snapshots by ID.
- `s.has_potential` tells whether the file holds the potential.

## All particles of one snapshot (test data)

For `r3`, snapshot 82, all nine subsample files (1, 3, 5, 9, 10, 12, 15, 20, 25 %: together 100 % of the 2048^3
particles) are in `sims/sahyadri/default2048/r3/pkc_full/`, about 81 GB:

```bash
for p in 01 03 05 09 10 12 15 20 25; do
  wget -c -x -nH --cut-dirs=1 http://sahyadri.tifr.res.in/data/sahyadri_sims/sims/sahyadri/default2048/r3/pkc_full/snap.082.s$p.0.pkc
done
```

```python
sf = PkcSnapshot("sahyadri_sims/sims/sahyadri/default2048/r3/pkc_full/snap.082")   # all files present: no partial=True
d = sf.read(subsamples=[25], fields=("pos", "ids"))    # one subsample at a time, or stream with sf.iter_blocks()
```

Reading everything at once needs several hundred GB of memory; read subsamples or stream.

## Format

The format is specified in the pkdgrav3 repository (`docs/snapcomp_format.md`); `pkcreader.py` was written from that
specification. See also the notebook
[Sahyadri_read_particles.ipynb](https://colab.research.google.com/github/a-paranjape/sahyadri-sandbox/blob/sahyadri_webpage/sahyadri_webpage/resources/Sahyadri_read_particles.ipynb)
(runs on Google Colab), sections 6-8.
