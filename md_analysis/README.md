# PET contact analysis

## Derived frame data in the supporting archive

Use `DATA` for the extracted archive root. The following route requires NumPy and pandas only.

```sh
python md_analysis/common_window.py DATA/Supporting/Fixed12_MD/MD_frame_metrics.csv runs/contact_tables --from-frames
```

Production-relative time starts at 0 ps in this table. The program selects the 201 frames from 0 through 2,000 ps for each replica and checks consistency between the minimum distance and occupancy at each cutoff. Compare the 27 rows of `replicas.csv` with `MD_common_2ns_sensitivity.csv`. The nine rows of `medians.csv` report atom-contact fractions, frame occupancies and final distances across three replicas per peptide and cutoff. The reported fractions range from 0 to 1. Multiply by 100 for percentages.

The table route summarises existing frame measurements. It does not read coordinates. Separate tables `S48_PET_contacts.csv` and `S48_shared_water.csv` supply the group and water counts. Supplementary Data 4 covers the full observation windows of 2 or 5 ns.

## Coordinate input

The original trajectories and matching topologies are external to the supporting archive.

```sh
python md_analysis/common_window.py inputs.csv runs/contact --water
```

Use one row per trajectory with columns `id,replica,topology_dir,xtc`. The full comparison comprises three replicas of each of three peptides. Resolve paths relative to the input CSV. List consecutive XTC segments in time order separated by semicolons. Each topology directory must contain `topol.top` and the archived `toppar/` files for HAA1, the peptide and TIP3. Use the original molecule order and matching coordinates. The reader checks atom counts, time steps and orthorhombic boxes.

The archived production clock begins at 600 ps. The program uses 201 frames at 10 ps intervals through 2600 ps. Change `--start-ps` only when the same production interval has a different time origin. PET atoms on the upper face are fixed from the initial production frame. The contact calculation uses periodic minimum-image distances in nm.

- `replicas.csv` separates the fraction of peptide heavy atoms in contact, averaged over frames, from the fraction of frames with any contact. The cutoffs are 0.45, 0.60 and 0.75 nm.
- `medians.csv` takes medians across replicas for each peptide and cutoff. Keep the random reference alongside the model-selected and heuristic peptides.
- `pet_groups.csv` separates terminal groups from repeat units, counting frames and normalising by exposed atom counts at 0.60 nm. The optional water analysis counts waters simultaneously near peptide N/O and PET O atoms. This geometric definition gives no hydrogen-bond lifetimes.

The selected peptide belongs to a separate fixed-12-mer campaign. Its heuristic control matches length, formal side-chain charge and residue-class totals, with different exact composition and hydropathy. Fig. 5e compares predicted pools and Fig. 5f compares individual trajectories. Full durations varied with the observed contacts, so use the common window for comparison. Short-time contacts on PET cannot establish binding affinity or test the PE–PET positional exchanges.

The earlier `analyze_adsorption.py` processes precomputed XVG time series. Its thresholded minimum-distance output is frame occupancy. The pilot scripts describe separate preparation workflows.
