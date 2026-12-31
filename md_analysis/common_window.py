"""PET contacts and shared waters from archived GROMACS production frames (SI S7).

The XTC reader returns native ps and nm. Only the first 2 ns of production
enter the comparison. No trajectory is modified or propagated.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

CUTOFFS = (0.45, 0.60, 0.75)
WATER_CUTOFFS = (0.32, 0.35, 0.38)


def section(file, name):
    group = ""
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.partition(";")[0].strip()
        if line.startswith("["):
            group = line.strip("[] ")
        elif group == name and line and not line.startswith("#"):
            yield line.split()


def atoms(path):
    rows = list(section(path, "atoms"))
    if not rows or any(int(a[0]) != i for i, a in enumerate(rows, 1)):
        raise ValueError(f"Expected consecutive atom indices in {path}")
    return [(int(a[2]), a[4], a[1], float(a[7])) for a in rows]


def topology(directory):
    """Read explicit CHARMM-GUI atom lists in the order stored in the XTC."""
    parts = list(section(directory / "topol.top", "molecules"))
    if [a[0] for a in parts] != ["HAA1", "PROA", "TIP3", "SOD", "CLA"]:
        raise ValueError("Check the molecule order before indexing the archived coordinates")
    n_chain, n_pep, n_water, na, cl = (int(a[1]) for a in parts)
    if (n_chain, n_pep) != (40, 1):
        raise ValueError("Expected 40 PET chains and one peptide")
    itp = directory / "toppar"
    (peptide,) = itp.glob("*_peptide.itp")
    pet, pep = atoms(itp / "HAA1.itp"), atoms(peptide)
    if [a[1] for a in atoms(itp / "TIP3.itp")] != ["OH2", "H1", "H2"]:
        raise ValueError("Unexpected water atom order")
    ph = np.array([i for i, a in enumerate(pep) if a[3] > 2])
    polar = np.array([pep[i][1].startswith(("N", "O")) for i in ph])
    heavy = [i for i, a in enumerate(pet) if a[3] > 2]
    carboxyl = [pet[i][0] == 1 and pet[i][1] in {"O1", "C1", "O2"} for i in heavy]
    methyl = [pet[i][0] == 95 and pet[i][2] == "CG331" for i in heavy]
    oxygen = [pet[i][1].startswith("O") for i in heavy]
    if sum(carboxyl) != 3 or sum(methyl) != 1:
        raise ValueError("PET chain end definitions disagree with Table S48")
    offset = n_chain * len(pet)
    w0 = offset + len(pep)
    return dict(
        natoms=w0 + 3 * n_water + na + cl,
        peptide=offset + ph, polar=polar, water=w0 + 3 * np.arange(n_water),
        pet=(np.arange(n_chain)[:, None] * len(pet) + heavy).ravel(),
        oxygen=np.tile(oxygen, n_chain), end=np.tile(carboxyl, n_chain),
        repeat=np.tile(~(np.array(carboxyl) | np.array(methyl)), n_chain),
    )


def xdr_path(path):
    # Some Windows XDR builds cannot open non-ASCII paths.
    path = str(path.resolve())
    if os.name == "nt" and not path.isascii():
        import ctypes
        buf = ctypes.create_unicode_buffer(32768)
        if ctypes.windll.kernel32.GetShortPathNameW(path, buf, len(buf)):
            return buf.value
    return path


def frames(paths, start_ps):
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile

    expected = np.arange(201) * 10 + start_ps
    count = 0
    for path in paths:
        with XTCFile(xdr_path(path), "r") as handle:
            for frame in handle:
                if frame.time < start_ps - 1e-4:
                    continue
                if not np.isclose(frame.time, expected[count], atol=1e-4, rtol=0):
                    raise ValueError(f"Non-contiguous times in {path}, expected {expected[count]} ps")
                box = np.diag(frame.box).astype(float)
                if not np.allclose(frame.box, np.diag(box)) or not np.all(box > 0):
                    raise ValueError("Only orthorhombic periodic cells are supported")
                yield frame.x, box
                count += 1
                if count == len(expected):
                    return
    raise ValueError(f"Missing production frames ({count}/201)")


def contacts(distances):
    """Columns are frames in time order and rows are peptide heavy atoms."""
    if distances.ndim != 2 or distances.shape[1] != 201 or not np.isfinite(distances).all():
        raise ValueError("Expected a complete, finite atom × 201 distance array")
    minima = distances.min(axis=0)
    return [dict(common_window_ns=2, cutoff_nm=c, atom_contact_fraction=(distances <= c).mean(),
                 frame_contact_fraction=(minima <= c).mean(), final_distance_nm=minima[-1])
            for c in CUTOFFS]


def analyse(stream, indices, water=False):
    from scipy.spatial import cKDTree

    dist, groups, waters = [], [], []
    face = None
    for x, box in stream:
        if len(x) != indices["natoms"]:
            raise ValueError("Atom counts disagree between trajectory and topology")
        if face is None:
            z = x[indices["pet"], 2]
            face = z >= np.quantile(z, 0.9)
            masks = [indices[k][face] for k in ("end", "repeat")]
            if not all(m.any() for m in masks):
                raise ValueError("Cannot normalise an empty interfacial group")
        pet = x[indices["pet"][face]] % box
        pep = x[indices["peptide"]] % box
        dist.append(cKDTree(pet, boxsize=box).query(pep)[0])
        hit = cKDTree(pep, boxsize=box).query(pet)[0] <= 0.60
        groups.append([hit[m].mean() for m in masks])
        if water:
            w = x[indices["water"]] % box
            dp = cKDTree(pep[indices["polar"]], boxsize=box).query(w, distance_upper_bound=0.4)[0]
            near = dp <= 0.4
            do = cKDTree(pet[indices["oxygen"][face]], boxsize=box).query(w[near])[0]
            united = np.maximum(dp[near], do)
            waters.append([(united <= c).sum() for c in WATER_CUTOFFS])
    result = contacts(np.asarray(dist).T)
    g = np.asarray(groups)
    extra = {"both_frames": int((g > 0).all(axis=1).sum())}
    for j, key in enumerate(("end", "repeat")):
        extra[key + "_atoms"] = int(masks[j].sum())
        extra[key + "_frames"] = int((g[:, j] > 0).sum())
        extra[key + "_per_atom_fraction"] = g[:, j].mean()
    if water:
        for c, values in zip(WATER_CUTOFFS, np.asarray(waters).T):
            extra[f"shared_{c:.2f}"] = values.mean()
            extra[f"frames_shared_{c:.2f}"] = int((values > 0).sum())
    return result, extra


def frame_table(data):
    """Aggregate the archived production-relative distances and contact fractions."""
    cols = ["contact_fraction_045", "contact_fraction_060", "contact_fraction_075"]
    required = ["id", "replica", "time_ps", "min_distance_nm", *cols]
    if data[required].isna().any().any() or (data.time_ps < 0).any():
        raise ValueError("Expected complete derived records and production-relative time")
    window = data[data.time_ps <= 2000].sort_values("time_ps")
    groups = window.groupby(["id", "replica"])
    expected = {(f"MDP0{i}", f"R{j}") for i in range(1, 4) for j in range(1, 4)}
    if set(groups.groups) != expected:
        raise ValueError("Expected three replicas of each of MDP01, MDP02 and MDP03")
    rows = []
    for (peptide, replica), part in groups:
        if not np.array_equal(part.time_ps, np.arange(0, 2001, 10)):
            raise ValueError(f"{peptide}/{replica}: incomplete or duplicated production clock")
        d = part.min_distance_nm.to_numpy()
        f = part[cols].to_numpy()
        if not (np.isfinite(d).all() and (d >= 0).all() and
                ((0 <= f) & (f <= 1)).all() and (np.diff(f, axis=1) >= 0).all()):
            raise ValueError("Invalid distance or contact fraction")
        for c, fraction in zip(CUTOFFS, f.T):
            occupied = d <= c
            if not np.array_equal(occupied, fraction > 0):
                raise ValueError(f"{peptide}/{replica}: inconsistent occupancy at {c} nm")
            rows.append(dict(id=peptide, replica=replica, common_window_ns=2, cutoff_nm=c,
                             atom_contact_fraction=fraction.mean(),
                             frame_contact_fraction=occupied.mean(), final_distance_nm=d[-1]))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="XTC manifest or exported frame CSV")
    parser.add_argument("out", type=Path)
    parser.add_argument("--start-ps", type=float, default=600.0)
    parser.add_argument("--water", action="store_true")
    parser.add_argument("--from-frames", action="store_true",
                        help="Use MD_frame_metrics.csv with time 0 at production start")
    args = parser.parse_args()
    if args.from_frames:
        if args.water or args.start_ps != 600.0:
            parser.error("Use --water and --start-ps only for XTC input")
        data = frame_table(pd.read_csv(args.manifest))
    else:
        root = args.manifest.parent
        records = pd.read_csv(args.manifest, dtype=str)
        if records.duplicated(["id", "replica"]).any() or records.empty or records.isna().any().any():
            parser.error("Use one complete row per independent replica")
        rows, groups = [], []
        for row in records.itertuples(index=False):
            ix = topology(root / row.topology_dir)
            xs = [root / file for file in row.xtc.split(";")]
            metrics, summary = analyse(frames(xs, args.start_ps), ix, args.water)
            keys = {"id": row.id, "replica": row.replica}
            rows.extend({**keys, **item} for item in metrics)
            groups.append({**keys, **summary})
        data = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out / "replicas.csv", index=False)
    if not args.from_frames:
        pd.DataFrame(groups).to_csv(args.out / "pet_groups.csv", index=False)
    summary = data.groupby(["id", "cutoff_nm"]).agg(
        n=("replica", "size"), median_atom_fraction=("atom_contact_fraction", "median"),
        median_frame_fraction=("frame_contact_fraction", "median"),
        median_final_distance_nm=("final_distance_nm", "median"))
    summary.to_csv(args.out / "medians.csv")


if __name__ == "__main__":
    main()
