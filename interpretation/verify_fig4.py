"""Check Fig. 4 and the residue-order tables against the data-only ZIP or its root."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import math
from collections import Counter, defaultdict
from contextlib import nullcontext
from itertools import groupby
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import positional as pos

BOOK = "Supplementary_Data/Supplementary_Data_2_Complete_Counterfactual_Analysis.xlsx"
SURF = pos.SURFACES
AA = set("ACDEFGHIKLMNPQRSTVWY")
METRICS = ("affinity", "margin", "beneficial", "margin_success", "joint")
ORDER = "Supporting/Residue_order/"
EDIT = "Supporting/Editing/"


def reader(archive):
    """Use paths relative to the archive root. No extraction or network access."""
    def read_bytes(name):
        if isinstance(archive, ZipFile):
            return archive.read(name)
        return (archive / name).read_bytes()

    def read_csv(filename):
        data = read_bytes(EDIT + filename)
        if filename.endswith(".gz"):
            data = gzip.decompress(data)
        return csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))

    return read_bytes, read_csv


def require(test, message):
    if not test:
        raise ValueError(message)


def close(a, b, key, tolerance=2e-6):
    require(abs(float(a) - float(b)) <= tolerance, f"{key}: {a} differs from {b}")


def sheet(book, index, fields=None):
    """Stream only the columns used from each worksheet in the distributed file."""
    target = f"xl/worksheets/sheet{index}.xml"
    header = {}
    with book.open(target) as stream:
        for event, row in ET.iterparse(stream, events=("end",)):
            if not row.tag.endswith("}row"):
                continue
            data = {}
            for cell in row:
                col = cell.get("r", "").rstrip("0123456789")
                if not header or col in header:
                    val = cell.findtext("{*}v")
                    if val is not None:
                        data[col] = val
            if not header:
                header = {c: k for c, k in data.items() if fields is None or k in fields}
                require(header, f"Invalid header in {target}")
            elif data:
                yield {header[c]: v for c, v in data.items()}
            row.clear()


def midranks(values):
    result = [0] * len(values)
    for x, indices in groupby(sorted(range(len(values)), key=values.__getitem__),
                              key=values.__getitem__):
        ids = list(indices)
        # The ranks start at one and ties receive the average rank.
        low = 1 + sum(y < x for y in values)
        for i in ids:
            result[i] = low + (len(ids) - 1) / 2
    return result


def spearman(x, y):
    a, b = midranks(x), midranks(y)
    ma, mb = fmean(a), fmean(b)
    a, b = [z - ma for z in a], [z - mb for z in b]
    return math.fsum(i*j for i, j in zip(a, b)) / math.sqrt(
        math.fsum(i*i for i in a) * math.fsum(j*j for j in b))


def add_edit(groups, seq, polymer, old, new, change):
    groups[old + ">" + new][seq][polymer].append(change)


def collapse(groups, polymer=None):
    """Average repeated sites, then polymers within each parent, then parents."""
    results = {}
    for edit, parents in groups.items():
        values = [fmean(fmean(effects) for s, effects in by_surface.items()
                        if polymer is None or s == polymer)
                  for by_surface in parents.values() if polymer is None or polymer in by_surface]
        if len(values) >= 5:
            results[edit] = (len(values), fmean(values))
    return results


def replication(discovery, evaluation, read):
    for surface in (None,) + SURF:
        a, b = [collapse(g, surface) for g in (discovery, evaluation)]
        common = sorted(a.keys() & b.keys())
        x, y = ([g[k][1] for k in common] for g in [a, b])
        rho = spearman(x, y)
        signs = sum((i > 0) == (j > 0) and (i < 0) == (j < 0) for i, j in zip(x, y))
        if surface is None:
            source = list(read("edit_replication.csv"))
            require(len(common) == len(source) == 342 and signs == 284, "Fig. 4e counts")
            require({r["edit"] for r in source} == set(common), "Substitution intersection")
            for r in source:
                edit = r["edit"]
                for k, g in [("discovery", a), ("evaluation", b)]:
                    n, effect = g[edit]
                    require(int(r["support_n_" + k]) == n, edit + " support")
                    close(r["effect_" + k], effect, edit + " " + k)
                require((a[edit][1] * b[edit][1] > 0) == (r["sign_agreement"] == "True"),
                        edit + " sign")
            close(rho, 0.8717318162243841, "Fig. 4e Spearman rho")
        else:
            r = next(row for row in read("replication_same_polymer_sensitivity.csv")
                     if row["surface"] == surface)
            require(len(common) == int(r["n_edits"]), surface + " count")
            close(r["rho"], rho, surface + " Spearman rho")
            close(r["sign_agreement"], signs / len(common), surface + " signs")
        print(f"Fig. 4e {surface or 'pooled'}: {signs}/{len(common)} agree, rho={rho:.6f}")


def inputs(wb, read):
    discovery, evaluation = [defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
                             for _ in range(2)]
    scan, observed, train, test, identifiers = {}, {}, {}, {}, {}
    for a in read("discovery_substitutions.csv.gz"):
        sid, seq, old, new = [a[k] for k in ("sequence_id", "sequence", "from_aa", "to_aa")]
        train[sid] = seq
        require(seq[int(a["position"])-1] == old and old != new, "Discovery edit")
        change = float(a["delta_score"])
        close(change, float(a["mutant_score"]) - float(a["wildtype_score"]), sid, 1e-5)
        add_edit(discovery, seq, a["surface"], old, new, change)
        observed[sid, a["effect_index_within_sequence"]] = change
    require(len(observed) == 27360, "Discovery rows")
    fold = {}
    for g in sheet(wb, 5, {"sequence_id", "effect_index_within_sequence", "observed", "crossfit_fold"}):
        sid = g["sequence_id"]
        close(g["observed"], observed.pop((sid, g["effect_index_within_sequence"])), sid)
        require(fold.setdefault(sid, g["crossfit_fold"]) == g["crossfit_fold"], sid + " fold")
    require(not observed and sorted(Counter(fold.values()).values()) == [24]*5, "Discovery folds")
    fields = {"sequence", "sequence_id", "surface", "position", "source_residue",
              "replacement_residue", "wild_type_score", "mutant_score", "delta_y", "improvement",
              "mutant_sequence"}
    for a in sheet(wb, 2, fields):
        sid, seq, s, old, new = [a[k] for k in ("sequence_id", "sequence", "surface",
                                                "source_residue", "replacement_residue")]
        pos = int(a["position"])
        test[sid], identifiers[seq] = seq, sid
        require(s in SURF and seq[pos-1] == old and new in AA - {old} and
                seq[:pos-1]+new+seq[pos:] == a["mutant_sequence"], sid + " edit")
        wt, mt, delta = map(float, [a["wild_type_score"], a["mutant_score"], a["delta_y"]])
        close(delta, mt - wt, sid + " mutant minus parent", 1e-5)
        close(-delta, a["improvement"], sid + " improvement")
        require((seq, pos, new, s) not in scan, "Duplicate evaluation edit")
        scan[seq, pos, new, s] = (wt, mt, delta)
        add_edit(evaluation, seq, s, old, new, delta)
    require(len(scan) == 43776 and len(set(train.values())) == 120 and len(identifiers) == 64,
            "Panel sizes")
    require(not set(train.values()).intersection(identifiers), "Parent overlap")
    outer = {v["sequence_id"]: v["outer_fold"] for v in read("Fig_S11_fold_manifest.csv")}
    require(set(outer) == set(test) and sorted(Counter(outer.values()).values()) == [12]+[13]*4,
            "Fig. S11 outer folds")
    print("Discovery: 120 parents (5 x 24). Evaluation: 64 (4 x 13 + 12). Shared: 0.")
    replication(discovery, evaluation, read)
    return scan, scan_frame(scan, identifiers)


def quantile(ordered, p):
    i = p * (len(ordered) - 1)
    j = int(i)
    return ordered[j] + (ordered[j+1] - ordered[j]) * (i-j)


def verify_decisions(scan, audit, read):
    norm = {a["surface"]: (float(a["training_mean"]), float(a["training_std"]))
            for a in read("training_normalization.csv")}

    def verify_effect(sequence, position, replacement, target, record):
        before, after = {}, {}
        for s in SURF:
            parent, mutant, change = scan[sequence, position, replacement, s]
            mean, sd = norm[s]
            before[s], after[s] = (mean-parent)/sd, (mean-mutant)/sd
            if s == target:
                require(int(float(record["beneficial"])) == int(change < 0), "Target direction")
        def distance(u):
            return u[target] - max(u[s] for s in SURF if s != target)
        da, dm = after[target] - before[target], distance(after) - distance(before)
        for metric, value in zip(METRICS, (da, dm, da > 0, dm > 0, da > 0 and dm > 0)):
            close(value, record[metric], sequence + " " + metric)

    alternatives = defaultdict(dict)
    key = lambda a: (a["sequence_id"], a["surface"], a["method_code"])
    for a in read("matched_random_alternatives.csv.gz"):
        group = alternatives[key(a)]
        require(a["replacement"] not in group, "Duplicate control")
        group[a["replacement"]] = a
    decisions = list(read("editing_decisions.csv.gz"))
    require(len(audit) == len(decisions) == len(alternatives) == 576, "Decision counts")
    by_key = {key(a): a for a in audit}
    methods = defaultdict(dict)
    for d in decisions:
        k = key(d)
        seq, pos, target = d["sequence"], int(d["position"]), d["surface"]
        old, new = d["source_residue"], d["replacement_residue"]
        require(seq[pos-1] == old and old != new, "Selected residue")
        for field, value in d.items():
            if field in ("sequence_id", "sequence", "surface", "method", "method_code",
                         "source_residue", "replacement_residue"):
                require(value == by_key[k][field], "Workbook " + field)
            else:
                close(value, by_key[k][field], "Workbook " + field, 1e-12)
        verify_effect(seq, pos, new, target, d)
        controls = alternatives.pop(k)
        require(set(controls) == AA - {old, new}, "18 alternatives at selected site")
        for replacement, a in controls.items():
            require(int(a["position"]) == pos and a["source_residue"] == old, "Control site")
            verify_effect(seq, pos, replacement, target, a)
        for metric in METRICS:
            avg = fmean(float(a[metric]) for a in controls.values())
            close(avg, d["random_"+metric], "Control " + metric, 1e-12)
            close(float(d[metric])-avg, d["advantage_"+metric], "Difference " + metric, 1e-12)
        methods[d["method_code"]][seq, target] = d
    require(not alternatives, "Unmatched controls")
    choices = lambda code: {(s, t, d["position"], d["replacement_residue"])
                            for (s, t), d in methods[code].items()}
    require(len(choices("R1") & choices("R2")) == 192, "R1 and R2 choices")
    print("Fig. 4f: 192/192 R1 and R2 choices coincide. Checked 576 decisions and 10,368 controls.")
    for code, expected in [("R1",(148,98)), ("R2",(148,98)), ("R3",(140,92))]:
        group = list(methods[code].values())
        b, j = [sum(int(float(a[m])) for a in group) for m in ("beneficial","joint")]
        require(len(group) == 192 and (b,j) == expected, code + " counts")
        print(f"{code} target {b}/192, joint {j}/192, target only {b-j}/192")
        for metric in ("beneficial", "joint"):
            rule, alt = (fmean(float(a[prefix+metric]) for a in group)
                         for prefix in ("", "random_"))
            print(f"  {metric}: {rule:.1%} vs {alt:.1%} ({round(3456*alt)}/3456), "
                  f"gain {100*(rule-alt):+.1f} percentage points")

    weights = defaultdict(dict)
    for row in read("paired_sequence_bootstrap_weights.csv.gz"):
        weights[int(row["replicate"])][row["sequence_id"]] = int(row["weight"])
    require(len(weights) == 500 and all(len(w)==64 and sum(w.values())==64
                                      for w in weights.values()), "Bootstrap counts")
    summaries = list(read("editing_summary.csv"))
    require(len(summaries) == 180, "Summary size")
    for row in summaries:
        field = {"rule":"","random":"random_","advantage":"advantage_"}[row["quantity"]] + row["metric"]
        data = defaultdict(list)
        for d in decisions:
            if d["method"] == row["method"] and row["surface"] in ("Macro", d["surface"]):
                data[d["sequence_id"]].append(float(d[field]))
        values = {k:fmean(v) for k,v in data.items()}
        require(len(values) == int(row["support_n"]) == 64, "Summary parents")
        close(fmean(values.values()), row["effect"], field, 1e-10)
        samples = sorted(math.fsum(v*w[k] for k,v in values.items())/64 for w in weights.values())
        for label, level in [("ci_low",0.025), ("ci_high",0.975)]:
            close(quantile(samples,level), row[label], field + " " + label, 1e-10)
    print("Verified 180 estimates and corresponding percentile intervals from 500 parent resamples.")
    return summaries


def compare(frame, reference, keys, label):
    """Compare matching rows, preserving categorical columns and full precision."""
    def ordered(data):
        result = data.set_index(keys).sort_index().rename_axis(columns=None)
        require(result.index.is_unique, f"{label}: repeated key")
        return result
    try:
        pd.testing.assert_frame_equal(
            ordered(frame), ordered(reference), check_dtype=False, check_exact=False,
            check_like=True, atol=1e-12, rtol=0,
        )
    except AssertionError as exc:
        raise ValueError(f"{label}: {exc}") from exc


def scan_frame(scan, ids):
    # The workbook preserves round-trippable decimal representations of
    # single-precision predictions. Convert each field separately.
    records = []
    for (seq, position, new, surface), values in scan.items():
        identifier = "matched_" + str(int(ids[seq].removeprefix("matched_")))
        records.append((identifier, seq, surface, position, seq[position - 1], new, *values))
    frame = pd.DataFrame(records, columns=[
        "sequence_id", "sequence", "surface", "position", "from_aa", "to_aa",
        "wildtype_score", "mutant_score", "delta_score",
    ])
    fields = ["wildtype_score", "mutant_score", "delta_score"]
    frame[fields] = frame[fields].astype(np.float32).astype(float)
    return pos.validate_panel(frame)


def matrix_summary(wb, frame):
    """Recompute 4a means and support. Retain the archived 95% intervals."""
    matrix = pd.DataFrame([a for a in sheet(wb, 3)
                           if a["record_type"] == "matrix_summary" and a.get("surface")])
    matrix = matrix.rename(columns={"source_residue": "from_aa", "replacement_residue": "to_aa"})
    keys = ["surface", "from_aa", "to_aa"]
    fields = ["support_n", "effect", "ci_low", "ci_high"]
    matrix = matrix.set_index(keys)[fields].apply(pd.to_numeric)
    require(matrix.index.is_unique, "Fig. 4a duplicate substitution")
    means = frame.groupby(["sequence_id", *keys]).delta_score.mean()
    summary = means.groupby(keys).agg(["size", "mean"]).reindex(matrix.index)
    require(len(matrix) == len(SURF) * len(AA)**2, "Fig. 4a matrix cardinality")
    require((matrix.support_n == summary["size"].fillna(0)).all(), "Fig. 4a support")
    use = matrix.support_n >= 5
    require(np.allclose(matrix.loc[use, "effect"], summary.loc[use, "mean"],
                        rtol=0, atol=1e-6), "Fig. 4a parent means")
    require((matrix.ci_low[use] <= matrix.ci_high[use]).all(), "Fig. 4a intervals")
    matrix.loc[~use, ["effect", "ci_low", "ci_high"]] = np.nan
    print(f"Fig. 4a: {use.sum()} supported cells. Nominal intervals read from Data 2.")
    return matrix.reset_index()


def exchanges(sites):
    """Reconstruct the two isomers from the parent and the matched position."""
    both = sites.pivot(index=["sequence", "position", "to_aa"], columns="surface", values="delta")
    pairs = []
    for (seq, site, aa), pe, pet in both[["PE", "PET"]].itertuples():
        require(seq[site - 1] == seq[-1], "Exchange requires the same initial residue")
        terminal = seq[:-1] + aa
        internal = seq[:site - 1] + aa + seq[site:]
        pairs.append((seq, site, aa, terminal, internal, pe, pet, pe - pet))
    return pd.DataFrame(pairs, columns=[
        "parent", "site", "residue", "terminal", "internal", "delta_PE", "delta_PET", "D",
    ])


def check_residue_order(frame, read_bytes):
    results = pos.analyse(frame, pos.RATIOS)
    terminal = ["surface", "cls", "terminal"]
    exchange_key = ["parent", "site", "residue"]
    pairs = exchanges(results["isomer_sites"])
    results["S55_individual_exchanges"] = pairs
    results["S55_opposing_Glu_exchanges"] = pairs[
        pairs.residue.eq("E") & (pairs.delta_PE > 0) & (pairs.delta_PET < 0)]
    for name, keys in {
        "legacy72": terminal, "primary72_500": terminal, "primary72_10000": terminal,
        "primary_classes": ["surface", "source", "cls"],
        "parents": ["sequence"], "isomer_sites": ["sequence", "surface", "position", "to_aa"],
        "matched_sites": ["sequence_id", "surface", "position", "from_aa"],
        "S56_intervals": ["statistic", "resampling_unit"], "S63_weighting": ["polymer"],
        "S55_individual_exchanges": exchange_key, "S55_opposing_Glu_exchanges": exchange_key,
        "thresholds": ["threshold"], "scale_sensitivity": ["r"],
    }.items():
        ref = pd.read_csv(io.BytesIO(read_bytes(ORDER + name + ".csv")),
                          float_precision="round_trip")
        compare(results[name], ref, keys, name)
    families = ("legacy72", "primary72_500", "S58_without_gly")
    counts = [(results[name].q < 0.05).sum() for name in families]
    require(counts == [8, 7, 5], "S33/S58 contrast counts")
    print("S33/S58: 8/72, 7/72, 5/60 significant contrasts (500 draws per family).")
    print("S55–S57: 36 parents, 29 clusters and eight S56 intervals checked.")
    print("Fig. 4b / S63a, parent-weighted means:")
    print(results["S63a"].to_string(index=False))
    return results


def verify(archive):
    read_bytes, read = reader(archive)
    with ZipFile(io.BytesIO(read_bytes(BOOK))) as wb:
        names = [s.get("name") for s in ET.fromstring(wb.read("xl/workbook.xml")).find("{*}sheets")]
        require(names == ["README", "mutation_level", "controlled_effects", "sign_reversal_tests",
                          "grammar_crossfit", "editing_audit", "data_dictionary", "provenance"],
                "Unexpected Data 2 sheet order")
        for record in sheet(wb, 8):
            if record["source_path"].startswith(EDIT):
                name = record["source_filename"]
                require(name not in (".", "..") and "/" not in name and "\\" not in name
                        and ":" not in name, "Invalid filename")
                digest = hashlib.sha256(read_bytes(EDIT + name)).hexdigest()
                require(digest == record["sha256"], f"Data 2 provenance: {name}")
        scan, frame = inputs(wb, read)
        summary = verify_decisions(scan, list(sheet(wb, 6)), read)
        matrix = matrix_summary(wb, frame)
    results = check_residue_order(frame, read_bytes)
    results["fig4a"] = matrix
    results["fig4e"] = pd.DataFrame(read("edit_replication.csv"))
    results["fig4f"] = pd.DataFrame(summary)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path,
                        help="Data ZIP or extracted directory containing Supplementary_Data")
    parser.add_argument("--output", type=Path, help="Export tables and numerical panels")
    args = parser.parse_args()
    if args.output and args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new or empty output directory")
    source = nullcontext(args.archive) if args.archive.is_dir() else ZipFile(args.archive)
    with source as archive:
        results = verify(archive)
    if args.output:
        from .figure4 import plot

        args.output.mkdir(parents=True, exist_ok=True)
        for name, table in results.items():
            table.to_csv(args.output / (name + ".csv"), index=False)
        plot(results, args.output)


if __name__ == "__main__":
    main()
