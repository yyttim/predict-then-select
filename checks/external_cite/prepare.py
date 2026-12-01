"""Prepare day-zero RNA-only source-trained features for held PBMC donors."""

import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

MARKERS = ("CD3", "CD14", "CD16", "CD19", "CD45", "CD56", "CD123", "HLA-DR")


def load_matrix(path, keep):
    with gzip.open(path, "rb") as handle, threadpool_limits(limits=5):
        m = mmread(handle)
    # The GEO matrix columns are cells. Select the baseline cells before
    # building the CSR matrix to limit peak memory.
    lookup = np.full(m.shape[1], -1, dtype=np.int32)
    lookup[keep] = np.arange(len(keep), dtype=np.int32)
    chunk = 2_000_000
    rows, cols, values = [], [], []
    for start in range(0, m.nnz, chunk):
        sl = slice(start, start + chunk)
        local = lookup[m.col[sl]]
        valid = local >= 0
        rows.append(local[valid])
        cols.append(m.row[sl][valid].astype(np.int32, copy=False))
        values.append(m.data[sl][valid].astype(np.float32))
    ngenes = m.shape[0]
    del m
    csr = sparse.coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(keep), ngenes),
    ).tocsr()
    csr.sort_indices()
    return csr


def normalized_inputs(root):
    meta = pd.read_csv(root / "GSE164378_sc.meta.data_3P.csv.gz", index_col=0)
    baseline = meta[meta.time == 0]
    assert len(meta) == 161764 and len(baseline) == 53364 and baseline.index.is_unique
    expected = np.array([6443, 5978, 4698, 5307, 7020, 6093, 8909, 8916])
    assert np.array_equal(baseline.donor.value_counts().sort_index().values, expected)
    matrix = {}
    library_checks = {}
    for acc, mod in (("GSM5008737", "RNA"), ("GSM5008738", "ADT")):
        prefix = root / f"{acc}_{mod}_3P-"
        ids = pd.read_csv(str(prefix) + "barcodes.tsv.gz", sep="\t", header=None)[0]
        index = pd.Index(ids)
        assert index.is_unique
        use = index.get_indexer(baseline.index)
        assert (use >= 0).all()
        values = load_matrix(str(prefix) + "matrix.mtx.gz", use)
        observed = np.asarray(values.sum(axis=1)).ravel()
        archived = baseline["nCount_" + mod].values
        if mod == "RNA":
            np.testing.assert_array_equal(observed, archived)
        agreement = float(np.corrcoef(observed, archived)[0, 1])
        assert agreement > 0.99
        library_checks[mod] = {
            "equal_fraction": float(np.mean(observed == archived)),
            "correlation": agreement,
        }
        matrix[mod] = values
        print("Matched", mod, values.shape, values.nnz, flush=True)
    rna = matrix.pop("RNA")
    total = np.asarray(rna.sum(axis=1)).ravel()
    assert (total > 0).all()
    rna.data *= np.repeat((1e4 / total).astype(np.float32), np.diff(rna.indptr))
    np.log1p(rna.data, out=rna.data)
    adt = matrix.pop("ADT")
    table = pd.read_csv(
        root / "GSM5008738_ADT_3P-features.tsv.gz", sep="\t", header=None
    )[0].tolist()
    # GEO calls one IgG2c isotype control "Rag-IgG2c".
    use = [
        i
        for i, x in enumerate(table)
        if not re.match(r"^(Rat|Rag|Mouse|Hamster)-IgG", x)
    ]
    total = np.asarray(adt[:, use].sum(axis=1)).ravel()
    assert (total > 0).all()
    groups = {
        m: [
            j
            for j, x in enumerate(table)
            if re.fullmatch(re.escape(m) + r"(?:-\d+)?", x)
        ]
        for m in MARKERS
    }
    assert all(groups.values())
    protein = np.column_stack(
        [np.asarray(adt[:, groups[m]].sum(axis=1)).ravel() for m in MARKERS]
    )
    protein = 1e4 * protein.astype(float) / total[:, None]
    qc = {
        "sources": {"RNA": "GSM5008737", "ADT": "GSM5008738", "series": "GSE164378"},
        "cohort": "day 0",
        "markers": {m: [table[j] for j in ix] for m, ix in groups.items()},
        "removed_isotype_channels": [
            table[j] for j in range(len(table)) if j not in use
        ],
        "donor_n": dict(
            zip(baseline.donor.value_counts().sort_index().index, expected.tolist())
        ),
        "source_UMI_totals": library_checks,
        "normalization": "Library totals recalculated from the distributed matrices. RNA totals exactly match metadata; the archived ADT QC column is highly correlated but not identical to the distributed 228-channel totals.",
    }
    return rna, protein, baseline, qc


def get_splits(donors, batches):
    splits = {d: (donors != d, donors == d) for d in np.unique(donors)}
    for src in np.unique(batches):
        splits["source_" + src] = (batches == src, batches != src)
    return splits


def prepare(root, out):
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "rna_log_normalized.npz"
    if (
        cache.exists()
        and (out / "cells.npz").exists()
        and (out / "provenance.json").exists()
    ):
        rna = sparse.load_npz(cache).tocsr()
        with np.load(out / "cells.npz") as v:
            donors, batches = v["donors"], v["batches"]
        qc = json.loads((out / "provenance.json").read_text())
    else:
        rna, y, md, qc = normalized_inputs(root)
        donors = md.donor.to_numpy(dtype=str)
        batches = md.Batch.to_numpy(dtype=str)
        np.savez_compressed(
            out / "cells.npz",
            proteins=y,
            donors=donors,
            batches=batches,
            ids=md.index.to_numpy(dtype=str),
            markers=MARKERS,
            lanes=md.lane.to_numpy(dtype=str),
        )
        sparse.save_npz(cache, rna, compressed=False)
        (out / "provenance.json").write_text(json.dumps(qc, indent=2))
    splits = get_splits(donors, batches)
    stats = {}
    for donor in np.unique(donors):
        vals = rna[donors == donor]
        stats[donor] = (
            vals.shape[0],
            np.asarray(vals.sum(axis=0, dtype=np.float64)).ravel(),
            np.asarray(vals.power(2).sum(axis=0, dtype=np.float64)).ravel(),
            np.bincount(vals.indices, minlength=rna.shape[1]),
        )
    hvg = {}
    for name, (train, _) in splits.items():
        selected = [stats[d] for d in np.unique(donors[train])]
        n, a, b, cnt = (sum(z[i] for z in selected) for i in range(4))
        variance = b / n - (a / n) ** 2
        variance[cnt < np.ceil(0.001 * n)] = -np.inf
        hvg[name] = np.sort(np.argsort(-variance, kind="stable")[:2000])
    all_genes = np.unique(np.concatenate(list(hvg.values())))
    dense = rna[:, all_genes].toarray()
    del rna
    scatter = {}
    with threadpool_limits(6):
        for donor in np.unique(donors):
            x = dense[donors == donor].astype(np.float64)
            scatter[donor] = x.T @ x
        for name, (use, _) in splits.items():
            selected = np.unique(donors[use])
            genes = hvg[name]
            idx = np.searchsorted(all_genes, genes)
            n = use.sum()
            mean = sum(stats[d][1][genes] for d in selected) / n
            covariance = sum(
                scatter[d][np.ix_(idx, idx)] for d in selected
            ) / n - np.outer(mean, mean)
            sd = np.sqrt(np.maximum(covariance.diagonal(), 1e-10))
            covariance /= sd[:, None]
            covariance /= sd[None, :]
            eigen, basis = eigh(
                covariance,
                subset_by_index=(len(genes) - 128, len(genes) - 1),
                check_finite=False,
            )
            weights = (basis / np.sqrt(eigen + 0.02 * eigen.mean())) / sd[:, None]
            coords = dense[:, idx] @ weights - mean @ weights
            np.save(out / f"{name}_features.npy", coords.astype(np.float32))
            np.savez(
                out / f"{name}_pca.npz",
                genes=genes,
                mean=mean,
                sd=sd,
                weights=weights,
                eigenvalues=eigen,
            )
            print("RNA-only source map", name, n, len(genes), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("geo", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    prepare(args.geo, args.out)
