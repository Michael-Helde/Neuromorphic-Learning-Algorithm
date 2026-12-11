"""Compare generated figure values with the separately maintained manuscript tables."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .run import write_csv


def compare(tables, reference, out):
    detail, groups = [], defaultdict(list)
    for name, rows in tables.items():
        field = "mean_similarity" if name.endswith("sweep") else "similarity"
        with (Path(reference)/(name+".csv")).open(newline="", encoding="utf-8") as stream:
            published = list(csv.DictReader(stream))
        keys = [k for k in published[0] if k not in {field,"source"}]
        generated = {tuple(str(r[k]) for k in keys):float(r[field]) for r in rows}
        for r in published:
            key = tuple(r[k] for k in keys)
            value = generated.get(key)
            group = (name,r["modality"],r.get("representation","Original"))
            error = None if value is None else value - float(r[field])
            groups[group].append(error)
            detail.append(dict(table=name, identity=" | ".join(key), manuscript=r[field],
                               regenerated=value, difference=error))
    summary = []
    for (table,modality,space), rows in groups.items():
        values = [abs(x) for x in rows if x is not None]
        summary.append(dict(table=table, modality=modality, representation=space,
                            available=len(values), expected=len(rows),
                            mean_absolute_difference=np.mean(values) if values else None,
                            maximum_absolute_difference=max(values) if values else None))
    write_csv(Path(out)/"comparison_by_value.csv", detail)
    write_csv(Path(out)/"comparison_summary.csv", summary)
    return summary


def compare_archived_pca(tables, path):
    fields = ("modality", "representation", "template", "gamma_cycle")
    scores = {tuple(str(r[k]) for k in fields): float(r["similarity"])
              for r in tables["figure2_similarity"]}
    counts = defaultdict(list)
    with Path(path).open(newline="",encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in fields)
            if row["representation"] == "PCA" and key in scores:
                counts[row["modality"]].append(scores[key] == float(row["similarity"]))
    return {modality:(sum(matches),len(matches)) for modality,matches in counts.items()}
