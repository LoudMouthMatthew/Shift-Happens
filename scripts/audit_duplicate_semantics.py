"""Read-only audit of Chapman-Shaoxing/Ningbo duplicate semantics.

This script does not regenerate labels or splits. It distinguishes disagreement
in raw diagnosis-code sets from disagreement in the frozen K target labels.
"""
from __future__ import annotations
import json
from src.data import labels as L
from src.data.splits import label_columns

def audit_duplicate_semantics(record_labels=None):
    frame = record_labels if record_labels is not None else L.read_table(L.LABELS_DIR / "record_labels.csv.gz")
    duplicates = L.find_cross_dataset_duplicates(frame)
    keyed = frame.set_index(["dataset","record_id"])
    targets = label_columns()
    raw_diff = 0
    target_diff = 0
    rows = []
    for _, row in duplicates.iterrows():
        ningbo = keyed.loc[("Ningbo", row["record_id"])]
        chapman = keyed.loc[("Chapman-Shaoxing", row["twin_record_id"])]
        raw_changed = L.code_set(ningbo["raw_diagnosis"], {}) != L.code_set(chapman["raw_diagnosis"], {})
        target_changed = ningbo[targets].tolist() != chapman[targets].tolist()
        raw_diff += int(raw_changed); target_diff += int(target_changed)
        rows.append({"ningbo_record_id":row["record_id"],"chapman_record_id":row["twin_record_id"],
                     "raw_diagnosis_diff":raw_changed,"target_labels_diff":target_changed})
    return {"duplicate_pairs":len(rows),"raw_diagnosis_conflicting_pairs":raw_diff,
            "target_label_conflicting_pairs":target_diff,"rows":rows}

def main():
    result=audit_duplicate_semantics()
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2,sort_keys=True))

if __name__=="__main__": main()
