from scripts.audit_duplicate_semantics import audit_duplicate_semantics

def test_committed_duplicate_semantics():
    result=audit_duplicate_semantics()
    assert result["duplicate_pairs"]==71
    assert result["raw_diagnosis_conflicting_pairs"]==42
    assert result["target_label_conflicting_pairs"]==0
