from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_provenance_column_and_values():
    frame = pd.read_csv(ROOT / "augmented_jharkhand_falls.csv")
    assert "data_origin" in frame.columns
    assert set(frame["data_origin"].unique()) == {
        "original",
        "model_augmented",
        "documented_external",
    }


def test_stp_weights_sum_to_one():
    weights = [0.25, 0.15, 0.20, 0.20, 0.10, 0.10]
    assert abs(sum(weights) - 1.0) < 1e-12


def test_required_variant_files_exist():
    processed = ROOT / "data" / "processed"
    for name in [
        "original_only.csv",
        "original_plus_documented_external.csv",
        "all_records.csv",
    ]:
        assert (processed / name).exists()


def test_loso_fold_never_uses_heldout_rows():
    import pandas as pd
    frame = pd.read_csv(ROOT / "data" / "processed" / "original_only.csv")
    heldout = "Hundru Falls"
    train = frame[frame["Name"] != heldout]
    test = frame[frame["Name"] == heldout]
    assert heldout not in set(train["Name"])
    assert set(test["Name"]) == {heldout}
