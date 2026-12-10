from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.parse import (
    parse_line,
    parse_batch,
    load_all_batches,
    create_binary_dataset,
    create_data_audit,
)


FEATURES = [f"f{i:03d}" for i in range(1, 129)]
ROOT = Path(__file__).resolve().parents[1]


def make_line(gas_id=1, concentration=10.0):
    features = [
        f"{i}:{float(i)}" for i in range(1, 129)
    ]

    return (
        f"{gas_id};{concentration} "
        + " ".join(features)
    )


def test_valid_line_preserves_all_features():
    row = parse_line(make_line())

    assert row["gas_id"] == 1
    assert row["concentration_ppmv"] == 10.0
    assert len(row) == 130

    assert [row[name] for name in FEATURES] == [
        float(i) for i in range(1, 129)
    ]


def test_features_are_read_by_index():
    fields = make_line().split()

    reversed_line = " ".join(
        [fields[0]] + fields[1:][::-1]
    )

    row = parse_line(reversed_line)

    assert list(row)[2:] == FEATURES

    assert [row[name] for name in FEATURES] == [
        float(i) for i in range(1, 129)
    ]
    
    
def test_missing_feature_is_rejected():
    fields = make_line().split()

    with pytest.raises(ValueError):
        parse_line(" ".join(fields[:-1]))


def test_duplicate_feature_is_rejected():
    fields = make_line().split()
    fields[-1] = "1:128.0"

    with pytest.raises(ValueError):
        parse_line(" ".join(fields))


@pytest.mark.parametrize("index", [0, 129])
def test_out_of_range_index_is_rejected(index):
    fields = make_line().split()
    fields[-1] = f"{index}:128.0"

    with pytest.raises(ValueError):
        parse_line(" ".join(fields))


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_nonfinite_feature_is_rejected(value):
    fields = make_line().split()
    fields[-1] = f"128:{value}"

    with pytest.raises(ValueError):
        parse_line(" ".join(fields))


@pytest.mark.parametrize("header", [
    "7;10.0",
    "1;0",
    "1;-5",
    "1;nan",
    "1",
])
def test_invalid_header_is_rejected(header):
    fields = make_line().split()
    fields[0] = header

    with pytest.raises(ValueError):
        parse_line(" ".join(fields))
        
        
def test_batch_creates_stable_ids(tmp_path):
    path = tmp_path / "batch3.dat"

    path.write_text(
        make_line(1) + "\n\n" + make_line(2) + "\n",
        encoding="utf-8"
    )

    df = parse_batch(path, batch_id=3)

    assert df.shape == (2, 132)

    assert df["sample_id"].tolist() == [
        "b03_00001",
        "b03_00003"
    ]

    assert df["batch_id"].tolist() == [3, 3]
    assert df["gas_id"].tolist() == [1, 2]

    assert df.columns.tolist() == [
        "sample_id",
        "batch_id",
        "gas_id",
        "concentration_ppmv"
    ] + FEATURES

    pd.testing.assert_frame_equal(
        df, parse_batch(path, batch_id=3)
    )


def test_empty_batch_is_rejected(tmp_path):
    path = tmp_path / "batch1.dat"
    path.write_text("\n", encoding="utf-8")

    with pytest.raises(ValueError):
        parse_batch(path, batch_id=1)
        
        
def test_audit_reports_problems_without_deleting_rows():
    df = pd.DataFrame([
        parse_line(make_line(gas))
        for gas in [1, 1, 2, 2]
    ])

    df["sample_id"] = ["a", "b", "c", "d"]
    df["batch_id"] = 1

    df.loc[2, "f001"] = np.nan
    df.loc[3, "f001"] = np.inf

    before = df.copy(deep=True)

    audit = create_data_audit(df).iloc[0]

    assert audit["total_samples"] == 4
    assert audit["ethanol_samples"] == 2
    assert audit["ethylene_samples"] == 2
    assert audit["missing_values"] == 1
    assert audit["invalid_values"] == 2
    assert audit["duplicate_rows"] == 1

    pd.testing.assert_frame_equal(df, before)
    
    
def test_real_data_matches_saved_csv_files():
    full = load_all_batches(
        ROOT / "data/raw/uci270"
    )

    binary = create_binary_dataset(full)

    assert full.shape == (13910, 132)
    assert binary.shape == (5491, 132)

    assert full["sample_id"].is_unique
    assert binary["sample_id"].is_unique

    assert set(binary["batch_id"]) == set(range(1, 11))

    assert binary["gas_id"].value_counts().to_dict() == {
        1: 2565,
        2: 2926
    }

    assert not full.isna().any().any()
    assert np.isfinite(full[FEATURES].to_numpy()).all()

    for name, expected in [
        ("all_measurements.csv", full),
        ("ethanol_ethylene.csv", binary),
        ("data_audit.csv", create_data_audit(full)),
    ]:
        saved = pd.read_csv(
            ROOT / "data/processed" / name
        )

        pd.testing.assert_frame_equal(
            saved,
            expected,
            check_exact=False,
            rtol=1e-10,
            atol=1e-12
        )