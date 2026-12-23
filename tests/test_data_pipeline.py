from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_pipeline import (
    MultiDatasetPipelineBuilder,
    transform_hf,
    transform_icbhi,
    transform_spr,
)
from src.dataset import Dataset, _aggregate_recordings
from src.eda_utils import target_classification_profile


class _DummyDataset(Dataset):
    def __init__(self, dataset_path: Path, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
        super().__init__(dataset_path)
        self._train = train_df
        self._test = test_df

    def get_train_test(
        self, split: float = 0.7, random_state: int = 42
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        return self._train.copy(), self._test.copy()


def test_aggregate_recordings_preserves_missing_rhonchi() -> None:
    raw = pd.DataFrame(
        {
            "wav_path": ["a.wav", "a.wav", "b.wav"],
            "filename": ["a", "a", "b"],
            "start": [0.0, 1.0, 0.0],
            "end": [1.0, 2.5, 3.0],
            "crackles": [False, True, False],
            "wheezes": [False, False, True],
            "rhonchi": pd.Series([pd.NA, pd.NA, True], dtype="boolean"),
        }
    )
    agg = _aggregate_recordings(raw)
    assert len(agg) == 2
    assert bool(agg.loc[0, "crackles"]) is True
    assert bool(agg.loc[0, "wheezes"]) is False
    assert pd.isna(agg.loc[0, "rhonchi"])
    assert bool(agg.loc[1, "rhonchi"]) is True


def test_pipeline_preserves_rhonchi_na_derives_cas_das_and_standardizes_metadata(
    tmp_path: Path,
) -> None:
    icbhi_train = pd.DataFrame(
        {
            "wav_path": ["icbhi_1.wav", "icbhi_2.wav"],
            "filename": ["icbhi_1", "icbhi_2"],
            "start": [0.0, 0.0],
            "end": [20.0, 20.0],
            "chest_location": ["Ar", "Tc"],
            "recording_equipment": ["AKGC417L", "Litt3200"],
            "crackles": [True, False],
            "wheezes": [False, True],
        }
    )
    icbhi_test = pd.DataFrame(
        {
            "wav_path": ["icbhi_3.wav"],
            "filename": ["icbhi_3"],
            "start": [0.0],
            "end": [20.0],
            "chest_location": ["Pl"],
            "recording_equipment": ["Meditron"],
            "crackles": [False],
            "wheezes": [False],
        }
    )
    hf_train = pd.DataFrame(
        {
            "wav_path": ["hf_1.wav", "hf_2.wav"],
            "filename": ["hf_1", "hf_2"],
            "start": [0.0, 0.0],
            "end": [15.0, 15.0],
            "chest_location": ["L1", None],
            "recording_equipment": ["trunc", "steth"],
            "crackles": [False, True],
            "wheezes": [False, False],
            "rhonchi": [True, False],
        }
    )
    hf_test = pd.DataFrame(
        {
            "wav_path": ["hf_3.wav"],
            "filename": ["hf_3"],
            "start": [0.0],
            "end": [15.0],
            "chest_location": ["L8"],
            "recording_equipment": ["trunc"],
            "crackles": [False],
            "wheezes": [False],
            "rhonchi": [False],
        }
    )
    spr_train = pd.DataFrame(
        {
            "wav_path": ["spr_1.wav", "spr_2.wav"],
            "filename": ["spr_1", "spr_2"],
            "start": [0.0, 0.0],
            "end": [10.0, 10.0],
            "chest_location": ["p1", "p8"],
            "crackles": [True, False],
            "wheezes": [False, False],
            "rhonchi": [False, False],
        }
    )
    spr_test = pd.DataFrame(
        {
            "wav_path": ["spr_3.wav"],
            "filename": ["spr_3"],
            "start": [0.0],
            "end": [10.0],
            "chest_location": ["p4"],
            "crackles": [False],
            "wheezes": [True],
            "rhonchi": [False],
        }
    )

    dummy_dir = tmp_path / "dummy_data"
    dummy_dir.mkdir()
    builder = (
        MultiDatasetPipelineBuilder(cache_path=tmp_path / "cache")
        .add_source(_DummyDataset(dummy_dir, icbhi_train, icbhi_test), transform_icbhi)
        .add_source(_DummyDataset(dummy_dir, hf_train, hf_test), transform_hf)
        .add_source(_DummyDataset(dummy_dir, spr_train, spr_test), transform_spr)
    )

    df_first = builder.build_dataset()
    # Second call reads from Parquet cache to verify NA round-trip.
    df_cached = builder.build_dataset()

    for df in (df_first, df_cached):
        indexed = df.set_index("filename")
        # ICBHI rhonchi remains NA, never 0/False.
        assert pd.isna(indexed.loc["icbhi_1", "rhonchi"])
        assert pd.isna(indexed.loc["icbhi_2", "rhonchi"])
        assert pd.isna(indexed.loc["icbhi_3", "rhonchi"])
        # Kleene 3-valued logic for CAS = wheezes | rhonchi.
        assert pd.isna(indexed.loc["icbhi_1", "cas"])
        assert bool(indexed.loc["icbhi_2", "cas"]) is True
        assert pd.isna(indexed.loc["icbhi_3", "cas"])
        # DAS = crackles.
        assert bool(indexed.loc["icbhi_1", "das"]) is True
        assert bool(indexed.loc["icbhi_2", "das"]) is False
        # HF_Lung rhonchi -> CAS = True even without wheezes.
        assert bool(indexed.loc["hf_1", "rhonchi"]) is True
        assert bool(indexed.loc["hf_1", "cas"]) is True
        assert bool(indexed.loc["hf_3", "cas"]) is False
        # Equipment & chest_location unification.
        assert indexed.loc["hf_1", "recording_equipment"] == "HF-Type-1"
        assert indexed.loc["hf_2", "recording_equipment"] == "Litt3200"
        assert pd.isna(indexed.loc["hf_2", "chest_location"])
        assert indexed.loc["hf_1", "chest_location"] == "Ar"
        assert indexed.loc["hf_3", "chest_location"] == "Pl"
        assert indexed.loc["spr_1", "recording_equipment"] == "Yunting"
        assert indexed.loc["spr_1", "chest_location"] == "Pl"
        assert indexed.loc["spr_2", "chest_location"] == "Other"
        assert indexed.loc["spr_3", "chest_location"] == "Lr"


def test_target_classification_profile_handles_nullable_labels() -> None:
    df = pd.DataFrame(
        {
            "crackles": pd.Series([True, False, True, False], dtype="boolean"),
            "wheezes": pd.Series([False, True, False, False], dtype="boolean"),
            "rhonchi": pd.Series([pd.NA, pd.NA, True, False], dtype="boolean"),
        }
    )
    prof, co = target_classification_profile(
        df,
        ["crackles", "wheezes", "rhonchi"],
        level_name="Nagranie",
        label_names={"crackles": "Trzeszczenia", "wheezes": "Świsty", "rhonchi": "Furczenia"},
    )
    rhonchi_row = prof[prof["Etykieta / Metryka"].str.contains("Furczenia")].iloc[0]
    assert int(rhonchi_row["Pozytywne (k)"]) == 1
    assert int(rhonchi_row["Razem (n)"]) == 2
    assert float(rhonchi_row["Udział (%)"]) == 50.0
    assert float(rhonchi_row["pos_weight (neg/pos)"]) == 1.0

    pair_cr = co[co["Para etykiet"] == "Trzeszczenia \u00d7 Furczenia"].iloc[0]
    assert int(pair_cr["Współwystąpienia (k)"]) == 1
    assert float(pair_cr["Udział (%)"]) == 50.0
