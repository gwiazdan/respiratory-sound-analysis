"""Unit tests for domain-balanced and group-capped neural training loss weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.classification.data import domain_keys
from src.classification.evaluation import per_domain_table
from src.classification.frozen import HeadConfig, train_head
from src.classification.mel_cnn import MelCNNConfig, train_classifier
from src.classification.training import (
    MaskedBCEWithLogitsLoss,
    TrainConfig,
    compute_sample_weights,
    resolve_sample_weights,
    run_variant_key,
    training_tag,
    weighted_bce,
)
from src.classification.vram import VRAMBatchLoader, VRAMSequenceStore


def test_domain_and_group_weighting_preserves_domain_priors_and_caps_mega_sessions() -> None:
    # Construct a synthetic corpus mirroring the real HF/SPR/ICBHI structure:
    # - hf:steth: 100 clips across 10 small days (10 each), 25% rhonchi positive
    # - hf:trunc: 1 mega-day of 200 clips (180 rhonchi positive) + 2 mega-days of 400 clips (0 positive)
    # - icbhi:Meditron: 40 clips across 8 patients (5 each), structural NaN for rhonchi
    # - spr:: 100 clips across 25 patients (4 each), 2% rhonchi positive (hits max_ratio cap)
    rng = np.random.default_rng(0)
    rows: list[tuple[str, str, float, float, float]] = [
        ("hf:steth", f"hf:day:steth_{d}", float(i < 4), float(i % 3 == 0), float(i < 3))
        for d in range(10)
        for i in range(10)
    ]
    rows.extend(
        ("hf:trunc", "hf:day:2019-07-16", float(i < 40), float(i < 50), float(i < 180))
        for i in range(200)
    )
    rows.extend(
        ("hf:trunc", f"hf:day:neg_{d}", float(i < 150), float(i < 100), 0.0)
        for d in range(2)
        for i in range(400)
    )
    rows.extend(
        ("icbhi:Meditron", f"icbhi:{p}", float(i < 2), float(i == 0), np.nan)
        for p in range(8)
        for i in range(5)
    )
    rows.extend(
        ("spr:", f"spr:{p}", float(rng.random() < 0.25), float(i == 0), float(p < 2 and i == 0))
        for p in range(25)
        for i in range(4)
    )

    domains = np.array([r[0] for r in rows], dtype=object)
    groups = np.array([r[1] for r in rows], dtype=object)
    y = np.array([[r[2], r[3], r[4]] for r in rows], dtype=np.float32)

    w_dom_only = compute_sample_weights(
        y, domains=domains, domain_balance=True, max_ratio=10.0, group_weighting="none"
    )
    w_cap = compute_sample_weights(
        y,
        domains=domains,
        groups=groups,
        domain_balance=True,
        max_ratio=10.0,
        group_weighting="cap",
        group_cap=30.0,
    )
    w_sqrt = compute_sample_weights(
        y,
        domains=domains,
        groups=groups,
        domain_balance=True,
        max_ratio=10.0,
        group_weighting="sqrt",
    )

    for w in (w_dom_only, w_cap, w_sqrt):
        assert w.dtype == np.float32
        assert w.shape == y.shape
        # Structural NaN entries get zero weight.
        assert np.all(w[~np.isfinite(y)] == 0.0)
        # Each annotated class column has mean weight == 1.0.
        for k in range(3):
            valid = np.isfinite(y[:, k])
            assert np.isclose(w[valid, k].mean(), 1.0, atol=1e-5)

        # In hf:steth and hf:trunc, effective P_w(rhonchi=1 | domain) must be strictly 0.5!
        for dom_name in ("hf:steth", "hf:trunc"):
            dm = np.isfinite(y[:, 2]) & (domains == dom_name)
            p_pos = float(w[dm & (y[:, 2] == 1.0), 2].sum() / w[dm, 2].sum())
            assert np.isclose(p_pos, 0.5, atol=1e-5), f"{dom_name}: got P_w={p_pos}"

        # In crackles & wheezes, every domain with both classes achieves P_w == 0.5.
        for k in (0, 1):
            for dom_name in np.unique(domains):
                dm = domains == dom_name
                p_pos = float(w[dm & (y[:, k] == 1.0), k].sum() / w[dm, k].sum())
                assert np.isclose(p_pos, 0.5, atol=1e-5)

    # Without group cap, mega-day 2019-07-16 dominates positive rhonchi mass; cap=30 cuts it sharply.
    mega = groups == "hf:day:2019-07-16"
    pos_rh = np.isfinite(y[:, 2]) & (y[:, 2] == 1.0)
    share_dom_only = float(w_dom_only[mega & pos_rh, 2].sum() / w_dom_only[pos_rh, 2].sum())
    share_cap = float(w_cap[mega & pos_rh, 2].sum() / w_cap[pos_rh, 2].sum())
    share_sqrt = float(w_sqrt[mega & pos_rh, 2].sum() / w_sqrt[pos_rh, 2].sum())
    assert share_cap < share_dom_only * 0.5
    assert share_sqrt < share_dom_only * 0.75
    # Under cap=30, max_w is substantially lower than under sqrt (better fine-tuning stability).
    assert float(w_cap[:, 2].max()) < float(w_sqrt[:, 2].max())


def test_class_weights_scale_loss_and_gradients_proportionally() -> None:
    y = np.array(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, np.nan],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    domains = np.array(["hf:steth", "hf:steth", "icbhi:Meditron", "hf:steth"], dtype=object)
    groups = np.array(["g1", "g2", "g3", "g4"], dtype=object)

    w_full = compute_sample_weights(
        y,
        domains=domains,
        groups=groups,
        domain_balance=True,
        group_weighting="cap",
        group_cap=30.0,
        class_weights=(1.0, 1.0, 1.0),
    )
    w_half = compute_sample_weights(
        y,
        domains=domains,
        groups=groups,
        domain_balance=True,
        group_weighting="cap",
        group_cap=30.0,
        class_weights=(1.0, 1.0, 0.5),
    )
    assert np.allclose(w_half[:, :2], w_full[:, :2])
    assert np.allclose(w_half[:, 2], 0.5 * w_full[:, 2])

    criterion: MaskedBCEWithLogitsLoss = weighted_bce(y, torch.device("cpu"))
    logits1 = torch.zeros((4, 3), requires_grad=True)
    logits2 = torch.zeros((4, 3), requires_grad=True)
    targets = torch.from_numpy(y)

    criterion(logits1, targets, torch.from_numpy(w_full)).backward()
    criterion(logits2, targets, torch.from_numpy(w_half)).backward()
    assert logits1.grad is not None
    assert logits2.grad is not None
    # Crackles & wheezes gradients are unchanged; rhonchi gradient is halved exactly.
    assert torch.allclose(logits2.grad[:, :2], logits1.grad[:, :2])
    assert torch.allclose(logits2.grad[:, 2], 0.5 * logits1.grad[:, 2])


def test_resolve_sample_weights_validation_and_training_tags() -> None:
    y = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]], dtype=np.float32)

    default_cfg = TrainConfig()
    assert resolve_sample_weights(y, default_cfg) is None
    assert training_tag(default_cfg) == ""
    assert run_variant_key("raw_nolim", default_cfg) == "raw_nolim"

    weighted_cfg = TrainConfig(
        domain_balance=True,
        domain_max_ratio=10.0,
        group_weighting="cap",
        group_cap=30.0,
    )
    assert training_tag(weighted_cfg) == "dombal_cap30"
    assert run_variant_key("raw_nolim", weighted_cfg) == "raw_nolim_dombal_cap30"

    cw_cfg = TrainConfig(
        domain_balance=True,
        domain_max_ratio=5.0,
        group_weighting="sqrt",
        class_weights=(1.0, 1.0, 0.5),
    )
    assert training_tag(cw_cfg) == "dombal_r5_sqrt_cw1-1-0p5"

    with pytest.raises(ValueError, match="domains"):
        resolve_sample_weights(y, weighted_cfg, domains=None, groups=["g1", "g2"])
    with pytest.raises(ValueError, match="groups"):
        resolve_sample_weights(y, weighted_cfg, domains=["hf:steth", "hf:steth"], groups=None)


def test_weighted_training_smoke_cpu_and_vram_loaders(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_train, n_val = 8, 4
    y_train = np.array(
        [
            [1, 0, 1],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [1, 0, np.nan],
            [0, 1, np.nan],
            [1, 0, 0],
            [0, 0, 0],
        ],
        dtype=np.float32,
    )
    y_val = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, np.nan]], dtype=np.float32)
    train_domains = np.array(
        ["hf:steth", "hf:steth", "hf:trunc", "hf:trunc", "icbhi:M", "icbhi:M", "spr:", "spr:"],
        dtype=object,
    )
    train_groups = np.array(["g1", "g1", "g2", "g2", "g3", "g4", "g5", "g6"], dtype=object)

    # 1. Frozen head (CropDataset + DataLoader on CPU)
    feat_train: list[Path] = []
    feat_val: list[Path] = []
    for i in range(n_train):
        p = tmp_path / f"f_tr_{i}.npy"
        np.save(p, rng.standard_normal((12, 16)).astype(np.float16))
        feat_train.append(p)
    for i in range(n_val):
        p = tmp_path / f"f_va_{i}.npy"
        np.save(p, rng.standard_normal((12, 16)).astype(np.float16))
        feat_val.append(p)

    cfg = TrainConfig(
        epochs=1,
        batch_size=4,
        num_workers=0,
        device="cpu",
        preload_vram=False,
        compile=False,
        domain_balance=True,
        group_weighting="cap",
        group_cap=2.0,
        class_weights=(1.0, 1.0, 0.5),
    )
    res_head = train_head(
        feat_train,
        y_train,
        feat_val,
        y_val,
        config=HeadConfig(hidden=16, dropout=0.0),
        train_config=cfg,
        progress=False,
        frame_seconds=0.16,
        train_domains=train_domains,
        train_groups=train_groups,
    )
    assert len(res_head.history) == 1
    assert np.isfinite(res_head.history["train_loss"].iloc[0])

    # 2. VRAMBatchLoader yields 4-tuples matching the weights tensor
    data_buf = torch.randn(n_train * 12, 16, dtype=torch.float16)
    starts = np.arange(0, n_train * 12, 12, dtype=np.int64)
    lengths = np.full(n_train, 12, dtype=np.int64)
    store = VRAMSequenceStore(data_buf, starts, lengths)
    w = resolve_sample_weights(y_train, cfg, train_domains, train_groups)
    assert w is not None
    batches = list(VRAMBatchLoader(store, y_train, batch_size=4, shuffle=False, weights=w))
    assert len(batches) == 2
    assert len(batches[0]) == 4
    assert torch.allclose(batches[0][3], torch.from_numpy(w[:4]))

    # 3. MelCNN (RecordingAudioDataset + DataLoader on CPU)
    wav_train: list[Path] = []
    wav_val: list[Path] = []
    for i in range(n_train):
        p = tmp_path / f"a_tr_{i}.npy"
        np.save(p, (0.05 * rng.standard_normal(4000)).astype(np.float32))
        wav_train.append(p)
    for i in range(n_val):
        p = tmp_path / f"a_va_{i}.npy"
        np.save(p, (0.05 * rng.standard_normal(4000)).astype(np.float32))
        wav_val.append(p)

    res_cnn = train_classifier(
        wav_train,
        y_train,
        wav_val,
        y_val,
        model_config=MelCNNConfig(channels=(8, 16), n_mels=16),
        train_config=cfg,
        progress=False,
        train_domains=train_domains,
        train_groups=train_groups,
    )
    assert len(res_cnn.history) == 1
    assert np.isfinite(res_cnn.history["train_loss"].iloc[0])


def test_domain_keys_and_per_domain_table() -> None:
    df = pd.DataFrame(
        {
            "source": ["hf", "hf", "spr", "icbhi"],
            "equipment": ["steth", "trunc", "", "Meditron"],
        }
    )
    keys = domain_keys(df)
    assert list(keys) == ["hf:steth", "hf:trunc", "spr:", "icbhi:Meditron"]

    y_val = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=np.float32)
    y_test = np.array(
        [[1, 0, 1], [0, 1, 0], [1, 0, 1], [0, 1, 0]],
        dtype=np.float32,
    )
    preds = np.array(
        [[0.9, 0.1, 0.8], [0.2, 0.8, 0.1], [0.85, 0.2, 0.9], [0.1, 0.9, 0.2]],
        dtype=np.float32,
    )
    test_dom = np.array(["hf:steth", "hf:steth", "hf:trunc", "hf:trunc"], dtype=object)
    models = {"m1": {"raw": [0]}}
    ens = {("m1", "raw"): {"val": preds, "test": preds}}
    table = per_domain_table(models, ens, y_val, y_test, test_dom, "raw")
    assert ("crackles", "hf:steth") in table.index
    assert ("rhonchi", "hf:trunc") in table.index
    assert float(table.loc[("rhonchi", "hf:trunc"), ("AUC", "m1")]) == pytest.approx(100.0)
