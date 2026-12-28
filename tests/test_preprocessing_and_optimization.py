"""Tests for AudioPreprocessor wiring and lossless GPU/VRAM optimisations."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
import torchaudio
import torchaudio.compliance.kaldi as ta_kaldi

from src.audio import AudioPreprocessor, default_preprocessor, denoising_preprocessor
from src.classification.atst_model.frame_ast import Attention as AtstAttention
from src.classification.atst_model.frame_ast import get_attention_mask
from src.classification.beats import BeatsClassifier, BeatsEncoder, _BeatsCore
from src.classification.beats_model import BEATs, BEATsConfig
from src.classification.data import SAMPLE_RATE, TARGETS, auc_per_class, labels_array
from src.classification.evaluation import (
    PairedBootstrap,
    evaluate,
    has_valid_run,
    load_seeds,
    tune_fusion,
)
from src.classification.frozen import ENCODER_SAMPLE_RATE, HeadConfig, PoolingHead, normalise_rms
from src.classification.mel_cnn import MelCNN, MelCNNConfig
from src.classification.training import weighted_bce
from src.classification.vram import VRAMBatchLoader, VRAMSequenceStore
from src.data_pipeline import _extract_audio_features
from src.denoising.cmgan import CMGAN, CMGANConfig
from src.denoising.inference import has_audio_dir, save_processed_audio
from src.denoising.manner import GlobalAttention as MannerGlobalAttention
from src.denoising.noise import SyntheticClinicalNoise
from src.denoising.training import CMGANRecipe
from src.denoising.training_data import NoisyCleanDataset, Recording, _cache_file, build_cache
from src.runtime import (
    auto_num_workers,
    configure_torch_gpu,
    denoiser_run,
    unwrap_compiled,
    variant_key,
)


def _make_sine_wav(
    path: Path, freq_hz: float, amplitude: float, sr: int = 4000, seconds: float = 2.0
) -> None:
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    y = amplitude * np.sin(2 * np.pi * freq_hz * t)
    sf.write(str(path), y, sr)


def test_audio_preprocessor_metadata_dtype_short_clip_and_filtering() -> None:
    pre = default_preprocessor()
    assert pre.cache_tag == "pre_hp80_b100-400_rms0p025_f50_nolim"
    assert pre.config_dict() == {
        "sr": 4000,
        "f_hp": 80.0,
        "f_low": 100.0,
        "f_high": 400.0,
        "target_rms": 0.025,
        "frame_ms": 50.0,
        "limiter": "none",
        "soft_knee": None,
        "ceiling": None,
        "lookahead_ms": None,
        "max_gain": 1e4,
    }

    den_pre = denoising_preprocessor()
    assert den_pre.cache_tag == "pre_hp80_b100-400_rms0p025_f50_env20"
    assert den_pre.config_dict() == {
        "sr": 4000,
        "f_hp": 80.0,
        "f_low": 100.0,
        "f_high": 400.0,
        "target_rms": 0.025,
        "frame_ms": 50.0,
        "limiter": "envelope",
        "soft_knee": None,
        "ceiling": 0.99,
        "lookahead_ms": 20.0,
        "max_gain": 1e4,
    }

    # Legacy hard-clip and tanh soft-knee configurations keep their historical cache_tags unchanged.
    legacy_clip = AudioPreprocessor(target_rms=0.1, limiter="clip")
    assert legacy_clip.cache_tag == "pre_hp80_b100-400_rms0p1_f50"
    legacy_tanh = AudioPreprocessor(target_rms=0.025, soft_knee=0.5)
    assert legacy_tanh.limiter == "tanh"
    assert legacy_tanh.cache_tag == "pre_hp80_b100-400_rms0p025_f50_sk0p5"

    # Contradictory or invalid limiter arguments fail fast.
    with pytest.raises(ValueError, match="soft_knee"):
        AudioPreprocessor(limiter="none", soft_knee=0.5)
    with pytest.raises(ValueError, match="soft_knee"):
        AudioPreprocessor(limiter="envelope", soft_knee=0.5)
    with pytest.raises(ValueError, match="lookahead_ms"):
        AudioPreprocessor(limiter="envelope", lookahead_ms=0.0)
    with pytest.raises(ValueError, match="limiter"):
        AudioPreprocessor(limiter="unknown")  # type: ignore[arg-type]

    # Ultra-short signal (< sosfiltfilt padlen) must not raise and returns float32.
    short = np.linspace(-0.2, 0.4, 12, dtype=np.float32)
    for norm in (pre, den_pre):
        out_short = norm(short)
        assert out_short.dtype == np.float32
        assert out_short.shape == short.shape
        assert np.isfinite(out_short).all()

    # Empty signal stays empty; pure digital silence stays finite and zero.
    assert pre(np.array([], dtype=np.float32)).size == 0
    assert den_pre(np.array([], dtype=np.float32)).size == 0
    silence = np.zeros(8000, dtype=np.float32)
    for norm in (pre, den_pre):
        out_silence = norm(silence)
        assert np.isfinite(out_silence).all()
        assert float(np.max(np.abs(out_silence))) == 0.0

    # Mix 25 Hz rumble + 220 Hz vesicular signal at two very different gains -> converged RMS & <80 Hz suppressed.
    sr = 4000
    t = np.arange(sr * 3, dtype=np.float32) / sr
    sig_quiet = 0.01 * np.sin(2 * np.pi * 220 * t) + 0.5 * np.sin(2 * np.pi * 25 * t)
    sig_loud = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.02 * np.sin(2 * np.pi * 25 * t)
    out_q = pre(sig_quiet)
    out_l = pre(sig_loud)
    assert out_q.dtype == np.float32
    rms_q = float(np.sqrt(np.mean(out_q**2)))
    rms_l = float(np.sqrt(np.mean(out_l**2)))
    assert abs(rms_q - rms_l) < 0.005
    assert 0.015 < rms_q < 0.04


def test_audio_preprocessor_soft_limiter_linearity_monotonicity_and_bounds() -> None:
    pre = AudioPreprocessor(limiter="tanh", soft_knee=0.5, ceiling=0.99)
    # Strictly linear below soft_knee (0.5), C1-smooth and monotonic above, bounded by ceiling (0.99).
    x = np.array(
        [-50.0, -2.5, -1.2, -0.5, -0.1, 0.0, 0.1, 0.5, 0.7, 1.2, 2.5, 50.0], dtype=np.float32
    )
    y = pre._limit(x)
    assert pre.ceiling is not None
    assert np.all(np.abs(y) <= pre.ceiling + 1e-6)
    # Strictly identity for |x| <= soft_knee.
    linear_mask = np.abs(x) <= 0.5
    assert np.allclose(y[linear_mask], x[linear_mask], atol=1e-7)
    # Odd symmetry and strict peak ordering in the compression region (unlike hard clip).
    assert np.allclose(y, -pre._limit(-x), atol=1e-6)
    assert 0.5 < y[8] < y[9] < y[10] < pre.ceiling
    # Finite float16 representation even for extreme spikes.
    y_f16 = y.astype(np.float16)
    assert np.isfinite(y_f16).all()

    # Impulse-preservation check on a synthetic breath + crackle burst signal.
    sr = 4000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    base = 0.05 * np.sin(2 * np.pi * 200 * t)
    sig_small = base.copy()
    sig_large = base.copy()
    sig_small[4000:4020] += 0.45  # moderate impulse
    sig_large[4000:4020] += 1.20  # strong impulse
    out_small = pre(sig_small)
    out_large = pre(sig_large)
    assert float(np.max(np.abs(out_large))) > float(np.max(np.abs(out_small)))
    assert float(np.max(np.abs(out_large))) <= pre.ceiling + 1e-6


def test_audio_preprocessor_none_and_envelope_limiter_spectral_purity() -> None:
    sr = 4000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    # Pure 200 Hz vesicular-band burst peaking at 3.0 (well above soft_knee=0.5 and ceiling=0.99).
    burst = (0.05 + 3.0 * np.exp(-(((t - 1.0) / 0.08) ** 2))) * np.sin(2 * np.pi * 200 * t)

    pre_none = default_preprocessor()
    pre_env = denoising_preprocessor()
    pre_tanh = AudioPreprocessor(limiter="tanh", soft_knee=0.5, ceiling=0.99)

    y_none = pre_none._limit(burst)
    y_env = pre_env._limit(burst)
    y_tanh = pre_tanh._limit(burst)

    # limiter="none" is strictly identity (0% harmonic distortion) and fits cleanly in float16.
    assert np.array_equal(y_none, burst)
    assert float(np.max(np.abs(y_none))) > 2.5
    assert np.isfinite(y_none.astype(np.float16)).all()

    # limiter="envelope" strictly respects ceiling everywhere, including edge spikes and short clips.
    assert pre_env.ceiling is not None
    assert float(np.max(np.abs(y_env))) <= pre_env.ceiling + 1e-6
    assert np.allclose(y_env, -pre_env._limit(-burst), atol=1e-12)
    assert np.isfinite(y_env.astype(np.float16)).all()

    edge_spikes = np.zeros(12, dtype=np.float64)
    edge_spikes[0] = 50.0
    edge_spikes[-1] = -25.0
    edge_limited = pre_env._limit(edge_spikes)
    assert edge_limited.shape == edge_spikes.shape
    assert float(np.max(np.abs(edge_limited))) <= pre_env.ceiling + 1e-6

    # Signals already within [-ceiling, ceiling] are returned strictly unchanged.
    quiet = 0.5 * np.sin(2 * np.pi * 200 * t)
    assert np.array_equal(pre_env._limit(quiet), quiet)

    # Spectral purity: envelope limiter must suppress spurious >400 Hz harmonics by >=60 dB vs tanh.
    freqs = np.fft.rfftfreq(len(burst), d=1.0 / sr)

    def _hf_ratio_db(sig: np.ndarray) -> float:
        power = np.abs(np.fft.rfft(sig)) ** 2
        return float(10.0 * np.log10((power[freqs >= 400.0].sum() + 1e-20) / (power[freqs >= 80.0].sum() + 1e-20)))

    hf_none_db = _hf_ratio_db(y_none)
    hf_env_db = _hf_ratio_db(y_env)
    hf_tanh_db = _hf_ratio_db(y_tanh)
    assert hf_none_db < -150.0
    assert hf_env_db < hf_tanh_db - 60.0


def test_extract_audio_features_includes_short_window_transient_features() -> None:
    sr = 4000
    t = np.arange(sr * 4, dtype=np.float32) / sr
    # Stationary vesicular tone vs same tone with short 10 ms high-frequency crackle impulses.
    clean = 0.05 * np.sin(2 * np.pi * 200 * t)
    impulsive = clean.copy()
    for pos in range(1000, len(t) - 40, 2000):
        burst_t = np.arange(40, dtype=np.float32) / sr
        env = np.exp(-burst_t / 0.003)
        impulsive[pos : pos + 40] += 0.4 * env * np.sin(2 * np.pi * 900 * burst_t)

    f_clean = _extract_audio_features(clean, sr, 0)
    f_imp = _extract_audio_features(impulsive, sr, 1)
    # 51 original + 20 short-window transient/band features = 71 features (+ "index" = 72 keys).
    assert len(f_clean) == 72
    assert len(f_imp) == 72
    for key, val in f_imp.items():
        if key != "index":
            assert np.isfinite(float(val)), f"Non-finite feature {key}: {val}"

    # Short-window impulsive detectors must respond strongly to 10 ms crackle bursts.
    assert f_imp["local_cf_p99"] > f_clean["local_cf_p99"]
    assert f_imp["teo_p999_med"] > f_clean["teo_p999_med"]
    assert f_imp["hf_burst_p99"] > f_clean["hf_burst_p99"]
    assert f_imp["band_600_1200_p95"] > f_clean["band_600_1200_p95"]

    # Minimum valid length (128 samples) must produce finite features without error.
    f_min = _extract_audio_features(clean[:128], sr, 2)
    assert len(f_min) == 72
    assert all(np.isfinite(float(v)) for k, v in f_min.items() if k != "index")


def test_save_processed_audio_and_build_cache_apply_preprocessor(tmp_path: Path) -> None:
    wav = tmp_path / "sample.wav"
    sr = 4000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Strong 20 Hz rumble + quiet 200 Hz signal.
    y = 0.6 * np.sin(2 * np.pi * 20 * t) + 0.01 * np.sin(2 * np.pi * 200 * t)
    sf.write(str(wav), y, sr)

    pre = default_preprocessor()
    seen_rms: list[float] = []

    def spy_process(audio: np.ndarray) -> np.ndarray:
        seen_rms.append(float(np.sqrt(np.mean(audio.astype(np.float32) ** 2))))
        return audio

    out_paths = save_processed_audio(
        [str(wav)],
        tmp_path / "clf_cache",
        process=spy_process,
        workers=1,
        audio_preprocessor=pre,
    )
    saved = np.load(out_paths[0]).astype(np.float32)
    # Without HP 80 Hz the 20 Hz rumble would have RMS ~0.42; after AudioPreprocessor it is ~0.025.
    assert len(seen_rms) == 1
    assert 0.015 < seen_rms[0] < 0.04
    assert np.allclose(saved, pre(y).astype(np.float16).astype(np.float32), atol=1e-3)

    # Denoising build_cache stores float16 preprocessed audio.
    rec = Recording(path=wav, group="g1", source="icbhi")
    denoise_cache = tmp_path / "denoise_cache"
    build_cache([rec], denoise_cache, n_jobs=1, audio_preprocessor=pre)
    cached = np.load(_cache_file(rec, denoise_cache))
    assert cached.dtype == np.float16
    assert np.allclose(cached.astype(np.float32), pre(y), atol=1e-3)


def test_synthetic_noise_respects_min_freq_hz() -> None:
    noise = SyntheticClinicalNoise(sample_rate=4000, split="train", min_freq_hz=80.0)
    sample = noise.sample(4000 * 4, np.random.default_rng(7))
    freqs = np.fft.rfftfreq(sample.size, d=1.0 / 4000)
    power = np.abs(np.fft.rfft(sample)) ** 2
    sub80_ratio = float(power[freqs < 60.0].sum() / (power.sum() + 1e-12))
    assert sub80_ratio < 0.05


def test_beats_vectorised_filterbank_matches_kaldi_reference() -> None:
    torch.manual_seed(0)
    cfg = BEATsConfig(
        {
            "encoder_layers": 1,
            "encoder_embed_dim": 64,
            "encoder_ffn_embed_dim": 128,
            "encoder_attention_heads": 4,
            "input_patch_size": 16,
            "embed_dim": 64,
        }
    )
    encoder = BeatsEncoder(BEATs(cfg), HeadConfig()).eval()
    audio = torch.randn(3, ENCODER_SAMPLE_RATE * 2)
    lengths = torch.tensor([ENCODER_SAMPLE_RATE, ENCODER_SAMPLE_RATE * 2, ENCODER_SAMPLE_RATE * 2])

    fbank, frames = encoder.filterbank(audio, lengths)
    ref_banks = [
        ta_kaldi.fbank(
            w[None].float() * 2**15,
            num_mel_bins=128,
            sample_frequency=ENCODER_SAMPLE_RATE,
            frame_length=25,
            frame_shift=10,
        )
        for w in audio
    ]
    ref = (torch.stack(ref_banks) - 15.41663) / (2 * 6.55582)
    assert fbank.shape == ref.shape
    assert torch.allclose(fbank, ref, atol=1e-4, rtol=1e-4)
    assert int(frames[0]) < int(frames[1])


def test_beats_core_matches_classifier_and_compiles() -> None:
    torch.manual_seed(0)
    cfg = BEATsConfig(
        {
            "encoder_layers": 1,
            "encoder_embed_dim": 64,
            "encoder_ffn_embed_dim": 128,
            "encoder_attention_heads": 4,
            "input_patch_size": 16,
            "embed_dim": 64,
            "relative_position_embedding": True,
            "num_buckets": 320,
            "max_distance": 800,
            "gru_rel_pos": True,
            "deep_norm": True,
            "layer_norm_first": False,
        }
    )
    model = BeatsClassifier(BEATs(cfg), HeadConfig(hidden=32, dropout=0.0)).eval()
    core = _BeatsCore(model.encoder, model.head)
    audio = torch.randn(2, SAMPLE_RATE * 2)
    lengths = torch.tensor([SAMPLE_RATE, SAMPLE_RATE * 2])

    with torch.no_grad():
        expected = model(audio, lengths)
        audio16 = model.resampler(audio.float())
        fbank, frames = model.encoder.filterbank(
            audio16, lengths * (ENCODER_SAMPLE_RATE // SAMPLE_RATE)
        )
        actual = core(model.encoder.augment_fbank(fbank), frames)

    assert torch.allclose(actual, expected, atol=1e-6)

    if torch.cuda.is_available():
        from src.runtime import maybe_compile

        device = configure_torch_gpu("cuda")
        model = model.to(device).train()
        compiled_core = maybe_compile(
            _BeatsCore(model.encoder, model.head), enabled=True, dynamic=True
        )
        for bsz, sec, lens in [
            (2, 2, [SAMPLE_RATE * 2, SAMPLE_RATE * 2]),
            (2, 2, [SAMPLE_RATE, SAMPLE_RATE * 2]),
        ]:
            a = torch.randn(bsz, SAMPLE_RATE * sec, device=device)
            lens_t = torch.tensor(lens, dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                with torch.autocast(device_type="cuda", enabled=False):
                    a16 = model.resampler(a.float())
                fb, fr = model.encoder.filterbank(
                    a16, lens_t * (ENCODER_SAMPLE_RATE // SAMPLE_RATE)
                )
                out = compiled_core(model.encoder.augment_fbank(fb), fr)
            out.float().sum().backward()
            model.zero_grad(set_to_none=True)
            assert out.shape == (bsz, len(TARGETS))
            assert torch.isfinite(out).all()


def test_atst_sdpa_matches_manual_attention() -> None:
    torch.manual_seed(1)
    attn = AtstAttention(dim=64, num_heads=4, qkv_bias=True).eval()
    x = torch.randn(2, 16, 64)
    lengths = torch.tensor([10, 16])

    sdpa_mask = get_attention_mask(x, lengths)
    out_sdpa, _ = attn(x, sdpa_mask)

    # Reference manual attention
    b, n, c = x.shape
    qkv = attn.qkv(x).reshape(b, n, 3, attn.num_heads, c // attn.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    raw_scores = (q @ k.transpose(-2, -1)) * attn.scale
    manual_mask = torch.arange(n)[None, :] >= lengths[:, None]
    raw_scores = raw_scores.masked_fill(manual_mask[:, None, None, :], -1e9)
    out_manual = attn.proj((raw_scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(b, n, c))

    assert torch.allclose(out_sdpa, out_manual, atol=1e-5, rtol=1e-5)


def test_manner_sdpa_matches_manual_attention() -> None:
    torch.manual_seed(2)
    attn = MannerGlobalAttention(n_head=2, d_model=32, d_k=16, d_v=16).eval()
    x = torch.randn(3, 12, 32)
    out_sdpa = attn(x)

    b, chunks, _ = x.shape
    q = attn.w_qs(x).view(b, chunks, attn.n_head, attn.d_k).transpose(1, 2)
    k = attn.w_ks(x).view(b, chunks, attn.n_head, attn.d_k).transpose(1, 2)
    v = attn.w_vs(x).view(b, chunks, attn.n_head, attn.d_v).transpose(1, 2)
    weights = torch.softmax(torch.matmul(q / attn.temperature, k.transpose(2, 3)), dim=-1)
    out_manual = attn.fc(torch.matmul(weights, v).transpose(1, 2).contiguous().view(b, chunks, -1))

    assert torch.allclose(out_sdpa, out_manual, atol=1e-5, rtol=1e-5)


def test_cached_resampler_matches_functional_resample() -> None:
    torch.manual_seed(3)
    audio = torch.randn(2, SAMPLE_RATE * 2)
    resampler = torchaudio.transforms.Resample(SAMPLE_RATE, ENCODER_SAMPLE_RATE)
    out_mod = resampler(audio)
    out_fn = torchaudio.functional.resample(audio, SAMPLE_RATE, ENCODER_SAMPLE_RATE)
    assert torch.allclose(out_mod, out_fn, atol=1e-6)


def test_cmgan_recipe_trains_without_extra_discriminator_grads() -> None:
    torch.manual_seed(4)
    model = CMGAN(CMGANConfig(model_sample_rate=4000, n_fft=100, hop_length=25, num_channel=16))
    recipe = CMGANRecipe(model, discriminator=True, cut_seconds=0.5)
    opt_g = recipe.optimizer(model.parameters(), lr=1e-3)
    assert recipe.discriminator is not None
    assert recipe.discriminator_optimizer is not None

    clean = torch.randn(2, 2000)
    noisy = clean + 0.1 * torch.randn(2, 2000)
    model.train()
    loss, enhanced = recipe.loss(model, clean, noisy, nullcontext)
    assert torch.isfinite(loss)
    assert enhanced.shape == clean.shape

    # Zero D grads after D step (which already ran inside recipe.loss), then run G backward:
    # D weights must stay gradient-free during G backward while G weights receive grads.
    recipe.discriminator_optimizer.zero_grad(set_to_none=True)
    opt_g.zero_grad(set_to_none=True)
    loss.backward()
    assert all(p.grad is None for p in recipe.discriminator.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_vram_sequence_store_fallback_and_gpu_roundtrip(tmp_path: Path) -> None:
    # CPU device always falls back cleanly to None.
    f0 = tmp_path / "a.npy"
    f1 = tmp_path / "b.npy"
    a0 = np.random.default_rng(0).standard_normal(6000).astype(np.float16)
    a1 = np.random.default_rng(1).standard_normal(3000).astype(np.float16)
    np.save(f0, a0)
    np.save(f1, a1)
    assert VRAMSequenceStore.try_from_files([f0, f1], "cpu") is None

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    store = VRAMSequenceStore.try_from_files([f0, f1], "cuda", reserve_bytes=512 * 1024**2)
    assert store is not None
    assert len(store) == 2
    assert store.device.type == "cuda"

    # With target_rms=0.05, get_row must match normalise_rms on the whole recording.
    row0 = store.get_row(0, target_rms=0.05).cpu().numpy()
    expected0 = normalise_rms(a0.astype(np.float32), 0.05)
    assert np.allclose(row0, expected0, atol=1e-3, rtol=1e-3)

    # Zero-copy subset view and VRAMBatchLoader.
    sub = store.subset([1, 0])
    assert sub.data.data_ptr() == store.data.data_ptr()
    loader = VRAMBatchLoader(
        sub,
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        batch_size=2,
        crop=4000,
        shuffle=False,
        target_rms=0.05,
    )
    batch, lengths, labels = next(iter(loader))
    assert batch.device.type == "cuda"
    assert batch.shape == (2, 4000)
    assert lengths.tolist() == [3000, 4000]
    assert labels.shape == (2, 2)
    # Padded tail of shorter recording must be exact zeros.
    assert float(batch[0, 3000:].abs().max()) == 0.0


def test_runtime_helpers_and_variant_key(tmp_path: Path) -> None:
    pre = default_preprocessor()
    den_pre = denoising_preprocessor()
    assert pre.cache_tag != den_pre.cache_tag
    assert variant_key(None, tmp_path, None) == "raw"
    assert variant_key(None, tmp_path, pre) == f"raw_{pre.cache_tag}"
    assert variant_key(None, tmp_path, den_pre) == f"raw_{den_pre.cache_tag}"

    ckpt_dir = tmp_path / "cmgan"
    ckpt_dir.mkdir()
    ckpt = ckpt_dir / "best.pt"
    ckpt.write_bytes(b"1234")
    key_raw = variant_key("cmgan", tmp_path, None)
    key_pre = variant_key("cmgan", tmp_path, pre)
    assert key_pre == f"{key_raw}_{pre.cache_tag}"

    # Denoiser trained on denoising_preprocessor(): tag is part of the run name and is not doubled.
    run = denoiser_run("wave-u-net", den_pre)
    assert run == f"wave_u_net_{den_pre.cache_tag}"
    assert denoiser_run("wave-u-net") == "wave_u_net"
    (tmp_path / run).mkdir()
    (tmp_path / run / "best.pt").write_bytes(b"12345")
    key = variant_key(run, tmp_path, den_pre)
    # Content digest of best.pt: sha256(b"12345") starts with 5994471abb01.
    assert key == f"{run}_5994471abb01"
    assert key.count(den_pre.cache_tag) == 1
    assert pre.cache_tag not in key

    from src.classification.workflow import RAW, audio_variants

    variants = audio_variants(pre, tmp_path, ("wave-u-net",), denoising_preprocessor=den_pre)
    assert variants[RAW] == (None, f"raw_{pre.cache_tag}")
    assert variants["wave_u_net"] == (run, key)
    variants_off = audio_variants(None, tmp_path, ("cmgan",), denoising_preprocessor=None)
    assert variants_off[RAW] == (None, "raw")
    assert variants_off["cmgan"][0] == "cmgan"

    assert auto_num_workers(4) >= 0
    configure_torch_gpu("cpu")
    model = MelCNN(MelCNNConfig())
    assert unwrap_compiled(model) is model
    assert model.config.f_min == 80.0


def test_masked_bce_and_weighted_bce_ignore_nan_targets() -> None:
    # Column 2 (rhonchi) has 2 NaNs (ICBHI), 1 positive, 3 negatives -> pos_weight = 3.0.
    train_y = np.array(
        [
            [1.0, 0.0, np.nan],
            [0.0, 1.0, np.nan],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    criterion = weighted_bce(train_y, torch.device("cpu"))
    expected_pw = torch.tensor([4.0 / 2.0, 5.0 / 1.0, 3.0 / 1.0], dtype=torch.float32)
    assert torch.allclose(criterion.pos_weight, expected_pw)

    torch.manual_seed(0)
    logits = torch.randn(6, 3, requires_grad=True)
    targets = torch.from_numpy(train_y)
    loss = criterion(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    # NaN entries must receive strictly zero gradient.
    assert float(logits.grad[0, 2].item()) == 0.0
    assert float(logits.grad[1, 2].item()) == 0.0
    # Annotated entries receive non-zero gradient.
    assert float(logits.grad[2, 2].abs().item()) > 0.0


def test_class_specific_pooling_head_supports_three_targets() -> None:
    assert TARGETS == ("crackles", "wheezes", "rhonchi")
    torch.manual_seed(5)
    head_cs = PoolingHead(32, HeadConfig(head="class_specific", hidden=16, dropout=0.0)).eval()
    head_attn = PoolingHead(32, HeadConfig(head="attention", hidden=16, dropout=0.0)).eval()
    head_attn.load_state_dict(head_cs.state_dict())

    x = torch.randn(2, 12, 32)
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[0, 8:] = False
    with torch.no_grad():
        out_cs = head_cs(x, mask)
        out_attn = head_attn(x, mask)

    assert out_cs.shape == (2, 3)
    # Class 0 (crackles) uses top-k, whereas continuous classes 1 & 2 (wheezes, rhonchi) use attention.
    assert not torch.allclose(out_cs[:, 0], out_attn[:, 0])
    assert torch.allclose(out_cs[:, 1:], out_attn[:, 1:], atol=1e-6)


def test_na_aware_evaluation_bootstrap_fusion_and_has_valid_run(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "crackles": pd.Series([True, False, True, False, True, False], dtype="boolean"),
            "wheezes": pd.Series([False, True, True, False, False, True], dtype="boolean"),
            "rhonchi": pd.Series([pd.NA, pd.NA, True, False, True, False], dtype="boolean"),
        }
    )
    y = labels_array(df)
    assert y.dtype == np.float32
    assert np.isnan(y[0, 2])
    assert np.isnan(y[1, 2])
    assert y[2, 2] == 1.0
    assert y[3, 2] == 0.0

    p1 = np.array(
        [
            [0.9, 0.2, 0.8],
            [0.1, 0.8, 0.2],
            [0.8, 0.9, 0.9],
            [0.2, 0.1, 0.1],
            [0.7, 0.3, 0.7],
            [0.3, 0.7, 0.3],
        ],
        dtype=np.float32,
    )
    p2 = np.clip(p1 * 0.8 + 0.1, 0.05, 0.95)

    aucs = auc_per_class(y, p1)
    assert aucs.shape == (3,)
    assert np.all(np.isfinite(aucs))
    assert aucs[2] == pytest.approx(1.0)

    # All-NA subset (simulating ICBHI for rhonchi) returns NaN cleanly without raising.
    icbhi_mask = np.array([True, True, False, False, False, False])
    metrics_icbhi = evaluate(y, p1, y, p1, mask=icbhi_mask)
    assert np.isnan(metrics_icbhi["rhonchi"]["AUC"])
    assert np.isfinite(metrics_icbhi["crackles"]["AUC"])

    boot = PairedBootstrap(
        y, n_resamples=50, seed=0, subsets={"all": np.ones(6, bool), "icbhi": icbhi_mask}
    )
    auc_rh, lo_rh, hi_rh = boot.interval(p1, 2, "all")
    assert np.isfinite(auc_rh)
    assert lo_rh <= hi_rh
    assert all(np.isnan(v) for v in boot.interval(p1, 2, "icbhi"))
    cmp_icbhi = boot.compare(p1, p2, 2, "icbhi")
    assert cmp_icbhi["istotna"] == "b.d."

    weights = tune_fusion([p1, p2], y)
    assert weights.shape == (2, 3)
    assert np.allclose(weights.sum(axis=0), 1.0)

    # has_valid_run & load_seeds must reject stale 2-class predictions and accept 3-class ones.
    old_seed = tmp_path / "seed0"
    old_seed.mkdir()
    np.savez(old_seed / "predictions.npz", val=p1[:, :2], test=p1[:, :2])
    assert not has_valid_run(old_seed, n_classes=3)
    assert load_seeds(tmp_path, n_classes=3) == {}

    new_seed = tmp_path / "seed1"
    new_seed.mkdir()
    np.savez(new_seed / "predictions.npz", val=p1, test=p1)
    assert has_valid_run(new_seed, n_classes=3)
    loaded = load_seeds(tmp_path, n_classes=3)
    assert list(loaded) == [1]


def test_shared_audio_dir_cache_reuse_for_denoising_and_inference(tmp_path: Path) -> None:
    wav = tmp_path / "sample.wav"
    _make_sine_wav(wav, freq_hz=220.0, amplitude=0.2, sr=4000, seconds=4.5)
    pre = default_preprocessor()

    raw_dir = tmp_path / "raw_pre"
    assert not has_audio_dir(raw_dir, [str(wav)])
    save_processed_audio([str(wav)], raw_dir, workers=1, audio_preprocessor=pre)
    assert has_audio_dir(raw_dir, [str(wav)])
    assert not has_audio_dir(raw_dir, [str(wav), str(tmp_path / "missing.wav")])

    # Denoising cache & dataset reuse raw_dir directly without writing duplicate .npy files.
    rec = Recording(path=wav, group="g1", source="icbhi")
    denoise_cache = tmp_path / "denoising_4k"
    build_cache([rec], denoise_cache, n_jobs=1, audio_preprocessor=pre, audio_dir=raw_dir)
    assert not denoise_cache.exists()

    ds = NoisyCleanDataset(
        [rec],
        cache_dir=denoise_cache,
        noise=SyntheticClinicalNoise(4000, split="test", min_freq_hz=80.0),
        snrs_db=(5.0,),
        segment_seconds=4.0,
        model_sample_rate=4000,
        train=False,
        seed=0,
        audio_dir=raw_dir,
    )
    assert len(ds) >= 1
    assert ds.files[0].parent == raw_dir
    clean, noisy = ds[0]
    assert clean.shape == (16_000,)
    assert noisy.shape == (16_000,)

    # save_processed_audio with source_audio_dir reads raw_dir without re-applying audio_preprocessor.
    calls = 0

    def fail_pre(audio: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return audio

    out_dir = tmp_path / "denoised_out"
    paths = save_processed_audio(
        [str(wav)],
        out_dir,
        process=lambda x: x * 0.5,
        workers=1,
        audio_preprocessor=fail_pre,
        source_audio_dir=raw_dir,
    )
    assert calls == 0
    raw_saved = np.load(next(raw_dir.glob("*.npy"))).astype(np.float32)
    out_saved = np.load(paths[0]).astype(np.float32)
    assert np.allclose(out_saved, raw_saved * 0.5, atol=1e-3)
