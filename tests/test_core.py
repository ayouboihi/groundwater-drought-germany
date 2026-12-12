import numpy as np
import pytest

from src.hydro import fdr_bh, monthly_means, sen_mk, sgi


def test_sgi_is_standard_normal_per_calendar_month():
    rng = np.random.default_rng(0)
    months = np.arange("1991-01", "2023-01", dtype="datetime64[M]")
    x = rng.gamma(2, 1, (5, len(months))) + np.sin(np.arange(len(months)) / 12 * 2 * np.pi)
    s = sgi(x, months)
    jan = s[:, ::12]
    assert np.allclose(jan.mean(1), 0, atol=1e-9)          # symmetric normal scores
    assert np.all(np.abs(jan).max(1) < 2.6)                  # 32 years -> bounded scores
    # monotone: higher level -> higher SGI within the same calendar month
    order = np.argsort(x[0, ::12])
    assert np.all(np.diff(jan[0, order]) > 0)


def test_monthly_means():
    dates = np.arange("2020-01-06", "2020-03-02", 7, dtype="datetime64[D]")
    vals = np.arange(len(dates), dtype=float)[None, :]
    m, um, cnt = monthly_means(vals, dates)
    assert len(um) == 2 and cnt.sum() == len(dates)
    assert m[0, 0] == pytest.approx(vals[0, :4].mean())


def test_sen_mk_detects_trend():
    t = np.arange(30.0)
    slope, p = sen_mk(-0.02 * t + np.random.default_rng(1).normal(0, 0.05, 30), t)
    assert slope == pytest.approx(-0.02, abs=0.005) and p < 0.01
    assert np.isnan(sen_mk(np.array([1.0, np.nan]), np.array([0.0, 1.0]))[0])


def test_fdr_bh():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, np.nan])
    sig = fdr_bh(p, 0.05)
    assert sig[:2].all() and not sig[2:].any()


def test_lstm_shapes():
    torch = pytest.importorskip("torch")
    from src.models import SEQ_LEN, GWLSTM, nse, windows
    X = torch.randn(4, 200, 6)
    xb = windows(X, np.array([0, 3]), np.array([60, 199]))
    assert xb.shape == (2, SEQ_LEN, 6)
    assert torch.equal(xb[1, -1], X[3, 199])
    out = GWLSTM(6, 5)(xb, torch.randn(2, 5))
    assert out.shape == (2,)
    assert nse(np.array([1.0, 2, 3]), np.array([1.0, 2, 3]), 2.0) == 1.0
