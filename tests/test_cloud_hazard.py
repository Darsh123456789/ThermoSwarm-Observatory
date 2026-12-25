"""Hazard of a breakup cloud: against a direct SGP4 close-approach count, a hand formula, and mass/number balances.
Offline; synthetic orbits only; fixed seeds. TEME, km and km/s."""
import numpy as np
import pytest
from sgp4.api import WGS72, Satrec

from observatory import breakup as B
from observatory import cloud_hazard as H

EPOCH = "2026-03-01T06:07:08Z"


def satellite(alt_km, inc_deg, node=0.0, ecc=0.0, argp=0.0, m=0.0, num=1):
    """Synthetic SGP4 object: altitude (km) of its semi-major axis, angles node, argp, m in radians, no drag."""
    s, a = Satrec(), B.RE_WGS72 + alt_km
    s.sgp4init(WGS72, "i", num, B._epoch_days(EPOCH), 0.0, 0.0, 0.0, ecc, argp, np.radians(inc_deg), m,
               60 * np.sqrt(B.MU_WGS72 / a ** 3), node)
    return s


def catalogue(n, seed):
    rng = np.random.default_rng(seed)
    return [satellite(rng.uniform(600, 1000), rng.choice([53, 74, 82, 98.6]), rng.uniform(0, 6.28),
                      rng.uniform(0, 0.02), rng.uniform(0, 6.28), rng.uniform(0, 6.28), k + 1) for k in range(n)]


@pytest.fixture(scope="module")
def cloud():
    """Explosion of 1000 kg at 800 km, 74 deg, fragments of 4 cm and more: (fragments, Satrecs)."""
    f = B.sbm_fragments("explosion", 1000.0, lc_min_m=0.04, rng=1)
    a, i = B.RE_WGS72 + 800, np.radians(74.0)
    r0, v0 = np.array([a, 0, 0]), np.sqrt(B.MU_WGS72 / a) * np.array([0, np.cos(i), np.sin(i)])
    return f, B.cloud_satrecs(EPOCH, *B.cloud_states(r0, v0, f, rng=2), f.am_m2kg)


@pytest.mark.filterwarnings("ignore:the smallest fragment")
def test_matches_a_direct_close_approach_count(cloud):
    """A sphere of 20 km in place of the hard body: expected number against counted SGP4 approaches."""
    f, sats = cloud
    objects, d, days = catalogue(60, 7), 20.0, 3
    counted = H.count_close_approaches(sats, objects, EPOCH, days, d, dt_s=30.0)
    haz = H.cloud_hazard(sats, f.mass_kg, objects, np.full(60, d * 1e3), EPOCH, days, h_km=22.0)
    model = haz.n_gt1cm.to_numpy().reshape(days, 60).T
    assert counted.sum() > 300
    assert abs(model.sum() - counted.sum()) < 4 * np.sqrt(counted.sum())
    assert np.corrcoef(model.sum(axis=1), counted.sum(axis=1))[0, 1] > 0.9
    chi2 = ((counted - model) ** 2 / np.maximum(model, 1)).mean()       # 1 for pure Poisson scatter
    assert chi2 < 1.5


def test_random_phase_rate_is_the_opik_wetherill_formula():
    """Two circular orbits at one altitude, planes 90 deg apart, meet at two points: per day
    2 (T_day / T) sigma w K_h(dr) / (T u^2 sin I) with w = sqrt(2) u."""
    f = B.sbm_fragments("explosion", 1000.0, rng=1).iloc[[0]]
    frag, obj, h = satellite(800, 90.0, node=np.pi / 2), satellite(800, 90.0), 200.0
    frag = B.cloud_satrecs(EPOCH, *[np.array([x]) for x in frag.sgp4(frag.jdsatepoch, frag.jdsatepochF)[1:]], f.am_m2kg)
    with pytest.warns(RuntimeWarning, match="smallest fragment"):
        n = H.cloud_hazard(frag, f.mass_kg, [obj], [50.0], EPOCH, 1, h_km=h, phases="random").n_gt10cm[0]
    a = B.RE_WGS72 + 800
    u, period = np.sqrt(B.MU_WGS72 / a), 2 * np.pi * np.sqrt(a ** 3 / B.MU_WGS72)
    sigma = np.pi * (0.050 + np.sqrt(f.area_m2.iloc[0] / np.pi) / 1e3) ** 2
    assert n == pytest.approx(2 * 86400 / period ** 2 * sigma * np.sqrt(2) * 0.75 / h / u, rel=0.02)


def test_sizes_come_back_from_the_satrecs(cloud):
    f, sats = cloud
    lc, area = H.fragment_sizes(sats, f.mass_kg)
    assert np.allclose(lc, f.lc_m, rtol=1e-9) and np.allclose(area, f.area_m2, rtol=1e-9)


def test_weighted_sample_keeps_counts_and_hazard():
    f = B.sbm_fragments("explosion", 1000.0, lc_min_m=0.01, rng=1)
    g, w = H.sample_cloud(f, 3000, rng=2)
    assert len(g) == 3000 and w.sum() == pytest.approx(len(f))
    assert (w[g.lc_m >= 0.1] == 1).all() and (g.lc_m >= 0.1).sum() == (f.lc_m >= 0.1).sum()
    a = B.RE_WGS72 + 800
    r0, v0 = np.array([a, 0, 0]), np.sqrt(B.MU_WGS72 / a) * np.array([0, 0.3, np.sqrt(1 - 0.09)])
    objects, total = catalogue(40, 3), []
    r, v = B.cloud_states(r0, v0, f, rng=5)
    sats = np.array(B.cloud_satrecs(EPOCH, r, v, f.am_m2kg), object)
    pick = g.index.to_numpy()
    for s, m, ww in ((sats, f.mass_kg, None), (sats[pick], g.mass_kg, w)):
        h = H.cloud_hazard(list(s), m, objects, np.full(40, 2.0), EPOCH, 2, weights=ww)
        assert (h.n_gt1cm >= h.n_gt10cm).all() and (h.n_gt10cm >= 0).all()
        total.append(h[["n_gt1cm", "n_gt10cm"]].sum().to_numpy())
    assert total[1][0] == pytest.approx(total[0][0], rel=0.10)          # sampled small fragments
    assert total[1][1] == pytest.approx(total[0][1], rel=1e-6)          # every large one was kept


@pytest.mark.filterwarnings("ignore:the smallest fragment")
def test_unusable_entries(cloud):
    f, sats = cloud
    broken = satellite(800, 53.0, ecc=0.0)
    objects = [satellite(800, 53.0), satellite(35786, 5.0)]
    ref = H.cloud_hazard(sats, f.mass_kg, objects, [1.0, 1.0], EPOCH, 1)
    assert ref.n_gt1cm[0] > 0 and ref.n_gt1cm[1] == 0                   # GEO is out of reach of the cloud
    holes = [None if k % 2 else s for k, s in enumerate(sats)]
    half = H.cloud_hazard(holes, f.mass_kg, objects, [1.0, 1.0], EPOCH, 1)
    assert 0 < half.n_gt1cm[0] < ref.n_gt1cm[0]
    with pytest.raises(ValueError):
        H.cloud_hazard(sats, f.mass_kg, [broken], [1.0, 1.0], EPOCH, 1)
    with pytest.raises(ValueError):
        H.cloud_hazard(sats, f.mass_kg[:-1], [broken], [1.0], EPOCH, 1)


@pytest.mark.filterwarnings("ignore:the smallest fragment")
def test_density_table_adds_up(cloud):
    f, sats = cloud
    t = H.density_table(sats, f.mass_kg, EPOCH, days=2, alt_edges_km=np.arange(100, 3001, 50.0))
    re = B.RE_WGS72
    vol = 2 * np.pi / 3 * ((re + t.alt_hi_km) ** 3 - (re + t.alt_lo_km) ** 3) * (
        np.sin(np.radians(t.lat_hi_deg)) - np.sin(np.radians(t.lat_lo_deg)))
    inside = (t.density_gt1cm_km3 * vol).sum()
    dead = H.cloud_hazard(sats, f.mass_kg, [satellite(35786, 5.0)], [1.0], EPOCH, 2).attrs["n_dead"]
    assert inside + t.attrs["outside_gt1cm"] == pytest.approx(len(f) - np.mean(dead), abs=2)
    peak = t.loc[t.groupby("alt_lo_km").density_gt1cm_km3.transform("sum").idxmax()]
    assert abs(peak.alt_lo_km - 800) <= 50                              # densest at the breakup altitude
    assert t[t.lat_lo_deg >= 80].density_gt1cm_km3.max() == 0           # 74 deg orbits do not reach 80 deg
    day = H.density_table(sats, f.mass_kg, EPOCH, days=2, alt_edges_km=np.arange(100, 3001, 50.0), per_day=True)
    mean = day.groupby(["alt_lo_km", "lat_lo_deg"]).density_gt1cm_km3.mean().to_numpy()
    assert np.allclose(mean, t.density_gt1cm_km3)
