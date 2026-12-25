"""NASA Standard Breakup Model: size, A/m and delta-v laws, mass budget, SGP4 fits, Gabbard diagram.
Offline; fixed seeds. States are TEME, km and km/s."""
import numpy as np
import pandas as pd
import pytest

from observatory import breakup as B

EPOCH = "2026-03-01T06:07:08.123Z"
SEED = 20260301


def circular(alt_km, inc_deg):
    """TEME state (km, km/s) of a circular two-body orbit, alt_km above 6378.135 km."""
    a, i = B.RE_WGS72 + alt_km, np.radians(inc_deg)
    u = np.radians(40.0)
    p, q = np.array([1.0, 0, 0]), np.array([0, np.cos(i), np.sin(i)])
    return a * (np.cos(u) * p + np.sin(u) * q), np.sqrt(B.MU_WGS72 / a) * (np.cos(u) * q - np.sin(u) * p)


def state_at(sat, t_utc):
    """SGP4 state (km, km/s, TEME) at t_utc, through the ordinary Julian-date interface."""
    t = pd.Timestamp(t_utc).tz_localize(None)
    e, r, v = sat.sgp4(t.normalize().to_julian_date(), (t - t.normalize()) / pd.Timedelta(days=1))
    assert e == 0
    return np.array(r), np.array(v)


@pytest.fixture(scope="module")
def explosion():
    """1000 kg spacecraft exploding at 800 km, 98.6 deg: (fragments, r, v, satrecs, parent state)."""
    f = B.sbm_fragments("explosion", 1000.0, rng=SEED)
    r0, v0 = circular(800.0, 98.6)
    r, v = B.cloud_states(r0, v0, f, rng=SEED + 1)
    return f, r, v, B.cloud_satrecs(EPOCH, r, v, f["am_m2kg"]), (r0, v0)


# ---------------------------------------------------------------- sizes
@pytest.mark.parametrize("rocket", [False, True])
def test_explosion_count_follows_the_law(rocket):
    f = B.sbm_fragments("explosion", 1000.0, parent_is_rocket_body=rocket, lc_min_m=0.02, rng=SEED)
    for lc in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        law = 6 * lc ** -1.6
        assert abs((f.lc_m >= lc).sum() - law) < 3 * np.sqrt(law)


def test_collision_count_follows_the_law():
    # 1000 kg + 10 kg at 10 km/s: catastrophic, M = 1010 kg. Near 1 m the mass budget wins over the law.
    f = B.sbm_fragments("collision", 1000.0, projectile_mass_kg=10.0, impact_speed_kms=10.0, lc_min_m=0.02, rng=SEED)
    for lc in (0.02, 0.05, 0.1, 0.2):
        law = 0.1 * 1010 ** 0.75 * lc ** -1.71
        assert abs((f.lc_m >= lc).sum() - law) < 3 * np.sqrt(law)


def test_count_is_unbiased_over_many_breakups():
    n = [len(B.sbm_fragments("explosion", 1000.0, rng=s)) for s in range(200)]
    law = 6 * 0.1 ** -1.6
    assert abs(np.mean(n) - law) < 4 * np.sqrt(law / 200)
    assert np.var(n) == pytest.approx(law, rel=0.35)                    # Poisson: variance = mean


# ---------------------------------------------------------------- area-to-mass
def test_am_parameters_at_hand_computed_points():
    # Lc = 0.2 m, lam = -0.69897: Eq. 6 and Eq. 5 evaluated by hand
    lam = np.log10(np.array([0.2]))
    craft, rocket = [0.50041, -0.72753, 0.22021, -1.20137, 0.5], [0.74966, -0.45, 0.55, -0.9, 0.23075]
    assert np.concatenate(B._am_large(lam, False)) == pytest.approx(craft, abs=1e-4)
    assert np.concatenate(B._am_large(lam, True)) == pytest.approx(rocket, abs=1e-4)
    # Lc = 3 cm, lam = -1.52288: Eq. 7
    assert np.concatenate(B._am_small(np.log10(np.array([0.03])))) == pytest.approx([-0.61797, 0.46355], abs=1e-4)


@pytest.mark.parametrize("lc,rocket", [(0.03, False), (0.095, False), (0.2, False), (0.2, True), (0.8, False)])
def test_am_samples_have_the_mixture_moments(lc, rocket):
    n = 200_000
    chi = np.log10(B._sample_am(np.full(n, lc), rocket, np.random.default_rng(SEED)))
    a, m1, s1, m2, s2 = (x[0] for x in B._am_large(np.log10(np.array([lc])), rocket))
    ms, ss = (x[0] for x in B._am_small(np.log10(np.array([lc]))))
    w = np.clip((lc - 0.08) / 0.03, 0, 1)
    p, m, s = np.array([w * a, w * (1 - a), 1 - w]), np.array([m1, m2, ms]), np.array([s1, s2, ss])
    mean = p @ m
    var = p @ (s ** 2 + m ** 2) - mean ** 2
    assert chi.mean() == pytest.approx(mean, abs=5 * np.sqrt(var / n))
    assert chi.var() == pytest.approx(var, rel=0.03)


# ---------------------------------------------------------------- delta-v
@pytest.mark.parametrize("kw,slope,offset", [
    (dict(kind="explosion"), 0.2, 1.85),
    (dict(kind="collision", projectile_mass_kg=10.0, impact_speed_kms=10.0), 0.9, 2.9)])
def test_median_delta_v(kw, slope, offset):
    f = B.sbm_fragments(parent_mass_kg=1000.0, lc_min_m=0.01, rng=SEED, **kw)
    mu = slope * np.log10(f.am_m2kg) + offset                           # log10(m/s)
    y = np.log10(f.dv_kms * 1e3)
    assert np.median(10 ** (y - mu)) == pytest.approx(1.0, rel=0.10)
    assert f.dv_kms.median() * 1e3 == pytest.approx(10 ** mu.mean(), rel=0.10)
    assert (y - mu).std() == pytest.approx(0.4, rel=0.05)


# ---------------------------------------------------------------- mass
def test_mass_never_exceeds_the_parent():
    for s in range(100):
        for m in (3.0, 200.0, 1000.0, 9000.0):
            f = B.sbm_fragments("explosion", m, rng=s)
            a = f.attrs
            assert f.mass_kg.sum() <= m
            assert f.mass_kg.sum() + a["mass_below_lc_min_kg"] + a["mass_unassigned_kg"] == pytest.approx(m)
        f = B.sbm_fragments("collision", 1000.0, projectile_mass_kg=10.0, impact_speed_kms=10.0, rng=s)
        assert f.attrs["catastrophic"] and f.mass_kg.sum() <= 1010.0
    assert np.allclose(f.area_m2, f.am_m2kg * f.mass_kg)
    assert (f > 0).all().all()


def test_catastrophic_threshold_and_cratered_target():
    # 0.5 m_p v^2 / m_t = 40 J/g at m_p = 0.8 kg for a 1000 kg target hit at 10 km/s
    above = B.sbm_fragments("collision", 1000.0, projectile_mass_kg=0.801, impact_speed_kms=10.0, rng=SEED)
    below = B.sbm_fragments("collision", 1000.0, projectile_mass_kg=0.799, impact_speed_kms=10.0, rng=SEED)
    assert above.attrs["catastrophic"] and above.attrs["ejecta_mass_kg"] == pytest.approx(1000.801)
    a = below.attrs
    assert not a["catastrophic"] and a["ejecta_mass_kg"] == pytest.approx(79.9)       # m_p v^2, v in km/s
    target = below.loc[a["remnant_index"]]
    assert below.mass_kg.sum() - target.mass_kg <= 79.9
    assert below.mass_kg.sum() + a["mass_below_lc_min_kg"] == pytest.approx(1000.799)
    assert target.dv_kms == pytest.approx(0.799 * 10 / 1000.799)


def test_bad_input_is_refused():
    for args, kw in [(("implosion", 1.0), {}), (("collision", 1.0), {}), (("explosion", -1.0), {}),
                     (("explosion", 1.0), dict(lc_min_m=1e-4)), (("explosion", 1.0), dict(impact_speed_kms=7.0))]:
        with pytest.raises(ValueError):
            B.sbm_fragments(*args, **kw)


# ---------------------------------------------------------------- states and element sets
def test_cloud_directions_are_isotropic():
    f = pd.DataFrame(dict(dv_kms=np.full(50_000, 0.1)))
    r0, v0 = circular(800.0, 98.6)
    r, v = B.cloud_states(r0, v0, f, rng=SEED)
    u = (v - v0) / 0.1
    assert (r == r0).all() and np.allclose(np.linalg.norm(u, axis=1), 1)
    assert np.abs(u.mean(0)).max() < 4 / np.sqrt(3 * 50_000)
    assert np.allclose(u.T @ u / 50_000, np.eye(3) / 3, atol=0.01)


def test_satrecs_reproduce_their_states(explosion):
    f, r, v, sats, _ = explosion
    assert len(sats) == len(f) and all(s is not None for s in sats)
    for s, rr, vv, am in zip(sats, r, v, f.am_m2kg):
        rs, vs = state_at(s, EPOCH)
        assert np.linalg.norm(rs - rr) < 0.010                          # 10 m
        assert np.linalg.norm(vs - vv) < 1e-5                           # 1 cm/s
        assert s.bstar == pytest.approx(2.2 * am / 12.741621, rel=1e-6)


@pytest.mark.parametrize("alt,inc", [(800.0, 0.0), (800.0, 144.0), (20000.0, 55.0), (35786.0, 8.0)])
def test_satrecs_in_other_orbits(alt, inc):
    # equatorial, retrograde and deep-space parents
    f = B.sbm_fragments("explosion", 1000.0, rng=SEED)
    r, v = B.cloud_states(*circular(alt, inc), f, rng=SEED)
    sats = B.cloud_satrecs(EPOCH, r, v, f.am_m2kg)
    err = [np.linalg.norm(state_at(s, EPOCH)[0] - rr) for s, rr in zip(sats, r) if s is not None]
    assert len(err) >= len(f) - 3 and max(err) < 0.010


def test_unbound_fragment_gives_none_and_a_warning():
    r0, v0 = circular(800.0, 98.6)
    with pytest.warns(RuntimeWarning, match="1 hyperbolic"):
        sats = B.cloud_satrecs(EPOCH, [r0, r0], [v0, 1.5 * v0], 0.01)
    assert sats[0] is not None and sats[1] is None
    g = B.gabbard(sats, EPOCH)
    assert g.iloc[0].notna().all() and g.iloc[1].isna().all()


# ---------------------------------------------------------------- B*
def test_bstar_worked_example():
    # Vallado: B = 12.741621 B*. A 1000 kg, 20 m^2, cd = 2.2 object has B = 0.044 m^2/kg.
    assert 2 / B.RHO0_KG_M2_ER == pytest.approx(12.741621, abs=1e-6)
    assert B.bstar_from_b(2.2 * 20 / 1000) == pytest.approx(0.0034532497, rel=1e-6)


def test_bstar_gives_the_right_decay_rate():
    # Independent of the constant above: SGP4's density is rho(r) = 2.461e-8 kg/m^3 [(120-78)/(h-78)]^4,
    # and a circular orbit decays at da/dt = -rho B sqrt(mu a).
    r, v = circular(500.0, 63.4)
    bal = 0.02                                                          # m^2/kg
    sat = B.cloud_satrecs(EPOCH, [r], [v], bal / 2.2)[0]
    t1 = pd.Timestamp(EPOCH) + pd.Timedelta(days=1)
    a = []
    for t in (EPOCH, t1):
        state_at(sat, t)
        a.append(sat.am * B.RE_WGS72 * 1e3)
    h = a[0] / 1e3 - B.RE_WGS72
    rho = 2.461e-8 * (42.0 / (h - 78.0)) ** 4
    assert (a[1] - a[0]) / 86400 == pytest.approx(-rho * bal * np.sqrt(B.MU_WGS72 * 1e9 * a[0]), rel=0.05)


# ---------------------------------------------------------------- Gabbard
def test_gabbard_x_is_centred_on_the_parent(explosion):
    f, r, v, sats, (r0, v0) = explosion
    g = B.gabbard(sats, EPOCH)
    p = B.gabbard(B.cloud_satrecs(EPOCH, [r0], [v0], 0.01), EPOCH).iloc[0]
    assert p.period_min == pytest.approx(100.9, abs=0.3)
    assert (g.apogee_km >= g.perigee_km).all()
    # both arms are populated, and the breakup altitude stays inside every orbit (15 km: periodic terms)
    right, left = g[g.period_min > p.period_min], g[g.period_min < p.period_min]
    assert min(len(left), len(right)) > 0.35 * len(g)
    assert (g.apogee_km > 800 - 15).all() and (g.perigee_km < 800 + 15).all()
    # mean height against period passes through the parent (Kepler, linear over +-3 min)
    x = g.period_min - p.period_min
    near = x.abs() < 3
    c = np.polyfit(x[near], (g.apogee_km + g.perigee_km)[near] / 2, 1)
    assert c[1] == pytest.approx((p.apogee_km + p.perigee_km) / 2, abs=1.0)
    # right arm: apogee climbs at 2 da/dP, perigee stays; left arm: the reverse
    slope = 2 * 2 * (B.RE_WGS72 + 800) / (3 * p.period_min)             # km per minute, Kepler's third law
    for arm, climbs, stays in ((right, "apogee_km", "perigee_km"), (left, "perigee_km", "apogee_km")):
        d = (arm.period_min - p.period_min).to_numpy()
        far = np.abs(d) > 1
        assert np.median((arm[climbs].to_numpy()[far] - 800) / d[far]) == pytest.approx(slope, rel=0.15)
        assert abs(np.median((arm[stays].to_numpy()[far] - 800) / d[far])) < 0.15 * slope
    # the tightest point of the X (smallest apogee - perigee) lies at the parent's period
    width = g.apogee_km - g.perigee_km
    assert abs(g.period_min[width.nsmallest(10).index].median() - p.period_min) < 0.5


# ---------------------------------------------------------------- published coefficients and scale factors
def test_am_coefficients_equal_the_published_table():
    """Eqs. 5-7 as printed in the final report of ESA/ESOC contract 15857/01/D/HK(SC) (Rossi et al. 2004), with
    rounded slopes, written out independently of _am_large and _am_small. lam = log10(Lc in m). The report
    rounds one slope, the rocket-body sigma2, to 0.16; 0.1636 is what makes that line end at its own value 0.1."""
    def pick(x, lo, hi, below, mid, above):
        return np.where(x <= lo, below, np.where(x >= hi, above, mid))

    x = np.linspace(-3.9, 0.9, 481)
    rocket = [pick(x, -1.4, 0.0, 1.0, 1 - 0.3571 * (x + 1.4), 0.5), pick(x, -0.5, 0.0, -0.45, -0.45 - 0.9 * (x + 0.5), -0.9),
              0.55 + 0 * x, -0.9 + 0 * x, pick(x, -1.0, 0.1, 0.28, 0.28 - 0.1636 * (x + 1), 0.1)]
    craft = [pick(x, -1.95, 0.55, 0.0, 0.3 + 0.4 * (x + 1.2), 1.0), pick(x, -1.1, 0.0, -0.6, -0.6 - 0.318 * (x + 1.1), -0.95),
             pick(x, -1.3, -0.3, 0.1, 0.1 + 0.2 * (x + 1.3), 0.3), pick(x, -0.7, -0.1, -1.2, -1.2 - 1.333 * (x + 0.7), -2.0),
             pick(x, -0.5, -0.3, 0.5, 0.5 - (x + 0.5), 0.3)]
    small = [pick(x, -1.75, -1.25, -0.3, -0.3 - 1.4 * (x + 1.75), -1.0), np.where(x <= -3.5, 0.2, 0.2 + 0.1333 * (x + 3.5))]
    for ours, printed in ((B._am_large(x, True), rocket), (B._am_large(x, False), craft), (B._am_small(x), small)):
        for a, b in zip(ours, printed):
            assert np.abs(a - b).max() < 5e-4                           # the rounding of the printed slopes


@pytest.mark.parametrize("s", [0.1, 0.5, 2.0])
def test_scale_s_scales_the_count(s):
    f = B.sbm_fragments("explosion", 1000.0, lc_min_m=0.02, rng=SEED, scale_s=s)
    for lc in (0.02, 0.05, 0.1):
        law = 6 * s * lc ** -1.6
        assert abs((f.lc_m >= lc).sum() - law) < 4 * np.sqrt(law) + 2   # + 2: at least two pieces above 1 m
    assert f.mass_kg.sum() <= 1000.0 and f.attrs["scale_s"] == s


def test_scale_s_default_and_limits():
    a, b = (B.sbm_fragments("explosion", 1000.0, rng=1, **k) for k in ({}, dict(scale_s=1.0)))
    pd.testing.assert_frame_equal(a, b)
    assert all(0 < s <= 2 for s in B.EXPLOSION_SCALE_S.values())
    for kw in (dict(kind="explosion", scale_s=0.0),
               dict(kind="collision", projectile_mass_kg=1.0, impact_speed_kms=10.0, scale_s=0.5)):
        with pytest.raises(ValueError):
            B.sbm_fragments(parent_mass_kg=1000.0, **kw)


# ---------------------------------------------------------------- two parents
def test_split_catastrophic_collision():
    share, count = [], []
    for s in range(40):
        f = B.sbm_fragments("collision", 900.0, projectile_mass_kg=560.0, impact_speed_kms=11.6, rng=s)
        a, b = B.split_collision(f, 900.0, 560.0, rng=s)
        assert sorted(np.r_[a.index, b.index]) == list(f.index)         # each fragment exactly once
        pd.testing.assert_frame_equal(pd.concat([a, b]).sort_index(), f, check_like=True)
        assert a.mass_kg.sum() <= 900.0 and b.mass_kg.sum() <= 560.0
        share.append(a.mass_kg.sum() / f.mass_kg.sum())
        count.append(len(a) / len(f))
    assert np.mean(share) == pytest.approx(900 / 1460, abs=0.01)
    assert np.mean(count) == pytest.approx(900 / 1460, abs=0.03)


def test_split_order_and_small_body():
    # 10 kg into 1000 kg: the small body gets about 1 % of the mass, and nothing longer than itself
    f = B.sbm_fragments("collision", 1000.0, projectile_mass_kg=10.0, impact_speed_kms=10.0, rng=SEED)
    small, large = B.split_collision(f, 10.0, 1000.0, rng=1)
    assert small.mass_kg.sum() <= 10.0 < large.mass_kg.sum() and small.lc_m.max() <= B._parent_length(10.0)
    a, b = B.split_collision(f, 1000.0, 10.0, rng=1)
    assert b.mass_kg.sum() <= 10.0 and a.mass_kg.sum() <= 1000.0


def test_split_cratering_collision():
    f = B.sbm_fragments("collision", 1000.0, projectile_mass_kg=0.5, impact_speed_kms=10.0, rng=SEED)
    target, proj = B.split_collision(f, 1000.0, 0.5, rng=1)
    assert f.attrs["remnant_index"] in target.index and proj.mass_kg.sum() <= 0.5


def test_split_refuses_wrong_input():
    f = B.sbm_fragments("collision", 1000.0, projectile_mass_kg=10.0, impact_speed_kms=10.0, rng=SEED)
    with pytest.raises(ValueError, match="1010"):
        B.split_collision(f, 1000.0, 20.0)
    with pytest.raises(ValueError):
        B.split_collision(B.sbm_fragments("explosion", 1000.0, rng=1), 500.0, 500.0)


# ---------------------------------------------------------------- hard element-set fits
@pytest.mark.filterwarnings("ignore:cloud_satrecs")
@pytest.mark.parametrize("name,most_lost", [("geo", 2), ("gto", 4)])
def test_near_equatorial_geo_and_gto_fits(name, most_lost):
    """GEO at 0.05 deg and GTO perigee: at most `most_lost` of ~960 fragments stay without an element set."""
    f = B.sbm_fragments("collision", 1000.0, projectile_mass_kg=10.0, impact_speed_kms=10.0, rng=3)
    parent = dict(geo=circular(35786.0, 0.05), gto=(np.array([B.RE_WGS72 + 250, 0, 0]), 10.2 * np.array([0, 0.9, 0.43])))
    r, v = B.cloud_states(*parent[name], f, rng=4)
    sats = B.cloud_satrecs(EPOCH, r, v, f.am_m2kg)
    bound = np.sum(v * v, axis=1) / 2 < B.MU_WGS72 / np.linalg.norm(r, axis=1)
    fitted = np.array([s is not None for s in sats])
    assert (bound & ~fitted).sum() <= most_lost and not (fitted & ~bound).any()
    for j in np.flatnonzero(fitted):
        rs, vs = state_at(sats[j], EPOCH)
        assert np.linalg.norm(rs - r[j]) < 0.010 and np.linalg.norm(vs - v[j]) < 2e-3
        assert sats[j].inclo >= 0


def test_position_only_fits_are_announced():
    # node 0, inclination 0.02 deg at GEO: inside the hole that SGP4 cannot reach
    a, i = 42164.0, np.radians(0.0212)
    r, v = np.array([a, 0, 0]), np.sqrt(B.MU_WGS72 / a) * np.array([0, np.cos(i), np.sin(i)])
    with pytest.warns(RuntimeWarning, match="position"):
        s, = B.cloud_satrecs(EPOCH, [r], [v], 0.01)
    assert np.linalg.norm(state_at(s, EPOCH)[0] - r) < 0.010
