import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from csf import ClothMap, inflate, mbf_costs, occupancy
from offroad_cloth import simulate
from slopes import evaluate, scan


BARAKUDA = Path(__file__).resolve().parents[4] / 'nav_stack/src/Barakuda'
CONFIG = BARAKUDA / 'barakuda_bringup/config/lidarsimtuned'


def original_inflation(layer, options):
    """Run the original SciPy plugin with CPU arrays at its CuPy boundaries."""
    source = BARAKUDA / ('elevation_mapping_cupy/elevation_mapping_cupy/script/'
                         'elevation_mapping_cupy/plugins/inflation.py')
    spec = importlib.util.spec_from_file_location('reference.inflation', source)
    module = importlib.util.module_from_spec(spec)
    shim = SimpleNamespace(ndarray=np.ndarray, asnumpy=np.asarray, asarray=np.asarray)
    with patch.dict(sys.modules, {'cupy': shim,
                                  'reference.plugin_manager': SimpleNamespace(PluginBase=object)}):
        spec.loader.exec_module(module)
    plugin = module.Inflation(**options)
    plugin.get_layer_data = lambda *args: layer
    with patch.dict(np.__dict__, {'bool': np.bool_}):
        return plugin(None, [], None, [], None, [])


@pytest.mark.parametrize('scene', ['easy', 'medium', 'hard'])
def test_profile_and_inflation(scene):
    mapper = ClothMap(CONFIG / f'emc_plugin_config_{scene}.yaml', 200, .15)
    values = np.random.default_rng(42).uniform(-.1, .32, (30, 30)).astype(np.float32)
    values[2, 2] = np.nan
    values[10, 10] = .8
    np.testing.assert_array_equal(inflate(values, mapper.options),
                                  original_inflation(values, mapper.options))
    xy = np.arange(-1.5, 1.5, .1) + .01
    x, y = np.meshgrid(xy, xy)
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.49)))
    grid, valid = mapper.update(points, points, np.zeros(3))
    assert valid and not (grid == 100).any()
    assert not mapper.update(points[:99], points[:99], np.zeros(3))[1]


def test_cloth_force_and_free_fall():
    # One step with no springs, plus a two-cell case after the left particle sticks.
    grid = np.array([[0., 1., np.inf, np.inf]], dtype=np.float32)
    np.testing.assert_allclose(simulate(grid, 0., .5, 1, 1, False), -.475, atol=1e-6)
    result = simulate(grid, 0., .5, 1, 21, False)
    assert result[0, 0] == 0
    assert 0 < result[0, 1] < result[0, 3]


def test_cost_thresholds():
    np.testing.assert_array_equal(occupancy(np.array([np.nan, -1, .15, .22, .29, .3])),
                                  [-1, -1, 0, 50, 99, 100])


def test_local_and_global_layers():
    mapper = ClothMap(CONFIG / 'emc_plugin_config_easy.yaml', 200, .15)
    mapper.memory.fill(0.)
    mapper.memory[100, 100] = .5
    local = mapper.local_grid()
    global_map, valid = mapper.update(np.empty((0, 3)), np.empty((0, 3)), np.zeros(3))
    assert not valid
    assert local[100, 100] == global_map[100, 100] == 100
    assert local[100, 102] == 0 and global_map[100, 102] == 100
    assert global_map[100, 103] == 0


def test_mbf_costs():
    np.testing.assert_array_equal(mbf_costs(np.array([np.nan, -1, .15, .22, .29, .3])),
                                  [255, 255, 0, 127, 253, 254])
    mapper = ClothMap(CONFIG / 'emc_plugin_config_easy.yaml', 200, .15)
    mapper.memory.fill(0.)
    mapper.memory[100, 100] = .5
    global_map, local = mapper.mbf_layers()
    assert global_map[100, 102] == 254 and local[100, 102] == 0


@pytest.mark.parametrize('scene', ['easy', 'medium', 'hard'])
def test_mbf_inflation_matches_original_plugin(scene):
    mapper = ClothMap(CONFIG / f'emc_plugin_config_{scene}.yaml', 60, .15)
    mapper.memory.fill(0.)
    mapper.memory[30, 30] = .5
    mapper.memory[30, 29] = np.nan
    legacy, local = mapper.mbf_layers()
    mapper.use_global_radius(CONFIG / 'costmap_global.yaml')
    expanded, local_after = mapper.mbf_layers()
    assert mapper.options['iterations'] == 5
    expected = original_inflation(mapper.memory + mapper.offset, mapper.options)
    np.testing.assert_array_equal(expanded, mbf_costs(expected))
    np.testing.assert_array_equal(local, local_after)
    assert legacy[30, 33] == 0
    assert expanded[30, 40] == 254 and expanded[30, 41] == 0
    assert expanded[30, 29] == 255 and local[30, 29] == 255


def test_rolling_window_world_alignment_and_no_wrap():
    mapper = ClothMap(CONFIG / 'emc_plugin_config_easy.yaml', 668, .15)
    mapper.enable_window(CONFIG / 'emc_core_param.yaml')
    mapper.memory[100, 100] = .5
    mapper.memory[0, 0] = .5
    mapper.move_to(np.array([.31, -.14]))
    global_grid, local = mapper.mbf_layers()
    assert local.shape == (200, 200) and global_grid.shape == (668, 668)
    assert local[101, 98] == global_grid[334, 334] == 254
    assert (local[:, -2:] == 255).all() and (local[0] == 255).all()
    mapper.move_to(np.array([-49., 0.]))
    assert np.isnan(mapper.memory).all()
    mapper.memory[100, 100] = .5
    assert mapper.mbf_layers()[0][334, 7] == 254
    mapper.move_to(np.array([100., 0.]))
    assert (mapper.mbf_layers()[0] == 255).all()


@pytest.mark.parametrize('scene,steps', [
    ('easy', 0), ('medium', 0), ('hard', 0), ('easy', 150), ('medium', 150)])
def test_rolling_noisy_slope_with_unobserved_patch(scene, steps):
    mapper = ClothMap(CONFIG / f'emc_plugin_config_{scene}.yaml', 668, .15, iterations=steps)
    mapper.enable_window(CONFIG / 'emc_core_param.yaml')
    points = scan(.05)
    for shift in (0., .45, -.6):
        base = np.array([shift, 0., .05*shift])
        grid, valid = mapper.update(points, points - base, base)
        assert valid and grid.shape == (668, 668)
        global_map, local = mapper.mbf_layers(mapper.inflated)
        assert global_map[334, 340] == 255 and grid[334, 340] == -1
        assert np.count_nonzero(local != 255) > 2700
        if not steps and scene in ('easy', 'medium'):
            # Characterize the original short fall on this slope. No physical wall.
            assert np.any(local == 254)
            if shift == 0.:
                reference = global_map == 254
            np.testing.assert_array_equal(global_map == 254, reference)
        else:
            assert np.all(local[local != 255] == 0)


@pytest.mark.parametrize('scene,steps', [('easy', 500), ('medium', 500), ('hard', 0)])
@pytest.mark.parametrize('grade', [-.15, -.10, -.05, 0., .05, .10, .15])
def test_slope_preserves_wall_and_unknown_cells(scene, steps, grade):
    count, lethal, inflated, center, global_center, _ = evaluate(scene, steps, grade, False)
    assert count > 2700 and lethal == inflated == center == global_center == 0
    observed, lethal, inflated, center, global_center, _ = evaluate(scene, steps, grade, True)
    assert observed == count and center == global_center == 254
    assert 0 < lethal < inflated < observed


@pytest.mark.parametrize('steps', [-1, 1001, 1.5, True])
def test_invalid_iterations(steps):
    with pytest.raises(ValueError):
        ClothMap(CONFIG / 'emc_plugin_config_easy.yaml', 668, .15, iterations=steps)


@pytest.mark.parametrize('scene,steps', [('easy', 500), ('medium', 500), ('hard', 0)])
@pytest.mark.parametrize('grade', [-.10, 0., .10])
def test_local_inflation_on_wide_block(scene, steps, grade):
    mapper = ClothMap(CONFIG / f'emc_plugin_config_{scene}.yaml', 668, .15,
                      iterations=steps, local_passes=2)
    mapper.enable_window(CONFIG / 'emc_core_param.yaml')
    mapper.use_global_radius(CONFIG / 'costmap_global.yaml')
    points = scan(grade)
    points[(abs(points[:, 0] - 2.) < .9) & (abs(points[:, 1]) < .66), 2] += .5
    mapper.update(points, points, np.zeros(3))
    expanded, local = mapper.mbf_layers(mapper.inflated)
    residual = mapper.memory + mapper.offset
    expected = original_inflation(residual, dict(mapper.options, iterations=2))
    np.testing.assert_array_equal(local, mbf_costs(expected))
    assert local[100, 113] == expanded[334, 347] == 254
    assert local[100, 106] == 255 and local[100, 90] == 0
    assert mapper.options['iterations'] == 5
    assert np.count_nonzero(expanded == 254) > np.count_nonzero(local == 254)


@pytest.mark.parametrize('scene', ['easy', 'medium', 'hard'])
@pytest.mark.parametrize('grade', [-.10, 0., .10])
def test_complete_misses_before_inflation(scene, grade):
    from misses import measure
    for case in ('wall', 'axis', 'level', 'zero_surface', 'isolated'):
        count, lethal, unknown, total = measure(scene, case, grade, fill_gaps=True)
        assert count == lethal == total and not unknown, case
    assert measure(scene, 'low', grade, fill_gaps=True)[3] == 0


@pytest.mark.parametrize('grade', [-.10, 0., .10])
def test_gap_filter_does_not_publish_unmeasured_ground(grade):
    mapper = ClothMap(CONFIG / 'emc_plugin_config_easy.yaml', 200, .15,
                      iterations=500, fill_gaps=True)
    cloud = scan(grade)
    raw = cloud - [0., 0., 1.]
    # Invalid sensor placeholders must not appear as elevated returns after TF.
    cloud = np.vstack((cloud, [1., 0., 1.], [1., 0., 1.]))
    raw = np.vstack((raw, np.zeros(3), [0., np.nan, 0.]))
    _, valid = mapper.update(cloud, raw, np.zeros(3))
    _, local = mapper.mbf_layers()
    assert valid and local[100, 106] == 255 and not (local == 254).any()


def test_sparse_packets_are_disjoint_and_expire():
    mapper = ClothMap(CONFIG / 'emc_plugin_config_easy.yaml', 200, .15,
                      batch_sparse=True, fill_gaps=True, iterations=500)
    points = scan(0.)[::40][:100]
    def send(cloud, stamp):
        return mapper.update(cloud, cloud, np.zeros(3), stamp)[1]
    assert not send(points[:60], 0)
    assert not send(points[60:], 1_000_000_000)
    assert not send(np.zeros((70, 3)), 1_100_000_000)
    assert send(points[:60], 1_200_000_000)
    assert not mapper.fragments
    assert not send(points[:60], 1_300_000_000)
    assert send(points, 1_400_000_000)
    assert not mapper.fragments


def test_inflate_unknown_only_near_observed_obstacles():
    layer = np.full((15, 15), np.nan)
    layer[7, 7] = .2
    options = dict(threshold=.15)
    assert np.isnan(inflate(layer, options)[7, 8])
    expanded = inflate(layer, options, inflate_unknown=True)
    assert expanded[7, 9] == 1 and np.isnan(expanded[7, 10])
    assert np.isnan(layer[7, 9])


def test_low_cost_thresholds():
    limits = (.10, .14, .15)
    residual = np.array([-.1, .10, .14, .15, .20, np.nan])
    assert mbf_costs(residual, limits).tolist() == [0, 0, 253, 254, 254, 255]
    assert occupancy(residual, limits).tolist() == [0, 0, 99, 100, 100, -1]
    with pytest.raises(ValueError):
        ClothMap(CONFIG / 'emc_plugin_config_easy.yaml', 200, .15, thresholds=(.15, .29, .15))


@pytest.mark.parametrize('scene', ['easy', 'medium', 'hard'])
@pytest.mark.parametrize('grade', [-.10, 0., .10])
def test_short_packets_and_low_wall(scene, grade):
    from sparse import measure
    assert measure(scene, grade, 50, .2, False)[:3] == (0, 255, 255)
    for count in (50, 100, 600):
        assert measure(scene, grade, count, 0., True)[3] == 0
        assert measure(scene, grade, count, .2, True)[:3] == (1, 254, 254)


def history_mapper(confirmations=1):
    mapper = ClothMap(CONFIG / 'emc_plugin_config_easy.yaml', 668, .15, iterations=500)
    mapper.enable_window(CONFIG / 'emc_core_param.yaml')
    mapper.accumulate(confirmations, 'easy')
    return mapper


def test_disjoint_return_and_reset():
    mapper = history_mapper()
    cloud = scan(0, True)
    first, _ = mapper.update(cloud, cloud, np.zeros(3), 1)
    original = mapper.memory.copy()
    away = np.array([33., -3., 0.])
    second, _ = mapper.update(cloud + away, cloud, away, 2)
    assert (second >= 0).sum() == 2 * (first >= 0).sum() > 0
    assert np.array_equal(first[first >= 0], second[first >= 0])
    mapper.move_to(np.zeros(2))
    np.testing.assert_equal(mapper.memory, original)
    mapper.reset()
    assert np.isnan(mapper.memory).all() and np.isnan(mapper.history.residual).all()


@pytest.mark.parametrize('count', [1, 3])
def test_clear_evidence(count):
    mapper = history_mapper(count)
    history = mapper.history

    def observe(value, t):
        cell = np.full_like(mapper.memory, np.nan)
        cell[100, 100] = value
        history.observe(mapper.center, cell, t, 0, mapper.thresholds)
        return history.residual[334, 334]

    assert observe(.5, 1) == .5
    assert observe(0, 1) == .5
    assert observe(np.nan, 2) == .5
    if count == 3:
        assert observe(0, 3) == .5
        assert observe(.22, 4) == .5
        assert observe(0, 5) == .5
        assert observe(0, 6) == .5
    assert observe(0, 7) == 0


def test_snapshot(tmp_path):
    mapper = history_mapper()
    history = mapper.history
    surface = SimpleNamespace(height=np.zeros_like(history.residual),
                              variance=np.zeros_like(history.residual),
                              seen=np.zeros_like(history.seen, dtype=float))
    surface.height[0, 0] = 8
    history.residual[0, 0] = .5
    path = tmp_path / 'map.npz'
    history.save(path, surface)
    history.clear()
    surface.height.fill(0)
    history.load(path, surface)
    assert surface.height[0, 0] == 8 and history.residual[0, 0] == .5
    with pytest.raises(ValueError):
        history_mapper(3).history.load(path, surface)
    mapper.move_to(np.array([-50.1, -50.1]))
    assert mapper.memory[100, 100] == .5
    assert np.isnan(mapper.memory[:100]).all()
    mapper.move_to(np.array([100., 0.]))
    assert np.isnan(mapper.memory).all()


@pytest.mark.parametrize('width,passes', [(3, 1), (5, 5), (5, 2), (7, 3), (4, 2)])
@pytest.mark.parametrize('unknown', [False, True])
def test_square_dilation_reference(width, passes, unknown):
    from scipy.ndimage import binary_dilation
    rng = np.random.default_rng(95930)
    for seeds in ([], [(0, 0)], [(21, 33)], [(5, 10), (6, 12)], [(0, 33), (21, 0)]):
        layer = rng.choice([.1, .31, np.nan, -1.], size=(22, 34)).astype('f')
        for pos in seeds:
            layer[pos] = .4
        expected = layer.copy()
        mask = binary_dilation(layer > .31, np.ones((width, width)), iterations=passes)
        expected[mask] = (np.fmax if unknown else np.maximum)(expected[mask], .6)
        options = dict(kernel_size=width, iterations=passes, inflation_cost=.6)
        np.testing.assert_array_equal(inflate(layer, options, inflate_unknown=unknown), expected)


@pytest.mark.parametrize('scene', ['easy', 'medium'])
@pytest.mark.parametrize('grade', [-.15, 0., .15])
@pytest.mark.parametrize('wall', [False, True])
def test_adaptive_ramps(scene, grade, wall):
    model = ClothMap(CONFIG / f'emc_plugin_config_{scene}.yaml', 668, .15, adaptive=True)
    model.enable_window(CONFIG / 'emc_core_param.yaml')
    pts = scan(grade, wall)
    model.update(pts, pts, np.zeros(3))
    assert 140 <= model.stop.steps <= 741
    assert model.stop.reason in ('stable', 'limit')
    _, local = model.mbf_layers()
    assert local[100, 113] == (254 if wall else 0)
    assert local[100, 106] == 255
    model.update(pts[:20], pts[:20], np.zeros(3))
    assert model.stop is None


def test_stability_checks_every_projected_cell():
    from csf import Stability
    ids = np.arange(100)
    stop = Stability(ids, ids, np.zeros(100), 0., .30, .31)
    cloth = np.zeros((100, 100))
    assert not stop(100, cloth)
    assert not stop(120, cloth)
    cloth[0, 0] = -.305
    assert not stop(140, cloth)
    cloth[0, 0] = -.315
    assert not stop(160, cloth)
    assert not stop(180, cloth)
    assert stop(200, cloth)


def test_adaptive_limits_and_original_physical_cap():
    with pytest.raises(ValueError):
        ClothMap(CONFIG/'emc_plugin_config_easy.yaml', 668, .15, adaptive=True, iterations=120)
    with pytest.raises(ValueError):
        ClothMap(CONFIG/'emc_plugin_config_hard.yaml', 668, .15, adaptive=True)
    grid = np.zeros((4, 4), dtype='f')
    steps = []
    actual = simulate(grid, 0., .3, 6, 1000, False, lambda n, z: steps.append(n) or False)
    assert steps[-1] == 741
    np.testing.assert_array_equal(actual, simulate(grid, 0., .3, 6, 741, False))


@pytest.mark.parametrize('enabled', [False, True])
def test_boundary_free_requires_three_measured_scans(enabled):
    mapper = history_mapper()
    mapper.accumulate(3, 'easy', clear_boundary=enabled)
    x, y = np.meshgrid(1.51 + .15*np.arange(14), 1.51 + .15*np.arange(14))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))

    def frame(t, z):
        cloud = points.copy()
        cloud[0, 2] = z
        if np.isnan(z):
            cloud = cloud[1:]
        with patch('csf.simulate', side_effect=lambda h, *args: np.zeros_like(h)):
            mapper.update(cloud, cloud, np.zeros(3), t)
        return mapper.mbf_layers()[1][110, 110]

    assert frame(1, .5) == 254
    assert frame(2, 0.) == frame(2, 0.) == 254
    assert frame(3, np.nan) == 254
    assert frame(4, 0.) == 254
    assert frame(5, .5) == 254
    assert frame(6, 0.) == frame(7, 0.) == 254
    assert frame(8, 0.) == (0 if enabled else 254)
    assert frame(9, .5) == 254


@pytest.mark.parametrize('grade', [-.15, 0., .15])
def test_boundary_mode_keeps_measured_wall(grade):
    mapper = ClothMap(CONFIG/'emc_plugin_config_easy.yaml', 668, .15, adaptive=True)
    mapper.enable_window(CONFIG/'emc_core_param.yaml')
    with pytest.raises(ValueError):
        mapper.accumulate(2, 'easy', clear_boundary=True)
    mapper.accumulate(3, 'easy', clear_boundary=True)
    for t in range(1, 6):
        cloud = scan(grade, True, seed=t)
        mapper.update(cloud, cloud, np.zeros(3), t)
        assert mapper.mbf_layers()[1][100, 113] == 254


def test_gap_fill_is_not_direct_boundary_evidence():
    model = ClothMap(CONFIG/'emc_plugin_config_easy.yaml', 668, .15, fill_gaps=True)
    model.enable_window(CONFIG/'emc_core_param.yaml')
    model.accumulate(3, 'easy', clear_boundary=True)
    # The second column maps to grid index 112 but cloth index 1, leaving
    # projected cloth index 2 empty. MinFilter can fill it, a return cannot.
    x, y = np.meshgrid([1.64, 1.81, *np.arange(2.11, 4., .15)], 1.51+.15*np.arange(14))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    for stamp in range(1, 6):
        points[1, 2] = .5 if stamp == 1 else 0
        with patch('csf.simulate', side_effect=lambda h, *args: np.zeros_like(h)) as simulate:
            model.update(points, points, np.zeros(3), stamp)
            assert np.isfinite(simulate.call_args.args[0][0, 2])
        assert model.mbf_layers()[1][110, 112] == 254


@pytest.mark.parametrize('highest', [True, False])
def test_raster_repeated_strided_and_invalid(highest):
    from offroad_cloth import raster
    rng = np.random.default_rng(42)
    rows, cols = rng.integers(0, 7, (200, 2)).T
    values = rng.normal(size=(200, 3)).astype(np.float32)[:, 2]
    expected = np.full((7, 7), -np.inf if highest else np.inf, np.float32)
    (np.maximum if highest else np.minimum).at(expected, (rows, cols), values)
    np.testing.assert_array_equal(raster(7, 7, rows, cols, values, highest), expected)
    with pytest.raises(ValueError):
        raster(7, 7, rows, cols + 7, values, highest)
    with pytest.raises(ValueError):
        raster(7, 7, rows, cols, values[:-1], highest)
