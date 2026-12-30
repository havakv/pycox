import pytest
import numpy as np
from pycox import utils

def test_kaplan_meier():
    durations = np.array([1., 1., 2., 3.])
    events = np.array([1, 1, 1, 0])
    surv = utils.kaplan_meier(durations, events)
    assert (surv.index.values == np.arange(4, dtype=float)).all()
    assert (surv.values == np.array([1., 0.5, 0.25, 0.25])).all()

@pytest.mark.parametrize('n', [10, 85, 259])
@pytest.mark.parametrize('p_cens', [0, 0.3, 0.8])
def test_kaplan_meier_vs_lifelines(n, p_cens):
    from lifelines import KaplanMeierFitter
    np.random.seed(0)
    durations = np.random.uniform(0, 100, n)
    events = np.random.binomial(1, 1 - p_cens, n).astype('float')
    km = utils.kaplan_meier(durations, events)
    kmf = KaplanMeierFitter().fit(durations, events).survival_function_['KM_estimate']
    assert km.shape == kmf.shape
    assert (km - kmf).abs().max() < 1e-14
    assert (km.index == kmf.index).all()


@pytest.mark.parametrize('start_duration', [-2, 0, 3, 2.5])
def test_kaplan_meier_start_duration(start_duration):
    durations = np.array([5, 7])
    events = np.array([1, 1])
    surv = utils.kaplan_meier(durations, events, start_duration=start_duration)
    np.testing.assert_array_equal(surv.index.values, [start_duration, 5, 7])
    np.testing.assert_allclose(surv.values, [1., 0.5, 0.])
    # The integral over the observed interval begins at the requested time.
    assert np.diff(surv.index.values) @ surv.values[:-1] == pytest.approx(6 - start_duration)


def test_kaplan_meier_negative_start_unsigned_durations():
    durations = np.array([5, 7], dtype=np.uint8)
    events = np.array([1, 1])
    surv = utils.kaplan_meier(durations, events, start_duration=-2)
    np.testing.assert_array_equal(surv.index.values, [-2, 5, 7])
    np.testing.assert_allclose(surv.values, [1., 0.5, 0.])


@pytest.mark.parametrize('start_duration', [5, 6])
def test_kaplan_meier_start_at_or_after_first_duration(start_duration):
    durations = np.array([5, 7])
    events = np.array([1, 1])
    if start_duration > durations.min():
        with pytest.warns(UserWarning, match='larger than minimum duration'):
            surv = utils.kaplan_meier(durations, events, start_duration=start_duration)
    else:
        surv = utils.kaplan_meier(durations, events, start_duration=start_duration)
    np.testing.assert_array_equal(surv.index.values, durations)
    np.testing.assert_allclose(surv.values, [0.5, 0.])
