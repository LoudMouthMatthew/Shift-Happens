import json
import random

import numpy as np
import pytest
import torch

from src.augmentation.perturbations import (
    PERTURBATIONS,
    apply_baseline_wander,
    apply_gain,
    apply_gaussian_noise,
    apply_lead_corruption,
    apply_perturbations,
    apply_time_shift,
)
from src.masking.lead_masks import DEFAULT_LEAD_CONFIGURATIONS, lead_mask

ALL_FUNCTIONS = [
    apply_gain,
    apply_baseline_wander,
    apply_gaussian_noise,
    apply_time_shift,
    apply_lead_corruption,
]
SAME_VALUES_ACROSS_LEAD_COUNTS = [
    apply_gain,
    apply_baseline_wander,
    apply_gaussian_noise,
    apply_time_shift,
]
FULL_CONFIG = {
    "gain": {},
    "baseline_wander": {},
    "gaussian_noise": {},
    "time_shift": {},
    "lead_corruption": {},
}
LENGTH = 1000
VALID_LENGTHS = [1000, 700, 400]


def make_generator(seed=7):
    return torch.Generator().manual_seed(seed)


def make_batch():
    waveform = torch.randn(3, 12, LENGTH, generator=make_generator(123), dtype=torch.float32) * 0.5
    time_mask = torch.zeros(3, LENGTH, dtype=torch.bool)
    for index in range(3):
        valid_length = VALID_LENGTHS[index]
        time_mask[index, :valid_length] = True
        waveform[index, :, valid_length:] = 0
    return waveform, time_mask


def run_all(waveform, time_mask, lead_configuration, generator):
    return apply_perturbations(waveform, time_mask, lead_configuration, generator, FULL_CONFIG)


FUNCTIONS_AND_PIPELINE = ALL_FUNCTIONS + [run_all]


@pytest.mark.parametrize("function", FUNCTIONS_AND_PIPELINE)
def test_same_seed_reproduces_and_new_seed_differs(function):
    waveform, time_mask = make_batch()
    first = function(waveform, time_mask, 12, make_generator(1))
    second = function(waveform, time_mask, 12, make_generator(1))
    third = function(waveform, time_mask, 12, make_generator(2))
    assert torch.equal(first, second)
    assert not torch.equal(first, third)


@pytest.mark.parametrize("function", FUNCTIONS_AND_PIPELINE)
def test_global_random_states_are_untouched(function):
    waveform, time_mask = make_batch()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    function(waveform, time_mask, 12, make_generator())
    assert random.getstate() == python_state
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])
    assert np.random.get_state()[2] == numpy_state[2]
    assert torch.equal(torch.get_rng_state(), torch_state)


@pytest.mark.parametrize("function", FUNCTIONS_AND_PIPELINE)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shape_dtype_and_inputs_are_preserved(function, dtype):
    waveform, time_mask = make_batch()
    waveform = waveform.to(dtype)
    waveform_before = waveform.clone()
    time_mask_before = time_mask.clone()
    result = function(waveform, time_mask, 12, make_generator())
    assert result.shape == waveform.shape
    assert result.dtype == dtype
    assert result is not waveform
    assert torch.equal(waveform, waveform_before)
    assert torch.equal(time_mask, time_mask_before)


@pytest.mark.parametrize("function", FUNCTIONS_AND_PIPELINE)
@pytest.mark.parametrize("lead_count", DEFAULT_LEAD_CONFIGURATIONS)
def test_masked_leads_are_exactly_zero(function, lead_count):
    waveform, time_mask = make_batch()
    result = function(waveform, time_mask, lead_count, make_generator())
    masked_leads = lead_mask(lead_count) == 0
    assert (result[:, masked_leads, :] == 0).all()


def test_pipeline_masks_inactive_leads_before_first_perturbation(monkeypatch):
    waveform = torch.ones(1, 12, 32)
    time_mask = torch.ones(1, 32, dtype=torch.bool)
    observed = {}

    def inspect_first(example, valid_length, lead_count, generator, **parameters):
        inactive = lead_mask(lead_count, device=example.device) == 0
        observed["inactive_zero"] = bool((example[inactive] == 0).all())
        return example.clone()

    monkeypatch.setitem(PERTURBATIONS, "time_shift", inspect_first)
    result = apply_perturbations(
        waveform,
        time_mask,
        2,
        make_generator(),
        {"time_shift": {}},
    )

    assert observed == {"inactive_zero": True}
    assert (result[:, 2:, :] == 0).all()


@pytest.mark.parametrize("function", FUNCTIONS_AND_PIPELINE)
def test_per_example_lead_configurations(function):
    waveform, time_mask = make_batch()
    list_result = function(waveform, time_mask, [12, 4, 2], make_generator())
    tensor_result = function(waveform, time_mask, torch.tensor([12, 4, 2]), make_generator())
    assert torch.equal(list_result, tensor_result)
    lead_counts = [12, 4, 2]
    for index in range(3):
        masked_leads = lead_mask(lead_counts[index]) == 0
        assert (list_result[index, masked_leads, :] == 0).all()


@pytest.mark.parametrize("function", FUNCTIONS_AND_PIPELINE)
def test_padding_is_zero_and_valid_samples_change(function):
    waveform, time_mask = make_batch()
    result = function(waveform, time_mask, 12, make_generator())
    changed_records = 0
    for index in range(3):
        valid_length = VALID_LENGTHS[index]
        assert (result[index, :, valid_length:] == 0).all()
        if not torch.equal(result[index, :, :valid_length], waveform[index, :, :valid_length]):
            changed_records = changed_records + 1
    # A time shift of zero is a valid draw, so not every record has to change.
    assert changed_records >= 1


@pytest.mark.parametrize("function", FUNCTIONS_AND_PIPELINE)
def test_missing_time_mask_means_all_samples_are_valid(function):
    waveform, _ = make_batch()
    all_valid = torch.ones(3, LENGTH, dtype=torch.bool)
    without_mask = function(waveform, None, 12, make_generator())
    with_mask = function(waveform, all_valid, 12, make_generator())
    assert torch.equal(without_mask, with_mask)


@pytest.mark.parametrize("function", FUNCTIONS_AND_PIPELINE)
def test_single_example_matches_batch_of_one(function):
    waveform, time_mask = make_batch()
    single = function(waveform[1], time_mask[1], 6, make_generator())
    batch = function(waveform[1:2], time_mask[1:2], 6, make_generator())
    assert single.shape == (12, LENGTH)
    assert torch.equal(single, batch[0])


@pytest.mark.parametrize("function", FUNCTIONS_AND_PIPELINE)
def test_splitting_a_batch_does_not_change_results(function):
    waveform, time_mask = make_batch()
    whole = function(waveform, time_mask, [12, 4, 2], make_generator())
    generator = make_generator()
    first_part = function(waveform[:1], time_mask[:1], [12], generator)
    second_part = function(waveform[1:], time_mask[1:], [4, 2], generator)
    assert torch.equal(whole, torch.cat([first_part, second_part]))


@pytest.mark.parametrize("function", SAME_VALUES_ACROSS_LEAD_COUNTS)
def test_shared_leads_match_across_lead_counts(function):
    waveform, time_mask = make_batch()
    twelve_leads = function(waveform, time_mask, 12, make_generator())
    two_leads = function(waveform, time_mask, 2, make_generator())
    assert torch.equal(twelve_leads[:, :2, :], two_leads[:, :2, :])


@pytest.mark.parametrize("function", FUNCTIONS_AND_PIPELINE)
def test_random_draws_do_not_depend_on_leads_or_padding(function):
    waveform, time_mask = make_batch()
    all_valid = torch.ones(3, LENGTH, dtype=torch.bool)
    reference = make_generator()
    function(waveform, all_valid, 12, reference)
    other = make_generator()
    function(waveform, time_mask, 2, other)
    assert torch.equal(reference.get_state(), other.get_state())


def test_gain_is_shared_by_all_leads_and_within_range():
    waveform = torch.ones(12, 50)
    for seed in range(20):
        result = apply_gain(waveform, None, 12, make_generator(seed), min_gain=0.9, max_gain=1.1)
        first_value = result[0, 0].item()
        assert 0.9 <= first_value <= 1.1 + 1e-6
        assert torch.equal(result, torch.full_like(waveform, first_value))


def test_noise_has_requested_scale():
    waveform = torch.zeros(12, 5000)
    result = apply_gaussian_noise(waveform, None, 12, make_generator(), noise_std_mv=0.02)
    assert result.std().item() == pytest.approx(0.02, rel=0.05)


def test_baseline_wander_stays_within_amplitude():
    waveform = torch.zeros(2, 12, 5000)
    result = apply_baseline_wander(waveform, None, 12, make_generator(), max_amplitude_mv=0.1)
    assert result.abs().max().item() <= 0.1 + 1e-6
    assert result.abs().max().item() > 0


def test_time_shift_moves_all_leads_together_and_holds_edges():
    length = 100
    ramp = torch.arange(length, dtype=torch.float32)
    multipliers = torch.arange(1, 13, dtype=torch.float32).unsqueeze(1)
    waveform = ramp * multipliers
    shifts_seen = set()
    for seed in range(30):
        result = apply_time_shift(waveform, None, 12, make_generator(seed), max_shift_samples=5)
        shift = 50 - int(result[0, 50].item())
        shifts_seen.add(shift)
        assert abs(shift) <= 5
        expected_positions = torch.clamp(ramp - shift, 0, length - 1)
        assert torch.equal(result, expected_positions * multipliers)
    assert len(shifts_seen) > 1


def test_time_shift_never_moves_data_into_padding():
    waveform = torch.ones(12, 100)
    waveform[:, 40:] = 0
    time_mask = torch.zeros(100, dtype=torch.bool)
    time_mask[:40] = True
    for seed in range(30):
        result = apply_time_shift(waveform, time_mask, 12, make_generator(seed), max_shift_samples=10)
        assert (result[:, :40] == 1).all()
        assert (result[:, 40:] == 0).all()


@pytest.mark.parametrize("valid_length", [1, 2, 3, 10])
@pytest.mark.parametrize("function", [apply_time_shift, apply_lead_corruption])
def test_records_shorter_than_the_limit_are_handled(function, valid_length):
    waveform = torch.ones(12, 100)
    waveform[:, valid_length:] = 0
    time_mask = torch.zeros(100, dtype=torch.bool)
    time_mask[:valid_length] = True
    for seed in range(20):
        result = function(waveform, time_mask, 12, make_generator(seed))
        assert (result[:, valid_length:] == 0).all()
        kept_samples = (result[:, :valid_length] == 1).sum(dim=1)
        assert (kept_samples >= 1).all()


@pytest.mark.parametrize("lead_count", DEFAULT_LEAD_CONFIGURATIONS)
def test_corruption_only_touches_available_leads_within_limit(lead_count):
    waveform = torch.ones(12, 1000)
    available = lead_mask(lead_count) == 1
    expected = waveform * lead_mask(lead_count).unsqueeze(1)
    for seed in range(30):
        result = apply_lead_corruption(waveform, None, lead_count, make_generator(seed),
                                       max_leads=2, max_duration_samples=100)
        changed = result != expected
        changed_per_lead = changed.sum(dim=1)
        assert (changed_per_lead[~available] == 0).all()
        assert (changed_per_lead <= 100).all()
        assert (changed_per_lead > 0).sum().item() == 2
        for lead in range(12):
            positions = torch.nonzero(changed[lead]).flatten()
            if len(positions) > 0:
                assert positions[-1] - positions[0] + 1 == len(positions)


def test_pipeline_uses_fixed_order_whatever_the_config_order():
    waveform, time_mask = make_batch()
    forward = {"gain": {}, "gaussian_noise": {}}
    backward = {"gaussian_noise": {}, "gain": {}}
    first = apply_perturbations(waveform, time_mask, 12, make_generator(), forward)
    second = apply_perturbations(waveform, time_mask, 12, make_generator(), backward)
    assert torch.equal(first, second)


def test_pipeline_with_one_perturbation_matches_direct_call():
    waveform, time_mask = make_batch()
    direct = apply_gain(waveform, time_mask, 4, make_generator(), min_gain=0.95, max_gain=1.05)
    config = {"gain": {"min_gain": 0.95, "max_gain": 1.05}}
    through_pipeline = apply_perturbations(waveform, time_mask, 4, make_generator(), config)
    assert torch.equal(direct, through_pipeline)


def test_empty_config_returns_unchanged_copy_and_uses_no_randomness():
    waveform, time_mask = make_batch()
    generator = make_generator()
    state_before = generator.get_state()
    result = apply_perturbations(waveform, time_mask, 12, generator, {})
    assert torch.equal(result, waveform)
    assert result is not waveform
    assert torch.equal(generator.get_state(), state_before)


def test_config_is_json_safe():
    config = {"gain": {"min_gain": 0.9, "max_gain": 1.1}, "time_shift": {"max_shift_samples": 10}}
    assert json.loads(json.dumps(config)) == config
    waveform, time_mask = make_batch()
    apply_perturbations(waveform, time_mask, 12, make_generator(), json.loads(json.dumps(config)))


def test_every_perturbation_is_registered():
    assert set(PERTURBATIONS.values()) == set(ALL_FUNCTIONS)


@pytest.mark.parametrize("function", ALL_FUNCTIONS)
def test_invalid_shapes_and_values_are_rejected(function):
    waveform, time_mask = make_batch()
    generator = make_generator()
    with pytest.raises(ValueError):
        function(torch.zeros(11, 10), None, 12, generator)
    with pytest.raises(ValueError):
        function(torch.zeros(10), None, 12, generator)
    with pytest.raises(ValueError):
        function(torch.zeros(12, 0), None, 12, generator)
    with pytest.raises(ValueError):
        function(torch.zeros(0, 12, 10), None, 12, generator)
    with pytest.raises(TypeError):
        function(torch.zeros(12, 10, dtype=torch.long), None, 12, generator)
    with pytest.raises(TypeError):
        function(np.zeros((12, 10)), None, 12, generator)
    not_finite = waveform.clone()
    not_finite[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        function(not_finite, time_mask, 12, generator)


@pytest.mark.parametrize("function", ALL_FUNCTIONS)
def test_invalid_time_masks_are_rejected(function):
    waveform, time_mask = make_batch()
    generator = make_generator()
    with pytest.raises(TypeError):
        function(waveform, time_mask.float(), 12, generator)
    with pytest.raises(ValueError):
        function(waveform, time_mask[0], 12, generator)
    empty_mask = time_mask.clone()
    empty_mask[0] = False
    with pytest.raises(ValueError):
        function(waveform, empty_mask, 12, generator)
    gap_mask = time_mask.clone()
    gap_mask[1, 10] = False
    with pytest.raises(ValueError):
        function(waveform, gap_mask, 12, generator)


@pytest.mark.parametrize("function", ALL_FUNCTIONS)
def test_invalid_lead_configurations_are_rejected(function):
    waveform, time_mask = make_batch()
    generator = make_generator()
    with pytest.raises(ValueError):
        function(waveform, time_mask, 5, generator)
    with pytest.raises(ValueError):
        function(waveform, time_mask, [12, 4], generator)
    with pytest.raises(ValueError):
        function(waveform, time_mask, [12, 4, 5], generator)
    with pytest.raises(TypeError):
        function(waveform, time_mask, [12, 4, 2.5], generator)
    with pytest.raises(TypeError):
        function(waveform, time_mask, True, generator)
    with pytest.raises(TypeError):
        function(waveform, time_mask, "12", generator)
    with pytest.raises(TypeError):
        function(waveform[0], time_mask[0], [12], generator)


@pytest.mark.parametrize("function", ALL_FUNCTIONS)
def test_generator_is_required(function):
    waveform, time_mask = make_batch()
    with pytest.raises(TypeError):
        function(waveform, time_mask, 12, None)
    with pytest.raises(TypeError):
        function(waveform, time_mask, 12, 42)


@pytest.mark.parametrize(
    "function, parameters",
    [
        (apply_gain, {"min_gain": 0.5}),
        (apply_gain, {"max_gain": 2.0}),
        (apply_gain, {"min_gain": 1.1, "max_gain": 0.9}),
        (apply_gain, {"min_gain": float("nan")}),
        (apply_baseline_wander, {"max_amplitude_mv": 0.3}),
        (apply_baseline_wander, {"max_amplitude_mv": -0.1}),
        (apply_baseline_wander, {"min_frequency_hz": 0.01}),
        (apply_baseline_wander, {"max_frequency_hz": 1.0}),
        (apply_baseline_wander, {"min_frequency_hz": 0.4, "max_frequency_hz": 0.1}),
        (apply_baseline_wander, {"sample_rate_hz": 0}),
        (apply_gaussian_noise, {"noise_std_mv": 0.1}),
        (apply_gaussian_noise, {"noise_std_mv": -0.01}),
        (apply_time_shift, {"max_shift_samples": 51}),
        (apply_time_shift, {"max_shift_samples": -1}),
        (apply_lead_corruption, {"max_leads": 0}),
        (apply_lead_corruption, {"max_leads": 3}),
        (apply_lead_corruption, {"max_duration_samples": 0}),
        (apply_lead_corruption, {"max_duration_samples": 501}),
    ],
)
def test_out_of_range_parameters_are_rejected(function, parameters):
    waveform, time_mask = make_batch()
    with pytest.raises(ValueError):
        function(waveform, time_mask, 12, make_generator(), **parameters)


@pytest.mark.parametrize(
    "function, parameters",
    [
        (apply_gain, {"min_gain": "0.9"}),
        (apply_gaussian_noise, {"noise_std_mv": True}),
        (apply_time_shift, {"max_shift_samples": 2.5}),
        (apply_lead_corruption, {"max_leads": True}),
    ],
)
def test_wrong_parameter_types_are_rejected(function, parameters):
    waveform, time_mask = make_batch()
    with pytest.raises(TypeError):
        function(waveform, time_mask, 12, make_generator(), **parameters)


def test_invalid_pipeline_configs_are_rejected():
    waveform, time_mask = make_batch()
    with pytest.raises(ValueError):
        apply_perturbations(waveform, time_mask, 12, make_generator(), {"polarity_flip": {}})
    with pytest.raises(TypeError):
        apply_perturbations(waveform, time_mask, 12, make_generator(), {"gain": 1.0})
    with pytest.raises(TypeError):
        apply_perturbations(waveform, time_mask, 12, make_generator(), ["gain"])
    with pytest.raises(TypeError):
        apply_perturbations(waveform, time_mask, 12, make_generator(), {"gain": {"strength": 1}})


def available_accelerator():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


@pytest.mark.parametrize("function", FUNCTIONS_AND_PIPELINE)
def test_accelerator_matches_cpu_result(function):
    device = available_accelerator()
    if device is None:
        pytest.skip("No accelerator available")
    waveform, time_mask = make_batch()
    cpu_result = function(waveform, time_mask, 4, make_generator())
    device_result = function(waveform.to(device), time_mask.to(device), 4, make_generator())
    assert device_result.device.type == device
    assert device_result.dtype == waveform.dtype
    assert torch.allclose(device_result.cpu(), cpu_result, atol=1e-5)


def test_generator_on_accelerator_is_rejected():
    device = available_accelerator()
    if device is None:
        pytest.skip("No accelerator available")
    waveform, time_mask = make_batch()
    with pytest.raises(ValueError):
        apply_gain(waveform, time_mask, 12, torch.Generator(device=device))
