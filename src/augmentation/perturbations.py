"""Deterministic ECG perturbations for robustness and augmentation experiments.

Waveforms are [12,T] or [B,12,T] in mV. Every function needs an explicit CPU
torch.Generator and never uses the global random number generators.

The number of random draws for an example does not depend on its lead
configuration or padding, and examples are processed one at a time, so the
result does not depend on how records are grouped into batches.
"""
import math

import torch

from src.masking.lead_masks import LEAD_ORDER, apply_lead_mask, lead_mask, validate_lead_configuration

NUM_LEADS = len(LEAD_ORDER)

GAIN_LIMITS = (0.8, 1.25)
BASELINE_AMPLITUDE_LIMIT_MV = 0.2
BASELINE_FREQUENCY_LIMITS_HZ = (0.05, 0.5)
NOISE_STD_LIMIT_MV = 0.05
TIME_SHIFT_LIMIT_SAMPLES = 50
CORRUPTION_DURATION_LIMIT_SAMPLES = 500
CORRUPTION_LEADS_LIMIT = 2


def _check_generator(generator):
    if not isinstance(generator, torch.Generator):
        raise TypeError("generator must be a torch.Generator")
    if generator.device.type != "cpu":
        raise ValueError("generator must be a CPU torch.Generator")


def _check_number(name, value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < low or value > high:
        raise ValueError(f"{name} must be between {low} and {high}, got {value}")


def _check_integer(name, value, low, high):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < low or value > high:
        raise ValueError(f"{name} must be between {low} and {high}, got {value}")


def _check_ordered(low_name, low_value, high_name, high_value):
    if low_value > high_value:
        raise ValueError(f"{low_name} must not be greater than {high_name}")


def _check_waveform(waveform):
    if not isinstance(waveform, torch.Tensor):
        raise TypeError("waveform must be a tensor")
    if waveform.ndim != 2 and waveform.ndim != 3:
        raise ValueError(f"waveform must be [12,T] or [B,12,T], got {tuple(waveform.shape)}")
    if waveform.shape[-2] != NUM_LEADS:
        raise ValueError(f"waveform must be [12,T] or [B,12,T], got {tuple(waveform.shape)}")
    if waveform.shape[-1] == 0:
        raise ValueError("waveform must have at least one time sample")
    if waveform.ndim == 3 and waveform.shape[0] == 0:
        raise ValueError("waveform batch must not be empty")
    if not waveform.is_floating_point():
        raise TypeError("waveform must have a floating point dtype")
    if not torch.isfinite(waveform).all():
        raise ValueError("waveform must be finite")


def _prepare_time_mask(time_mask, batch_waveform, is_single):
    batch_size = batch_waveform.shape[0]
    length = batch_waveform.shape[2]
    if time_mask is None:
        return torch.ones((batch_size, length), dtype=torch.bool, device=batch_waveform.device)
    if not isinstance(time_mask, torch.Tensor) or time_mask.dtype != torch.bool:
        raise TypeError("time_mask must be a bool tensor")
    if time_mask.device != batch_waveform.device:
        raise ValueError("time_mask and waveform must be on the same device")
    if is_single:
        expected_shape = (length,)
    else:
        expected_shape = (batch_size, length)
    if tuple(time_mask.shape) != expected_shape:
        raise ValueError(f"time_mask must have shape {expected_shape}, got {tuple(time_mask.shape)}")
    if is_single:
        batch_mask = time_mask.unsqueeze(0)
    else:
        batch_mask = time_mask
    if not batch_mask[:, 0].all():
        raise ValueError("time_mask must be a nonempty valid prefix")
    if (batch_mask[:, 1:] & ~batch_mask[:, :-1]).any():
        raise ValueError("time_mask must be a nonempty valid prefix")
    return batch_mask


def _prepare_lead_configurations(lead_configuration, batch_size, is_single):
    if isinstance(lead_configuration, int) and not isinstance(lead_configuration, bool):
        values = []
        for _ in range(batch_size):
            values.append(lead_configuration)
    elif is_single:
        raise TypeError("A [12,T] waveform needs an int lead configuration")
    elif isinstance(lead_configuration, torch.Tensor):
        if lead_configuration.ndim != 1:
            raise ValueError("lead configuration tensor must be one-dimensional")
        values = lead_configuration.detach().cpu().tolist()
    elif isinstance(lead_configuration, (list, tuple)):
        values = list(lead_configuration)
    else:
        raise TypeError("lead configuration must be an int, list, tuple or tensor")

    if len(values) != batch_size:
        raise ValueError("Number of lead configurations must equal batch size")

    configurations = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("lead configurations must be ints")
        validate_lead_configuration(value)
        configurations.append(value)
    return configurations


def _prepare(waveform, time_mask, lead_configuration, generator):
    _check_generator(generator)
    _check_waveform(waveform)
    is_single = waveform.ndim == 2
    if is_single:
        batch_waveform = waveform.unsqueeze(0)
    else:
        batch_waveform = waveform
    batch_mask = _prepare_time_mask(time_mask, batch_waveform, is_single)
    configurations = _prepare_lead_configurations(lead_configuration, batch_waveform.shape[0], is_single)
    # The scientific contract is mask -> perturb active leads -> reapply mask.
    # Mask here before any perturbation; _finish re-applies the same official
    # mask after perturbation so inactive leads are exactly zero at both edges.
    batch_waveform = apply_lead_mask(batch_waveform, configurations)
    return batch_waveform, batch_mask, configurations, is_single


def _finish(examples, batch_mask, configurations, is_single):
    result = torch.stack(examples)
    # Padding and masked leads must stay exactly zero after any perturbation.
    result = result.masked_fill(~batch_mask[:, None, :], 0)
    result = apply_lead_mask(result, configurations)
    if is_single:
        return result[0]
    return result


def _match_example(values, example):
    # Random values are made on the CPU, then moved next to the waveform.
    values = values.to(dtype=example.dtype)
    return values.to(device=example.device)


def _random_numbers(shape, generator):
    return torch.rand(shape, generator=generator, dtype=torch.float64)


def _gain_example(example, valid_length, lead_count, generator, min_gain, max_gain):
    random_value = _random_numbers((1,), generator).item()
    gain = min_gain + (max_gain - min_gain) * random_value
    return example * gain


def _baseline_wander_example(example, valid_length, lead_count, generator, max_amplitude_mv,
                             min_frequency_hz, max_frequency_hz, sample_rate_hz):
    length = example.shape[1]
    random_values = _random_numbers((NUM_LEADS, 3), generator)
    amplitudes = random_values[:, 0] * max_amplitude_mv
    frequencies = min_frequency_hz + (max_frequency_hz - min_frequency_hz) * random_values[:, 1]
    phases = random_values[:, 2] * 2 * math.pi
    times = torch.arange(length, dtype=torch.float64) / sample_rate_hz

    wander = torch.zeros((NUM_LEADS, length), dtype=torch.float64)
    for lead in range(NUM_LEADS):
        angle = 2 * math.pi * frequencies[lead] * times + phases[lead]
        wander[lead] = amplitudes[lead] * torch.sin(angle)

    return example + _match_example(wander, example)


def _gaussian_noise_example(example, valid_length, lead_count, generator, noise_std_mv):
    length = example.shape[1]
    noise = torch.randn((NUM_LEADS, length), generator=generator, dtype=torch.float64)
    noise = noise * noise_std_mv
    return example + _match_example(noise, example)


def _time_shift_example(example, valid_length, lead_count, generator, max_shift_samples):
    drawn = torch.randint(-max_shift_samples, max_shift_samples + 1, (1,), generator=generator)
    shift = drawn.item()

    largest_allowed = valid_length - 1
    if shift > largest_allowed:
        shift = largest_allowed
    if shift < -largest_allowed:
        shift = -largest_allowed

    result = example.clone()
    if shift > 0:
        result[:, shift:valid_length] = example[:, 0:valid_length - shift]
        result[:, 0:shift] = example[:, 0:1]
    if shift < 0:
        amount = -shift
        result[:, 0:valid_length - amount] = example[:, amount:valid_length]
        result[:, valid_length - amount:valid_length] = example[:, valid_length - 1:valid_length]
    return result


def _lead_corruption_example(example, valid_length, lead_count, generator, max_leads, max_duration_samples):
    priorities = _random_numbers((NUM_LEADS,), generator)
    segment_values = _random_numbers((max_leads, 2), generator)
    available = lead_mask(lead_count, device="cpu")

    # Highest priority first, keeping only leads this configuration provides.
    chosen_leads = []
    order = torch.argsort(priorities, descending=True).tolist()
    for lead in order:
        if available[lead] == 1 and len(chosen_leads) < max_leads:
            chosen_leads.append(lead)

    result = example.clone()
    # At most half of the valid samples, so a lead is never fully flat.
    longest_segment = min(max_duration_samples, valid_length // 2)
    if longest_segment == 0:
        return result

    for index in range(len(chosen_leads)):
        lead = chosen_leads[index]
        duration_value = segment_values[index, 0].item()
        start_value = segment_values[index, 1].item()
        duration = 1 + int(duration_value * longest_segment)
        if duration > longest_segment:
            duration = longest_segment
        latest_start = valid_length - duration
        start = int(start_value * (latest_start + 1))
        if start > latest_start:
            start = latest_start
        result[lead, start:start + duration] = 0
    return result


def _run_on_examples(example_function, parameters, waveform, time_mask, lead_configuration, generator):
    batch_waveform, batch_mask, configurations, is_single = _prepare(
        waveform, time_mask, lead_configuration, generator)
    examples = []
    for index in range(batch_waveform.shape[0]):
        valid_length = int(batch_mask[index].sum().item())
        example = example_function(batch_waveform[index], valid_length, configurations[index],
                                   generator, **parameters)
        examples.append(example)
    return _finish(examples, batch_mask, configurations, is_single)


def apply_gain(waveform, time_mask, lead_configuration, generator, min_gain=0.9, max_gain=1.1):
    """Scale each record by one random gain shared by all of its leads."""
    _check_number("min_gain", min_gain, GAIN_LIMITS[0], GAIN_LIMITS[1])
    _check_number("max_gain", max_gain, GAIN_LIMITS[0], GAIN_LIMITS[1])
    _check_ordered("min_gain", min_gain, "max_gain", max_gain)
    parameters = {"min_gain": min_gain, "max_gain": max_gain}
    return _run_on_examples(_gain_example, parameters, waveform, time_mask, lead_configuration, generator)


def apply_baseline_wander(waveform, time_mask, lead_configuration, generator, max_amplitude_mv=0.1,
                          min_frequency_hz=0.05, max_frequency_hz=0.5, sample_rate_hz=500):
    """Add a slow sinusoid with random amplitude, frequency and phase to each lead."""
    low_frequency = BASELINE_FREQUENCY_LIMITS_HZ[0]
    high_frequency = BASELINE_FREQUENCY_LIMITS_HZ[1]
    _check_number("max_amplitude_mv", max_amplitude_mv, 0, BASELINE_AMPLITUDE_LIMIT_MV)
    _check_number("min_frequency_hz", min_frequency_hz, low_frequency, high_frequency)
    _check_number("max_frequency_hz", max_frequency_hz, low_frequency, high_frequency)
    _check_ordered("min_frequency_hz", min_frequency_hz, "max_frequency_hz", max_frequency_hz)
    _check_number("sample_rate_hz", sample_rate_hz, 1, math.inf)
    parameters = {
        "max_amplitude_mv": max_amplitude_mv,
        "min_frequency_hz": min_frequency_hz,
        "max_frequency_hz": max_frequency_hz,
        "sample_rate_hz": sample_rate_hz,
    }
    return _run_on_examples(_baseline_wander_example, parameters, waveform, time_mask,
                            lead_configuration, generator)


def apply_gaussian_noise(waveform, time_mask, lead_configuration, generator, noise_std_mv=0.02):
    """Add independent Gaussian noise to every lead and time sample."""
    _check_number("noise_std_mv", noise_std_mv, 0, NOISE_STD_LIMIT_MV)
    parameters = {"noise_std_mv": noise_std_mv}
    return _run_on_examples(_gaussian_noise_example, parameters, waveform, time_mask,
                            lead_configuration, generator)


def apply_time_shift(waveform, time_mask, lead_configuration, generator, max_shift_samples=25):
    """Shift all leads of a record together inside its valid samples.

    Vacated samples repeat the nearest edge value. Data never moves into padding.
    """
    _check_integer("max_shift_samples", max_shift_samples, 0, TIME_SHIFT_LIMIT_SAMPLES)
    parameters = {"max_shift_samples": max_shift_samples}
    return _run_on_examples(_time_shift_example, parameters, waveform, time_mask,
                            lead_configuration, generator)


def apply_lead_corruption(waveform, time_mask, lead_configuration, generator, max_leads=1,
                          max_duration_samples=250):
    """Flatten one short segment in each of up to max_leads available leads."""
    _check_integer("max_leads", max_leads, 1, CORRUPTION_LEADS_LIMIT)
    _check_integer("max_duration_samples", max_duration_samples, 1, CORRUPTION_DURATION_LIMIT_SAMPLES)
    parameters = {"max_leads": max_leads, "max_duration_samples": max_duration_samples}
    return _run_on_examples(_lead_corruption_example, parameters, waveform, time_mask,
                            lead_configuration, generator)


# Dictionary order is the fixed order used by apply_perturbations.
PERTURBATIONS = {
    "time_shift": apply_time_shift,
    "gain": apply_gain,
    "baseline_wander": apply_baseline_wander,
    "gaussian_noise": apply_gaussian_noise,
    "lead_corruption": apply_lead_corruption,
}


def apply_perturbations(waveform, time_mask, lead_configuration, generator, config):
    """Apply the perturbations named in config, in the fixed PERTURBATIONS order.

    config maps a perturbation name to a dict of its keyword arguments, for
    example {"gain": {"min_gain": 0.9, "max_gain": 1.1}, "gaussian_noise": {}}.
    """
    if not isinstance(config, dict):
        raise TypeError("config must be a dict")
    for name in config:
        if name not in PERTURBATIONS:
            raise ValueError(f"Unknown perturbation {name!r}; expected {tuple(PERTURBATIONS)}")
        if not isinstance(config[name], dict):
            raise TypeError(f"Parameters for {name} must be a dict")

    batch_waveform, batch_mask, configurations, is_single = _prepare(
        waveform, time_mask, lead_configuration, generator)

    # Finish every perturbation for one record before starting the next record,
    # so that splitting a batch cannot change the order of the random draws.
    examples = []
    for index in range(batch_waveform.shape[0]):
        example = batch_waveform[index]
        for name in PERTURBATIONS:
            if name in config:
                perturbation = PERTURBATIONS[name]
                example = perturbation(example, batch_mask[index], configurations[index],
                                       generator, **config[name])
        examples.append(example)
    return _finish(examples, batch_mask, configurations, is_single)
