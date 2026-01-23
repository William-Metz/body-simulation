"""Predefined mattress height configurations."""
import numpy as np
from typing import Callable, Dict, List

from src.mattress import Mattress


PresetFunc = Callable[[Mattress], None]


def flat_preset(mattress: Mattress, height: float = 0.5) -> None:
    """Set all columns to uniform height."""
    mattress.set_all_heights(height)


def alternating_preset(mattress: Mattress, low: float = 0.3, high: float = 0.7) -> None:
    """Checkerboard pattern of alternating heights."""
    heights = np.zeros((mattress.rows, mattress.cols))
    for r in range(mattress.rows):
        for c in range(mattress.cols):
            heights[r, c] = high if (r + c) % 2 == 0 else low
    mattress.set_heights_from_array(heights)


def wave_preset(mattress: Mattress, amplitude: float = 0.3, periods: float = 2.0) -> None:
    """Sinusoidal wave pattern along body length."""
    heights = np.zeros((mattress.rows, mattress.cols))
    for r in range(mattress.rows):
        phase = (r / mattress.rows) * periods * 2 * np.pi
        h = 0.5 + amplitude * np.sin(phase)
        heights[r, :] = h
    mattress.set_heights_from_array(heights)


def body_contour_preset(mattress: Mattress) -> None:
    """Ergonomic contour matching typical body pressure points.

    Lower under heavy areas (pelvis, shoulders), higher elsewhere
    to redistribute pressure away from bedsore risk zones.
    """
    heights = np.ones((mattress.rows, mattress.cols)) * 0.6  # Base height

    # Define zones as fraction of mattress length
    # Head zone (0-10%): medium support
    head_end = int(mattress.rows * 0.10)
    heights[:head_end, :] = 0.5

    # Shoulder zone (10-25%): lower to reduce pressure
    shoulder_start = int(mattress.rows * 0.10)
    shoulder_end = int(mattress.rows * 0.25)
    heights[shoulder_start:shoulder_end, :] = 0.4

    # Upper back (25-45%): medium-high
    back_start = int(mattress.rows * 0.25)
    back_end = int(mattress.rows * 0.45)
    heights[back_start:back_end, :] = 0.55

    # Pelvis/sacrum zone (45-60%): lower to reduce pressure
    pelvis_start = int(mattress.rows * 0.45)
    pelvis_end = int(mattress.rows * 0.60)
    heights[pelvis_start:pelvis_end, :] = 0.35

    # Thighs (60-80%): medium
    thigh_start = int(mattress.rows * 0.60)
    thigh_end = int(mattress.rows * 0.80)
    heights[thigh_start:thigh_end, :] = 0.5

    # Heels (90-100%): lower to reduce pressure
    heel_start = int(mattress.rows * 0.90)
    heights[heel_start:, :] = 0.4

    mattress.set_heights_from_array(heights)


def pressure_relief_cycle_preset(mattress: Mattress, phase: int = 0) -> None:
    """Alternating pressure relief pattern (cycles through phases 0-3).

    Simulates how medical mattresses periodically shift pressure.
    """
    heights = np.ones((mattress.rows, mattress.cols)) * 0.5

    # Create stripes that shift based on phase
    stripe_width = max(1, mattress.rows // 4)

    for r in range(mattress.rows):
        stripe_idx = (r // stripe_width + phase) % 4
        if stripe_idx % 2 == 0:
            heights[r, :] = 0.7
        else:
            heights[r, :] = 0.3

    mattress.set_heights_from_array(heights)


def wave_horizontal_preset(mattress: Mattress, phase: float = 0.0,
                           amplitude: float = 0.2, wavelength: float = 1.0) -> None:
    """Animated horizontal wave traveling side to side (across body width).

    Args:
        mattress: The mattress to modify
        phase: Current animation phase (0.0 to 2*pi for one complete cycle)
        amplitude: Wave amplitude (0.0 to 0.5)
        wavelength: Wavelength as fraction of mattress width
    """
    heights = np.zeros((mattress.rows, mattress.cols))

    for c in range(mattress.cols):
        # Wave travels along columns (side to side)
        spatial_phase = (c / mattress.cols) / wavelength * 2 * np.pi
        h = 0.5 + amplitude * np.sin(spatial_phase - phase)
        heights[:, c] = h

    mattress.set_heights_from_array(heights)


def wave_vertical_preset(mattress: Mattress, phase: float = 0.0,
                         amplitude: float = 0.2, wavelength: float = 0.5) -> None:
    """Animated vertical wave traveling head to feet (along body length).

    Args:
        mattress: The mattress to modify
        phase: Current animation phase (0.0 to 2*pi for one complete cycle)
        amplitude: Wave amplitude (0.0 to 0.5)
        wavelength: Wavelength as fraction of mattress length
    """
    heights = np.zeros((mattress.rows, mattress.cols))

    for r in range(mattress.rows):
        # Wave travels along rows (head to feet)
        spatial_phase = (r / mattress.rows) / wavelength * 2 * np.pi
        h = 0.5 + amplitude * np.sin(spatial_phase - phase)
        heights[r, :] = h

    mattress.set_heights_from_array(heights)


def wave_diagonal_preset(mattress: Mattress, phase: float = 0.0,
                         amplitude: float = 0.2, wavelength: float = 0.7) -> None:
    """Animated diagonal wave traveling from corner to corner.

    Args:
        mattress: The mattress to modify
        phase: Current animation phase (0.0 to 2*pi for one complete cycle)
        amplitude: Wave amplitude (0.0 to 0.5)
        wavelength: Wavelength as fraction of diagonal length
    """
    heights = np.zeros((mattress.rows, mattress.cols))

    # Diagonal distance normalization
    max_diag = np.sqrt(mattress.rows**2 + mattress.cols**2)

    for r in range(mattress.rows):
        for c in range(mattress.cols):
            # Distance along diagonal
            diag_dist = (r + c) / max_diag
            spatial_phase = diag_dist / wavelength * 2 * np.pi
            h = 0.5 + amplitude * np.sin(spatial_phase - phase)
            heights[r, c] = h

    mattress.set_heights_from_array(heights)


# Registry of all presets (static presets only - animated waves handled separately)
_PRESETS: Dict[str, PresetFunc] = {
    "flat": flat_preset,
    "alternating": alternating_preset,
    "wave": wave_preset,
    "body_contour": body_contour_preset,
}

# Animated wave presets - these take a phase parameter for animation
_ANIMATED_PRESETS: Dict[str, Callable[[Mattress, float], None]] = {
    "wave_horizontal": wave_horizontal_preset,
    "wave_vertical": wave_vertical_preset,
    "wave_diagonal": wave_diagonal_preset,
}


def get_preset_names() -> list:
    """Get list of available static preset names."""
    return list(_PRESETS.keys())


def get_animated_preset_names() -> list:
    """Get list of available animated preset names."""
    return list(_ANIMATED_PRESETS.keys())


def get_preset(name: str) -> PresetFunc:
    """Get static preset function by name."""
    if name not in _PRESETS:
        raise ValueError(f"Unknown preset: {name}. Available: {get_preset_names()}")
    return _PRESETS[name]


def get_animated_preset(name: str) -> Callable[[Mattress, float], None]:
    """Get animated preset function by name.

    Animated presets take (mattress, phase) where phase is the animation phase.
    """
    if name not in _ANIMATED_PRESETS:
        raise ValueError(f"Unknown animated preset: {name}. Available: {get_animated_preset_names()}")
    return _ANIMATED_PRESETS[name]
