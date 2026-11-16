"""Optical Materials Lab computational core."""

from .dispersion import calculate_dispersion, fresnel_coefficients, pulse_broadening
from .models import MaterialModel

__all__ = ["MaterialModel", "calculate_dispersion", "fresnel_coefficients", "pulse_broadening"]
