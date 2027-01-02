"""Kernels of the instrument: from the intensity of the rays to the channels of a spectrum.

The weights depend on the instrument, its pointing and the frequencies, not on the coma.
"""

from __future__ import annotations


def beam_flux(weight, intensity, xp):
    """``S(nu) = Σ_rays w_ray I_ray(nu)``: `weight (nray,)` [sr], `intensity (nray, nnu)`; `(nnu,)`."""

    return weight @ intensity


def channel_average(response, spectrum, xp):
    """``S_k = Σ_j W_kj S(nu_j)``: `response (nchan, nnu)`, whose rows sum to one, `spectrum (nnu,)`."""

    return response @ spectrum


__all__ = ["beam_flux", "channel_average"]
