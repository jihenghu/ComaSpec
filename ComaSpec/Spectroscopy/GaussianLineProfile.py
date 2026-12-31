"""Gaussian spectral-line profile.

The width is the standard deviation `sigma_v` in velocity, not the 1/e
half-width (``sqrt(2) sigma_v``) or the FWHM (``2.355 sigma_v``); see
"Conventions" in the main README.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erf

from ..Kernels import LineOptics as kernels
from ..Utils.Backend import NUMPY
from ..Utils.Constants import c
from ..Utils.Validation import ValidationError
from .LineProfile import LineProfile


@dataclass(frozen=True)
class LineProfileWeights:
    """Dimensionless bin-integrated profile weights plus calculation metadata."""

    weights: np.ndarray
    metadata: dict


class GaussianLineProfile(LineProfile):
    """Normalized Gaussian line profile using standard-deviation width."""

    def __init__(self, *, sigma_v_turb=0.0):
        self.sigma_v_turb = self._require_nonnegative_finite(
            sigma_v_turb,
            name="sigma_v_turb",
        )

    @staticmethod
    def _require_positive_finite(value, *, name, scalar=False):
        array = np.asarray(value, dtype=np.float64)
        if scalar and array.ndim != 0:
            raise ValidationError(f"{name} must be scalar")
        if not np.all(np.isfinite(array)):
            raise ValidationError(f"{name} must contain only finite values")
        if not np.all(array > 0.0):
            raise ValidationError(f"{name} must be positive")
        return float(array) if array.ndim == 0 else array

    @staticmethod
    def _require_nonnegative_finite(value, *, name):
        array = np.asarray(value, dtype=np.float64)
        if not np.all(np.isfinite(array)):
            raise ValidationError(f"{name} must contain only finite values")
        if not np.all(array >= 0.0):
            raise ValidationError(f"{name} must be non-negative")
        return float(array) if array.ndim == 0 else array

    @classmethod
    def sigma_v(cls, *, T=None, mass=None, sigma_v_turb=0.0):
        """Return ``sqrt(k_B T / mass + sigma_v_turb**2)`` in m s^-1."""

        T = cls._require_positive_finite(T, name="T")
        mass = cls._require_positive_finite(mass, name="mass", scalar=True)
        sigma_v_turb = cls._require_nonnegative_finite(
            sigma_v_turb,
            name="sigma_v_turb",
        )
        return kernels.doppler_width(T, mass, sigma_v_turb, NUMPY)

    @classmethod
    def sigma_nu(cls, *, nu_ul=None, T=None, mass=None, sigma_v_turb=0.0):
        """Return ``(nu_ul / c) * sigma_v`` in Hz."""

        nu_ul = cls._require_frequency(nu_ul, name="nu_ul", scalar=True)
        return (nu_ul / c) * cls.sigma_v(
            T=T,
            mass=mass,
            sigma_v_turb=sigma_v_turb,
        )

    def evaluate_from_velocity(
        self,
        *,
        nu_ul=None,
        v_los=None,
        nu=None,
        T=None,
        mass=None,
        sigma_v_turb=None,
        **kwargs,
    ):
        """Evaluate the profile after deriving ``nu_center`` from ``v_los``."""

        nu_center = self.nu_center_from_velocity(
            nu_ul=nu_ul,
            v_los=v_los,
            **kwargs,
        )
        return self.evaluate(
            nu_ul=nu_ul,
            nu_center=nu_center,
            nu=nu,
            T=T,
            mass=mass,
            sigma_v_turb=sigma_v_turb,
        )

    def bin_integrated_weights(
        self,
        *,
        nu_ul=None,
        nu_center=None,
        nu_edges=None,
        T=None,
        mass=None,
        sigma_v_turb=None,
        renormalize=False,
        renormalize_tol=1.0e-12,
    ):
        """Integrate the Gaussian over observer-bin edges using ``erf``.

        Returns dimensionless weights with frequency as the last axis and
        metadata recording whether finite-grid renormalization was applied.
        """

        nu_ul, nu_center, edges = self.validate_frequency_roles(
            nu_ul=nu_ul,
            nu_center=nu_center,
            nu=nu_edges,
        )
        edges = np.asarray(edges, dtype=np.float64)
        if edges.ndim != 1:
            raise ValidationError("nu_edges must be one-dimensional")
        if edges.size < 2:
            raise ValidationError("nu_edges must contain at least two edges")
        if not np.all(np.diff(edges) > 0.0):
            raise ValidationError("nu_edges must be strictly increasing")
        if not isinstance(renormalize, (bool, np.bool_)):
            raise ValidationError("renormalize must be boolean")

        if sigma_v_turb is None:
            sigma_v_turb = self.sigma_v_turb
        sigma_nu = self.sigma_nu(
            nu_ul=nu_ul,
            T=T,
            mass=mass,
            sigma_v_turb=sigma_v_turb,
        )

        center = np.asarray(nu_center, dtype=np.float64)
        width = np.asarray(sigma_nu, dtype=np.float64)
        lower = edges[:-1]
        upper = edges[1:]
        root_two_width = np.sqrt(2.0) * width

        if center.ndim == 0 and width.ndim == 0:
            z_upper = (upper - center) / root_two_width
            z_lower = (lower - center) / root_two_width
        else:
            z_upper = (upper - center[..., np.newaxis]) / root_two_width[..., np.newaxis]
            z_lower = (lower - center[..., np.newaxis]) / root_two_width[..., np.newaxis]

        weights = 0.5 * (erf(z_upper) - erf(z_lower))
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        sums = weights.sum(axis=-1)
        metadata = {
            "finite_grid_renormalized": False,
            "pre_renormalization_sum": np.array(sums, dtype=np.float64, copy=True),
            "renormalize_tol": float(renormalize_tol),
            "method": "erf_bin_integral",
        }

        if renormalize:
            if not np.all(sums > 0.0):
                raise ValidationError("cannot renormalize zero retained profile weight")
            needs_renormalization = ~np.isclose(
                sums,
                1.0,
                rtol=renormalize_tol,
                atol=renormalize_tol,
            )
            if np.any(needs_renormalization):
                weights = np.ascontiguousarray(weights / sums[..., np.newaxis], dtype=np.float64)
                metadata["finite_grid_renormalized"] = True

        return LineProfileWeights(weights=weights, metadata=metadata)

    def bin_integrated_weights_from_velocity(
        self,
        *,
        nu_ul=None,
        v_los=None,
        nu_edges=None,
        T=None,
        mass=None,
        sigma_v_turb=None,
        renormalize=False,
        renormalize_tol=1.0e-12,
        **kwargs,
    ):
        """Integrate profile bins after deriving ``nu_center`` from ``v_los``."""

        nu_center = self.nu_center_from_velocity(
            nu_ul=nu_ul,
            v_los=v_los,
            **kwargs,
        )
        return self.bin_integrated_weights(
            nu_ul=nu_ul,
            nu_center=nu_center,
            nu_edges=nu_edges,
            T=T,
            mass=mass,
            sigma_v_turb=sigma_v_turb,
            renormalize=renormalize,
            renormalize_tol=renormalize_tol,
        )

    def _evaluate(self, *, nu_ul, nu_center, nu, T=None, mass=None, sigma_v_turb=None):
        if sigma_v_turb is None:
            sigma_v_turb = self.sigma_v_turb
        sigma_nu = self.sigma_nu(
            nu_ul=nu_ul,
            T=T,
            mass=mass,
            sigma_v_turb=sigma_v_turb,
        )

        nu_array = np.asarray(nu, dtype=np.float64)
        center = np.asarray(nu_center, dtype=np.float64)
        width = np.asarray(sigma_nu, dtype=np.float64)

        if nu_array.ndim == 0:
            x = nu_array - center
        elif center.ndim == 0 and width.ndim == 0:
            x = nu_array - center
        else:
            x = nu_array - center[..., np.newaxis]
            width = width[..., np.newaxis]

        phi = np.exp(-0.5 * (x / width) ** 2) / (np.sqrt(2.0 * np.pi) * width)
        return np.ascontiguousarray(phi, dtype=np.float64)


__all__ = ["GaussianLineProfile", "LineProfileWeights"]
