"""Tests for Gaussian line-profile evaluation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import trapezoid

from ComaSpec.Spectroscopy.GaussianLineProfile import GaussianLineProfile, LineProfileWeights
from ComaSpec.Spectroscopy.LineProfile import LineProfile
from ComaSpec.Utils.Constants import c, k_B, m_h2o
from ComaSpec.Utils.Validation import ValidationError


def test_gaussian_profile_derives_thermal_and_frequency_widths():
    profile = GaussianLineProfile()
    nu_ul = 556.9359877e9
    T = np.array([50.0, 200.0])

    sigma_v = profile.sigma_v(T=T, mass=m_h2o)
    sigma_nu = profile.sigma_nu(nu_ul=nu_ul, T=T, mass=m_h2o)

    assert np.allclose(sigma_v, np.sqrt(k_B * T / m_h2o))
    assert np.allclose(sigma_nu, (nu_ul / c) * sigma_v)
    assert np.isclose(sigma_v[1] / sigma_v[0], 2.0)


def test_turbulent_width_defaults_to_zero_and_adds_in_quadrature():
    profile = GaussianLineProfile(sigma_v_turb=12.0)
    T = 100.0

    thermal = np.sqrt(k_B * T / m_h2o)
    sigma_v = profile.sigma_v(T=T, mass=m_h2o, sigma_v_turb=profile.sigma_v_turb)

    assert np.isclose(sigma_v, np.sqrt(thermal**2 + 12.0**2))
    assert GaussianLineProfile().sigma_v_turb == 0.0


def test_profile_evaluates_normalized_phi_on_frequency_grid():
    profile = GaussianLineProfile()
    nu_ul = 556.9359877e9
    T = 80.0
    sigma_nu = profile.sigma_nu(nu_ul=nu_ul, T=T, mass=m_h2o)
    nu = np.linspace(nu_ul - 8.0 * sigma_nu, nu_ul + 8.0 * sigma_nu, 20001)

    phi = profile.evaluate(nu_ul=nu_ul, nu_center=nu_ul, nu=nu, T=T, mass=m_h2o)

    assert phi.shape == nu.shape
    assert phi.dtype == np.float64
    assert phi.flags["C_CONTIGUOUS"]
    assert np.isclose(trapezoid(phi, nu), 1.0, rtol=1.0e-5)
    assert np.isclose(phi.max(), 1.0 / (np.sqrt(2.0 * np.pi) * sigma_nu), rtol=1.0e-5, atol=0.0)
    assert np.isclose(phi.max() * sigma_nu, 1.0 / np.sqrt(2.0 * np.pi), rtol=1.0e-5)


def test_profile_vectorizes_with_frequency_last_axis():
    profile = GaussianLineProfile()
    nu_ul = 556.9359877e9
    T = np.array([50.0, 100.0, 200.0])
    v_los = np.array([-100.0, 0.0, 100.0])
    nu_center = LineProfile.nu_center_from_velocity(nu_ul=nu_ul, v_los=v_los)
    sigma_nu = profile.sigma_nu(nu_ul=nu_ul, T=T, mass=m_h2o)
    offsets = np.linspace(-3.0, 3.0, 7)
    nu = nu_ul + offsets * sigma_nu.max()

    phi = profile.evaluate(nu_ul=nu_ul, nu_center=nu_center, nu=nu, T=T, mass=m_h2o)

    assert phi.shape == (3, 7)
    assert phi.flags["C_CONTIGUOUS"]
    assert np.allclose(
        phi[:, 3],
        np.exp(-0.5 * ((nu[3] - nu_center) / sigma_nu) ** 2)
        / (np.sqrt(2.0 * np.pi) * sigma_nu), atol=0.0)


def test_scalar_frequency_returns_per_cell_profile():
    profile = GaussianLineProfile()
    nu_ul = 556.9359877e9
    nu_center = np.array([nu_ul - 1.0e6, nu_ul, nu_ul + 1.0e6])

    phi = profile.evaluate(
        nu_ul=nu_ul,
        nu_center=nu_center,
        nu=nu_ul,
        T=np.full(3, 100.0),
        mass=m_h2o,
    )

    assert phi.shape == (3,)


def test_evaluate_from_velocity_uses_declared_sign_convention():
    profile = GaussianLineProfile()
    nu_ul = 556.9359877e9
    v_los = np.array([-100.0, 0.0, 100.0])
    nu_center = profile.nu_center_from_velocity(nu_ul=nu_ul, v_los=v_los)
    sigma_nu = profile.sigma_nu(nu_ul=nu_ul, T=100.0, mass=m_h2o)
    nu = nu_center[:, np.newaxis] + np.array([-1.0, 0.0, 1.0]) * sigma_nu

    phi = profile.evaluate_from_velocity(
        nu_ul=nu_ul,
        v_los=v_los,
        nu=nu,
        T=np.full(3, 100.0),
        mass=m_h2o,
    )

    assert nu_center[0] > nu_ul
    assert nu_center[2] < nu_ul
    assert np.argmax(phi, axis=1).tolist() == [1, 1, 1]


def test_bin_integrated_weights_sum_to_unity_on_wide_grid():
    profile = GaussianLineProfile()
    nu_ul = 556.9359877e9
    T = np.array([50.0, 100.0, 200.0])
    v_los = np.array([-100.0, 0.0, 100.0])
    nu_center = profile.nu_center_from_velocity(nu_ul=nu_ul, v_los=v_los)
    sigma_nu = profile.sigma_nu(nu_ul=nu_ul, T=T, mass=m_h2o)
    edges = np.linspace(
        np.min(nu_center - 9.0 * sigma_nu),
        np.max(nu_center + 9.0 * sigma_nu),
        301,
    )

    result = profile.bin_integrated_weights(
        nu_ul=nu_ul,
        nu_center=nu_center,
        nu_edges=edges,
        T=T,
        mass=m_h2o,
    )

    assert isinstance(result, LineProfileWeights)
    assert result.weights.shape == (3, 300)
    assert result.weights.dtype == np.float64
    assert result.weights.flags["C_CONTIGUOUS"]
    assert np.all(result.weights >= 0.0)
    assert np.allclose(result.weights.sum(axis=-1), 1.0, rtol=1.0e-14, atol=1.0e-14)
    assert result.metadata["finite_grid_renormalized"] is False
    assert result.metadata["method"] == "erf_bin_integral"


def test_bin_integrated_weights_are_erf_integrals_not_center_sampling():
    profile = GaussianLineProfile()
    nu_ul = 556.9359877e9
    T = 100.0
    sigma_nu = profile.sigma_nu(nu_ul=nu_ul, T=T, mass=m_h2o)
    edges = nu_ul + np.array([-1.0, 0.0, 1.0]) * sigma_nu
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)

    result = profile.bin_integrated_weights(
        nu_ul=nu_ul,
        nu_center=nu_ul,
        nu_edges=edges,
        T=T,
        mass=m_h2o,
    )
    sampled = profile.evaluate(
        nu_ul=nu_ul,
        nu_center=nu_ul,
        nu=centers,
        T=T,
        mass=m_h2o,
    ) * widths

    assert result.weights.shape == (2,)
    assert np.allclose(result.weights, [0.3413447460685429, 0.3413447460685429])
    assert not np.allclose(result.weights, sampled)


def test_narrow_grid_renormalization_is_reported_in_metadata():
    profile = GaussianLineProfile()
    nu_ul = 556.9359877e9
    T = np.array([100.0, 120.0])
    nu_center = np.array([nu_ul, nu_ul + 1.0e5])
    sigma_nu = profile.sigma_nu(nu_ul=nu_ul, T=T, mass=m_h2o)
    edges = np.linspace(nu_ul - 0.25 * sigma_nu.min(), nu_ul + 0.25 * sigma_nu.min(), 8)

    result = profile.bin_integrated_weights(
        nu_ul=nu_ul,
        nu_center=nu_center,
        nu_edges=edges,
        T=T,
        mass=m_h2o,
        renormalize=True,
    )

    assert result.weights.shape == (2, 7)
    assert np.allclose(result.weights.sum(axis=-1), 1.0)
    assert result.metadata["finite_grid_renormalized"] is True
    assert np.all(result.metadata["pre_renormalization_sum"] < 1.0)


def test_bin_integrated_weights_from_velocity_keeps_frequency_last_axis():
    profile = GaussianLineProfile()
    nu_ul = 556.9359877e9
    v_los = np.array([-50.0, 0.0, 50.0, 100.0])
    T = np.full(4, 100.0)
    nu_center = profile.nu_center_from_velocity(nu_ul=nu_ul, v_los=v_los)
    sigma_nu = profile.sigma_nu(nu_ul=nu_ul, T=T, mass=m_h2o)
    edges = np.linspace(
        np.min(nu_center - 7.0 * sigma_nu),
        np.max(nu_center + 7.0 * sigma_nu),
        25,
    )

    result = profile.bin_integrated_weights_from_velocity(
        nu_ul=nu_ul,
        v_los=v_los,
        nu_edges=edges,
        T=T,
        mass=m_h2o,
    )

    assert result.weights.shape == (4, 24)
    assert result.weights.flags["C_CONTIGUOUS"]


def test_gaussian_profile_rejects_nonphysical_inputs():
    profile = GaussianLineProfile()

    with pytest.raises(ValidationError, match="T must be positive"):
        profile.evaluate(nu_ul=1.0e9, nu_center=1.0e9, nu=1.0e9, T=0.0, mass=m_h2o)
    with pytest.raises(ValidationError, match="mass must be positive"):
        profile.evaluate(nu_ul=1.0e9, nu_center=1.0e9, nu=1.0e9, T=100.0, mass=0.0)
    with pytest.raises(ValidationError, match="sigma_v_turb must be non-negative"):
        GaussianLineProfile(sigma_v_turb=-1.0)
    with pytest.raises(ValidationError, match="nu_edges must be strictly increasing"):
        profile.bin_integrated_weights(
            nu_ul=1.0e9,
            nu_center=1.0e9,
            nu_edges=[1.0e9, 0.9e9],
            T=100.0,
            mass=m_h2o,
        )
