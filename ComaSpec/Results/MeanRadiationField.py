"""`MeanRadiationField` — profile-integrated mean intensity `jBar`."""

from __future__ import annotations

import numpy as np

from ..Utils.Validation import ValidationError


class MeanRadiationField:
    """Holds `jBar (ncell, ntransition)`, `jBar_ul = ∫ J_nu phi_ul dnu`.

    This is the profile-integrated contract returned by the population-coupling
    RT solvers and consumed by the radiative mechanisms. No frequency grid.

    Solvers may attach diagnostics of how `jBar` was formed. Every one is
    optional, `(ncell, ntransition)` unless noted, and ignored by the mechanisms:

    * `jBar_external` — the incident field at the outer boundary (e.g. CMB);
    * `escape_probability` — the profile- and angle-averaged transmission from
      the edge of the model to the cell: ``<beta>`` for the local model, the
      transmission to the outer boundary or the nucleus surface for the
      spherical Λ solver;
    * `lambda_star` — the cell's coupling to its own source function, so that
      ``jBar = lambda_star * S + (everything else)``; ``<1 - beta>`` locally;
    * `lambda_operator` — the full ``Λ_ij`` `(ncell, ncell, ntransition)` of the
      spherical Λ solver, with ``jBar_i = sum_j Λ_ij S_j + jBar^boundary_i``;
    * `inverted` — bool mask of cells whose opacity was negative and was
      treated as zero (no maser amplification);
    * `metadata` — free-form solver settings.

    One attribute is *not* ignored by the mechanisms: `ali_lambda_star`, set only
    on the effective field of accelerated Λ-iteration (`accelerated`). When it is
    present, `jBar` already has ``ali_lambda_star * S`` removed and
    `SpontaneousEmission` uses ``A_ul (1 - ali_lambda_star)``.
    """

    def __init__(
        self,
        jBar,
        *,
        jBar_external=None,
        escape_probability=None,
        lambda_star=None,
        lambda_operator=None,
        inverted=None,
        metadata=None,
        ali_lambda_star=None,
    ):
        self.jBar = np.ascontiguousarray(jBar, dtype=np.float64)  # (ncell, ntransition)
        self.jBar_external = _optional(jBar_external)
        self.escape_probability = _optional(escape_probability)
        self.lambda_star = _optional(lambda_star)
        self.lambda_operator = _optional(lambda_operator)
        self.inverted = None if inverted is None else np.ascontiguousarray(inverted, dtype=bool)
        self.metadata = {} if metadata is None else dict(metadata)
        self.ali_lambda_star = _optional(ali_lambda_star)

    def accelerated(self, source, defined):
        """The effective field of accelerated Λ-iteration (Rybicki & Hummer 1991).

        ``jBar_eff = jBar - Λ* S_old`` with ``Λ* = lambda_star`` where the source
        function `source` of the current populations is `defined`, clipped to
        ``[0, 1]``, and ``Λ* = 0`` elsewhere: where the opacity is zero or the
        populations are inverted, the step falls back to plain Λ-iteration.
        Any such choice of ``Λ*`` leaves the fixed point unchanged, because the
        same ``Λ*`` enters `jBar_eff` and the spontaneous emission
        ``A_ul (1 - Λ*)``; it changes only how fast the iteration gets there.
        The masks select between safe values (no 0/0 or inf in the dropped
        branch), as `escape_beta` does.

        ``jBar_eff`` is non-negative in exact arithmetic, but in a thick line it
        is the small difference of two nearly equal numbers, so it is clipped at
        zero. When `lambda_star` is formed from the same numbers as `jBar`, as
        both solvers do, the clip catches only round-off. How often it binds and
        how deep are recorded in `metadata` (``ali_clipped``, the number of
        clipped entries, and ``ali_clip_depth``, the largest clipped amount
        relative to ``max(jBar, Λ* S)`` of that entry), so a solver whose
        `lambda_star` does not match its `jBar` shows up.
        """

        if self.lambda_star is None:
            raise ValidationError("accelerated() needs a field with lambda_star")
        source = np.asarray(source, dtype=np.float64)
        defined = np.asarray(defined, dtype=bool)
        if source.shape != self.jBar.shape or defined.shape != self.jBar.shape:
            raise ValidationError(
                f"source and defined must have shape {self.jBar.shape}, "
                f"got {source.shape} and {defined.shape}"
            )
        lam = np.clip(np.where(defined, self.lambda_star, 0.0), 0.0, 1.0)
        local = lam * np.where(defined, source, 0.0)
        difference = self.jBar - local
        clipped = difference < 0.0
        scale = np.maximum(np.maximum(self.jBar, local), np.finfo(np.float64).tiny)
        depth = float(np.max(np.where(clipped, -difference / scale, 0.0), initial=0.0))
        jBar_eff = np.maximum(difference, 0.0)
        return MeanRadiationField(
            jBar_eff,
            jBar_external=self.jBar_external,
            escape_probability=self.escape_probability,
            lambda_star=self.lambda_star,
            lambda_operator=self.lambda_operator,
            inverted=self.inverted,
            metadata={**self.metadata, "ali": True,
                      "ali_clipped": int(np.count_nonzero(clipped)),
                      "ali_clip_depth": depth},
            ali_lambda_star=lam,
        )

    @property
    def ntransition(self):
        return self.jBar.shape[1]


def _optional(values):
    return None if values is None else np.ascontiguousarray(values, dtype=np.float64)
