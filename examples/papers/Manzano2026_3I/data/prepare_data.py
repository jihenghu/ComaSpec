"""Nucleus-pixel Band 6 spectra of 3I/ATLAS on 4 Nov 2025, from the ALMA image cubes.

Reads the two primary-beam-corrected cubes of the Band 6 execution block
(ADS/JAO.ALMA#2025.A.00002.T, ACA, spectral windows 28 and 30), imaged with
natural weighting as in Salazar Manzano et al. (2026), and writes the spectrum
of the pixel on the nucleus:

    band6_nov4_spw28.txt   HDO 2_11-2_12 at 241.5616 GHz and CH3OH 5_K-4_K up to 241.794 GHz
                           (the lines at 241.700, 241.767 and 241.791 GHz)
    band6_nov4_spw30.txt   CH3OH 5_K-4_K, 241.74-241.92 GHz
    band6_nov4.json        geometry, beam, channel and noise of both windows

The nucleus is the pixel nearest the centroid of a Gaussian, of the size of the
beam, fitted to the map of the CH3OH emission (spw 30) summed over the channels
above 3 sigma. Both windows use that pixel. The noise is 1.4826 x the median
absolute deviation of the whole spectrum.

    python prepare_data.py /path/to/casa_nov4

The cubes are not in this repository (70 MB each); the three output files are.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
C = 299792458.0


def read_fits(path):
    """Header (as a dict) and data cube (channel, y, x) of a simple FITS image, with numpy only."""

    header, nblock = {}, 0
    with open(path, "rb") as fh:
        done = False
        while not done:
            block = fh.read(2880)
            nblock += 1
            for i in range(0, 2880, 80):
                card = block[i:i + 80].decode("ascii")
                key = card[:8].strip()
                if key == "END":
                    done = True
                    break
                if card[8:10] != "= ":
                    continue
                raw = card[10:].strip()
                if raw.startswith("'"):
                    header[key] = raw.split("'")[1].strip()
                    continue
                raw = raw.split("/")[0].strip()
                for cast in (int, float):
                    try:
                        header[key] = cast(raw)
                        break
                    except ValueError:
                        continue
    shape = tuple(header[f"NAXIS{k}"] for k in range(header["NAXIS"], 0, -1))
    data = np.memmap(path, dtype=">f4", mode="r", offset=2880 * nblock, shape=shape)
    return header, np.asarray(data, dtype=np.float64).reshape(-1, header["NAXIS2"], header["NAXIS1"])


def read_cube(path):
    h, d = read_fits(path)
    nu = h["CRVAL3"] + (np.arange(h["NAXIS3"]) + 1 - h["CRPIX3"]) * h["CDELT3"]          # Hz
    east = -(np.arange(h["NAXIS1"]) + 1 - h["CRPIX1"]) * 3600 * abs(h["CDELT1"])         # arcsec
    north = (np.arange(h["NAXIS2"]) + 1 - h["CRPIX2"]) * 3600 * h["CDELT2"]
    return h, d, nu, east, north


def nucleus_pixel(d, east, north, fwhm, box=12.5):
    """(y, x) of the pixel nearest the Gaussian centroid of the 3-sigma-clipped line map."""

    with warnings.catch_warnings():                       # pixels outside the primary beam are NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(d, axis=0)
        sigma = 1.4826 * np.nanmedian(np.abs(d - med), axis=0)
    img = np.where(d > 3.0 * sigma[None], d, 0.0).sum(axis=0)
    img[np.isnan(sigma)] = np.nan
    E, N = np.meshgrid(east, north)
    ok = np.isfinite(img) & (np.abs(E) < box) & (np.abs(N) < box)
    s = fwhm / 2.3548
    j, i = np.unravel_index(np.nanargmax(np.where(ok, img, -np.inf)), img.shape)

    def residual(p):
        amp, e0, n0, base = p
        return (base + amp * np.exp(-((E - e0) ** 2 + (N - n0) ** 2) / (2 * s * s)) - img)[ok]

    e0, n0 = least_squares(residual, [img[j, i], E[j, i], N[j, i], 0.0]).x[1:3]
    return int(np.argmin(np.abs(north - n0))), int(np.argmin(np.abs(east - e0))), (float(e0), float(n0))


def main(cube_dir):
    cube_dir = Path(cube_dir)
    cubes = {spw: read_cube(cube_dir / f"nov4.b6.spw{spw}.cube.natural.pbcor.fits") for spw in (28, 30)}
    h, d, nu, east, north = cubes[30]
    j, i, (e0, n0) = nucleus_pixel(d, east, north, 3600 * np.sqrt(h["BMAJ"] * h["BMIN"]))
    print(f"nucleus: {e0:+.2f}\" E, {n0:+.2f}\" N of the phase centre -> pixel (y, x) = ({j}, {i})")

    meta = {
        "target": "3I/ATLAS (C/2025 N1)",
        "date": "2025-11-04",
        "project": "ADS/JAO.ALMA#2025.A.00002.T, Atacama Compact Array, Band 6",
        "heliocentric_distance_au": 1.37,
        "geocentric_distance_au": 2.24,
        "nucleus_offset_arcsec": {"east": round(e0, 2), "north": round(n0, 2)},
        "nucleus_pixel_yx": [j, i],
        "imaging": "tclean, natural weighting, 8-arcsec circular mask on the nucleus, threshold 2 x RMS, "
                   "continuum subtracted in the uv plane, primary-beam corrected",
        "channel_average": 2,
        "window_function": "hanning",
        "flux_unit": "Jy/beam",
        "windows": {},
    }
    for spw, (h, d, nu, _, _) in cubes.items():
        y = d[:, j, i]
        order = np.argsort(nu)
        nu, y = nu[order], y[order]
        sigma = float(1.4826 * np.median(np.abs(y - np.median(y))))
        name = f"band6_nov4_spw{spw}.txt"
        np.savetxt(HERE / name, np.column_stack([nu / 1e9, y]), fmt=["%.12f", "%.6e"],
                   header="3I/ATLAS, ALMA ACA Band 6, 4 Nov 2025, nucleus pixel, spw " + str(spw) + "\n"
                          "frequency in the comet frame [GHz]   flux density [Jy/beam]")
        meta["windows"][f"spw{spw}"] = {
            "file": name,
            "nchan": int(nu.size),
            "frequency_GHz": [round(nu[0] / 1e9, 6), round(nu[-1] / 1e9, 6)],
            "channel_width_kHz": round(abs(h["CDELT3"]) / 1e3, 4),
            "beam_arcsec": [round(3600 * h["BMAJ"], 3), round(3600 * h["BMIN"], 3)],
            "beam_pa_deg": round(h["BPA"], 2),
            "rms_Jy_per_beam": round(sigma, 5),
            "frame": h.get("SPECSYS", ""),
        }
        print(f"{name}: {nu.size} channels, {nu[0] / 1e9:.6f}-{nu[-1] / 1e9:.6f} GHz, "
              f"beam {3600 * h['BMAJ']:.2f}\" x {3600 * h['BMIN']:.2f}\", rms {1e3 * sigma:.1f} mJy/beam")
    (HERE / "band6_nov4.json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "casa_nov4")
