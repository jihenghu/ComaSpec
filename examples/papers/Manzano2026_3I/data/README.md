# ALMA Band 6 spectrum of 3I/ATLAS, 4 November 2025

The spectrum at the nucleus of the interstellar comet 3I/ATLAS from the ALMA Compact Array (ACA)
observation of 4 November 2025 that Salazar Manzano et al. (2026, *Nature Astronomy*) analyse.
The notebook in `..` reads only these files. This folder may later move to its own repository
that is cloned into this place.

| file | content |
|---|---|
| `band6_nov4_spw28.txt` | spectral window 28: frequency [GHz], flux density [Jy/beam]; holds HDO 2_11–2_12 and CH3OH 5_K–4_K up to 241.794 GHz |
| `band6_nov4_spw30.txt` | spectral window 30, same columns; CH3OH 5_K–4_K from 241.737 GHz |
| `band6_nov4.json` | date, distances, nucleus position, restoring beam, channels and noise of both windows |
| `prepare_data.py` | the script that wrote the three files from the image cubes |

## Source

ALMA project 2025.A.00002.T (ADS/JAO.ALMA#2025.A.00002.T), Band 6 execution block of
4 November 2025, ACA. The raw data were restored with the ALMA pipeline and imaged with CASA
`tclean` as the paper describes: natural weighting, an 8″ circular mask on the nucleus, a stop
threshold of 2 × the channel rms, continuum subtracted in the uv plane, primary-beam corrected.
The channel grid and the spectral frame (the comet's rest frame) are those of the pipeline products.

```bash
python prepare_data.py /path/to/casa_nov4      # reads nov4.b6.spw{28,30}.cube.natural.pbcor.fits
```

## Processing

* **Nucleus pixel.** The CH3OH emission of window 30, summed over the channels above 3 σ, is fitted
  with a beam-sized Gaussian; the pixel nearest its centre (5.27″ east, 0.83″ south of the phase
  centre, the ephemeris position) is the nucleus. Both windows use that pixel.
* **Spectrum.** The values of that pixel in every channel, sorted by frequency. A pixel of a
  deconvolved image is in Jy per restoring beam and already holds the flux integrated over the beam.
* **Noise.** 1.4826 × the median absolute deviation of each whole window (22 and 24 mJy/beam;
  the paper quotes 21 mJy/beam).
* **Channels.** 244.17 kHz, 1907 and 1908 channels. The response, a Hanning taper with two native
  channels averaged, is assumed: neither the paper nor the cube headers record it.
