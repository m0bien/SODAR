# SODAR — Sound Radar

An acoustic radar that uses a PC speaker and microphone to detect nearby objects.
It uses FMCW, noise and LFM waveforms across roughly 300 Hz–18 kHz, has a maximum range of about 2 m,
and shows a range-Doppler map.

| Folder | What's inside |
|---|---|
| `python/` | **Current version (v0.4, Dec 2026).** Live radar at about 30 fps with target tracking, simulator, tests. See `python/README.md` |
| `matlab/` | My MATLAB work. `SODARver2.m` (phase II main), `SODAR_TX.m` (waveform transmitter), `SODAR_FMCW.m`, `SODAR_MMF.m`, `AudioRadar.m`, `RxMicResponse.m`, `SODAR.mlapp` (App Designer GUI) with `SODAR_exported.m`, and the test data `FMCWwaveform.csv` and `mcchirp.mat` |
| `matlab/simulation/` | `sodar_equation.m` (range equation) and `air_absorption.m` (not in Git) |
| `docs/` (not in Git) | Feasibility Study v1.1 (2015), SODAR CW write-up and concept slides |
| `references/` (not in Git) | Papers (HRM applications) |
| `renzym-app-v0.5/` (not in Git) | Renzym's delivery: the MATLAB code converted to C++, plus a Windows 10 UWP app with source, installer, demo video and test vector. Built with VS2015. See its `readme.txt` |

## Ideas to improve later
- Keystone (range-migration) correction for fast targets
- Gesture / breathing detection on top of the range-Doppler map
- Port the range equation (`matlab/simulation/sodar_equation.m`) with indoor settings to predict detection range
