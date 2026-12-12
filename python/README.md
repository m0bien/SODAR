# SODAR in Python

A sound radar that uses the PC speaker and microphone. It plays chirps at 8–16 kHz, records the
echoes, and shows a range-Doppler map with detected moving targets. It is a Python rewrite of the
MATLAB work in `../matlab`.

## Setup (once)

```powershell
cd SODAR\python
python -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install -e .
```

## Use

```powershell
.venv\Scripts\python -m sodar info                 # settings and what they give (resolution, max range, max speed)
.venv\Scripts\python -m sodar simulate --show      # simulated scene, no hardware
.venv\Scripts\python -m sodar devices              # list audio devices
.venv\Scripts\python -m sodar live -v              # live radar with tracking; press Stop (or close the window) to end
.venv\Scripts\python -m sodar live -vv             # same, and print every raw detection
.venv\Scripts\python -m sodar live --no-tracking   # circle every raw detection instead of confirmed targets
.venv\Scripts\python -m sodar live --blocking       # older mode: one CPI at a time, about 1 fps
.venv\Scripts\python -m sodar capture out\a.npz    # record one CPI for offline work
.venv\Scripts\python -m sodar replay out\a.npz --show
```

You can change the settings on the command line, for example `--waveform fmcw`, `--f-start 10000 --f-stop 18000`,
`--pulses 64`, `--mic-distance 0.35` or `--device 1,4` (input,output).

**Audio path.** Live mode and `capture` open the mic and speaker through WASAPI in exclusive mode
(`--api wasapi`, the default). The normal Windows path (`--api mme`) passes the mic through Windows voice
processing (echo cancellation, noise suppression). That processing treats the chirps as speaker echo and
silences them about 3 s after start: on this PC the mic dropped to -97 dBFS and range zero jumped
around, so Tx and Rx looked out of sync. If WASAPI cannot open, SODAR falls back to MME and prints a
warning; then turn off *Audio enhancements* for the microphone in Windows Sound settings. While SODAR
runs, exclusive mode keeps other apps from using the monitor speaker. If the direct path stays below
8 dB for more than 1 s, the plot title shows **NO DIRECT PATH** and a warning is printed.

**Devices.** SODAR uses the Windows default mic and speaker, but skips headphones, headsets and Bluetooth
devices, because the mic cannot hear them. Devices are recognised by name, so a Bluetooth speaker with an
unusual name can slip through. To choose yourself: `--device "Logitech WASAPI,CR270BU WASAPI"`. Names are safer
than numbers, which change when a device connects. The `audio:` line at start shows what is in use.

**Set `--mic-distance`** to the real speaker-to-mic distance in metres. Range zero is calibrated from the
direct sound path, so this value shifts every range reading.

Default settings (`sodar info`): 2.2 cm range resolution, 2.3 m maximum range, ±0.54 m/s maximum speed,
3.4 cm/s speed resolution, about 0.43 s per measurement (CPI).

### Live mode

The speaker plays the pulse train without gaps through one full-duplex audio stream (`stream.py`). The mic
samples go into a ring buffer. Each display frame processes the most recent 0.43 s CPI, so successive CPIs
overlap and the picture refreshes at about 30 fps. Processing takes about 5 ms and drawing about 21 ms,
because only the changing parts are redrawn. The colour scale is fixed at dB above the noise floor, so the
picture does not flicker. On this PC (monitor speaker and webcam mic) it ran at 31 fps with no audio dropouts.

### Target confirmation (`tracking.py`)

Raw detections are drawn as small white crosses. A **target** (red circle, id, range and trail) is shown only
once its detections have lasted **one CPI + 0.5 s (about 0.93 s)** and it was detected in at least 60% of the
frames in that time. Because frames overlap, an event lasting D seconds stays visible for D + 0.43 s, so
counting frames would confirm a click or a cough. Counting time does not. Movements shorter than 0.5 s are
never reported.

Unconfirmed detections are linked frame to frame by nearest neighbour inside a narrow gate (±10 cm, ±0.12 m/s).

**One target per person.** Head, body and legs echo separately. A confirmed target takes every detection within
±35 cm and ±0.25 m/s as its own, and absorbs other tracks there. Two people closer than that, moving alike,
show as one target. Reflections via a wall can still appear as a second target further away.

**Ghosts.** A person's reflections off walls and furniture look like weaker targets moving the same way. Echoes more
than 10 dB below the strongest one moving in that direction are ignored (`weak_echo_db`). This can hide
a second person who reflects weakly and moves the same way; try `--set weak_echo_db=20` on a recording.

**Turning round.** The radar is blind near zero speed, so a target vanishes as it turns. It is kept for 1.5 s,
its predicted motion slows to a stop, and it accepts a nearby detection in any direction, keeping its id. The
cost: a target that really leaves stays on screen about 1 s longer, and people crossing closely can swap ids.

Settings are in `TrackerConfig`.

## Record and replay (`recording.py`)

```powershell
.venv\Scripts\python -m sodar live -v --record --note "walking in and out"    # saved in recordings\
.venv\Scripts\python -m sodar replay recordings\NAME.wav                      # watch it again
.venv\Scripts\python -m sodar replay recordings\NAME.wav --fast --set cfar_pfa=1e-8 --set coast_s=2
.venv\Scripts\python -m sodar replay recordings\NAME.wav --fast --tracks out\tracks.csv
```

A recording is a 24-bit WAV with all mic channels plus a JSON file with the radar settings; keep the two together.
It takes about 17 MB a minute. Replay steps through the file at a fixed rate, so the same file and settings always
give the same result. `--set` changes detection and tracker settings. The waveform cannot change: it was already played.

**Privacy.** Sound well below the chirps (under 6 kHz by default) is filtered out before saving, so speech should not
be intelligible. `--keep-speech` turns this off, and chirps starting at a low frequency weaken it. `recordings/` and
`*.wav` are kept out of Git.

## Add-on: position across the room (`sodar_angle`, experimental)

A separate package next to `sodar`. The base radar does not import it and works the same without it.

With two speakers and one mic, each speaker gives its own range to a target (speaker -> target -> mic). A
target off to one side is nearer one speaker, so the two ranges differ, and together with the geometry they
give the target's position. The left speaker plays 8-12 kHz and the right 12-16 kHz at the same time; the
mic separates them by frequency.

```
python -m sodar_angle info
python -m sodar_angle live --spacing 0.52 --mic-offset 0.08 --amplitude 0.2 --device "Logitech WASAPI,Realtek WASAPI"
python -m sodar_angle live ... --record          # replay with: python -m sodar_angle replay FILE
```

`--spacing` is the distance between the speakers and `--mic-offset` how far the mic sits behind the middle of
the line between them (measure once with a tape). A second window shows the room from above.

Costs: range resolution 4.3 cm per speaker (half the band each); pairing fails above about 0.46 m/s.
Status: forward distance is good, but across position was about 2.7 times too large in the first walks
(50 cm sideways read as about 1.3 m). Not calibrated yet; a test at taped positions is the next step.

It uses three extension points of the base radar, which other add-ons can use too:

- `stream.AudioStreamer(transmit=...)`: play any PRI, on one or more output channels;
- `cli.run_live(args, cfg, view, proc=..., transmit=..., on_frame=..., meta=...)`: the live loop with any
  processor that has `push()` and `latest()`, a callback per frame, and extra data stored with a recording;
- `extra` dicts on `Detection` and `stream.Frame` (`Frame.extra["direct_path_db"]` feeds the watchdog).

A recording whose JSON names an `addon` is refused by `python -m sodar replay` with a hint to use the add-on.

## How it works

Range zero: several copies of the chirp can reach the mic almost equally strong. In live mode the first 30 frames
vote for one, and range zero stays on it (following clock drift) while it is within 6 dB of the strongest. After
an audio slip it takes about 1 s to move.

```
speaker ── LFM pulse every PRI ──► room ──► microphone
                                              │
  matched filter (analytic, Hann-weighted reference)
  find the direct speaker→mic path (the earliest strong arrival); it marks range zero and the device latency
  find it again in every pulse, to a fraction of a sample, and align each pulse on it
                                            ← removes clock drift between separate speaker and mic devices
  divide each pulse by its direct path      ← removes mic auto-gain and phase drift
  subtract the mean over pulses             ← removes everything static (walls, desk, direct path)
  FFT over pulses                           → range-Doppler map
  2-D CA-CFAR, skipping speeds within 1 bin of zero → detections
```

Code in `src/sodar/`:

| File | Contents |
|---|---|
| `config.py` | all settings and derived quantities |
| `waveforms.py` | LFM, FMCW and noise waveforms |
| `simulate.py` | simulated scene |
| `processing.py` | processing chain |
| `detection.py` | CFAR detection |
| `audio.py` | synchronised play and record of one CPI (`capture`, `live --blocking`) |
| `stream.py` | continuous duplex stream, ring buffer and sliding-window processing for live mode |
| `recording.py` | recording sessions and replaying them |
| `tracking.py` | links detections over time and confirms targets |
| `plotting.py` | live plot |
| `cli.py` | command line |

## Tests

```powershell
.venv\Scripts\python -m pytest
```

The tests use the simulator. They check:
- device latency is recovered, including latency longer than one PRI
- range and speed accuracy for all three waveforms
- static clutter is removed
- receding targets read as positive speed and approaching targets as negative
- the speed of sound follows the temperature setting
- false alarms on an empty scene stay rare
- removal of mic gain drift
- tracking of clock drift between speaker and mic
- the lost-signal warning threshold separates a mic that hears the speaker from one that does not
- range zero is the earliest arrival even when a second path is louder
- streaming with random chunk sizes, following drift, and relocking after an audio dropout
- recording: samples and settings survive saving, low-frequency sound is removed, and replays repeat exactly
- tracking: several echoes of one person make one target, which keeps its id when it turns round
- tracking: steady targets confirm with one id; random false alarms and events shorter than 0.5 s never do
- end to end (stream + tracker): a walking target is confirmed, while a 0.3 s moving reflector and a click
  produce raw detections but are never confirmed

## Known limitations (next round)

- **Range migration.** A target moving at 0.3 m/s crosses several range cells within one CPI. This smears
  its peak, and with the noise waveform it biases speed about 20% low. Keystone processing is the fix.
- **FMCW ghost.** The FMCW waveform can show a weak ghost (about 10 dB below the target) because the sweep restarts every PRI.
- **Speed limit.** The maximum speed is ±0.54 m/s, so a fast hand wave aliases. Use a shorter `--pri` (shorter max range) to raise it.
- **Separate devices.** On this PC the monitor speaker and webcam mic clocks differ by about 106 ppm, which moves
  every echo about 5 samples per second. Per-pulse alignment tracks this; a speaker and mic on the same sound card would avoid it.
- **Weak direct path.** The direct path is only about 14–19 dB above the room reverberation, and a second arrival
  (probably the monitor's other speaker) is almost as strong. Range zero wobbles by about ±2 cm between frames.
  A mic placed about 10 cm in front of one speaker would give a clean direct path.
- **Slow to confirm.** A real target appears about 0.93 s after it starts moving, and brief gestures (under 0.5 s)
  are not reported. Lower `min_event_s` in `TrackerConfig` for faster but less certain confirmation.
- **Accuracy not yet measured.** Walking is tracked on the hardware, but not yet compared with measured positions.
