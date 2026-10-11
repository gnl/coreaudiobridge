# coreaudiobridge

Drift-corrected, real-time audio bridge between CoreAudio devices on macOS. It connects an
"aux" device (Bluetooth headphones, a USB interface, a mic, another virtual device) to your
existing setup (e.g. BlackHole devices feeding a mixer), in one or both directions, at whatever
sample rates each device runs.

```
send:    --send-from device  ->  aux device (--aux or --aux-to)
return:  aux device (--aux or --aux-from)  ->  --return-to device
```

Each direction resamples between the two devices' rates and keeps nudging the ratio by a few ppm,
so the buffer between the two independent clocks stays a fixed size: no creeping latency, no
periodic clicks. Devices are always opened at their current sample rate and format; it never
changes a device's settings.

## Build and install

```sh
brew install rustup && rustup-init -y   # once, if you don't have Rust
cargo install --path coreaudiobridge    # optimized binary in ~/.cargo/bin/coreaudiobridge
```

Run it from a terminal app that has Microphone permission (System Settings → Privacy &
Security → Microphone); input devices deliver silence without it.

## Use

```sh
coreaudiobridge --list

# Bluetooth headset both ways
coreaudiobridge --aux "FiiO BTR3" --send-from "BlackHole-D-7-8 2ch" --return-to "BlackHole-C-5-6 2ch"

# Headphones and a separate mic
coreaudiobridge --aux-to "USB Interface" --aux-from "USB Mic" --send-from "BlackHole 16ch" --send-ch 3,4 --return-to "BlackHole 2ch"

# Just capture a device into BlackHole
coreaudiobridge --aux-from "USB Mic" --return-to "BlackHole 2ch"
```

Devices are a name (case-insensitive substring) or a number from `--list` (pinned to that
device's name at startup). Two devices with the exact same name can't be told apart and are
reported as an error. `--aux` sets the aux device for both directions; `--aux-to` and
`--aux-from` set them separately and can't be combined with `--aux`. Every configured device is
checked at startup (channels, direction); devices that aren't connected yet are waited for
quietly ("waiting for … to appear" is logged once) and picked up as soon as CoreAudio reports
them. A device that's listed but has no channels yet (still connecting) is retried every
250 ms until it's ready; a device that refuses to open is retried every 3 s.

**Modes.** With both directions configured there are two modes, switchable while running:
one-way (send only) and two-way (send + return). Keys: `1` = one-way, `2` = two-way,
space = toggle; or from a hotkey app, `pkill -USR1 -x coreaudiobridge`. `--start 2` starts
in two-way mode. With only one direction configured, it just runs, and the mode options are
refused.

**Channels.** `--send-ch`, `--aux-to-ch`, `--aux-from-ch` and `--return-ch` all default to `1,2`
(and are refused for a direction that isn't configured). A mono device (most mics, or a
Bluetooth headset in its call profile) uses channel 1 whatever was asked; asking a
multi-channel device for channels it doesn't have is an error. Mapping between the two sides:
the same count maps 1:1, one channel is copied to all, and several channels into one are
averaged. Other combinations (e.g. 3 → 2) are refused at startup as ambiguous.

**Bluetooth.** Opening a Bluetooth device's mic switches the whole device to its call profile:
mono, 16 kHz, lower quality. Whenever the return direction runs from a Bluetooth `--aux` /
`--aux-from` (two-way mode, or a return-only setup), the mic is held open and the switch is
awaited before anything connects. Leaving two-way mode releases it and, if the send direction
plays into that same device, waits for the music profile. If audio stops flowing during
two-way, the hold is restarted along with everything else (a hold can die without its device
disappearing), so the restart may take one trip through the music profile. Non-Bluetooth
devices skip all of this.
Limits: Bluetooth is recognised from the device's transport type, so a headset wrapped in an
aggregate device isn't (use it directly); and a Bluetooth mic used as `--send-from` gets no
profile handling (you'll get a note at startup; use it as `--aux`/`--aux-from` instead).

**Other options.** Ctrl-C quits (a second Ctrl-C force-quits, still restoring the terminal).
`-v` prints levels, buffer and drift every 5 s, plus the buffer size each device accepted.
`--tone` sends a 440 Hz test tone instead of the send audio. `--blocksize` (16-4096, default
128) and `--latency-ms` (default 8; 0 = the smallest safe buffer) trade latency for headroom.
`coreaudiobridge --help` for everything.

## Design notes

- Audio callbacks never allocate, lock or wait (tested with `assert_no_alloc`); the two sides
  share only atomics and a lock-free ring buffer. One caveat outside this code: the
  coreaudio-rs glue around each callback reallocates its input buffer if CoreAudio ever changes
  the callback size mid-stream; rare, and at worst a one-off glitch.
- Resampling is a sinc resampler with a long filter when both sides run at 44.1 kHz or more
  (flat to ~20.9 kHz) and a shorter, lower-latency one otherwise.
- If a device in use disappears (switched off, unplugged), the bridge stops, waits quietly for
  it to come back, and resumes. It checks on every CoreAudio device-list notification, because
  CoreAudio can keep a stream running after its device is gone. A watchdog also rebuilds
  everything if audio stops flowing.
- Waiting is event-driven, with no polling: CoreAudio notifies the program when devices are
  added or removed and when a watched device's sample rate changes (that's how Bluetooth
  profile switches are detected), and keys and signals wake it directly. Waiting for a device
  costs no wake-ups at all; while running, the watchdog checks once a second that audio is
  still flowing, since audio stopping doesn't always come with a notification. `-v` logs every notification, e.g.
  `(CoreAudio: device list changed)`. If a device connects or disconnects and no such line
  appears, notifications aren't reaching the program, and it won't notice; please report that,
  with the macOS version.

## Layout

- `src/bridge.rs` – the real-time core: channel mapping, resampler, drift controller, lock-free
  FIFO, plus simulation tests (`cargo test --release`)
- `src/backend/mac.rs` – CoreAudio (AUHAL) device access, plus tests against the real CoreAudio
  that run with `cargo test --release` on a Mac. They need a BlackHole device installed and
  write into it for about a second (silence, or an inaudible -100 dBFS signal).
- `src/backend/fake.rs` – simulated devices and notifications, used off-macOS for testing
  (`FAKE_BT_APPEARS_AFTER=<s>` delays the fake headset, `FAKE_BT_OFF=<from>-<to>` switches it
  off for a while, `FAKE_LOG_QUERIES=1` logs device queries)
- `src/main.rs` – command line, one-way/two-way switching, Bluetooth handling, watchdog, keys
  and signals
