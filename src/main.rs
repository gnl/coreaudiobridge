//! coreaudiobridge: drift-corrected, real-time audio bridge between CoreAudio devices.
//!
//!   send:    --send-from device  ->  aux device (--aux / --aux-to)
//!   return:  aux device (--aux / --aux-from)  ->  --return-to device
//!
//! Each direction resamples between the two devices' rates and keeps nudging the ratio by a few
//! ppm so the buffer between the two clocks stays a fixed size. With both directions configured
//! there are two modes, switchable while running: one-way (send only) and two-way (send + return).
//! Bluetooth aux devices get special handling, because opening a Bluetooth mic switches the whole
//! device to its call profile.

mod backend;
mod bridge;

use std::io::{IsTerminal, Read};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use clap::{Parser, ValueEnum};

use backend::{DeviceInfo, Stream, Watch, devices, open_input, open_output, watch_devices, watch_rate};
use bridge::{InputSide, OutputSide, Shared, bridge, mappable, now_ms};

const STALL_MS: u64 = 2500; // no callbacks for this long -> rebuild everything
const REPORT: Duration = Duration::from_secs(5); // status / glitch report interval
const GRACE: Duration = Duration::from_secs(3); // glitches right after a (re)start are just streams settling
const SWITCH_MARGIN: Duration = Duration::from_millis(500); // extra wait after a Bluetooth profile switch
// While running, the watchdog looks this often. It's the only timed wake-up: everything else
// (keys, signals, CoreAudio notifications) wakes the control loop directly.
const CHECK: Duration = Duration::from_millis(250);
// Retrying a device that's there but not ready (still connecting): that state is short and each
// try is one device lookup, so retry briskly. Anything that actually failed (e.g. a device that
// wouldn't open) is retried slowly, so a Bluetooth mic that keeps failing doesn't flap its profile.
const RETRY_NOT_READY: Duration = Duration::from_millis(250);
const RETRY_FAILED: Duration = Duration::from_secs(3);

const AFTER_HELP: &str = "\
Directions:
  send    --send-from device  ->  aux device (--aux or --aux-to)
  return  aux device (--aux or --aux-from)  ->  --return-to device
With both directions configured there are two modes, switchable while running:
  one-way  send only
  two-way  send + return
Keys in the terminal: 1 = one-way, 2 = two-way, space = toggle.
Or toggle from a hotkey app with:  pkill -USR1 -x coreaudiobridge
With only one direction configured, that direction just runs (one-way).

Channels (all default to 1,2): a mono device (most mics, or a Bluetooth headset in its call
profile) uses channel 1 whatever was asked. Mapping: same count = 1:1, one -> many = copied,
many -> one = averaged; other combinations are refused.

Bluetooth: opening a Bluetooth device's mic switches the whole device to its call profile
(lower quality, mono). Whenever the return direction runs from a Bluetooth --aux/--aux-from,
the mic is held open and the switch awaited before connecting. Leaving two-way mode releases
it, and waits for the music profile if the send direction plays into that same device.

Examples:
  coreaudiobridge --list
  coreaudiobridge --aux \"FiiO BTR3\" --send-from \"BlackHole-D-7-8 2ch\" --return-to \"BlackHole-C-5-6 2ch\"
  coreaudiobridge --aux-from \"USB Mic\" --return-to \"BlackHole 2ch\"";

/// 1-based channel list on the command line ("3,4"), stored 0-based.
#[derive(Clone, Debug)]
struct Chans(Vec<usize>);

impl FromStr for Chans {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        s.split(',')
            .map(|c| match c.trim().parse::<usize>() {
                Ok(n) if n >= 1 => Ok(n - 1),
                _ => Err(format!("channels are 1-based numbers like \"1,2\", got {s:?}")),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Chans)
    }
}

const STEREO: [usize; 2] = [0, 1]; // the default for every channel option

fn show_ch(chans: &[usize]) -> String {
    chans.iter().map(|c| (c + 1).to_string()).collect::<Vec<_>>().join(",")
}

/// On the command line these are `1` and `2`, matching the keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Mode {
    /// one-way: send only
    #[value(name = "1")]
    OneWay,
    /// two-way: send + return
    #[value(name = "2")]
    TwoWay,
}

#[derive(Parser, Debug)]
#[command(version, about = "Drift-corrected, real-time audio bridge between CoreAudio devices", after_help = AFTER_HELP)]
struct Cli {
    /// List audio devices and exit
    #[arg(long)]
    list: bool,
    /// Aux device for both directions: name (substring, case-insensitive) or number from --list
    #[arg(long, conflicts_with_all = ["aux_to", "aux_from"])]
    aux: Option<String>,
    /// Aux device the return direction captures from (instead of --aux)
    #[arg(long)]
    aux_from: Option<String>,
    /// Channels of the aux device to capture the return direction from [default: 1,2]
    #[arg(long)]
    aux_from_ch: Option<Chans>,
    /// Aux device the send direction plays into (instead of --aux)
    #[arg(long)]
    aux_to: Option<String>,
    /// Channels of the aux device to play the send direction into [default: 1,2]
    #[arg(long)]
    aux_to_ch: Option<Chans>,
    /// Device whose audio is sent to the aux device
    #[arg(long)]
    send_from: Option<String>,
    /// Channels of --send-from to take [default: 1,2]
    #[arg(long)]
    send_ch: Option<Chans>,
    /// Device the aux device's audio is returned to
    #[arg(long)]
    return_to: Option<String>,
    /// Channels of --return-to to write the return direction to [default: 1,2]
    #[arg(long)]
    return_ch: Option<Chans>,
    /// Buffer between the two clocks, per direction, in ms; raised automatically if the
    /// devices' chunk sizes need more
    #[arg(long, default_value_t = 4.0, value_parser = bounded(0.0, 1000.0))]
    latency_ms: f64,
    /// Frames per callback (16-4096); devices that can't go that low use their own minimum
    /// (-v shows what each device accepted)
    #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(u32).range(16..=4096))]
    blocksize: u32,
    /// Max seconds to wait for a Bluetooth device to switch profiles; usually much less is needed
    #[arg(long, default_value_t = 4.0, value_parser = bounded(0.0, 60.0))]
    settle: f64,
    /// Mode to start in when both directions are configured: 1 = one-way, 2 = two-way [default: 1]
    #[arg(long, value_enum)]
    start: Option<Mode>,
    /// Don't read 1/2/space from the terminal
    #[arg(long)]
    no_keys: bool,
    /// Send a 440 Hz test tone to the aux device instead of the --send-from audio
    #[arg(long)]
    tone: bool,
    /// Print levels, buffer and drift status every 5 s
    #[arg(short, long)]
    verbose: bool,
}

impl Cli {
    /// Check the combination of options, and fold --aux into --aux-to / --aux-from.
    fn normalize(&mut self) -> Result<()> {
        if self.send_from.is_none() && self.return_to.is_none() {
            bail!("nothing to do: give --send-from and/or --return-to");
        }
        if self.aux_to.is_some() && self.send_from.is_none() {
            bail!("--aux-to is only used with --send-from");
        }
        if self.aux_from.is_some() && self.return_to.is_none() {
            bail!("--aux-from is only used with --return-to");
        }
        if self.tone && self.send_from.is_none() {
            bail!("--tone replaces the send direction's audio, so it needs --send-from");
        }
        if let Some(aux) = self.aux.take() {
            if self.send_from.is_some() {
                self.aux_to = Some(aux.clone());
            }
            if self.return_to.is_some() {
                self.aux_from = Some(aux);
            }
        }
        if self.send_from.is_some() && self.aux_to.is_none() {
            bail!("--send-from needs --aux or --aux-to");
        }
        if self.return_to.is_some() && self.aux_from.is_none() {
            bail!("--return-to needs --aux or --aux-from");
        }
        if self.send_from.is_none() && (self.send_ch.is_some() || self.aux_to_ch.is_some()) {
            bail!("--send-ch and --aux-to-ch are only used with --send-from");
        }
        if self.return_to.is_none() && (self.aux_from_ch.is_some() || self.return_ch.is_some()) {
            bail!("--aux-from-ch and --return-ch are only used with --return-to");
        }
        if self.start.is_some() && !self.both_directions() {
            bail!("--start only applies with both directions (--send-from and --return-to)");
        }
        // A mono device falling back to channel 1 always maps, so checking the requested counts
        // here means a mapping can never fail later, e.g. only when switching modes.
        for (direction, from, to, from_opt, to_opt) in [
            ("send", self.send_ch(), self.aux_to_ch(), "--send-ch", "--aux-to-ch"),
            ("return", self.aux_from_ch(), self.return_ch(), "--aux-from-ch", "--return-ch"),
        ] {
            if !mappable(from.len(), to.len()) {
                bail!(
                    "{direction}: can't map {} channels ({from_opt}) onto {} ({to_opt}); \
                     use the same number on both sides, or 1 on either side",
                    from.len(),
                    to.len()
                );
            }
        }
        Ok(())
    }

    fn send_ch(&self) -> &[usize] {
        self.send_ch.as_ref().map_or(&STEREO, |c| &c.0)
    }
    fn aux_to_ch(&self) -> &[usize] {
        self.aux_to_ch.as_ref().map_or(&STEREO, |c| &c.0)
    }
    fn aux_from_ch(&self) -> &[usize] {
        self.aux_from_ch.as_ref().map_or(&STEREO, |c| &c.0)
    }
    fn return_ch(&self) -> &[usize] {
        self.return_ch.as_ref().map_or(&STEREO, |c| &c.0)
    }

    fn both_directions(&self) -> bool {
        self.send_from.is_some() && self.return_to.is_some()
    }
}

/// clap parser for a number within [lo, hi] (also rejects NaN and infinity).
fn bounded(lo: f64, hi: f64) -> impl Fn(&str) -> Result<f64, String> + Clone + Send + Sync + 'static {
    move |s| match s.parse::<f64>() {
        Ok(v) if (lo..=hi).contains(&v) => Ok(v),
        _ => Err(format!("expected a number from {lo} to {hi}")),
    }
}

fn log(msg: impl AsRef<str>) {
    use std::io::Write;
    // Not println!: that panics if stdout is a closed pipe, and this also runs in CoreAudio
    // notification blocks.
    let _ = writeln!(std::io::stdout().lock(), "{} {}", chrono::Local::now().format("%H:%M:%S"), msg.as_ref());
}

fn dbfs(peak: f32) -> String {
    if peak < 1e-6 { "  silent".into() } else { format!("{:5.1} dBFS", 20.0 * peak.log10()) }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dir {
    In,
    Out,
}

impl Dir {
    fn channels(self, d: &DeviceInfo) -> usize {
        if self == Dir::In { d.in_ch } else { d.out_ch }
    }
    fn kind(self) -> &'static str {
        if self == Dir::In { "input" } else { "output" }
    }
}

/// Why `start` failed: a device that isn't there yet is waited for (until CoreAudio reports a
/// change); one that's there but not ready is retried quickly; one that failed to open (or another
/// passing problem) is retried slowly; a bad argument ends the program.
enum StartError {
    Absent(anyhow::Error),
    NotReady(anyhow::Error),
    Retry(anyhow::Error),
    Fatal(anyhow::Error),
}

impl StartError {
    fn into_inner(self) -> anyhow::Error {
        match self {
            StartError::Absent(e) | StartError::NotReady(e) | StartError::Retry(e) | StartError::Fatal(e) => e,
        }
    }
}

impl From<anyhow::Error> for StartError {
    fn from(e: anyhow::Error) -> Self {
        StartError::Retry(e)
    }
}

/// A lookup while running: an ambiguous name is waited out (retried) rather than ending the
/// program, since it can be a device briefly listed twice, or one plugged in mid-session.
/// At startup, `preflight` reports it as an error instead.
fn running(found: Result<DeviceInfo, StartError>) -> Result<DeviceInfo, StartError> {
    found.map_err(|e| match e {
        StartError::Fatal(e) => StartError::Retry(e),
        e => e,
    })
}

fn find_device(devs: &[DeviceInfo], spec: &str, dir: Dir) -> Result<DeviceInfo, StartError> {
    let kind = dir.kind();
    let spec_l = spec.to_lowercase();
    let cands: Vec<&DeviceInfo> =
        devs.iter().filter(|d| dir.channels(d) > 0 && d.name.to_lowercase().contains(&spec_l)).collect();
    let exact: Vec<&&DeviceInfo> = cands.iter().filter(|d| d.name.to_lowercase() == spec_l).collect();
    match exact.as_slice() {
        [d] => return Ok((**d).clone()),
        [] => {}
        _ => {
            return Err(StartError::Fatal(anyhow!(
                "there are several {kind} devices called {spec:?}, and devices can only be told apart by name; \
                 disconnect or rename one"
            )));
        }
    }
    match cands.as_slice() {
        [d] => Ok((*d).clone()),
        [] if devs.iter().any(|d| d.name.to_lowercase().contains(&spec_l)) => {
            // It's there but without channels this way: not ready yet (mid-connect, or switching
            // profiles), or the wrong device. CoreAudio won't send a device-list notification when
            // it becomes ready, so this is retried every RETRY_NOT_READY (preflight reports it at startup).
            Err(StartError::NotReady(anyhow!("{spec:?} has no {kind} channels (yet)")))
        }
        [] => Err(StartError::Absent(anyhow!("waiting for an {kind} device matching {spec:?} to appear"))),
        many => {
            let names: Vec<String> = many.iter().map(|d| format!("{:?}", d.name)).collect();
            Err(StartError::Fatal(anyhow!(
                "{spec:?} matches several {kind} devices ({}); be more specific or use the number from --list.",
                names.join(", ")
            )))
        }
    }
}

/// The channels to use on `dev`: as asked, or channel 1 alone if the device turns out to be mono
/// (a mic, or a Bluetooth headset in its call profile). Asking for channels a multi-channel
/// device doesn't have is an error, since that's almost certainly a typo.
fn pick_channels(dev: &DeviceInfo, dir: Dir, want: &[usize], what: &str) -> Result<Vec<usize>, StartError> {
    let have = dir.channels(dev);
    if want.iter().all(|&c| c < have) {
        Ok(want.to_vec())
    } else if have == 1 {
        Ok(vec![0])
    } else {
        Err(StartError::Fatal(anyhow!(
            "{what} {}: {:?} only has {have} {} channels",
            show_ch(want),
            dev.name,
            dir.kind()
        )))
    }
}

/// Current output rate of the device called `name` (fresh rescan); None if it isn't there or
/// is mid-reconfiguration (rate 0).
fn out_rate(name: &str) -> Option<f64> {
    let devs = devices().ok()?;
    find_device(&devs, name, Dir::Out).ok().map(|d| d.rate).filter(|&r| r > 0.0)
}

/// Channel list for the log, marking a mono fallback.
fn describe_ch(used: &[usize], asked: &[usize]) -> String {
    if used == asked { show_ch(used) } else { format!("{} (mono device)", show_ch(used)) }
}

/// Check every configured device once at startup, so mistakes show up now rather than the first
/// time a mode switch needs that device. Devices that aren't there yet are skipped (they may
/// connect later); a device that exists but lacks the needed direction is an error.
fn preflight(a: &Cli) -> Result<()> {
    let devs = devices()?;
    let checks = [
        (a.send_from.as_deref(), Dir::In, a.send_ch(), "--send-ch"),
        (a.aux_to.as_deref(), Dir::Out, a.aux_to_ch(), "--aux-to-ch"),
        (a.aux_from.as_deref(), Dir::In, a.aux_from_ch(), "--aux-from-ch"),
        (a.return_to.as_deref(), Dir::Out, a.return_ch(), "--return-ch"),
    ];
    for (spec, dir, chans, what) in checks {
        let Some(spec) = spec else { continue };
        match find_device(&devs, spec, dir) {
            Ok(dev) => {
                pick_channels(&dev, dir, chans, what).map_err(StartError::into_inner)?;
                if dir == Dir::In && dev.bluetooth && a.aux_from.as_deref() != Some(spec) {
                    log(format!(
                        "note: {} is a Bluetooth mic; opening it switches that device to its call profile. \
                         Use it as --aux/--aux-from to get that handled.",
                        dev.name
                    ));
                }
            }
            Err(StartError::Fatal(e)) => return Err(e),
            Err(StartError::NotReady(_)) => bail!("{spec:?} has no {} channels", dir.kind()),
            Err(StartError::Retry(e)) => return Err(e),
            Err(StartError::Absent(_)) => {} // may connect later
        }
    }
    Ok(())
}

/// Wrap the audio-thread halves so a bug in our processing can't take the process down: a panic
/// is caught, the stream goes silent, and the monitor restarts everything.
fn guarded_input(mut side: InputSide, sh: Arc<Shared>) -> backend::InputCallback {
    Box::new(move |data, ch| {
        if !sh.failed.load(Relaxed) && catch_unwind(AssertUnwindSafe(|| side.process(data, ch))).is_err() {
            sh.failed.store(true, Relaxed);
        }
    })
}

fn guarded_output(mut side: OutputSide, sh: Arc<Shared>) -> backend::OutputCallback {
    Box::new(move |out, ch| {
        if sh.failed.load(Relaxed) || catch_unwind(AssertUnwindSafe(|| side.process(out, ch))).is_err() {
            sh.failed.store(true, Relaxed);
            out.fill(0.0);
        }
    })
}

enum Exit {
    Switch,
    Fault,
    Gone, // a device we use disappeared
    Quit,
}

/// Counts everything the control loop reacts to: CoreAudio notifications (devices added or
/// removed, a watched device's sample rate changing), key presses and signals. Waiting code sleeps
/// until the count moves instead of polling. Whoever bumps it sets any flags first, so a waiter
/// that reads the count *before* checking the flags can't miss an event.
#[derive(Default)]
struct Changes {
    count: Mutex<u64>,
    cv: Condvar,
}

impl Changes {
    fn bump(&self) {
        *self.count.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        self.cv.notify_all();
    }
    fn seen(&self) -> u64 {
        *self.count.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Wait for the count to move past `seen`, for at most `timeout` (`None`: no limit); true if
    /// it moved.
    fn wait(&self, seen: u64, timeout: Option<Duration>) -> bool {
        let guard = self.count.lock().unwrap_or_else(|e| e.into_inner());
        let guard = match timeout {
            Some(t) => self.cv.wait_timeout_while(guard, t, |n| *n == seen).unwrap_or_else(|e| e.into_inner()).0,
            None => self.cv.wait_while(guard, |n| *n == seen).unwrap_or_else(|e| e.into_inner()),
        };
        *guard != seen
    }
}

/// A do-nothing input stream on a Bluetooth device's mic. While it's open, the device stays in its
/// call profile, so retrying a start (e.g. while another device is still missing) doesn't bounce it
/// through its music profile. It's kept while the mic's device object exists; a watchdog restart
/// drops it anyway, since a hold can die without its device going away.
struct Holder {
    _stream: Stream,
    id: u32,      // the mic's device object
    name: String, // the Bluetooth device
}

struct Engine {
    a: Cli,
    streams: Vec<Stream>,
    in_use: Vec<(u32, String)>, // device id and name behind each stream
    bridges: Vec<Arc<Shared>>,
    holder: Option<Holder>,
    keys: bool, // reading 1/2/space from the terminal
    want_two_way: Arc<AtomicBool>,
    two_way: bool,
    toggle: Arc<AtomicBool>, // set by SIGUSR1
    quit: Arc<AtomicBool>,
    changes: Arc<Changes>, // wakes the control loop: CoreAudio notifications, keys, signals
}

impl Engine {
    fn runs_send(&self) -> bool {
        self.a.send_from.is_some()
    }

    /// The return direction runs when it's the only one configured, or in two-way mode.
    fn runs_return(&self) -> bool {
        self.a.return_to.is_some() && (self.a.send_from.is_none() || self.two_way)
    }

    /// Pending quit or mode-switch request, if any.
    fn request(&self) -> Option<Exit> {
        if self.quit.load(Relaxed) {
            return Some(Exit::Quit);
        }
        if self.toggle.swap(false, Relaxed) {
            if self.a.both_directions() {
                self.want_two_way.fetch_xor(true, Relaxed);
            } else {
                log("toggle ignored: modes need both directions (--send-from and --return-to)");
            }
        }
        (self.want_two_way.load(Relaxed) != self.two_way).then_some(Exit::Switch)
    }

    /// Sleep up to `d`, waking early for a quit or mode request.
    fn nap(&self, d: Duration) {
        self.sleep_unless(d, || self.request().is_some());
    }

    /// Sleep up to `d`, or until `stop()` is true; it's checked whenever the control loop is woken.
    fn sleep_unless(&self, d: Duration, stop: impl Fn() -> bool) {
        let t0 = Instant::now();
        loop {
            let seen = self.changes.seen(); // before checking, so an event in between isn't missed
            let left = d.saturating_sub(t0.elapsed());
            if stop() || left.is_zero() {
                return;
            }
            self.changes.wait(seen, Some(left));
        }
    }

    /// Wait until a Bluetooth device has actually changed profile. Its call profile runs at a
    /// lower rate than its music profile (e.g. 16 kHz vs 44.1 kHz), so going to call we wait for
    /// the rate to drop below the highest seen while waiting, and going to music for it to rise
    /// above the lowest. Tracking that extreme (rather than "any change from `before`") means a
    /// device still finishing the opposite switch isn't mistaken for the one we want.
    /// Gives up after --settle and carries on.
    fn wait_for_switch(&self, name: &str, before: Option<f64>, to_call: bool) {
        let profile = if to_call { "call" } else { "music" };
        let t0 = Instant::now();
        let deadline = Duration::from_secs_f64(self.a.settle);
        let mut extreme = before;
        let mut rate_watch: Option<(u32, Option<Watch>)> = None; // device id, and its listener if we got one
        let mut seen_device = false;
        // Event-driven: look at the device once, then sleep until CoreAudio reports a change to its
        // sample rate or to the device list (a profile switch may also replace the device object).
        loop {
            let seen = self.changes.seen(); // before checking quit, so a Ctrl-C in between isn't missed
            if t0.elapsed() >= deadline || self.quit.load(Relaxed) {
                break;
            }
            let (dev, gone) = match devices().map(|d| find_device(&d, name, Dir::Out)) {
                Ok(Ok(d)) if d.rate > 0.0 => (Some(d), false),
                Ok(Err(StartError::Absent(_))) => (None, true),
                _ => (None, false), // not ready, mid-reconfiguration (0 Hz), or unreadable: look again
            };
            if let Some(dev) = &dev
                && rate_watch.as_ref().map(|w| w.0) != Some(dev.id)
            {
                let c = self.changes.clone();
                let verbose = self.a.verbose.then(|| dev.name.clone());
                let w = watch_rate(dev.id, move || {
                    if let Some(name) = &verbose {
                        log(format!("(CoreAudio: {name} sample rate changed)"));
                    }
                    c.bump();
                });
                rate_watch = Some((dev.id, w.ok())); // a failed registration isn't retried for this device
                continue; // look again now that we're listening, so a change in between isn't missed
            }
            let Some(r) = dev.map(|d| d.rate) else {
                if gone && seen_device {
                    return; // the device went away mid-switch: let start() wait for it to come back
                }
                // No notification says when a not-ready device becomes ready, so look again soon.
                let limit = if gone { deadline } else { RETRY_NOT_READY };
                self.changes.wait(seen, Some(limit.min(deadline.saturating_sub(t0.elapsed()))));
                continue;
            };
            seen_device = true;
            match extreme {
                Some(x) if (to_call && r < x) || (!to_call && r > x) => {
                    self.sleep_unless(SWITCH_MARGIN, || self.quit.load(Relaxed));
                    log(format!(
                        "{name} is in its {profile} profile ({x:.0} -> {r:.0} Hz) after {:.1}s",
                        t0.elapsed().as_secs_f64()
                    ));
                    return;
                }
                Some(x) => extreme = Some(if to_call { x.max(r) } else { x.min(r) }),
                None => extreme = Some(r),
            }
            // Until a notification, a key or a signal (Ctrl-C ends the loop), or the deadline.
            self.changes.wait(seen, Some(deadline.saturating_sub(t0.elapsed())));
        }
        if !self.quit.load(Relaxed) {
            log(format!("didn't see {name} switch to its {profile} profile within {}s; carrying on", self.a.settle));
        }
    }

    /// Release the Bluetooth mic hold, and if the send direction plays into that same device,
    /// wait for it to get back to its music profile before connecting to it again.
    fn release_holder(&mut self) {
        let Some(h) = self.holder.take() else { return };
        // Same matching rule as find_device: the aux-to spec is a substring of the device name.
        let plays_into_it = (self.a.aux_to.as_deref())
            .is_some_and(|spec| h.name.to_lowercase().contains(&spec.to_lowercase()));
        let name = h.name.clone();
        let before = out_rate(&name);
        let present = devices().is_ok_and(|d| !matches!(find_device(&d, &name, Dir::Out), Err(StartError::Absent(_))));
        drop(h);
        if plays_into_it && present {
            log(format!("released the {name} mic; waiting for the music profile"));
            self.wait_for_switch(&name, before, false);
        }
    }

    fn start(&mut self) -> Result<(), StartError> {
        let bs = self.a.blocksize;
        let chunk = bs as usize; // resampler chunk = block size

        if self.runs_return() {
            let devs = devices()?;
            let aux_from = self.a.aux_from.as_deref().unwrap_or_default();
            let mic = running(find_device(&devs, aux_from, Dir::In))?;
            if self.holder.as_ref().is_some_and(|h| h.id != mic.id) {
                self.holder = None; // the headset came back as a new device object: hold it afresh
            }
            if mic.bluetooth && self.holder.is_none() {
                // Opening the mic flips the device to its call profile. Hold it open, wait for the
                // switch to finish, and only then connect, so we bind to the call-profile endpoints.
                let before = out_rate(&mic.name);
                let stream = open_input(&mic, bs, Box::new(|_, _| {}))?;
                self.holder = Some(Holder { _stream: stream, id: mic.id, name: mic.name.clone() });
                log(format!("holding the {} mic open; waiting for the call profile", mic.name));
                self.wait_for_switch(&mic.name, before, true);
                if self.quit.load(Relaxed) {
                    return Ok(()); // Ctrl-C during the wait: don't open streams just to close them
                }
            }
        }

        let devs = devices()?; // rescan AFTER any switch so we bind to the current endpoints
        let a = &self.a;
        // Look up and check every device first, and only then open streams: if one isn't ready
        // yet, the quick retry doesn't open and close the others each time round.
        let ret = if self.runs_return() {
            let mic = running(find_device(&devs, a.aux_from.as_deref().unwrap_or_default(), Dir::In))?;
            if self.holder.as_ref().is_some_and(|h| h.id != mic.id) {
                // The headset went away and came back while we were waiting for its profile switch.
                self.holder = None;
                return Err(StartError::NotReady(anyhow!("{} reconnected during the profile switch; starting over", mic.name)));
            }
            let dst = running(find_device(&devs, a.return_to.as_deref().unwrap_or_default(), Dir::Out))?;
            let src_ch = pick_channels(&mic, Dir::In, a.aux_from_ch(), "--aux-from-ch")?;
            let dst_ch = pick_channels(&dst, Dir::Out, a.return_ch(), "--return-ch")?;
            Some((mic, dst, src_ch, dst_ch))
        } else {
            None
        };
        let send = if self.runs_send() {
            let src = running(find_device(&devs, a.send_from.as_deref().unwrap_or_default(), Dir::In))?;
            let out = running(find_device(&devs, a.aux_to.as_deref().unwrap_or_default(), Dir::Out))?;
            let src_ch = pick_channels(&src, Dir::In, a.send_ch(), "--send-ch")?;
            let dst_ch = pick_channels(&out, Dir::Out, a.aux_to_ch(), "--aux-to-ch")?;
            Some((src, out, src_ch, dst_ch))
        } else {
            None
        };

        if let Some((mic, dst, src_ch, dst_ch)) = ret {
            let (inp, out, sh) = bridge("return", src_ch.clone(), dst_ch.clone(), mic.rate, dst.rate, a.latency_ms, chunk)?;
            let s = open_input(&mic, bs, guarded_input(inp, sh.clone()))?;
            self.report_buffer("return", "in ", &mic, &s);
            self.streams.push(s);
            self.in_use.push((mic.id, mic.name.clone()));
            let s = open_output(&dst, bs, guarded_output(out, sh.clone()))?;
            self.report_buffer("return", "out", &dst, &s);
            self.streams.push(s);
            self.in_use.push((dst.id, dst.name.clone()));
            self.bridges.push(sh);
            log(format!(
                "return: {} ({:.0} Hz) ch {} -> {} ({:.0} Hz) ch {}",
                mic.name, mic.rate, describe_ch(&src_ch, a.aux_from_ch()), dst.name, dst.rate, describe_ch(&dst_ch, a.return_ch())
            ));
        }

        if let Some((src, out, src_ch, dst_ch)) = send {
            let (mut inp, outside, sh) = bridge("send", src_ch.clone(), dst_ch.clone(), src.rate, out.rate, a.latency_ms, chunk)?;
            inp.tone = a.tone;
            let s = open_output(&out, bs, guarded_output(outside, sh.clone()))?;
            self.report_buffer("send", "out", &out, &s);
            self.streams.push(s);
            self.in_use.push((out.id, out.name.clone()));
            let s = open_input(&src, bs, guarded_input(inp, sh.clone()))?;
            self.report_buffer("send", "in ", &src, &s);
            self.streams.push(s);
            self.in_use.push((src.id, src.name.clone()));
            self.bridges.push(sh);
            log(format!(
                "send: {} ({:.0} Hz) ch {} -> {} ({:.0} Hz) ch {}",
                src.name, src.rate, describe_ch(&src_ch, a.send_ch()), out.name, out.rate, describe_ch(&dst_ch, a.aux_to_ch())
            ));
        }

        for b in &self.bridges {
            b.restart_clean(); // drop what piled up while opening; start the controller clean
        }
        Ok(())
    }

    /// With -v: the IO buffer size each device actually accepted.
    fn report_buffer(&self, direction: &str, side: &str, dev: &DeviceInfo, s: &Stream) {
        if !self.a.verbose {
            return;
        }
        match s.buffer {
            Some(b) => {
                let range = if b.max > 0 { format!("device allows {}-{}", b.min, b.max) } else { "range unknown".into() };
                log(format!(
                    "[{direction}] {side} {}: {} frames = {:.2} ms (asked {}, {range})",
                    dev.name, b.frames, b.frames as f64 / dev.rate * 1000.0, self.a.blocksize
                ));
            }
            None => log(format!("[{direction}] {side} {}: buffer size unknown", dev.name)),
        }
    }

    fn stop(&mut self) {
        self.streams.clear(); // dropping a stream stops it
        self.in_use.clear();
        self.bridges.clear();
    }

    /// Drop the mic hold if its device object is gone (switched off, or back as a new object).
    fn drop_stale_holder(&mut self) {
        let Some(id) = self.holder.as_ref().map(|h| h.id) else { return };
        if devices().is_ok_and(|d| !d.iter().any(|d| d.id == id)) {
            self.holder = None;
        }
    }

    /// The first device we're streaming with that has disappeared. CoreAudio can keep calling a
    /// stream whose device is gone, so the stall watchdog alone won't notice.
    fn gone_device(&self) -> Option<String> {
        let devs = devices().ok()?;
        // By id: a device that's still there keeps its id (a name can fail to read transiently).
        self.in_use.iter().find(|(id, _)| !devs.iter().any(|d| d.id == *id)).map(|(_, name)| name.clone())
    }

    /// `changes_seen`: the notification count from before the streams were opened, so a device
    /// that vanished while they were being opened is noticed too.
    fn monitor(&mut self, mut changes_seen: u64) -> Exit {
        let t0 = Instant::now();
        let mut next_check = CHECK;
        let mut next_report = REPORT;
        let mut settled = false;
        let mut glitches = vec![(0u64, 0u64, 0u64); self.bridges.len()];
        let mut snap: Vec<(u64, u64, Instant)> = self
            .bridges
            .iter()
            .map(|b| (b.in_frames.load(Relaxed), b.out_frames.load(Relaxed), t0))
            .collect();
        loop {
            let now_seen = self.changes.seen(); // read before checking requests, so none slips through
            if let Some(x) = self.request() {
                return x;
            }
            if now_seen != changes_seen {
                changes_seen = now_seen;
                if let Some(name) = self.gone_device() {
                    log(format!("{name} disappeared"));
                    return Exit::Gone;
                }
            }
            let elapsed = t0.elapsed();
            if elapsed >= next_check {
                while next_check <= elapsed {
                    next_check += CHECK; // (skips checks missed while, e.g., the process was suspended)
                }
                if let Some(x) = self.watchdog() {
                    return x;
                }
                if !settled && elapsed >= GRACE {
                    settled = true;
                    self.bridges.iter().for_each(|b| b.reset_counters());
                }
                if elapsed >= next_report {
                    while next_report <= elapsed {
                        next_report += REPORT;
                    }
                    self.report(settled, &mut glitches, &mut snap);
                }
            }
            // Sleep until the next check, or until something happens (a key, a signal, a CoreAudio
            // notification), whichever comes first.
            self.changes.wait(changes_seen, Some(next_check.saturating_sub(t0.elapsed())));
        }
    }

    /// A callback that failed, or audio that stopped flowing without any notification saying why.
    fn watchdog(&self) -> Option<Exit> {
        let now = now_ms();
        for b in &self.bridges {
            if b.failed.load(Relaxed) {
                log(format!("[{}] internal error in the audio callback; restarting", b.name));
                return Some(Exit::Fault);
            }
            let last = b.in_last_ms.load(Relaxed).min(b.out_last_ms.load(Relaxed));
            if now.saturating_sub(last) > STALL_MS {
                log(format!("[{}] audio stopped flowing (device disconnected or reconfigured)", b.name));
                return Some(Exit::Fault);
            }
        }
        None
    }

    /// Glitch counts when they change (once settled), and with -v the levels, buffer and drift.
    fn report(&self, settled: bool, glitches: &mut [(u64, u64, u64)], snap: &mut [(u64, u64, Instant)]) {
        for (i, b) in self.bridges.iter().enumerate() {
            let (fi, fo, ts) = snap[i];
            let dt = ts.elapsed().as_secs_f64();
            let (ni, no) = (b.in_frames.load(Relaxed), b.out_frames.load(Relaxed));
            let (mi, mo) = ((ni - fi) as f64 / dt, (no - fo) as f64 / dt);
            snap[i] = (ni, no, Instant::now());
            let xr = (b.underruns.load(Relaxed), b.overruns.load(Relaxed), b.resyncs.load(Relaxed));
            if settled && xr != glitches[i] {
                glitches[i] = xr;
                log(format!("[{}] glitches so far: {} underruns, {} overruns, {} resyncs", b.name, xr.0, xr.1, xr.2));
            }
            let (pin, pout) = b.take_peaks();
            if self.a.verbose {
                log(format!(
                    "[{}] level in {}, out {} | buffer {:5.1} ms (target {:.0}), drift {:+7.1} ppm, callbacks {mi:.0} -> {mo:.0} Hz",
                    b.name, dbfs(pin), dbfs(pout), b.fill_s() * 1000.0, b.eff_target() * 1000.0, b.corr() * 1e6
                ));
            }
        }
    }

    fn run(&mut self) -> Result<()> {
        let keys = if self.keys { " (keys: 1 = one-way, 2 = two-way, space = toggle)" } else { "" };
        let mut announced: Option<bool> = None; // the mode last logged
        let mut waiting: Option<String> = None; // the start problem last logged
        loop {
            if self.quit.load(Relaxed) {
                break;
            }
            let _ = self.request(); // fold a pending SIGUSR1 into want_two_way
            self.two_way = self.want_two_way.load(Relaxed);
            if announced != Some(self.two_way) {
                log(format!("--- {} mode ---", if self.two_way { "two-way" } else { "one-way" }));
                announced = Some(self.two_way);
            }
            if !self.runs_return() {
                // leaving two-way mode (or a failed two-way start left the mic held)
                self.release_holder();
            }
            let seen = self.changes.seen(); // before trying, so a device appearing meanwhile isn't missed
            match self.start() {
                Ok(()) => waiting = None,
                Err(StartError::Fatal(e)) => {
                    self.stop();
                    return Err(e);
                }
                Err(e @ (StartError::Absent(_) | StartError::NotReady(_) | StartError::Retry(_))) => {
                    self.stop();
                    self.drop_stale_holder(); // its device may have gone while we were busy
                    // Say once what we're waiting for, then keep retrying quietly until that changes.
                    let limit = match e {
                        StartError::Absent(_) => None,
                        StartError::NotReady(_) => Some(RETRY_NOT_READY),
                        _ => Some(RETRY_FAILED),
                    };
                    let msg = match e {
                        StartError::Absent(e) => format!("{e:#}..."),
                        e => format!("can't start yet ({:#}); retrying", e.into_inner()),
                    };
                    if waiting.as_ref() != Some(&msg) {
                        log(&msg);
                        waiting = Some(msg);
                    }
                    // A missing device: try again when CoreAudio says the device list changed (or
                    // on a key or signal), with no timer at all. Otherwise also retry on a timer,
                    // since no notification says when a device becomes ready.
                    if self.request().is_none() {
                        self.changes.wait(seen, limit); // `seen` predates the attempt: nothing is missed
                    }
                    continue;
                }
            }
            if self.quit.load(Relaxed) {
                break;
            }
            log(format!("running{keys}. Ctrl-C to quit"));
            match self.monitor(seen) {
                Exit::Quit => break,
                Exit::Switch => self.stop(), // the top of the loop releases the mic when leaving two-way
                Exit::Gone => {
                    // Straight back to start(), which waits quietly for the device to return.
                    self.stop();
                    self.drop_stale_holder();
                }
                Exit::Fault => {
                    self.stop();
                    // Start the Bluetooth mic hold afresh too: a hold can be dead even though its device
                    // is listed (e.g. it reconnected under the same id). That costs one trip through
                    // the music profile, which the direction-aware switch detection handles.
                    self.holder = None;
                    log("restarting in 2 s");
                    announced = None; // say which mode we restart into
                    self.nap(Duration::from_secs(2));
                }
            }
        }
        self.stop();
        self.holder = None;
        Ok(())
    }
}

/// The terminal settings to restore, readable from a signal handler (see the second Ctrl-C).
static SAVED_TTY: OnceLock<nix::libc::termios> = OnceLock::new();

/// Puts the terminal in cbreak mode (single keypresses, no echo; Ctrl-C still works) and
/// restores it when dropped.
struct TermGuard(Option<nix::sys::termios::Termios>);

impl TermGuard {
    fn cbreak() -> Self {
        use nix::sys::termios::{LocalFlags, SetArg, tcgetattr, tcsetattr};
        let stdin = std::io::stdin();
        let Ok(orig) = tcgetattr(&stdin) else { return TermGuard(None) };
        let _ = SAVED_TTY.set(orig.clone().into());
        let mut t = orig.clone();
        t.local_flags.remove(LocalFlags::ICANON | LocalFlags::ECHO);
        match tcsetattr(&stdin, SetArg::TCSANOW, &t) {
            Ok(()) => TermGuard(Some(orig)),
            Err(_) => TermGuard(None),
        }
    }
}

impl Drop for TermGuard {
    fn drop(&mut self) {
        if let Some(orig) = &self.0 {
            let _ = nix::sys::termios::tcsetattr(std::io::stdin(), nix::sys::termios::SetArg::TCSANOW, orig);
        }
    }
}

/// Keys only make sense in the foreground: a backgrounded process touching the terminal gets
/// stopped by the shell.
fn interactive() -> bool {
    let stdin = std::io::stdin();
    stdin.is_terminal() && nix::unistd::tcgetpgrp(&stdin).is_ok_and(|p| p == nix::unistd::getpgrp())
}

/// `--aux 3` etc.: pin numbers from --list to that device's name once, at startup, so a rescan
/// after devices come and go can't silently pick a different device.
fn resolve_numbers(a: &mut Cli) -> Result<()> {
    let devs = devices()?;
    for spec in [&mut a.aux_to, &mut a.aux_from, &mut a.send_from, &mut a.return_to].into_iter().flatten() {
        if let Ok(i) = spec.parse::<usize>() {
            let d = devs.get(i).ok_or_else(|| anyhow!("there's no device {i}; run with --list"))?;
            *spec = d.name.clone();
        }
    }
    Ok(())
}

/// Blocks on the terminal. A key that changes the wanted mode sets it, then wakes the control loop
/// (a key for the mode it's already in doesn't, so it can't cut a retry back-off short).
fn read_keys(want_two_way: Arc<AtomicBool>, changes: Arc<Changes>) {
    let mut stdin = std::io::stdin().lock();
    let mut byte = [0u8; 1];
    while let Ok(1) = stdin.read(&mut byte) {
        let changed = match byte[0] {
            b'1' => want_two_way.swap(false, Relaxed),
            b'2' => !want_two_way.swap(true, Relaxed),
            b' ' => {
                want_two_way.fetch_xor(true, Relaxed);
                true
            }
            _ => false,
        };
        if changed {
            changes.bump();
        }
    }
}

fn list() -> Result<()> {
    println!("  #   in  out    rate  name");
    for d in devices()? {
        let bt = if d.bluetooth { "  (Bluetooth)" } else { "" };
        println!("{:3}  {:3}  {:3}  {:6.0}  {}{bt}", d.index, d.in_ch, d.out_ch, d.rate, d.name);
    }
    Ok(())
}

fn main() -> ExitCode {
    match real_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn real_main() -> Result<()> {
    let mut a = Cli::parse();
    if a.list {
        return list();
    }
    a.normalize()?;
    resolve_numbers(&mut a)?;
    preflight(&a)?;

    let quit = Arc::new(AtomicBool::new(false));
    let toggle = Arc::new(AtomicBool::new(false));
    let changes = Arc::new(Changes::default());
    {
        use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM, SIGUSR1};
        use signal_hook::flag;
        // First Ctrl-C asks for a clean shutdown; a second one exits immediately, putting the
        // terminal back first. Registered before the flag, so it sees the *previous* Ctrl-C.
        let q = quit.clone();
        // SAFETY: the handler only does an atomic load, tcsetattr and _exit, which are all
        // async-signal-safe.
        unsafe {
            signal_hook::low_level::register(SIGINT, move || {
                if q.load(Relaxed) {
                    if let Some(t) = SAVED_TTY.get() {
                        nix::libc::tcsetattr(0, nix::libc::TCSANOW, t);
                    }
                    nix::libc::_exit(130);
                }
            })?;
        }
        for sig in [SIGINT, SIGTERM, SIGHUP] {
            flag::register(sig, quit.clone())?;
        }
        flag::register(SIGUSR1, toggle.clone())?;
        // The flags are set inside the signal handler, which can't safely wake another thread.
        // This thread gets each signal afterwards (through signal-hook's self-pipe) and does that.
        let mut signals = signal_hook::iterator::Signals::new([SIGINT, SIGTERM, SIGHUP, SIGUSR1])?;
        let c = changes.clone();
        thread::spawn(move || signals.forever().for_each(|_| c.bump()));
    }

    // Modes only exist with both directions; a single direction is one-way and just runs.
    let _device_watch = {
        let c = changes.clone();
        let verbose = a.verbose;
        watch_devices(move || {
            if verbose {
                log("(CoreAudio: device list changed)");
            }
            c.bump();
        })?
    };

    let want_two_way = Arc::new(AtomicBool::new(a.start == Some(Mode::TwoWay)));
    let keys = a.both_directions() && !a.no_keys && interactive();
    let _term = if keys {
        let guard = TermGuard::cbreak();
        let (w, c) = (want_two_way.clone(), changes.clone());
        thread::spawn(move || read_keys(w, c));
        Some(guard)
    } else {
        None
    };

    let mut eng = Engine {
        a,
        streams: Vec::new(),
        in_use: Vec::new(),
        bridges: Vec::new(),
        holder: None,
        keys,
        two_way: want_two_way.load(Relaxed),
        want_two_way,
        toggle,
        quit,
        changes,
    };
    let result = eng.run();
    if result.is_ok() {
        log("stopped");
    }
    result // the terminal is restored when `_term` drops, before the error is printed
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Cli> {
        let mut a = Cli::try_parse_from(std::iter::once("coreaudiobridge").chain(args.iter().copied()))?;
        a.normalize()?;
        Ok(a)
    }

    #[test]
    fn aux_fills_whichever_directions_are_used() {
        let a = parse(&["--aux", "BT", "--send-from", "BH1", "--return-to", "BH2"]).unwrap();
        assert_eq!((a.aux_to.as_deref(), a.aux_from.as_deref()), (Some("BT"), Some("BT")));
        assert!(a.both_directions());
        let a = parse(&["--aux", "BT", "--send-from", "BH1"]).unwrap();
        assert_eq!((a.aux_to.as_deref(), a.aux_from.as_deref()), (Some("BT"), None));
        let a = parse(&["--aux", "Mic", "--return-to", "BH2"]).unwrap();
        assert_eq!((a.aux_to.as_deref(), a.aux_from.as_deref()), (None, Some("Mic")));
        assert!(!a.both_directions());
    }

    #[test]
    fn separate_aux_devices() {
        let a = parse(&["--aux-to", "Phones", "--aux-from", "Mic", "--send-from", "BH1", "--return-to", "BH2"]).unwrap();
        assert_eq!((a.aux_to.as_deref(), a.aux_from.as_deref()), (Some("Phones"), Some("Mic")));
        assert!(parse(&["--aux-from", "Mic", "--return-to", "BH2"]).is_ok(), "return only");
    }

    #[test]
    fn bad_combinations_are_refused() {
        for args in [
            &["--aux", "X", "--aux-to", "Y", "--send-from", "BH"][..], // --aux with --aux-to
            &["--aux", "X", "--aux-from", "Y", "--return-to", "BH"],   // --aux with --aux-from
            &["--aux", "X"],                                          // nothing to do
            &["--send-from", "BH"],                                   // no aux-to
            &["--return-to", "BH"],                                   // no aux-from
            &["--aux-from", "Mic", "--send-from", "BH"],              // aux-from without return, no aux-to
            &["--aux-to", "X", "--aux-from", "Y", "--send-from", "BH"], // aux-from unused
            &["--aux-from", "Mic", "--return-to", "BH", "--tone"],    // tone without send
            &["--aux", "X", "--send-from", "BH", "--latency-ms", "NaN"],
            &["--aux", "X", "--send-from", "BH", "--blocksize", "8"],
        ] {
            assert!(parse(args).is_err(), "should be refused: {args:?}");
        }
    }

    #[test]
    fn options_must_belong_to_a_configured_direction() {
        let send = ["--aux", "X", "--send-from", "BH"];
        let ret = ["--aux", "X", "--return-to", "BH"];
        let with = |base: &[&str], extra: &[&str]| parse(&[base, extra].concat());
        assert!(with(&send, &["--aux-from-ch", "1"]).is_err());
        assert!(with(&send, &["--return-ch", "1"]).is_err());
        assert!(with(&ret, &["--send-ch", "1"]).is_err());
        assert!(with(&ret, &["--aux-to-ch", "1"]).is_err());
        assert!(with(&send, &["--start", "2"]).is_err(), "--start needs both directions");
        assert!(with(&send, &["--send-ch", "3,4"]).is_ok());
        assert!(parse(&["--aux", "X", "--send-from", "A", "--return-to", "B", "--start", "2"]).is_ok());
        assert!(parse(&["--aux", "X", "--send-from", "A", "--return-to", "B", "--start", "1"]).is_ok());
        assert!(parse(&["--aux", "X", "--send-from", "A", "--return-to", "B", "--start", "two-way"]).is_err());
    }

    #[test]
    fn mappings_are_checked_up_front() {
        let send = |s: &str, d: &str| parse(&["--aux", "X", "--send-from", "BH", "--send-ch", s, "--aux-to-ch", d]);
        assert!(send("1,2", "1,2").is_ok());
        assert!(send("1", "1,2").is_ok(), "mono -> stereo");
        assert!(send("1,2,3,4", "1").is_ok(), "many -> mono");
        assert!(send("1,2,3", "1,2").is_err(), "3 -> 2 is ambiguous");
        let ret = |s: &str, d: &str| parse(&["--aux", "X", "--return-to", "BH", "--aux-from-ch", s, "--return-ch", d]);
        assert!(ret("1,2", "1,2,3").is_err());
        assert!(ret("3", "1,2").is_ok());
    }

    fn dev(in_ch: usize, out_ch: usize) -> DeviceInfo {
        DeviceInfo { index: 0, id: 0, name: "dev".into(), in_ch, out_ch, rate: 48000.0, bluetooth: false }
    }

    #[test]
    fn channel_picking() {
        let stereo_ask = [0, 1];
        assert_eq!(pick_channels(&dev(2, 2), Dir::In, &stereo_ask, "x").ok(), Some(vec![0, 1]));
        assert_eq!(pick_channels(&dev(1, 0), Dir::In, &stereo_ask, "x").ok(), Some(vec![0]), "mono mic falls back");
        assert_eq!(pick_channels(&dev(0, 1), Dir::Out, &stereo_ask, "x").ok(), Some(vec![0]), "mono output falls back");
        assert_eq!(pick_channels(&dev(16, 0), Dir::In, &[2, 3], "x").ok(), Some(vec![2, 3]));
        assert!(matches!(pick_channels(&dev(2, 2), Dir::In, &[2, 3], "x"), Err(StartError::Fatal(_))), "typo on a stereo device");
    }

    #[test]
    fn duplicate_names_are_ambiguous_but_split_devices_are_fine() {
        let named = |index, name: &str, in_ch, out_ch| DeviceInfo { index, name: name.into(), in_ch, out_ch, ..dev(0, 0) };
        // a Bluetooth headset shows up as an input device and an output device with the same name
        let devs = vec![named(0, "Headset", 1, 0), named(1, "Headset", 0, 2), named(2, "USB Audio", 0, 2), named(3, "USB Audio", 0, 2)];
        assert_eq!(find_device(&devs, "headset", Dir::In).ok().map(|d| d.index), Some(0));
        assert_eq!(find_device(&devs, "headset", Dir::Out).ok().map(|d| d.index), Some(1));
        assert!(matches!(find_device(&devs, "USB Audio", Dir::Out), Err(StartError::Fatal(_))), "two identical dongles");
        assert!(matches!(find_device(&devs, "nothing", Dir::Out), Err(StartError::Absent(_))), "missing: may appear later");
    }
}

#[cfg(test)]
#[global_allocator]
static ALLOC_CHECK: assert_no_alloc::AllocDisabler = assert_no_alloc::AllocDisabler;

#[cfg(test)]
mod realtime_tests {
    use super::*;
    use assert_no_alloc::{assert_no_alloc, reset_violation_count, violation_count};

    /// Runs the real audio callbacks (panic guard included) through every path they have:
    /// priming, drift correction with a moving ratio, mixing, the test tone, underruns,
    /// backlog resyncs and flushes - and fails if any of it touches the allocator.
    fn exercise(src: Vec<usize>, in_ch: usize, dst: Vec<usize>, out_ch: usize, in_rate: f64, out_rate: f64, tone: bool) {
        let (mut inp, out, sh) = bridge("rt", src, dst, in_rate, out_rate, 8.0, 128).unwrap();
        inp.tone = tone;
        let mut in_cb = guarded_input(inp, sh.clone());
        let mut out_cb = guarded_output(out, sh.clone());
        let input: Vec<f32> = (0..128 * in_ch).map(|i| ((i as f32) * 0.01).sin() * 0.5).collect();
        let mut output = vec![0.0f32; 128 * out_ch];
        let mut big = vec![0.0f32; 1024 * out_ch];
        let out_per_in = out_rate / in_rate;

        let (mut underran, mut resynced) = (false, false);
        reset_violation_count();
        assert_no_alloc(|| {
            let mut owed = 0.0;
            for i in 0..20_000u32 {
                in_cb(&input, in_ch); // normal running, slightly faster input clock -> ratio moves
                owed += out_per_in * 0.999;
                while owed >= 1.0 {
                    out_cb(&mut output, out_ch);
                    owed -= 1.0;
                }
                match i {
                    5000..=5040 => out_cb(&mut output, out_ch), // input stall -> underruns
                    8000 => {
                        for _ in 0..200 { in_cb(&input, in_ch); } // output stall -> backlog -> resync
                    }
                    11_999 => {
                        underran = sh.underruns.load(Relaxed) > 0;
                        resynced = sh.resyncs.load(Relaxed) > 0;
                    }
                    12_000 => sh.restart_clean(), // flush path
                    15_000 => out_cb(&mut big, out_ch), // oversized output callback
                    _ => {}
                }
            }
        });
        assert!(underran && resynced, "underrun/resync paths weren't exercised");
        assert!(!sh.failed.load(Relaxed), "callback panicked");
        assert!(sh.corr().abs() > 0.0, "drift correction never engaged");
        assert_eq!(violation_count(), 0, "audio callbacks touched the allocator");
    }

    #[test]
    fn checker_catches_an_allocation() {
        reset_violation_count();
        assert_no_alloc(|| std::hint::black_box(vec![1u8; 64]).len());
        assert!(violation_count() > 0, "assert_no_alloc isn't actually watching");
        reset_violation_count();
    }

    #[test]
    fn stereo_paths_never_allocate() {
        exercise(vec![0, 1], 2, vec![0, 1], 2, 48000.0, 44100.0, false);
    }

    #[test]
    fn mono_mappings_never_allocate() {
        exercise(vec![0, 1], 2, vec![0], 1, 48000.0, 16000.0, false); // stereo -> mono
        exercise(vec![0], 1, vec![0, 1], 2, 16000.0, 48000.0, false); // mono -> stereo
    }

    #[test]
    fn tone_and_wide_device_never_allocate() {
        exercise(vec![2, 3], 16, vec![0, 1], 2, 48000.0, 44100.0, true);
    }
}
