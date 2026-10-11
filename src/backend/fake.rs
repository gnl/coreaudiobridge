//! Fake devices for exercising the program off-macOS. Models the parts that matter:
//! a Bluetooth headset whose mic, when opened, flips it to its call profile after a delay
//! (16 kHz mono output), and back to its music profile (44.1 kHz stereo) a while after the mic is
//! released; an output stream opened in one profile goes dead when the headset switches to the
//! other. Plus plain devices (BlackHole-style, a USB mic, a USB interface) that never change.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};

use super::{BufferInfo, DeviceInfo, InputCallback, OutputCallback};

const MIC: u32 = 10;
const BT_OUT: u32 = 11;
const TO_CALL: f64 = 0.7;
const TO_MUSIC: f64 = 1.8;

struct Headset {
    mic_users: usize,
    changed: Option<Instant>,
}
static HEADSET: Mutex<Headset> = Mutex::new(Headset { mic_users: 0, changed: None });

fn call_mode() -> bool {
    let h = HEADSET.lock().unwrap_or_else(|e| e.into_inner());
    let age = h.changed.map_or(f64::MAX, |t| t.elapsed().as_secs_f64());
    if h.mic_users > 0 { age > TO_CALL } else { age <= TO_MUSIC && h.changed.is_some() }
}

fn mic_users(delta: isize) {
    let mut h = HEADSET.lock().unwrap_or_else(|e| e.into_inner());
    let before = h.mic_users;
    h.mic_users = before.saturating_add_signed(delta);
    if (before == 0) != (h.mic_users == 0) {
        h.changed = Some(Instant::now());
    }
}

/// Test hooks, in seconds since start: FAKE_BT_APPEARS_AFTER=<s> hides the Bluetooth headset
/// until then (switched on after the program starts); FAKE_BT_OFF=<from>-<to> hides it during
/// that window (switched off and on again). Like CoreAudio, streams already open on it keep
/// getting called while it's gone.
fn bt_connected() -> bool {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let t = START.get_or_init(Instant::now).elapsed().as_secs_f64();
    let num = |v: &str| v.trim().parse::<f64>().ok();
    let before = std::env::var("FAKE_BT_APPEARS_AFTER").ok().and_then(|v| num(&v)).is_some_and(|a| t < a);
    let off = std::env::var("FAKE_BT_OFF").ok().and_then(|v| {
        let (a, b) = v.split_once('-')?;
        Some(num(a)? <= t && t < num(b)?)
    });
    !before && off != Some(true)
}

thread_local! {
    static IS_NOTIFIER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn devices() -> Result<Vec<DeviceInfo>> {
    // Test hook: FAKE_LOG_QUERIES=1 prints every device query the program makes (not the fake's
    // own change detection), to check that waiting really doesn't poll.
    if std::env::var_os("FAKE_LOG_QUERIES").is_some() && !IS_NOTIFIER.get() {
        eprintln!("[fake] device query");
    }
    let call = call_mode();
    let d = |index, id, name: &str, in_ch, out_ch, rate, bluetooth| DeviceInfo {
        index, id, name: name.into(), in_ch, out_ch, rate, bluetooth,
    };
    let mut devs = vec![
        d(0, MIC, "FiiO BTR3", 1, 0, 16000.0, true),
        if call { d(1, BT_OUT, "FiiO BTR3", 0, 1, 16000.0, true) } else { d(1, BT_OUT, "FiiO BTR3", 0, 2, 44100.0, true) },
        d(2, 20, "BlackHole-D-7-8 2ch", 2, 2, 48000.0, false),
        d(3, 21, "BlackHole-C-5-6 2ch", 2, 2, 48000.0, false),
        d(4, 30, "USB Mic", 1, 0, 48000.0, false),
        d(5, 31, "USB Interface", 2, 2, 96000.0, false),
    ];
    if !bt_connected() {
        devs.retain(|d| !d.bluetooth);
    }
    Ok(devs)
}

pub struct Stream {
    run: Arc<AtomicBool>,
    mic: bool,
    pub buffer: Option<BufferInfo>,
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.run.store(false, Relaxed);
        if self.mic {
            mic_users(-1);
        }
    }
}

fn clock(rate: f64, frames: usize, run: Arc<AtomicBool>, mut tick: impl FnMut() -> bool + Send + 'static) {
    thread::spawn(move || {
        let period = Duration::from_secs_f64(frames as f64 / rate);
        let mut next = Instant::now();
        while run.load(Relaxed) && tick() {
            next += period;
            thread::sleep(next.saturating_duration_since(Instant::now()));
        }
    });
}

/// Fake buffer-size ranges: Bluetooth won't go below 64 frames, everything else below 15.
fn buffer(dev: &DeviceInfo, requested: u32) -> BufferInfo {
    let min = if dev.id == MIC || dev.id == BT_OUT { 64 } else { 15 };
    BufferInfo { frames: requested.clamp(min, 4096), min, max: 4096 }
}

pub fn open_input(dev: &DeviceInfo, blocksize: u32, mut cb: InputCallback) -> Result<Stream> {
    if dev.in_ch == 0 {
        bail!("{:?} has no usable input", dev.name);
    }
    let mic = dev.id == MIC;
    if mic {
        mic_users(1);
    }
    let run = Arc::new(AtomicBool::new(true));
    let buf_info = buffer(dev, blocksize);
    let (ch, frames) = (dev.in_ch, buf_info.frames as usize);
    let mut n = 0u64;
    let rate = dev.rate;
    let mut buf = vec![0.0f32; frames * ch];
    clock(dev.rate, frames, run.clone(), move || {
        for f in 0..frames {
            let v = 0.3 * (std::f64::consts::TAU * 440.0 * (n + f as u64) as f64 / rate).sin() as f32;
            buf[f * ch..(f + 1) * ch].fill(v);
        }
        n += frames as u64;
        cb(&buf, ch);
        true
    });
    Ok(Stream { run, mic, buffer: Some(buf_info) })
}

pub fn open_output(dev: &DeviceInfo, blocksize: u32, mut cb: OutputCallback) -> Result<Stream> {
    if dev.out_ch == 0 {
        bail!("{:?} has no usable output", dev.name);
    }
    let run = Arc::new(AtomicBool::new(true));
    let buf_info = buffer(dev, blocksize);
    let (ch, frames) = (dev.out_ch, buf_info.frames as usize);
    let bt = dev.id == BT_OUT;
    let opened_in_call = call_mode();
    let mut buf = vec![0.0f32; frames * ch];
    clock(dev.rate, frames, run.clone(), move || {
        if bt && call_mode() != opened_in_call {
            return false; // the headset switched profiles under us: this endpoint is dead
        }
        cb(&mut buf, ch);
        true
    });
    Ok(Stream { run, mic: false, buffer: Some(buf_info) })
}

// ---- notifications: a background thread compares device snapshots and fires watchers, standing
// in for CoreAudio's own change notifications.

type Callback = Arc<dyn Fn() + Send + Sync>;

struct Watcher {
    key: u64,
    object: Option<u32>, // None = the device list, Some(id) = that device's sample rate
    cb: Callback,
}

static WATCHERS: Mutex<Vec<Watcher>> = Mutex::new(Vec::new());
static NEXT_KEY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A registered fake listener; dropping it unregisters it.
pub struct Watch(u64);

impl Drop for Watch {
    fn drop(&mut self) {
        WATCHERS.lock().unwrap_or_else(|e| e.into_inner()).retain(|w| w.key != self.0);
    }
}

fn notifier() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        thread::spawn(|| {
            IS_NOTIFIER.set(true);
            let snapshot = || devices().unwrap_or_default().iter().map(|d| (d.id, d.in_ch, d.out_ch, d.rate)).collect::<Vec<_>>();
            let mut prev = snapshot();
            loop {
                thread::sleep(Duration::from_millis(20));
                let now = snapshot();
                // Like CoreAudio: the device list only changes when devices are added or removed,
                // not when a device's channels change.
                let list_changed = now.len() != prev.len() || now.iter().zip(&prev).any(|(a, b)| a.0 != b.0);
                let rate_changed: Vec<u32> = now
                    .iter()
                    .filter(|a| prev.iter().any(|b| b.0 == a.0 && b.3 != a.3))
                    .map(|a| a.0)
                    .collect();
                let fire: Vec<Callback> = WATCHERS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .iter()
                    .filter(|w| match w.object {
                        None => list_changed,
                        Some(id) => rate_changed.contains(&id),
                    })
                    .map(|w| w.cb.clone())
                    .collect();
                fire.iter().for_each(|cb| cb());
                prev = now;
            }
        });
    });
}

fn watch(object: Option<u32>, cb: impl Fn() + Send + Sync + 'static) -> Result<Watch> {
    notifier();
    let key = NEXT_KEY.fetch_add(1, Relaxed);
    WATCHERS.lock().unwrap_or_else(|e| e.into_inner()).push(Watcher { key, object, cb: Arc::new(cb) });
    Ok(Watch(key))
}

pub fn watch_devices(cb: impl Fn() + Send + Sync + 'static) -> Result<Watch> {
    watch(None, cb)
}

pub fn watch_rate(id: u32, cb: impl Fn() + Send + Sync + 'static) -> Result<Watch> {
    watch(Some(id), cb)
}
