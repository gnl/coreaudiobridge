//! Platform-independent core: one direction of audio, from an input device's callback
//! through a drift-corrected resampler and a lock-free FIFO to an output device's callback.
//!
//! Real-time rules for everything called from the audio callbacks: no allocation, no locks,
//! no I/O, no panics. All buffers are allocated up front; the two sides share only atomics
//! and a single-producer/single-consumer lock-free ring buffer.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result};
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{
    Adjustable, Async, FixedAsync, Resampler, SincInterpolationParameters, WindowFunction,
};

// Drift controller. e = (buffer fill - target) in seconds.
// correction c = -(KP*e + I), I' = KI*e  ->  critically damped, ~10 s time constant.
// Real clock drift is tens of ppm; the clamp (0.5 %) is just a safety rail.
const KP: f64 = 0.2;
const KI: f64 = 0.01;
const MAX_CORR: f64 = 0.005;
const FILL_SMOOTH_S: f64 = 0.5; // smoothing of the buffer-fill measurement
// Resampler filter length. Longer = flatter top end but more delay (~half the length, in input
// frames). Music-rate paths get the long filter (flat to ~20.9 kHz at 44.1k, +~1.3 ms); call-mode
// paths touch 16 kHz audio where the short one already covers everything there is.
fn sinc_len(in_rate: f64, out_rate: f64) -> usize {
    if in_rate.min(out_rate) >= 44100.0 { 256 } else { 128 }
}

/// Milliseconds since the program started (monotonic). Used for the stall watchdog.
pub fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn load_f64(a: &AtomicU64) -> f64 {
    f64::from_bits(a.load(Relaxed))
}
fn store_f64(a: &AtomicU64, v: f64) {
    a.store(v.to_bits(), Relaxed)
}
/// Atomic max for non-negative floats (their bit patterns sort the same way as their values).
fn max_f32(a: &AtomicU32, v: f32) {
    a.fetch_max(v.to_bits(), Relaxed);
}

/// State both sides (and the monitor thread) can see. Everything is atomic.
pub struct Shared {
    pub name: &'static str,
    pub in_rate: f64,
    pub out_rate: f64,
    pub target_s: f64,
    chunk: usize, // resampler input chunk: the FIFO is refilled in bursts of this many input frames
    pub in_frames: AtomicU64,
    pub out_frames: AtomicU64,
    pub underruns: AtomicU64,
    pub overruns: AtomicU64,
    pub resyncs: AtomicU64,
    pub in_last_ms: AtomicU64,
    pub out_last_ms: AtomicU64,
    peak_in: AtomicU32,
    peak_out: AtomicU32,
    fill_s: AtomicU64,
    corr: AtomicU64,
    max_in: AtomicUsize, // largest callback chunks seen on each side
    max_out: AtomicUsize,
    primed: AtomicBool,
    flush_out: AtomicBool, // ask the output side to drop what's buffered and re-prime
    reset_in: AtomicBool,  // ask the input side to reset its controller
    reseed: AtomicBool,    // output just (re)primed or resynced: input should re-measure, not average
    pub failed: AtomicBool, // a callback panicked or the resampler errored; the monitor restarts
}

impl Shared {
    /// The requested buffer, raised if needed so the devices' actual chunk sizes can't underrun it:
    /// one full input chunk + half an output chunk + 2 ms for timing jitter.
    pub fn eff_target(&self) -> f64 {
        let floor = 0.5 * self.max_out.load(Relaxed) as f64 / self.out_rate
            + self.max_in.load(Relaxed).max(self.chunk) as f64 / self.in_rate
            + 0.002;
        self.target_s.max(floor)
    }
    pub fn fill_s(&self) -> f64 {
        load_f64(&self.fill_s)
    }
    pub fn corr(&self) -> f64 {
        load_f64(&self.corr)
    }
    /// Peak levels since the last call, and reset them.
    pub fn take_peaks(&self) -> (f32, f32) {
        (
            f32::from_bits(self.peak_in.swap(0, Relaxed)),
            f32::from_bits(self.peak_out.swap(0, Relaxed)),
        )
    }
    pub fn reset_counters(&self) {
        self.underruns.store(0, Relaxed);
        self.overruns.store(0, Relaxed);
        self.resyncs.store(0, Relaxed);
    }
    /// Drop whatever piled up while streams were being opened, and start the controller clean.
    pub fn restart_clean(&self) {
        self.flush_out.store(true, Relaxed);
        self.reset_in.store(true, Relaxed);
        self.reset_counters();
        let now = now_ms();
        self.in_last_ms.store(now, Relaxed);
        self.out_last_ms.store(now, Relaxed);
    }
}

/// Lives in the input device's callback.
pub struct InputSide {
    sh: Arc<Shared>,
    src: Vec<usize>, // device channels to take (count: same as width, or 1, or width is 1)
    width: usize,    // channels carried through the bridge (= destination channels)
    resampler: Async<f32>,
    chunk: usize,
    staging: Vec<f32>, // one resampler chunk, interleaved
    pos: usize,        // frames currently in `staging`
    resampled: Vec<f32>,
    prod: HeapProd<f32>,
    frame: Vec<f32>, // scratch for one mixed frame
    fill: f64,
    integ: f64,
    corr: f64,
    pub tone: bool,
    tone_phase: f64,
}

/// Lives in the output device's callback.
pub struct OutputSide {
    sh: Arc<Shared>,
    dst: Vec<usize>, // device channels to write
    width: usize,
    cons: HeapCons<f32>,
    tmp: Vec<f32>,
}

/// Whether `src` channels can be mapped onto `dst` channels: the same count (1:1), one onto many
/// (copied to each) or many onto one (averaged). Anything else is ambiguous, so it's refused.
pub fn mappable(src: usize, dst: usize) -> bool {
    src > 0 && dst > 0 && (src == dst || src == 1 || dst == 1)
}

/// Build both halves of one direction.
/// `src`: input-device channels to read; `dst`: output-device channels to write (0-based).
pub fn bridge(
    name: &'static str,
    src: Vec<usize>,
    dst: Vec<usize>,
    in_rate: f64,
    out_rate: f64,
    latency_ms: f64,
    chunk: usize,
) -> Result<(InputSide, OutputSide, Arc<Shared>)> {
    anyhow::ensure!(mappable(src.len(), dst.len()), "can't map {} channels onto {}", src.len(), dst.len());
    let width = dst.len();
    let target_s = latency_ms / 1000.0;
    let sh = Arc::new(Shared {
        name,
        in_rate,
        out_rate,
        target_s,
        chunk,
        in_frames: AtomicU64::new(0),
        out_frames: AtomicU64::new(0),
        underruns: AtomicU64::new(0),
        overruns: AtomicU64::new(0),
        resyncs: AtomicU64::new(0),
        in_last_ms: AtomicU64::new(now_ms()),
        out_last_ms: AtomicU64::new(now_ms()),
        peak_in: AtomicU32::new(0),
        peak_out: AtomicU32::new(0),
        fill_s: AtomicU64::new(target_s.to_bits()),
        corr: AtomicU64::new(0),
        max_in: AtomicUsize::new(0),
        max_out: AtomicUsize::new(0),
        primed: AtomicBool::new(false),
        flush_out: AtomicBool::new(false),
        reset_in: AtomicBool::new(false),
        reseed: AtomicBool::new(false),
        failed: AtomicBool::new(false),
    });

    let params = SincInterpolationParameters::new(sinc_len(in_rate, out_rate), WindowFunction::BlackmanHarris2);
    let resampler = Async::<f32>::new_sinc(
        out_rate / in_rate,
        1.0 + 2.0 * MAX_CORR,
        &params,
        chunk,
        width,
        FixedAsync::Input,
    )
    .context("creating the resampler")?;
    let resampled = vec![0.0; resampler.output_frames_max() * width];

    // One second of audio (or 4x the target, if that's somehow bigger). A multiple of `width`,
    // so pushes and pops always move whole frames.
    let cap_frames = (out_rate as usize).max(4 * (target_s * out_rate) as usize);
    let (prod, cons) = HeapRb::<f32>::new(cap_frames * width).split();

    let input = InputSide {
        sh: sh.clone(),
        src,
        width,
        resampler,
        chunk,
        staging: vec![0.0; chunk * width],
        pos: 0,
        resampled,
        prod,
        frame: vec![0.0; width],
        fill: target_s,
        integ: 0.0,
        corr: 0.0,
        tone: false,
        tone_phase: 0.0,
    };
    let output = OutputSide {
        sh: sh.clone(),
        dst,
        width,
        cons,
        tmp: vec![0.0; 8192 * width],
    };
    Ok((input, output, sh))
}

impl InputSide {
    /// `data`: interleaved samples straight from the input device, `dev_ch` channels per frame.
    pub fn process(&mut self, data: &[f32], dev_ch: usize) {
        let sh = Arc::clone(&self.sh); // (atomic refcount bump; no allocation)
        let frames = data.len() / dev_ch.max(1);
        sh.in_last_ms.store(now_ms(), Relaxed);
        sh.in_frames.fetch_add(frames as u64, Relaxed);
        sh.max_in.fetch_max(frames, Relaxed);
        if sh.reset_in.swap(false, Relaxed) {
            self.fill = sh.target_s;
            self.integ = 0.0;
            self.corr = 0.0;
        }

        // Drift controller: measure how full the FIFO is, nudge the resampling ratio.
        let dt = frames as f64 / sh.in_rate;
        let a = (dt / FILL_SMOOTH_S).min(1.0);
        let queued_s = (self.prod.occupied_len() / self.width) as f64 / sh.out_rate;
        if sh.reseed.swap(false, Relaxed) {
            self.fill = queued_s; // the old average describes a buffer that no longer exists
        }
        self.fill += a * (queued_s - self.fill);
        if sh.primed.load(Relaxed) {
            let e = self.fill - sh.eff_target();
            self.integ = (self.integ + KI * e * dt).clamp(-MAX_CORR, MAX_CORR);
            self.corr = (-(KP * e + self.integ)).clamp(-MAX_CORR, MAX_CORR);
        }
        store_f64(&sh.fill_s, self.fill);
        store_f64(&sh.corr, self.corr);

        // Map the wanted device channels onto the bridge width, one frame at a time:
        // 1:1, one copied to all, or all averaged into one (see `mappable`).
        let s = self.src.len();
        let mut peak = 0.0f32;
        for f in 0..frames {
            let row = &data[f * dev_ch..(f + 1) * dev_ch];
            let get = |c: usize| row.get(c).copied().unwrap_or(0.0);
            if s == self.width {
                for (slot, &c) in self.frame.iter_mut().zip(&self.src) {
                    *slot = get(c);
                }
            } else if s == 1 {
                self.frame.fill(get(self.src[0]));
            } else {
                self.frame[0] = self.src.iter().map(|&c| get(c)).sum::<f32>() / s as f32;
            }
            for &v in &self.frame {
                peak = peak.max(v.abs());
            }
            if self.tone {
                let v = 0.2 * (self.tone_phase * std::f64::consts::TAU).sin() as f32;
                self.tone_phase = (self.tone_phase + 440.0 / sh.in_rate).fract();
                self.frame.fill(v);
            }
            let at = self.pos * self.width;
            self.staging[at..at + self.width].copy_from_slice(&self.frame);
            self.pos += 1;
            if self.pos == self.chunk {
                self.resample_chunk();
                self.pos = 0;
            }
        }
        max_f32(&sh.peak_in, peak);
    }

    fn resample_chunk(&mut self) {
        let sh = &*self.sh;
        let _ = self.resampler.set_resample_ratio_relative(1.0 + self.corr, true);
        let out_max = self.resampled.len() / self.width;
        let (Ok(input), Ok(mut output)) = (
            InterleavedSlice::new(&self.staging[..], self.width, self.chunk),
            InterleavedSlice::new_mut(&mut self.resampled[..], self.width, out_max),
        ) else {
            sh.failed.store(true, Relaxed); // can't happen with our sizes; if it does, restart loudly
            return;
        };
        let Ok((_, n)) = self.resampler.process_into_buffer(&input, &mut output, None) else {
            sh.failed.store(true, Relaxed);
            return;
        };
        let samples = (n * self.width).min(self.resampled.len());
        let pushed = self.prod.push_slice(&self.resampled[..samples]);
        if pushed < samples {
            sh.overruns.fetch_add(1, Relaxed);
        }
    }
}

impl OutputSide {
    /// `out`: the output device's interleaved buffer to fill, `dev_ch` channels per frame.
    pub fn process(&mut self, out: &mut [f32], dev_ch: usize) {
        let sh = Arc::clone(&self.sh);
        let w = self.width;
        let frames = out.len() / dev_ch.max(1);
        out.fill(0.0);
        sh.out_last_ms.store(now_ms(), Relaxed);
        sh.out_frames.fetch_add(frames as u64, Relaxed);
        sh.max_out.fetch_max(frames, Relaxed);

        if sh.flush_out.swap(false, Relaxed) {
            self.skip(self.cons.occupied_len() / w);
            sh.primed.store(false, Relaxed);
        }
        let target = (sh.eff_target() * sh.out_rate) as usize;
        let queued = self.queued_frames();
        if !sh.primed.load(Relaxed) {
            if queued < target.max(frames) {
                return;
            }
            sh.primed.store(true, Relaxed);
            sh.reseed.store(true, Relaxed);
        }
        if queued > 3 * target + frames {
            // way behind (e.g. after a stall): jump back to the target, plus the block this
            // callback is about to take out
            self.skip(queued - target - frames);
            sh.resyncs.fetch_add(1, Relaxed);
            sh.reseed.store(true, Relaxed);
        }

        let mut done = 0;
        let mut peak = 0.0f32;
        while done < frames {
            let want = (frames - done).min(self.tmp.len() / w);
            let got = self.cons.pop_slice(&mut self.tmp[..want * w]) / w;
            for f in 0..got {
                let row = &mut out[(done + f) * dev_ch..(done + f + 1) * dev_ch];
                for (k, &d) in self.dst.iter().enumerate() {
                    let v = self.tmp[f * w + k];
                    if let Some(slot) = row.get_mut(d) {
                        *slot = v;
                    }
                    peak = peak.max(v.abs());
                }
            }
            done += got;
            if got < want {
                // ran dry: play silence for the rest and wait for the buffer to refill
                sh.underruns.fetch_add(1, Relaxed);
                sh.primed.store(false, Relaxed);
                break;
            }
        }
        max_f32(&sh.peak_out, peak);
    }

    /// Whole frames currently buffered (exact: the consumer re-reads the producer's position).
    pub fn queued_frames(&self) -> usize {
        self.cons.occupied_len() / self.width
    }

    fn skip(&mut self, frames: usize) {
        self.cons.skip(frames * self.width);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two independent clocks, event-driven: the input device produces `in_bs`-frame chunks at
    /// `in_rate * (1 + drift)`, the output device pulls `out_bs`-frame chunks at `out_rate`.
    struct Case {
        in_rate: f64,
        out_rate: f64,
        drift_ppm: f64,
        src: Vec<usize>,
        in_ch: usize,
        dst: Vec<usize>,
        out_ch: usize,
        in_bs: usize,
        out_bs: usize,
        secs: f64,
        latency_ms: f64,
        chunk: usize,
        stall_at: Option<f64>, // output device stops calling back for 100 ms at this time
    }

    struct Outcome {
        late_underruns: u64,
        overruns: u64,
        fill_min_ms: f64,
        fill_max_ms: f64,
        tone_hz: f64,
        corr_ppm: f64,
        after_stall_min_ms: f64,
    }

    fn run(c: &Case) -> Outcome {
        let (mut inp, mut out, sh) = bridge(
            "t", c.src.clone(), c.dst.clone(), c.in_rate, c.out_rate, c.latency_ms, c.chunk,
        )
        .unwrap();
        let true_in = c.in_rate * (1.0 + c.drift_ppm * 1e-6);
        let (mut t_in, mut t_out) = (0.0f64, 0.0001f64);
        let mut n_in = 0u64;
        let settle = c.secs / 2.0;
        let mut late_base = None;
        let (mut fmin, mut fmax) = (f64::MAX, 0.0f64);
        let mut tail: Vec<f32> = Vec::new();
        let mut after_stall_min = f64::MAX;
        let mut inbuf = vec![0.0f32; c.in_bs * c.in_ch];
        let mut outbuf = vec![0.0f32; c.out_bs * c.out_ch];
        while t_in.min(t_out) < c.secs {
            if t_in <= t_out {
                for f in 0..c.in_bs {
                    let v = (std::f64::consts::TAU * 1000.0 * (n_in + f as u64) as f64 / true_in).sin()
                        as f32;
                    for ch in 0..c.in_ch {
                        inbuf[f * c.in_ch + ch] = 0.5 * v;
                    }
                }
                n_in += c.in_bs as u64;
                inp.process(&inbuf, c.in_ch);
                t_in += c.in_bs as f64 / true_in;
            } else {
                if c.stall_at.is_some_and(|ts| t_out >= ts && t_out < ts + 0.1) {
                    t_out += c.out_bs as f64 / c.out_rate; // device stalled: no callback
                    continue;
                }
                out.process(&mut outbuf, c.out_ch);
                if c.stall_at.is_some_and(|ts| t_out > ts + 0.3) {
                    after_stall_min = after_stall_min.min(out.queued_frames() as f64 / c.out_rate * 1000.0);
                }
                if t_out > settle {
                    late_base.get_or_insert(sh.underruns.load(Relaxed));
                    let q = out.queued_frames() as f64 / c.out_rate * 1000.0;
                    fmin = fmin.min(q);
                    fmax = fmax.max(q);
                }
                if t_out > c.secs - 2.0 {
                    tail.extend(outbuf.iter().step_by(c.out_ch).copied());
                }
                t_out += c.out_bs as f64 / c.out_rate;
            }
        }
        // pitch from zero crossings over the last 2 s of the first destination channel
        let crossings = tail.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count();
        let tone_hz = crossings as f64 / (tail.len() as f64 / c.out_rate);
        Outcome {
            late_underruns: sh.underruns.load(Relaxed) - late_base.unwrap_or(0),
            overruns: sh.overruns.load(Relaxed),
            fill_min_ms: fmin,
            fill_max_ms: fmax,
            tone_hz,
            corr_ppm: sh.corr() * 1e6,
            after_stall_min_ms: after_stall_min,
        }
    }

    fn case(in_rate: f64, out_rate: f64, drift_ppm: f64) -> Case {
        Case {
            in_rate, out_rate, drift_ppm,
            src: vec![0, 1], in_ch: 2, dst: vec![0, 1], out_ch: 2,
            in_bs: 128, out_bs: 128, secs: 120.0, latency_ms: 8.0, chunk: 128, stall_at: None,
        }
    }

    fn check(name: &str, c: Case) {
        let o = run(&c);
        println!(
            "{name:42} underruns(after settle)={} overruns={} fill={:.1}-{:.1} ms tone={:.1} Hz corr={:+.0} ppm",
            o.late_underruns, o.overruns, o.fill_min_ms, o.fill_max_ms, o.tone_hz, o.corr_ppm
        );
        assert_eq!(o.late_underruns, 0, "{name}: underruns after settling");
        assert_eq!(o.overruns, 0, "{name}: overruns");
        assert!((o.tone_hz - 1000.0).abs() < 2.0, "{name}: pitch off: {}", o.tone_hz);
        assert!(o.fill_max_ms < 40.0, "{name}: latency crept up to {} ms", o.fill_max_ms);
        // the controller must actually cancel the drift
        assert!((o.corr_ppm + c.drift_ppm).abs() < 0.5 * c.drift_ppm.abs() + 30.0, "{name}: corr {}", o.corr_ppm);
    }

    #[test]
    fn stereo_48k_to_44k1_with_drift() {
        check("stereo 48k->44.1k, +100 ppm", case(48000.0, 44100.0, 100.0));
        check("stereo 48k->44.1k, -80 ppm", case(48000.0, 44100.0, -80.0));
    }

    #[test]
    fn recovers_from_output_stall() {
        // A 100 ms output stall forces a resync; afterwards the buffer must not sink far below its
        // normal low point (before the fix it dropped from 6.6 to 2.1 ms, eating the safety margin).
        let mut c = case(48000.0, 44100.0, 80.0);
        c.stall_at = Some(70.0);
        let o = run(&c);
        c.stall_at = None;
        let normal = run(&c);
        println!(
            "lowest buffer: {:.1} ms normally, {:.1} ms after a 100 ms output stall",
            normal.fill_min_ms, o.after_stall_min_ms
        );
        assert_eq!(o.late_underruns, 0);
        assert!(o.after_stall_min_ms > normal.fill_min_ms - 1.5, "buffer sank to {:.1} ms after a resync", o.after_stall_min_ms);
    }

    #[test]
    fn small_blocks() {
        for bs in [32usize, 16] {
            let mut c = case(48000.0, 44100.0, 100.0);
            (c.in_bs, c.out_bs, c.chunk, c.latency_ms, c.secs) = (bs, bs, bs, 0.0, 60.0);
            check(&format!("stereo 48k->44.1k, blocksize {bs}, floor only"), c);
            let mut c = case(16000.0, 48000.0, -120.0);
            (c.src, c.in_ch, c.in_bs, c.out_bs, c.chunk, c.latency_ms, c.secs) = (vec![0], 1, bs, bs, bs, 0.0, 60.0);
            check(&format!("mono 16k->stereo 48k, blocksize {bs}, floor only"), c);
        }
    }

    #[test]
    fn output_pulls_big_chunks() {
        let mut c = case(48000.0, 44100.0, 60.0);
        c.out_bs = 512;
        check("stereo, output pulls 512 frames", c);
    }

    #[test]
    fn stereo_48k_to_mono_16k() {
        let mut c = case(48000.0, 16000.0, 50.0);
        c.dst = vec![0];
        c.out_ch = 1;
        check("stereo 48k -> mono 16k", c);
    }

    #[test]
    fn mono_16k_to_stereo_48k() {
        let mut c = case(16000.0, 48000.0, -120.0);
        c.src = vec![0];
        c.in_ch = 1;
        check("mono 16k -> stereo 48k", c);
    }

    #[test]
    fn picks_channels_from_wide_device() {
        // BlackHole 16ch, take channels 3,4 into a stereo device's 1,2
        let mut c = case(48000.0, 44100.0, 30.0);
        c.src = vec![2, 3];
        c.in_ch = 16;
        check("ch 3,4 of a 16ch device", c);
    }

    #[test]
    fn channel_mapping_rules() {
        // what's allowed
        for (s, d) in [(1, 1), (2, 2), (4, 4), (1, 2), (1, 6), (2, 1), (8, 1)] {
            assert!(mappable(s, d), "{s} -> {d} should map");
        }
        for (s, d) in [(2, 4), (4, 2), (3, 2), (0, 2), (2, 0)] {
            assert!(!mappable(s, d), "{s} -> {d} should be refused");
            assert!(bridge("t", (0..s).collect(), (0..d).collect(), 48000.0, 48000.0, 8.0, 128).is_err());
        }
        // what it does: L=0.8, R=0.2 through each mapping
        let through = |src: Vec<usize>, dst: Vec<usize>| -> Vec<f32> {
            let w = dst.len();
            let (mut inp, mut out, _) = bridge("t", src, dst, 48000.0, 48000.0, 8.0, 128).unwrap();
            let x: Vec<f32> = (0..128).flat_map(|_| [0.8f32, 0.2]).collect();
            let mut o = vec![0.0f32; 128 * w];
            for _ in 0..50 {
                inp.process(&x, 2);
                out.process(&mut o, w);
            }
            o[64 * w..65 * w].to_vec() // one frame from the middle
        };
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 0.01);
        assert!(close(&through(vec![0, 1], vec![0, 1]), &[0.8, 0.2]), "stereo 1:1");
        assert!(close(&through(vec![1, 0], vec![0, 1]), &[0.2, 0.8]), "swapped channels");
        assert!(close(&through(vec![0, 1], vec![0]), &[0.5]), "stereo -> mono averages");
        assert!(close(&through(vec![1], vec![0, 1]), &[0.2, 0.2]), "mono -> stereo copies");
    }

    #[test]
    fn floor_raises_target_for_big_mic_chunks() {
        let (_i, _o, sh) = bridge("t", vec![0], vec![0, 1], 16000.0, 48000.0, 4.0, 128).unwrap();
        sh.max_in.store(128, Relaxed);
        sh.max_out.store(128, Relaxed);
        let t = sh.eff_target() * 1000.0;
        assert!((t - (8.0 + 128.0 / 48.0 / 2.0 + 2.0)).abs() < 0.01, "target {t}");
    }

    #[test]
    fn tone_replaces_input() {
        let (mut inp, mut out, sh) = bridge("t", vec![0, 1], vec![0, 1], 48000.0, 48000.0, 8.0, 128).unwrap();
        inp.tone = true;
        let silence = vec![0.0f32; 256];
        let mut o = vec![0.0f32; 256];
        for _ in 0..200 {
            inp.process(&silence, 2);
            out.process(&mut o, 2);
        }
        let (pin, pout) = sh.take_peaks();
        assert_eq!(pin, 0.0);
        assert!(pout > 0.15 && pout < 0.25, "tone peak {pout}");
    }

    #[test]
    fn underrun_and_resync_are_counted() {
        let (mut inp, mut out, sh) = bridge("t", vec![0], vec![0], 48000.0, 48000.0, 8.0, 128).unwrap();
        let x = vec![0.1f32; 128];
        let mut o = vec![0.0f32; 128];
        for _ in 0..10 {
            inp.process(&x, 1);
        }
        out.process(&mut o, 1); // primes
        for _ in 0..20 {
            out.process(&mut o, 1); // input stalled -> runs dry
        }
        assert!(sh.underruns.load(Relaxed) >= 1);
        for _ in 0..100 {
            inp.process(&x, 1); // output stalled -> backlog
        }
        out.process(&mut o, 1);
        out.process(&mut o, 1);
        assert!(sh.resyncs.load(Relaxed) >= 1, "backlog should trigger a resync");
        assert!(out.queued_frames() as f64 / 48.0 < 3.0 * sh.eff_target() * 1000.0);
    }
}
