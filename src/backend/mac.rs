//! macOS backend: CoreAudio HAL output units (AUHAL), one per stream.
//!
//! Deliberately hands-off with devices: each unit is opened at the device's *current* nominal
//! sample rate and channel count, and the only thing we set is our own client-side format and
//! this process's IO buffer size. We never change a device's sample rate or hardware (physical)
//! format, so devices that are part of an aggregate (or used by other apps) keep their settings.

use std::mem;
use std::ptr::{NonNull, null};

use anyhow::{Result, bail};
use block2::RcBlock;
use coreaudio::audio_unit::audio_format::LinearPcmFlags;
use coreaudio::audio_unit::render_callback::{self, data};
use coreaudio::audio_unit::{AudioUnit, Element, IOType, SampleFormat, Scope, StreamFormat};
use dispatch2::{DispatchQueue, DispatchRetained};
use objc2_audio_toolbox::{kAudioOutputUnitProperty_CurrentDevice, kAudioOutputUnitProperty_EnableIO};
use objc2_core_foundation::{CFRetained, CFString};
use objc2_core_audio::{
    AudioObjectAddPropertyListenerBlock, AudioObjectGetPropertyData, AudioObjectGetPropertyDataSize,
    AudioObjectID, AudioObjectRemovePropertyListenerBlock, kAudioHardwarePropertyDevices, kAudioObjectSystemObject,
    AudioObjectPropertyAddress, AudioObjectPropertyScope, kAudioDevicePropertyBufferFrameSize,
    kAudioDevicePropertyBufferFrameSizeRange,
    kAudioDevicePropertyNominalSampleRate, kAudioDevicePropertyStreamConfiguration,
    kAudioDevicePropertyTransportType, kAudioObjectPropertyName,
    kAudioObjectPropertyElementMain, kAudioObjectPropertyScopeGlobal,
    kAudioDeviceTransportTypeBluetooth, kAudioDeviceTransportTypeBluetoothLE,
    kAudioObjectPropertyScopeInput, kAudioObjectPropertyScopeOutput,
};

use objc2_core_audio_types::AudioValueRange;

use super::{BufferInfo, DeviceInfo, InputCallback, OutputCallback};

/// A running stream. Dropping it stops and disposes the audio unit.
pub struct Stream {
    _unit: AudioUnit,
    pub buffer: Option<BufferInfo>,
}

fn address(selector: u32, scope: AudioObjectPropertyScope) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: scope,
        mElement: kAudioObjectPropertyElementMain,
    }
}

/// The device's current nominal sample rate.
fn nominal_rate(id: AudioObjectID) -> Option<f64> {
    let addr = address(kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal);
    let mut rate: f64 = 0.0;
    let mut size = mem::size_of::<f64>() as u32;
    // SAFETY: the property is a Float64; we pass a correctly sized, aligned f64 to write into.
    let status = unsafe {
        AudioObjectGetPropertyData(
            id,
            NonNull::from(&addr),
            0,
            null(),
            NonNull::from(&mut size),
            NonNull::from(&mut rate).cast(),
        )
    };
    (status == 0 && rate > 0.0).then_some(rate)
}

/// Bluetooth (classic or LE), from the device's transport type. A Bluetooth device wrapped in an
/// aggregate device reports "aggregate", so it isn't recognised; use the device directly.
fn is_bluetooth(id: AudioObjectID) -> bool {
    let addr = address(kAudioDevicePropertyTransportType, kAudioObjectPropertyScopeGlobal);
    let mut transport: u32 = 0;
    let mut size = mem::size_of::<u32>() as u32;
    // SAFETY: the property is a UInt32; we pass a correctly sized, aligned u32 to write into.
    let status = unsafe {
        AudioObjectGetPropertyData(
            id,
            NonNull::from(&addr),
            0,
            null(),
            NonNull::from(&mut size),
            NonNull::from(&mut transport).cast(),
        )
    };
    status == 0
        && (transport == kAudioDeviceTransportTypeBluetooth || transport == kAudioDeviceTransportTypeBluetoothLE)
}

/// Total channels the device has in one direction (sum over its streams).
fn channel_count(id: AudioObjectID, scope: AudioObjectPropertyScope) -> usize {
    let addr = address(kAudioDevicePropertyStreamConfiguration, scope);
    let mut size: u32 = 0;
    // SAFETY: plain size query with valid pointers.
    let status = unsafe {
        AudioObjectGetPropertyDataSize(id, NonNull::from(&addr), 0, null(), NonNull::from(&mut size))
    };
    if status != 0 || size < 8 {
        return 0;
    }
    // The property is an AudioBufferList: u32 mNumberBuffers, then (8-byte aligned) an array of
    // AudioBuffer { u32 mNumberChannels; u32 mDataByteSize; void* mData } (16 bytes each).
    // Read it into u64-aligned storage, then parse the bytes without any pointer casts.
    let mut storage = vec![0u64; (size as usize).div_ceil(8)];
    // SAFETY: `storage` has at least `size` bytes, suitably aligned for an AudioBufferList.
    let status = unsafe {
        AudioObjectGetPropertyData(
            id,
            NonNull::from(&addr),
            0,
            null(),
            NonNull::from(&mut size),
            NonNull::from(storage.as_mut_slice()).cast(),
        )
    };
    if status != 0 {
        return 0;
    }
    let bytes: Vec<u8> = storage.iter().flat_map(|w| w.to_ne_bytes()).take(size as usize).collect();
    let u32_at = |off: usize| {
        bytes.get(off..off + 4).map_or(0, |b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
    };
    let n_buffers = u32_at(0) as usize;
    (0..n_buffers).map(|i| u32_at(8 + 16 * i) as usize).sum()
}

/// All device ids. The list can change between asking for its size and reading it (we read it
/// right after change notifications), so trust the size CoreAudio reports for the read itself.
fn device_ids() -> Result<Vec<AudioObjectID>> {
    let addr = address(kAudioHardwarePropertyDevices, kAudioObjectPropertyScopeGlobal);
    let system = kAudioObjectSystemObject as AudioObjectID;
    let mut size: u32 = 0;
    // SAFETY: plain size query with valid pointers.
    let status = unsafe { AudioObjectGetPropertyDataSize(system, NonNull::from(&addr), 0, null(), NonNull::from(&mut size)) };
    if status != 0 {
        bail!("listing audio devices (OSStatus {status})");
    }
    let mut capacity = size as usize / mem::size_of::<AudioObjectID>() + 4; // a little slack
    // If the list filled the whole buffer it may have grown in between: read again, bigger.
    for _ in 0..4 {
        let mut ids = vec![0 as AudioObjectID; capacity];
        let mut size = (capacity * mem::size_of::<AudioObjectID>()) as u32;
        // SAFETY: `ids` is a zeroed, writable buffer of `size` bytes; CoreAudio writes at most
        // that and reports in `size` how much it wrote.
        let status = unsafe {
            AudioObjectGetPropertyData(system, NonNull::from(&addr), 0, null(), NonNull::from(&mut size), NonNull::from(ids.as_mut_slice()).cast())
        };
        let n = size as usize / mem::size_of::<AudioObjectID>();
        if status == 0 && n < capacity {
            ids.truncate(n);
            return Ok(ids);
        }
        capacity *= 2; // full (or "too small"): it grew
    }
    bail!("listing audio devices: the list kept changing")
}

fn device_name(id: AudioObjectID) -> Option<String> {
    let addr = address(kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal);
    let mut name: *const CFString = null();
    let mut size = mem::size_of::<*const CFString>() as u32;
    // SAFETY: the property is a CFStringRef that we receive retained (+1), into a pointer-sized,
    // writable slot.
    let status = unsafe {
        AudioObjectGetPropertyData(id, NonNull::from(&addr), 0, null(), NonNull::from(&mut size), NonNull::from(&mut name).cast())
    };
    let name = NonNull::new(name as *mut CFString).filter(|_| status == 0)?;
    // SAFETY: we own that +1 reference; CFRetained releases it when dropped.
    Some(unsafe { CFRetained::from_raw(name) }.to_string())
}

pub fn devices() -> Result<Vec<DeviceInfo>> {
    let ids = device_ids()?;
    Ok(ids
        .into_iter()
        .enumerate()
        .map(|(index, id)| DeviceInfo {
            index,
            id,
            name: device_name(id).unwrap_or_else(|| format!("device {id}")),
            in_ch: channel_count(id, kAudioObjectPropertyScopeInput),
            out_ch: channel_count(id, kAudioObjectPropertyScopeOutput),
            rate: nominal_rate(id).unwrap_or(0.0),
            bluetooth: is_bluetooth(id),
        })
        .collect())
}

/// A HAL unit pinned to `dev` (never the "default output" unit, which would follow the system
/// default device around), with IO enabled in one direction only.
fn unit_for(dev: &DeviceInfo, input: bool) -> Result<AudioUnit> {
    let mut unit = AudioUnit::new_uninitialized(IOType::HalOutput)?;
    let (on, off) = (1u32, 0u32);
    unit.set_property(kAudioOutputUnitProperty_EnableIO, Scope::Input, Element::Input, Some(if input { &on } else { &off }))?;
    unit.set_property(kAudioOutputUnitProperty_EnableIO, Scope::Output, Element::Output, Some(if input { &off } else { &on }))?;
    unit.set_property(kAudioOutputUnitProperty_CurrentDevice, Scope::Global, Element::Output, Some(&dev.id))?;
    Ok(unit)
}

fn client_format(dev: &DeviceInfo, channels: usize) -> StreamFormat {
    StreamFormat {
        sample_rate: dev.rate,
        sample_format: SampleFormat::F32,
        flags: LinearPcmFlags::IS_FLOAT | LinearPcmFlags::IS_PACKED, // interleaved
        channels: channels as u32,
    }
}

/// This process's IO buffer size for the device (CoreAudio keeps it per process), clamped to
/// what the device supports, so asking for too little gets its minimum rather than its default.
/// Returns the size actually in effect afterwards, with the device's allowed range.
fn set_buffer_size(unit: &mut AudioUnit, frames: u32) -> Option<BufferInfo> {
    let range = unit
        .get_property::<AudioValueRange>(kAudioDevicePropertyBufferFrameSizeRange, Scope::Global, Element::Output)
        .ok()
        .filter(|r| r.mMinimum >= 1.0 && r.mMaximum >= r.mMinimum);
    let frames = range.map_or(frames, |r| (frames as f64).clamp(r.mMinimum, r.mMaximum) as u32);
    // Best effort: if the device still refuses, it just keeps its own size.
    let _ = unit.set_property(kAudioDevicePropertyBufferFrameSize, Scope::Global, Element::Output, Some(&frames));
    let actual = unit.get_property::<u32>(kAudioDevicePropertyBufferFrameSize, Scope::Global, Element::Output).ok()?;
    let (min, max) = range.map_or((0, 0), |r| (r.mMinimum as u32, r.mMaximum as u32));
    Some(BufferInfo { frames: actual, min, max })
}

pub fn open_input(dev: &DeviceInfo, blocksize: u32, mut cb: InputCallback) -> Result<Stream> {
    if dev.in_ch == 0 || dev.rate <= 0.0 {
        bail!("{:?} has no usable input", dev.name);
    }
    let mut unit = unit_for(dev, true)?;
    unit.set_stream_format(client_format(dev, dev.in_ch), Scope::Output, Element::Input)?;
    let buffer = set_buffer_size(&mut unit, blocksize);
    type Args = render_callback::Args<data::Interleaved<f32>>;
    unit.set_input_callback(move |args: Args| {
        cb(&*args.data.buffer, args.data.channels);
        Ok(())
    })?;
    unit.initialize()?;
    unit.start()?;
    Ok(Stream { _unit: unit, buffer })
}

pub fn open_output(dev: &DeviceInfo, blocksize: u32, mut cb: OutputCallback) -> Result<Stream> {
    if dev.out_ch == 0 || dev.rate <= 0.0 {
        bail!("{:?} has no usable output", dev.name);
    }
    let mut unit = unit_for(dev, false)?;
    unit.set_stream_format(client_format(dev, dev.out_ch), Scope::Input, Element::Output)?;
    let buffer = set_buffer_size(&mut unit, blocksize);
    type Args = render_callback::Args<data::Interleaved<f32>>;
    unit.set_render_callback(move |args: Args| {
        cb(args.data.buffer, args.data.channels);
        Ok(())
    })?;
    unit.initialize()?;
    unit.start()?;
    Ok(Stream { _unit: unit, buffer })
}

/// A registered CoreAudio property listener; dropping it unregisters it.
///
/// Uses the block-based API with our own dispatch queue, so notifications arrive on a CoreAudio /
/// libdispatch thread without needing a run loop (a command-line tool doesn't run one).
pub struct Watch {
    object: AudioObjectID,
    addr: AudioObjectPropertyAddress,
    queue: DispatchRetained<DispatchQueue>,
    block: RcBlock<dyn Fn(u32, NonNull<AudioObjectPropertyAddress>)>,
}

impl Drop for Watch {
    fn drop(&mut self) {
        // SAFETY: the same object, address, queue and block that were registered.
        let status = unsafe {
            AudioObjectRemovePropertyListenerBlock(
                self.object,
                NonNull::from(&self.addr),
                Some(&self.queue),
                RcBlock::as_ptr(&self.block),
            )
        };
        // Expected to fail only if the device itself is gone (its listeners go with it).
        if status != 0 && self.object == kAudioObjectSystemObject as AudioObjectID {
            eprintln!("warning: couldn't unregister a CoreAudio listener (OSStatus {status})");
        }
        // Let a notification that was already queued finish before the block can be released.
        // (Our serial queue; its blocks never wait on the thread dropping this.)
        self.queue.exec_sync(|| {});
        // The tests only watch devices that stay put, so there every removal must succeed (a
        // mismatched queue or block would silently leave the listener registered).
        if cfg!(test) && !std::thread::panicking() {
            assert_eq!(status, 0, "unregistering a CoreAudio listener");
        }
    }
}

fn watch(object: AudioObjectID, selector: u32, on_change: impl Fn() + Send + Sync + 'static) -> Result<Watch> {
    let addr = address(selector, kAudioObjectPropertyScopeGlobal);
    let queue = DispatchQueue::new("coreaudiobridge.notifications", None);
    let block: RcBlock<dyn Fn(u32, NonNull<AudioObjectPropertyAddress>)> =
        RcBlock::new(move |_count: u32, _addrs: NonNull<AudioObjectPropertyAddress>| on_change());
    // SAFETY: a valid address and queue; CoreAudio copies the block and keeps it until it's removed
    // (in `Drop`), and the block only captures `Send + Sync` state.
    let status = unsafe {
        AudioObjectAddPropertyListenerBlock(object, NonNull::from(&addr), Some(&queue), RcBlock::as_ptr(&block))
    };
    if status != 0 {
        bail!("couldn't register for CoreAudio notifications (OSStatus {status})");
    }
    Ok(Watch { object, addr, queue, block })
}

/// Call `on_change` whenever devices are added or removed.
pub fn watch_devices(on_change: impl Fn() + Send + Sync + 'static) -> Result<Watch> {
    watch(kAudioObjectSystemObject as AudioObjectID, kAudioHardwarePropertyDevices, on_change)
}

/// Call `on_change` whenever the device's nominal sample rate changes.
pub fn watch_rate(id: u32, on_change: impl Fn() + Send + Sync + 'static) -> Result<Watch> {
    watch(id, kAudioDevicePropertyNominalSampleRate, on_change)
}

/// Tests against the real CoreAudio, so they run only on macOS. They need a BlackHole device
/// (any BlackHole build with inputs and outputs). The stream tests write into it for about a
/// second: silence, or a -100 dBFS DC signal, inaudible if something is listening to it.
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    /// The IO buffer size is per process and device, so stream tests take turns.
    static STREAMS: Mutex<()> = Mutex::new(());

    /// An id no device has.
    const GHOST: AudioObjectID = 0x7FFF_0000;

    fn blackhole() -> DeviceInfo {
        devices()
            .expect("listing devices")
            .into_iter()
            .find(|d| d.name.to_lowercase().contains("blackhole") && d.in_ch > 0 && d.out_ch > 0 && d.rate > 0.0)
            .expect("these tests need a BlackHole device (with inputs and outputs) installed")
    }

    #[test]
    fn lists_devices() {
        let devs = devices().unwrap();
        let mut ids: Vec<_> = devs.iter().map(|d| d.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), devs.len(), "device ids are unique");
        assert!(!ids.contains(&0), "no unknown (0) ids, e.g. from unused slack in the read buffer");
        let bh = blackhole(); // found by name, so names were read
        assert!(!bh.bluetooth, "BlackHole isn't Bluetooth");
        assert!((8000.0..=768_000.0).contains(&bh.rate), "plausible sample rate: {}", bh.rate);
    }

    #[test]
    fn unusable_devices_fail_cleanly() {
        // Property reads on a device that doesn't exist (e.g. one that just went away).
        assert_eq!(nominal_rate(GHOST), None);
        assert_eq!(channel_count(GHOST, kAudioObjectPropertyScopeInput), 0);
        assert_eq!(channel_count(GHOST, kAudioObjectPropertyScopeOutput), 0);
        assert_eq!(device_name(GHOST), None);
        assert!(!is_bluetooth(GHOST));
        // Opening it, as if it vanished between being looked up and being opened.
        let bh = blackhole();
        let ghost = DeviceInfo { id: GHOST, ..bh.clone() };
        assert!(open_input(&ghost, 128, Box::new(|_, _| {})).is_err());
        assert!(open_output(&ghost, 128, Box::new(|_, _| {})).is_err());
        // A direction the device doesn't have, or no usable rate.
        assert!(open_input(&DeviceInfo { in_ch: 0, ..bh.clone() }, 128, Box::new(|_, _| {})).is_err());
        assert!(open_output(&DeviceInfo { out_ch: 0, ..bh.clone() }, 128, Box::new(|_, _| {})).is_err());
        assert!(open_output(&DeviceInfo { rate: 0.0, ..bh }, 128, Box::new(|_, _| {})).is_err());
    }

    #[test]
    fn listeners_register_and_unregister() {
        // Dropping a Watch asserts (in tests) that the listener was actually removed.
        let bh = blackhole();
        for _ in 0..20 {
            let devices = watch_devices(|| {}).expect("device-list listener");
            let rate = watch_rate(bh.id, || {}).expect("sample-rate listener");
            drop(rate);
            drop(devices);
        }
    }

    #[test]
    fn buffer_size_requests_are_clamped_to_the_device_range() {
        let _turn = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
        let bh = blackhole();
        for ask in [1, 64, 1 << 20] {
            let s = open_output(&bh, ask, Box::new(|buf: &mut [f32], _| buf.fill(0.0))).expect("opening BlackHole output");
            let b = s.buffer.expect("buffer size reported");
            assert!(b.max > 0 && b.min <= b.max, "range reported: {b:?}");
            assert_eq!(b.frames, ask.clamp(b.min, b.max), "asked {ask}: {b:?}");
        }
    }

    #[test]
    fn streams_run_at_the_device_rate_and_loop_back() {
        const LEVEL: f32 = 1e-5; // -100 dBFS
        let _turn = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
        let bh = blackhole();
        let (written, read) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        let peak = Arc::new(AtomicU32::new(0)); // f32 bits: for non-negative floats, same order as the values

        let w = written.clone();
        let out = open_output(
            &bh,
            128,
            Box::new(move |buf: &mut [f32], ch: usize| {
                buf.fill(LEVEL);
                w.fetch_add((buf.len() / ch) as u64, Relaxed);
            }),
        )
        .expect("opening BlackHole output");
        let (r, p) = (read.clone(), peak.clone());
        let inp = open_input(
            &bh,
            128,
            Box::new(move |buf: &[f32], ch: usize| {
                let m = buf.iter().fold(0f32, |m, s| m.max(s.abs()));
                p.fetch_max(m.to_bits(), Relaxed);
                r.fetch_add((buf.len() / ch) as u64, Relaxed);
            }),
        )
        .expect("opening BlackHole input");

        thread::sleep(Duration::from_millis(500)); // past the start-up
        let (w0, r0, t0) = (written.load(Relaxed), read.load(Relaxed), Instant::now());
        thread::sleep(Duration::from_secs(1));
        let dt = t0.elapsed().as_secs_f64();
        let (w1, r1) = (written.load(Relaxed), read.load(Relaxed));
        drop((out, inp));

        for (what, frames) in [("output", w1 - w0), ("input", r1 - r0)] {
            let rate = frames as f64 / dt;
            assert!(
                (rate / bh.rate - 1.0).abs() < 0.15,
                "{what} callbacks ran at {rate:.0} frames/s; {} is at {} Hz",
                bh.name,
                bh.rate
            );
        }
        let peak = f32::from_bits(peak.load(Relaxed));
        assert!(peak >= LEVEL * 0.5, "what was written to {} should come back on its input (peak {peak:e})", bh.name);
    }
}
