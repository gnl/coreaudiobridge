//! Audio device access. The real backend is CoreAudio (macOS only); elsewhere a fake backend
//! with simulated devices is used so the whole program can be exercised in tests.

#[cfg(target_os = "macos")]
mod mac;
#[cfg(target_os = "macos")]
pub use mac::{Stream, Watch, devices, open_input, open_output, watch_devices, watch_rate};

#[cfg(not(target_os = "macos"))]
mod fake;
#[cfg(not(target_os = "macos"))]
pub use fake::{Stream, Watch, devices, open_input, open_output, watch_devices, watch_rate};

/// Called on the input device's audio thread with interleaved samples and the channel count.
pub type InputCallback = Box<dyn FnMut(&[f32], usize) + Send + 'static>;
/// Called on the output device's audio thread with the interleaved buffer to fill.
pub type OutputCallback = Box<dyn FnMut(&mut [f32], usize) + Send + 'static>;

/// The IO buffer size a stream actually got, and what the device allows.
#[derive(Clone, Copy, Debug)]
pub struct BufferInfo {
    pub frames: u32,
    pub min: u32,
    pub max: u32,
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub index: usize,
    pub id: u32,
    pub name: String,
    pub in_ch: usize,
    pub out_ch: usize,
    pub rate: f64,
    /// Bluetooth (classic or LE). Opening a Bluetooth device's mic switches the whole device
    /// to its call profile, which changes its output too.
    pub bluetooth: bool,
}
