import threading
import time

import pyaudio
import numpy as np


class AudioAnalyzer:
    """Captures and analyzes audio on its own thread; the getters return the
    latest result immediately. Reading inside the render loop would cap the
    frame rate at the chunk rate, and fall behind the music below it."""

    SPECTRUM_BINS = 32

    def __init__(self, chunk=1024, rate=44100, device_index: int | None = None):
        self.chunk = chunk
        self.rate = rate
        self.pa = pyaudio.PyAudio()
        self.stream = None
        self._device_index = device_index
        # Held when (re)opening the stream so a device switch can't race
        # against an in-flight read in get_bands().
        self._device_lock = threading.Lock()
        # Half-chunk hops with a full-chunk window: updates ~86x a second.
        self.hop = chunk // 2
        self._samples = np.zeros(chunk, dtype=np.float32)
        self._open_stream(device_index)

        # Envelope follower: fast attack so transients punch through,
        # slow release (controlled by smoothing_factor) keeps them visible.
        self.smoothed_bands = np.array([0.0, 0.0, 0.0])
        self.smoothing_factor = 0.5
        self.attack_factor = 0.15

        # Hann window — without it, spectral leakage bleeds energy between bands.
        self.window = np.hanning(chunk).astype(np.float32)

        # Musical EQ split (Hz), mapped to FFT bins for this sample rate.
        freqs = np.fft.rfftfreq(chunk, d=1.0 / rate)
        self.bass_mask = (freqs >= 20.0)   & (freqs < 250.0)
        self.mid_mask  = (freqs >= 250.0)  & (freqs < 2000.0)
        self.high_mask = (freqs >= 2000.0) & (freqs < 8000.0)

        # Per-band running peak for auto-gain. Peaks decay slowly so the
        # visualization doesn't over-react during quiet passages.
        self.peaks = np.array([0.05, 0.05, 0.05])
        self.peak_decay = 0.995  # ~5s half-life at 30fps
        self.peak_floor = 0.02   # ignore signals below room noise

        # Log-spaced spectrum, 40 Hz to 10 kHz. Every bin spans at least one
        # FFT bin so the low end has no gaps.
        edges = np.geomspace(40.0, 10000.0, self.SPECTRUM_BINS + 1) * chunk / rate
        self._spec_lo = np.floor(edges[:-1]).astype(int)
        self._spec_hi = np.maximum(np.ceil(edges[1:]).astype(int), self._spec_lo + 1)
        self._spec_peak = np.full(self.SPECTRUM_BINS, 0.05)
        self._spectrum = np.zeros(self.SPECTRUM_BINS)

        # Beat: a bass jump well above its recent average.
        self._bass_avg = 0.0
        self._last_beat_t = 0.0
        self._beat_count = 0

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    @classmethod
    def list_input_devices(cls) -> list[tuple[int, str]]:
        """Enumerate all input-capable devices. Returns [(index, label)].
        Each PyAudio init re-queries the OS so newly-plugged devices appear
        on the next refresh. PulseAudio/PipeWire 'monitor' sources show up
        here too — that's how to capture system audio on Linux."""
        out: list[tuple[int, str]] = []
        pa = pyaudio.PyAudio()
        try:
            for i in range(pa.get_device_count()):
                try:
                    info = pa.get_device_info_by_index(i)
                except Exception:
                    continue
                if info.get("maxInputChannels", 0) > 0:
                    name = str(info.get("name", f"device {i}"))
                    out.append((i, name))
        finally:
            pa.terminate()
        return out

    def _open_stream(self, device_index: int | None) -> None:
        """Close any existing stream and open a new one on the chosen device.
        Caller is responsible for holding _device_lock. None resolves to the
        OS default input device, but we record the resolved index so the UI
        combo can reflect the real selection rather than 'default'."""
        if self.stream is not None:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        if device_index is None:
            try:
                device_index = int(self.pa.get_default_input_device_info().get("index"))
            except Exception:
                device_index = None
        try:
            kwargs = dict(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.rate,
                input=True,
                frames_per_buffer=self.chunk,
            )
            if device_index is not None:
                kwargs["input_device_index"] = device_index
            self.stream = self.pa.open(**kwargs)
            self._device_index = device_index
        except Exception as e:
            print(f"Warning: Could not open audio stream (device={device_index}): {e}")
            self.stream = None

    def set_device(self, device_index: int | None) -> None:
        """Switch the input device. Safe to call from the UI thread — the
        next get_bands() call will read from the new stream."""
        with self._device_lock:
            if device_index == self._device_index and self.stream is not None:
                return
            self._open_stream(device_index)

    @property
    def current_device(self) -> int | None:
        return self._device_index

    def _capture_loop(self):
        while self._running:
            raw = None
            with self._device_lock:
                if self.stream is not None:
                    try:
                        raw = np.frombuffer(
                            self.stream.read(self.hop, exception_on_overflow=False),
                            dtype=np.int16,
                        ).astype(np.float32) / 32768.0
                    except Exception:
                        pass
            if raw is None or len(raw) != self.hop:
                self.smoothed_bands = np.zeros(3)
                self._spectrum = np.zeros(self.SPECTRUM_BINS)
                time.sleep(0.05)
                continue
            # Yield so set_device() can take the lock between reads.
            time.sleep(0)
            self._samples = np.concatenate((self._samples[self.hop:], raw))
            self._analyze(self._samples)

    def _analyze(self, samples):
        power = np.abs(np.fft.rfft(samples * self.window)) ** 2

        bass = np.sqrt(np.mean(power[self.bass_mask]) + 1e-12)
        mids = np.sqrt(np.mean(power[self.mid_mask])  + 1e-12)
        high = np.sqrt(np.mean(power[self.high_mask]) + 1e-12)
        band_energy = np.array([bass, mids, high])

        # Factors are defined per full chunk; hops are half that, hence **0.5.
        self.peaks = np.maximum(band_energy, self.peaks * self.peak_decay ** 0.5)
        denom = np.maximum(self.peaks, self.peak_floor)
        normalized = np.minimum(band_energy / denom, 1.5)

        rising = normalized > self.smoothed_bands
        mix = np.where(rising, self.attack_factor, self.smoothing_factor) ** 0.5
        self.smoothed_bands = self.smoothed_bands * mix + normalized * (1.0 - mix)

        spec = np.sqrt(np.array([
            power[lo:hi].mean() for lo, hi in zip(self._spec_lo, self._spec_hi)
        ]))
        self._spec_peak = np.maximum(spec, self._spec_peak * self.peak_decay ** 0.5)
        level = spec / np.maximum(self._spec_peak, self.peak_floor)
        self._spectrum = np.where(level > self._spectrum, level, self._spectrum * 0.88)

        now = time.perf_counter()
        if (normalized[0] > 0.35 and normalized[0] > self._bass_avg * 1.4
                and now - self._last_beat_t > 0.25):
            self._last_beat_t = now
            self._beat_count += 1
        self._bass_avg = self._bass_avg * 0.97 + normalized[0] * 0.03

    def get_bands(self):
        return self.smoothed_bands.tolist()

    def get_spectrum(self) -> np.ndarray:
        """SPECTRUM_BINS levels in [0, 1], low to high."""
        return self._spectrum

    def get_beat(self) -> tuple[int, float]:
        """(beats so far, seconds since the last one)."""
        return self._beat_count, time.perf_counter() - self._last_beat_t

    def close(self):
        self._running = False
        self._thread.join(timeout=1.0)
        with self._device_lock:
            if self.stream:
                try:
                    self.stream.stop_stream()
                    self.stream.close()
                except Exception:
                    pass
                self.stream = None
        self.pa.terminate()
