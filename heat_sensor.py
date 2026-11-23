"""
爐邊溫度監測（電腦端）：讀 ESP32 + DHT11 經 USB 序列埠送來的溫度，判斷「爐火使用中」。

ESP32 每 2 秒送一行 JSON：{"t":25.0,"h":60.0}；讀取失敗送 {"err":"read"}（韌體見 esp32/heat_monitor）。

判斷方式
  - 啟動後先收 BASELINE_SAMPLES 筆當作「平常室溫」
  - 比室溫高 HOT_RISE °C 以上，或超過 HOT_ABSOLUTE °C（避免啟動時爐子已開、室溫基準被拉高）→ 爐火使用中
  - 降回門檻以下 HOT_HYSTERESIS °C 才解除，避免在門檻附近來回閃爍
  - 超過 STALE_SECONDS 沒收到資料 → 狀態不明，不判定為使用中
"""
import json
import statistics
import threading
import time

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # 沒裝 pyserial 時整個功能停用，主程式照常運作
    serial = None
    list_ports = None

BAUD = 115200
BASELINE_SAMPLES = 5
HOT_RISE = 5.0
HOT_ABSOLUTE = 45.0
HOT_HYSTERESIS = 1.0
STALE_SECONDS = 10.0
PROBE_SECONDS = 4.0      # 每個序列埠最多試幾秒，看會不會送出溫度資料
RECONNECT_SECONDS = 3.0


class StoveMonitor:
    def __init__(self, port=None):
        self.port = port            # 指定序列埠；None = 自動尋找
        self.connected_port = None
        self.temp = None
        self.humidity = None
        self.baseline = None
        self.hot = False
        self.error = None
        self._samples = []
        self._last_data = 0.0
        self._stop = threading.Event()
        self._thread = None

    # ---- 對外狀態 ----
    @property
    def available(self):
        return serial is not None

    @property
    def fresh(self):
        return self.temp is not None and time.monotonic() - self._last_data < STALE_SECONDS

    @property
    def stove_hot(self):
        """爐火使用中（資料過舊時一律回 False，不誤判）"""
        return self.hot and self.fresh

    def describe(self):
        """給狀態列顯示的一句話"""
        if not self.available:
            return "爐溫：未安裝 pyserial"
        if self.connected_port is None:
            return "爐溫：感測器未連接"
        if not self.fresh:
            return "爐溫：讀取中…" if self.error is None else "爐溫：感測器讀取失敗"
        if self.stove_hot:
            return f"🔥 爐火使用中 {self.temp:.1f}°C"
        return f"爐溫：{self.temp:.1f}°C"

    # ---- 資料處理（不碰硬體，方便測試）----
    def feed_line(self, line, now=None):
        """處理一行序列埠資料；回傳是否為有效溫度。"""
        now = time.monotonic() if now is None else now
        try:
            data = json.loads(line)
        except (ValueError, TypeError):
            return False
        if not isinstance(data, dict):
            return False
        if "err" in data:
            self.error = str(data["err"])
            return False
        try:
            t, h = float(data["t"]), float(data["h"])
        except (KeyError, TypeError, ValueError):
            return False
        self.temp, self.humidity, self.error = t, h, None
        self._last_data = now
        if self.baseline is None:
            self._samples.append(t)
            if len(self._samples) >= BASELINE_SAMPLES:
                self.baseline = statistics.median(self._samples)
        self._update_hot()
        return True

    def _threshold(self):
        if self.baseline is None:
            return HOT_ABSOLUTE
        return min(self.baseline + HOT_RISE, HOT_ABSOLUTE)

    def _update_hot(self):
        limit = self._threshold()
        if self.hot:
            self.hot = self.temp >= limit - HOT_HYSTERESIS
        else:
            self.hot = self.temp >= limit

    # ---- 序列埠 ----
    def start(self):
        if self.available and self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()

    def _candidate_ports(self):
        if self.port:
            return [self.port]
        # USB 轉序列晶片（CP210x、CH340、FTDI 等）都有 VID；藍牙虛擬序列埠沒有，跳過
        return [p.device for p in list_ports.comports() if p.vid is not None]

    def _open_probe(self, device):
        """打開序列埠並等它送出溫度資料；不是 ESP32 溫度計就關掉回傳 None。"""
        try:
            ser = serial.Serial(device, BAUD, timeout=1)
        except (serial.SerialException, OSError):
            return None
        deadline = time.monotonic() + PROBE_SECONDS
        while time.monotonic() < deadline and not self._stop.is_set():
            try:
                line = ser.readline().decode("utf-8", "ignore").strip()
            except (serial.SerialException, OSError):
                break
            if line.startswith("{") and ('"t"' in line or '"err"' in line):
                self.feed_line(line)
                return ser
        ser.close()
        return None

    def _run(self):
        while not self._stop.is_set():
            ser = None
            for device in self._candidate_ports():
                ser = self._open_probe(device)
                if ser is not None:
                    self.connected_port = device
                    break
            if ser is None:
                self.connected_port = None
                self._stop.wait(RECONNECT_SECONDS)
                continue
            try:
                while not self._stop.is_set():
                    line = ser.readline().decode("utf-8", "ignore").strip()
                    if line:
                        self.feed_line(line)
            except (serial.SerialException, OSError):
                pass  # 拔線：回到外圈重新尋找
            finally:
                ser.close()
                self.connected_port = None
