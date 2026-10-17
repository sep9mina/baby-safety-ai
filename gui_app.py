"""
PyQt5 圖形介面整合版 － 萬潤 2026 競賽整合最終版
整合特點：
  - 安全區 / 危險區模式切換（進入警戒 / 離開警戒）
  - 警戒區自動比例存檔與載入（換解析度仍對齊）
  - 最新幀背景讀取器 LatestFrameReader（消除串流延遲、支援斷線自動重連）
  - YOLO11n + ByteTrack 自訂參數（延長緩衝防掉 ID）
  - 連續幀驗證 HSV 色彩直方圖特徵重連（防跳大人、穩定鎖回）
  - 展示模式（玩偶/任何物體鎖定支援）
  - Discord Webhook 彈窗設定、即時測試與冷卻推播（5 秒間隔）
  - 媽媽預錄語音即時防抖動警報（1 秒重播）
"""

import json
import os
import sys
import threading
import time
import requests

import cv2
import numpy as np
from ultralytics import YOLO

from stream_reader import LatestFrameReader, open_capture

from PyQt5.QtCore import QSettings, Qt, QTimer, QUrl
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtMultimedia import QMediaContent, QMediaPlayer
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

# ---- 物件類別與門檻常數 ----
PERSON_CLASS_ID = 0
TEDDY_CLASS_ID = 77             # COCO：teddy bear
TARGET_CLASS_IDS = [PERSON_CLASS_ID, TEDDY_CLASS_ID]
DETECT_CONF = 0.15              # 玩偶信心門檻較低，設為 0.15p

COLOR_TARGET = (0, 0, 255)      # 紅色：鎖定的目標(幼童/玩偶)
COLOR_OTHER = (0, 255, 0)       # 綠色：其他被偵測到的人
COLOR_OBJECT = (160, 160, 160)  # 灰色：展示模式下的其他物體
COLOR_ZONE = (0, 255, 255)      # 黃色：警戒區（危險區模式）
COLOR_SAFE_ZONE = (255, 200, 0) # 淺藍色：安全區模式
COLOR_FOOT = (255, 0, 255)      # 洋紅色：腳點標記

# ---- 區域類型 ----
ZONE_MODE_DANGER = "danger"     # 危險區：幼童「進入」區域就警報
ZONE_MODE_SAFE = "safe"         # 安全區：幼童「離開」區域就警報

MODEL_NAME = "yolo11n.pt"
TRACKER_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bytetrack_custom.yaml")

# ---- 語音警報參數 ----
ALERT_ENTER_FRAMES = 4          # 連續幾幀處於危險狀態才觸發警報
ALERT_LEAVE_FRAMES = 10         # 連續幾幀不在危險狀態才算脫離
ALERT_REPLAY_SECONDS = 1.0      # 重複播放間隔：1.0 秒
DEFAULT_AUDIO_NAMES = ("mom_voice.wav", "mom_voice.mp3")

# ---- Discord 推播模組 ----
DISCORD_WEBHOOK_URL = "https://discord.com/api/webhooks/1557385801170559076/MUWJ4qb4wzEyAyrr9KsT_QIFDzsv2psQu2vUCYro1axcxTWv7Xzo8DoFn4XFPd2HQQCV"
DISCORD_NOTIFY_COOLDOWN = 5.0   # 發送間隔：5.0 秒
_last_discord_notify_time = 0.0
_active_webhook_url = DISCORD_WEBHOOK_URL


def set_webhook_url(url):
    global _active_webhook_url
    _active_webhook_url = url or DISCORD_WEBHOOK_URL


def send_discord_test(url):
    """送一則純文字測試訊息，回傳 (成功與否, 說明)"""
    try:
        r = requests.post(url, data={"content": "✅ 寶寶守護系統：Discord 通知連線測試成功"}, timeout=5)
        if r.status_code in (200, 204):
            return True, "測試訊息已送出，請到 Discord 頻道確認"
        return False, f"Discord 回應錯誤（HTTP {r.status_code}），請確認網址是否正確"
    except Exception as e:
        return False, f"無法連線至 Discord：{e}"


def _discord_worker(img_path, child_id, zone_mode):
    """在背景執行緒中傳送截圖與文字，避免畫面掉幀"""
    try:
        event = "已離開安全區" if zone_mode == ZONE_MODE_SAFE else "已進入危險警戒區"
        payload = {
            "content": f"🚨 **【即時危險警報】**\n偵測到目標幼童（ID: {child_id}）{event}！請立即確認現場狀況！"
        }
        with open(img_path, "rb") as f:
            files = {"file": (os.path.basename(img_path), f, "image/jpeg")}
            requests.post(_active_webhook_url, data=payload, files=files, timeout=5)
        print(f"[通知成功] 已發送即時危險截圖至 Discord (目標 ID: {child_id})")
    except Exception as e:
        print(f"⚠️ [通知失敗] 無法連線至 Discord: {e}")


def send_parent_alert(frame, child_id, zone_mode=ZONE_MODE_DANGER):
    global _last_discord_notify_time
    now = time.monotonic()
    if now - _last_discord_notify_time < DISCORD_NOTIFY_COOLDOWN:
        return

    _last_discord_notify_time = now
    os.makedirs("snapshots", exist_ok=True)
    img_filename = f"snapshots/alert_{int(time.time())}_child{child_id}.jpg"
    cv2.imwrite(img_filename, frame)

    t = threading.Thread(
        target=_discord_worker,
        args=(img_filename, child_id, zone_mode),
        daemon=True
    )
    t.start()


# ---- Re-ID 顏色比對門檻 ----
REID_SIMILARITY_THRESHOLD = 0.55  # 相似度門檻
REID_CONFIRM_FRAMES = 3          # 連續 3 幀確認，防止跳到路人身上

PANEL_STYLE = """
QWidget#panel { background: #f8fafc; }
QGroupBox {
    font-size: 14px; font-weight: bold; color: #111827;
    border: 1px solid #e2e8f0; border-radius: 10px;
    margin-top: 20px; padding: 16px 8px 8px 8px; background: #ffffff;
}
QGroupBox::title {
    subcontrol-origin: margin; subcontrol-position: top left;
    left: 10px; top: 0px; padding: 1px 6px;
    background: #f8fafc; color: #111827;
}
QPushButton {
    background: #f1f5f9; color: #0f172a; border: 1px solid #cbd5e1;
    border-radius: 8px; padding: 4px 8px; font-size: 14px; font-weight: bold;
}
QPushButton:hover { background: #e2e8f0; }
QPushButton:pressed { background: #cbd5e1; }
QPushButton:checked { background: #2563eb; color: #ffffff; border: 1px solid #1d4ed8; }
QPushButton#primary { background: #16a34a; color: #ffffff; border: 1px solid #15803d; }
QPushButton#primary:hover { background: #15803d; }
QPushButton#danger { background: #fee2e2; color: #b91c1c; border: 1px solid #fca5a5; }
QPushButton#danger:hover { background: #fecaca; }
QComboBox {
    background: #ffffff; color: #0f172a; border: 1px solid #cbd5e1;
    border-radius: 6px; padding: 4px 8px; font-size: 14px;
}
"""

ALERT_STYLES = {
    "idle": ("待機中\n尚未鎖定目標", "#e5e7eb", "#374151"),
    "nozone": ("目標已鎖定\n尚未設定警戒區", "#dbeafe", "#1e40af"),
    "lost": ("目標短暫離開\n正在自動比對特徵...", "#fed7aa", "#9a3412"),
    "safe": ("安全\n幼童在警戒區外", "#bbf7d0", "#166534"),
    "danger_on": ("危險！\n幼童進入警戒區", "#dc2626", "#ffffff"),
    "danger_off": ("危險！\n幼童進入警戒區", "#fecaca", "#991b1b"),
    "safe_in": ("安全\n幼童在安全區內", "#bbf7d0", "#166534"),
    "left_on": ("危險！\n幼童離開安全區", "#dc2626", "#ffffff"),
    "left_off": ("危險！\n幼童離開安全區", "#fecaca", "#991b1b"),
}


def get_foot_point(x1, y1, x2, y2):
    return (x1 + x2) // 2, y2


def is_inside_zone(zone_points, point):
    if len(zone_points) < 3:
        return False
    contour = np.array(zone_points, dtype=np.int32).reshape((-1, 1, 2))
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0


def extract_color_hist(frame, x1, y1, x2, y2):
    """擷取人體軀幹/玩偶中心區域並計算 HSV 色彩直方圖（含邊界裁切防護）。"""
    fh, fw = frame.shape[:2]
    x1, x2 = max(0, x1), min(fw, x2)
    y1, y2 = max(0, y1), min(fh, y2)

    h_box = y2 - y1
    w_box = x2 - x1
    if h_box <= 10 or w_box <= 10:
        return None

    # 取中心區塊，避開背景雜訊
    crop_y1 = int(y1 + h_box * 0.2)
    crop_y2 = int(y1 + h_box * 0.8)
    crop_x1 = int(x1 + w_box * 0.15)
    crop_x2 = int(x2 - w_box * 0.15)

    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def find_available_cameras(max_index=5):
    available = []
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            available.append(i)
            cap.release()
    return available


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("寶寶不可以喔！幼童危險區域邊緣視覺偵測與主動干預系統")
        self.resize(1280, 760)

        # ---- 狀態變數 ----
        self.target_id = None
        self.target_color_hist = None
        self.target_cls = None
        self._reset_reid()
        self.boxes = []
        self.drawing_zone = False
        self.zone_points = []
        self.zone_closed = False
        self.setting_target_mode = True
        self._last_frame_size = None
        self._current_raw_frame = None

        self.drawing_rect = False
        self.rect_start = None
        self.rect_cur = None
        self.mirror = False

        self._alert_key = None
        self._in_zone_frames = 0
        self._out_zone_frames = 0
        self._last_voice_time = 0.0
        self.audio_path = None
        self.settings = QSettings("BaoBao", "GuiApp")
        saved_mode = str(self.settings.value("zone_mode", ZONE_MODE_DANGER))
        self.zone_mode = ZONE_MODE_SAFE if saved_mode == ZONE_MODE_SAFE else ZONE_MODE_DANGER
        self._pending_zone_ratios = self._load_saved_zone()

        self.player = QMediaPlayer(self)
        self.player.setVolume(80)
        self.player.error.connect(self._on_player_error)

        self.model = YOLO(MODEL_NAME)

        # ---- 攝影機來源解析 ----
        default_src = 0
        if "--source" in sys.argv:
            idx = sys.argv.index("--source")
            if idx + 1 < len(sys.argv):
                val = sys.argv[idx + 1]
                default_src = int(val) if val.isdigit() else val

        self.camera_index = default_src
        self.cap = None
        self.open_camera(self.camera_index)

        self.video_label = QLabel("尚未開啟攝影機")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video_label.setStyleSheet("background: #111827; color: #9ca3af; font-size: 16px; border-radius: 12px;")
        self.video_label.mousePressEvent = self.on_video_click
        self.video_label.mouseMoveEvent = self.on_video_move
        self.video_label.mouseReleaseEvent = self.on_video_release

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("就緒")
        self.discord_label = QLabel()
        self.status.addPermanentWidget(self.discord_label)
        self._apply_discord_url(str(self.settings.value("discord_url", "")))
        self.demo_label = QLabel()
        self.status.addPermanentWidget(self.demo_label)

        self._build_menu()
        self._update_demo_label()
        self._build_central()
        self._load_saved_audio()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def _build_menu(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("檔案(&F)")
        exit_action = QAction("離開程式", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        camera_menu = menubar.addMenu("相機(&C)")
        select_camera_action = QAction("選擇攝影機...", self)
        select_camera_action.triggered.connect(self.on_select_camera)
        camera_menu.addAction(select_camera_action)

        view_menu = menubar.addMenu("顯示(&V)")
        self.mirror_action = QAction("鏡像畫面", self, checkable=True)
        self.mirror_action.setChecked(self.mirror)
        self.mirror_action.triggered.connect(self.on_toggle_mirror)
        view_menu.addAction(self.mirror_action)

        target_menu = menubar.addMenu("目標(&T)")
        self.set_target_action = QAction("設定目標模式（點擊畫面鎖定幼童）", self, checkable=True)
        self.set_target_action.setChecked(True)
        self.set_target_action.triggered.connect(self.on_toggle_target_mode)
        target_menu.addAction(self.set_target_action)

        self.demo_mode_action = QAction("展示模式（可鎖定任何物體，用娃娃代替幼童）", self, checkable=True)
        self.demo_mode_action.setChecked(self.settings.value("demo_mode", "false") == "true")
        self.demo_mode_action.triggered.connect(self.on_toggle_demo_mode)
        target_menu.addAction(self.demo_mode_action)

        self.clear_target_action = QAction("解除目標鎖定", self)
        self.clear_target_action.triggered.connect(self.on_clear_target)
        target_menu.addAction(self.clear_target_action)

        zone_menu = menubar.addMenu("警戒區(&Z)")
        self.draw_zone_action = QAction("開始畫警戒區", self, checkable=True)
        self.draw_zone_action.triggered.connect(self.on_toggle_draw_zone)
        zone_menu.addAction(self.draw_zone_action)

        self.draw_rect_action = QAction("矩形框選警戒區", self, checkable=True)
        self.draw_rect_action.triggered.connect(self.on_toggle_draw_rect)
        zone_menu.addAction(self.draw_rect_action)

        self.close_zone_action = QAction("封閉警戒區", self)
        self.close_zone_action.triggered.connect(self.on_close_zone)
        zone_menu.addAction(self.close_zone_action)

        self.clear_zone_action = QAction("清除警戒區", self)
        self.clear_zone_action.triggered.connect(self.on_clear_zone)
        zone_menu.addAction(self.clear_zone_action)

        alarm_menu = menubar.addMenu("語音警報(&A)")
        self.alarm_enable_action = QAction("啟用語音警報", self, checkable=True)
        self.alarm_enable_action.setChecked(True)
        self.alarm_enable_action.triggered.connect(self.on_toggle_alarm)
        alarm_menu.addAction(self.alarm_enable_action)

        self.choose_audio_action = QAction("選擇語音檔...", self)
        self.choose_audio_action.triggered.connect(self.on_choose_audio)
        alarm_menu.addAction(self.choose_audio_action)

        self.test_audio_action = QAction("試播語音", self)
        self.test_audio_action.triggered.connect(self.on_test_audio)
        alarm_menu.addAction(self.test_audio_action)

        settings_menu = menubar.addMenu("設定(&S)")
        discord_action = QAction("Discord 通知網址...", self)
        discord_action.triggered.connect(self.on_discord_settings)
        settings_menu.addAction(discord_action)

        help_menu = menubar.addMenu("說明(&H)")
        about_action = QAction("關於本系統", self)
        about_action.triggered.connect(self.on_about)
        help_menu.addAction(about_action)

    def on_toggle_demo_mode(self, on):
        self.settings.setValue("demo_mode", "true" if on else "false")
        self._update_demo_label()
        self.status.showMessage("展示模式開啟：點選娃娃即可鎖定" if on else "展示模式關閉：只偵測人", 3000)

    def _update_demo_label(self):
        self.demo_label.setText("偵測：展示模式（任何物體）" if self.demo_mode_action.isChecked() else "偵測：只偵測人")

    def _apply_discord_url(self, url):
        url = url.strip()
        set_webhook_url(url)
        self.discord_label.setText("Discord：自訂" if url else "Discord：預設（Demo）")

    def on_discord_settings(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Discord 通知網址")
        dlg.resize(560, 150)
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel("貼上你的 Discord Webhook 網址（留空 = 使用預設 Demo 頻道）："))
        edit = QLineEdit(str(self.settings.value("discord_url", "")))
        edit.setPlaceholderText("https://discord.com/api/webhooks/...")
        layout.addWidget(edit)

        row = QHBoxLayout()
        test_btn = QPushButton("測試發送")
        reset_btn = QPushButton("恢復預設")
        save_btn = QPushButton("儲存")
        cancel_btn = QPushButton("取消")
        for b in (test_btn, reset_btn, save_btn, cancel_btn):
            row.addWidget(b)
        layout.addLayout(row)

        def on_test():
            url = edit.text().strip() or DISCORD_WEBHOOK_URL
            ok, msg = send_discord_test(url)
            (QMessageBox.information if ok else QMessageBox.warning)(dlg, "測試結果", msg)

        def on_save():
            url = edit.text().strip()
            if url and not url.startswith("https://discord.com/api/webhooks/"):
                QMessageBox.warning(dlg, "網址格式不對", "Webhook 網址應以 https://discord.com/api/webhooks/ 開頭")
                return
            dlg.accept()

        test_btn.clicked.connect(on_test)
        reset_btn.clicked.connect(lambda: edit.setText(""))
        save_btn.clicked.connect(on_save)
        cancel_btn.clicked.connect(dlg.reject)

        if dlg.exec_() == QDialog.Accepted:
            url = edit.text().strip()
            if url:
                self.settings.setValue("discord_url", url)
            else:
                self.settings.remove("discord_url")
            self._apply_discord_url(url)
            self.status.showMessage("Discord 通知網址已更新", 3000)

    def _make_button(self, text, action, checkable=False, name=None, tip=None):
        btn = QPushButton(text)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setMinimumHeight(36)
        btn.setCheckable(checkable)
        if name:
            btn.setObjectName(name)
        if tip:
            btn.setToolTip(tip)
        btn.clicked.connect(lambda _checked=False, a=action: a.trigger())
        return btn

    def _build_central(self):
        panel = QWidget()
        panel.setObjectName("panel")
        panel.setStyleSheet(PANEL_STYLE)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(8, 8, 8, 8)
        panel_layout.setSpacing(6)

        self.alert_label = QLabel()
        self.alert_label.setAlignment(Qt.AlignCenter)
        self.alert_label.setWordWrap(True)
        self.alert_label.setMinimumHeight(90)
        panel_layout.addWidget(self.alert_label)

        self.mode_label = QLabel()
        self.mode_label.setWordWrap(True)
        self.mode_label.setStyleSheet(
            "color: #1e3a8a; background: #eff6ff; border-radius: 8px; padding: 6px 8px; font-size: 13px; font-weight: bold;"
        )
        panel_layout.addWidget(self.mode_label)

        # 1. 目標管理
        target_box = QGroupBox("目標設定")
        target_layout = QVBoxLayout(target_box)
        self.btn_target = self._make_button("鎖定目標（點選畫面）", self.set_target_action, checkable=True)
        self.btn_clear_target = self._make_button("解除鎖定", self.clear_target_action, name="danger")
        target_layout.addWidget(self.btn_target)
        target_layout.addWidget(self.btn_clear_target)
        panel_layout.addWidget(target_box)

        # 2. 警戒區（危險區/安全區雙模式）
        zone_box = QGroupBox("警戒區防護")
        zone_layout = QVBoxLayout(zone_box)
        self.zone_mode_combo = QComboBox()
        self.zone_mode_combo.addItem("危險區（進入就警報）", ZONE_MODE_DANGER)
        self.zone_mode_combo.addItem("安全區（離開就警報）", ZONE_MODE_SAFE)
        self.zone_mode_combo.setCurrentIndex(self.zone_mode_combo.findData(self.zone_mode))
        self.zone_mode_combo.activated.connect(self.on_zone_mode_changed)
        zone_layout.addWidget(self.zone_mode_combo)

        self.btn_rect = self._make_button("矩形框選（拖曳）", self.draw_rect_action, checkable=True)
        self.btn_poly = self._make_button("多邊形（逐點點擊）", self.draw_zone_action, checkable=True)
        zone_layout.addWidget(self.btn_rect)
        zone_layout.addWidget(self.btn_poly)

        zone_row = QHBoxLayout()
        self.btn_close_zone = self._make_button("封閉區域", self.close_zone_action, name="primary")
        self.btn_clear_zone = self._make_button("清除區域", self.clear_zone_action, name="danger")
        zone_row.addWidget(self.btn_close_zone)
        zone_row.addWidget(self.btn_clear_zone)
        zone_layout.addLayout(zone_row)
        panel_layout.addWidget(zone_box)

        # 3. 語音警報
        voice_box = QGroupBox("語音警報干預")
        voice_layout = QVBoxLayout(voice_box)
        self.btn_alarm = self._make_button("啟用語音警報", self.alarm_enable_action, checkable=True)
        voice_layout.addWidget(self.btn_alarm)
        self.audio_label = QLabel("語音檔：未設定")
        self.audio_label.setWordWrap(True)
        self.audio_label.setStyleSheet("color: #475569; font-size: 12px;")
        voice_layout.addWidget(self.audio_label)

        voice_row = QHBoxLayout()
        self.btn_choose_audio = self._make_button("選擇語音檔", self.choose_audio_action)
        self.btn_test_audio = self._make_button("試播", self.test_audio_action)
        voice_row.addWidget(self.btn_choose_audio, 2)
        voice_row.addWidget(self.btn_test_audio, 1)
        voice_layout.addLayout(voice_row)

        volume_row = QHBoxLayout()
        volume_label = QLabel("音量")
        volume_label.setStyleSheet("color: #0f172a; font-size: 13px; font-weight: bold;")
        self.volume_slider = QSlider(Qt.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(self.player.volume())
        self.volume_slider.valueChanged.connect(self.player.setVolume)
        volume_row.addWidget(volume_label)
        volume_row.addWidget(self.volume_slider, 1)
        voice_layout.addLayout(volume_row)
        panel_layout.addWidget(voice_box)

        # 4. 視訊來源與顯示
        cam_box = QGroupBox("視訊來源")
        cam_layout = QVBoxLayout(cam_box)
        self.camera_combo = QComboBox()
        self.camera_combo.addItem(f"攝影機 {self.camera_index}", self.camera_index)
        self.camera_combo.activated.connect(self.on_camera_combo_activated)
        cam_layout.addWidget(self.camera_combo)

        cam_btn_row = QHBoxLayout()
        self.btn_scan = QPushButton("重新掃描")
        self.btn_scan.setCursor(Qt.PointingHandCursor)
        self.btn_scan.setMinimumHeight(36)
        self.btn_scan.clicked.connect(self.on_scan_cameras)
        self.btn_mirror = self._make_button("鏡像畫面", self.mirror_action, checkable=True)
        cam_btn_row.addWidget(self.btn_scan, 2)
        cam_btn_row.addWidget(self.btn_mirror, 1)
        cam_layout.addLayout(cam_btn_row)
        panel_layout.addWidget(cam_box)

        panel_layout.addStretch(1)

        container = QWidget()
        root = QHBoxLayout(container)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        scroll.setMinimumWidth(275)
        scroll.setStyleSheet("QScrollArea { background: #f8fafc; border: none; }")
        root.addWidget(self.video_label, 3)
        root.addWidget(scroll, 1)
        self.setCentralWidget(container)

        for act in (
            self.set_target_action,
            self.draw_zone_action,
            self.draw_rect_action,
            self.mirror_action,
            self.alarm_enable_action,
        ):
            act.toggled.connect(self._sync_buttons)

        self._sync_buttons()
        self._set_alert("idle")

    def _sync_buttons(self, *_):
        pairs = [
            (self.btn_target, self.set_target_action),
            (self.btn_poly, self.draw_zone_action),
            (self.btn_rect, self.draw_rect_action),
            (self.btn_mirror, self.mirror_action),
            (self.btn_alarm, self.alarm_enable_action),
        ]
        for btn, act in pairs:
            btn.setChecked(act.isChecked())

        if self.set_target_action.isChecked():
            mode = "目前模式：鎖定目標\n點選畫面上的幼童或玩偶"
        elif self.draw_rect_action.isChecked():
            mode = "目前模式：矩形框選\n在畫面上按住左鍵拖曳"
        elif self.draw_zone_action.isChecked():
            mode = "目前模式：多邊形\n逐點點擊，完成後按「封閉區域」"
        else:
            mode = "目前模式：待機"
        self.mode_label.setText(mode)

    def _set_alert(self, key):
        if key == self._alert_key:
            return
        self._alert_key = key
        text, bg, fg = ALERT_STYLES[key]
        self.alert_label.setText(text)
        self.alert_label.setStyleSheet(
            f"background: {bg}; color: {fg}; border-radius: 14px; padding: 8px; font-size: 20px; font-weight: bold;"
        )

    def _update_alert_indicator(self, target_found, target_danger):
        safe_mode = self.zone_mode == ZONE_MODE_SAFE
        if self.target_id is None:
            key = "idle"
        elif not self.zone_closed:
            key = "nozone"
        elif not target_found:
            key = "lost"
        elif target_danger:
            blink_on = int(time.monotonic() * 3) % 2 == 0
            if safe_mode:
                key = "left_on" if blink_on else "left_off"
            else:
                key = "danger_on" if blink_on else "danger_off"
        else:
            key = "safe_in" if safe_mode else "safe"
        self._set_alert(key)

    def on_zone_mode_changed(self, idx):
        mode = self.zone_mode_combo.itemData(idx)
        if mode == self.zone_mode:
            return
        self.zone_mode = mode
        self.settings.setValue("zone_mode", mode)
        self._in_zone_frames = 0
        self._out_zone_frames = 0
        name = "安全區：離開區域警報" if mode == ZONE_MODE_SAFE else "危險區：進入區域警報"
        self.status.showMessage(f"區域類型已切換為【{name}】", 3000)

    # ------------------------------------------------------------------
    # 警戒區自動比例存檔與載入
    # ------------------------------------------------------------------
    def _save_zone(self):
        if self.zone_closed and self._last_frame_size is not None:
            w, h = self._last_frame_size
            ratios = [[round(x / w, 4), round(y / h, 4)] for x, y in self.zone_points]
            self.settings.setValue("zone_points", json.dumps(ratios))
        else:
            self.settings.remove("zone_points")

    def _load_saved_zone(self):
        raw = self.settings.value("zone_points", "")
        if not raw:
            return None
        try:
            ratios = json.loads(str(raw))
        except ValueError:
            return None
        if not isinstance(ratios, list) or len(ratios) < 3:
            return None
        return ratios

    def _restore_pending_zone(self):
        w, h = self._last_frame_size
        self.zone_points = [(int(rx * w), int(ry * h)) for rx, ry in self._pending_zone_ratios]
        self.zone_closed = True
        self._pending_zone_ratios = None
        self.status.showMessage(f"已自動載入上次儲存之警戒區（{len(self.zone_points)} 頂點）", 3000)

    def open_camera(self, index):
        if self.cap is not None:
            self.cap.stop()
            self.cap = None

        src = int(index) if isinstance(index, str) and index.isdigit() else index
        first_cap = open_capture(src)
        if not first_cap.isOpened():
            first_cap.release()
            QMessageBox.warning(self, "錯誤", f"無法開啟影像來源：{index}")
            return False

        caps = [first_cap]
        self.cap = LatestFrameReader(src, opener=lambda s: caps.pop() if caps else open_capture(s)).start()
        self.camera_index = index
        return True

    def on_select_camera(self):
        available = find_available_cameras()
        items = [f"實體攝影機 {i}" for i in available]
        items.append("自訂 IP 串流網址...")

        choice, ok = QInputDialog.getItem(
            self,
            "選擇影像來源",
            "請選擇實體攝影機或輸入網路串流：",
            items,
            0,
            False,
        )
        if not ok or not choice:
            return

        if choice == "自訂 IP 串流網址...":
            url, ok_input = QInputDialog.getText(
                self,
                "輸入 IP 網址",
                "請輸入 RTSP 或 HTTP 串流網址：",
                text=str(self.camera_index) if isinstance(self.camera_index, str) else "http://",
            )
            if ok_input and url.strip():
                target = url.strip()
                if self.open_camera(target):
                    self._reset_all_targets()
                    self._select_combo(target)
                    self.status.showMessage(f"已切換至串流：{target}", 3000)
        else:
            cam_idx = int(choice.split()[-1])
            if self.open_camera(cam_idx):
                self._reset_all_targets()
                self._select_combo(cam_idx)
                self.status.showMessage(f"已切換至攝影機 {cam_idx}", 3000)

    def _select_combo(self, cam_index):
        idx = self.camera_combo.findData(cam_index)
        if idx < 0:
            self.camera_combo.addItem(f"來源: {cam_index}", cam_index)
            idx = self.camera_combo.findData(cam_index)
        self.camera_combo.setCurrentIndex(idx)

    def on_camera_combo_activated(self, idx):
        cam = self.camera_combo.itemData(idx)
        if cam is None or cam == self.camera_index:
            return
        old = self.camera_index
        if self.open_camera(cam):
            self._reset_all_targets()
            self.zone_points = []
            self.zone_closed = False
            self._pending_zone_ratios = None
            self._save_zone()
            self.status.showMessage("已切換攝影機，目標與區域已重置", 3000)
        else:
            self.open_camera(old)
            self._select_combo(old)

    def on_scan_cameras(self):
        self.timer.stop()
        current = self.camera_index
        if self.cap is not None:
            self.cap.stop()
            self.cap = None

        self.status.showMessage("掃描攝影機中...")
        QApplication.processEvents()
        available = find_available_cameras()

        self.camera_combo.clear()
        for i in available:
            self.camera_combo.addItem(f"攝影機 {i}", i)

        if available:
            target = current if current in available else available[0]
            self.open_camera(target)
            self._select_combo(self.camera_index)
            self.status.showMessage(f"找到 {len(available)} 支可用攝影機", 3000)
        else:
            QMessageBox.warning(self, "錯誤", "找不到可用的攝影機")

        self.timer.start(30)

    def on_toggle_mirror(self, checked):
        self.mirror = checked
        self.zone_points = []
        self.zone_closed = False
        self._pending_zone_ratios = None
        self._save_zone()
        self.status.showMessage("鏡像狀態已變更，警戒區已清除", 3000)

    def on_toggle_target_mode(self, checked):
        self.setting_target_mode = checked
        if checked:
            self.draw_zone_action.setChecked(False)
            self.drawing_zone = False
            self.draw_rect_action.setChecked(False)
            self.drawing_rect = False

    def on_clear_target(self):
        self._reset_all_targets()
        self.status.showMessage("已解除目標鎖定與特徵記憶", 3000)

    def _reset_all_targets(self):
        self.target_id = None
        self.target_color_hist = None
        self.target_cls = None
        self._reset_reid()

    def _reset_reid(self):
        self._others_ids = set()       # 同框出現的非目標，避免搶 ID
        self._reid_candidate = None    # 當前最相似候選
        self._reid_streak = 0          # 連續幾幀確認

    def on_toggle_draw_zone(self, checked):
        self.drawing_zone = checked
        if checked:
            self.set_target_action.setChecked(False)
            self.setting_target_mode = False
            self.draw_rect_action.setChecked(False)
            self.drawing_rect = False
            if self.zone_closed:
                self.zone_points = []
                self.zone_closed = False
            self.draw_zone_action.setText("停止畫警戒區")
        else:
            self.draw_zone_action.setText("開始畫警戒區")

    def on_close_zone(self):
        if len(self.zone_points) >= 3:
            self.zone_closed = True
            self.drawing_zone = False
            self.draw_zone_action.setChecked(False)
            self.draw_zone_action.setText("開始畫警戒區")
            self._save_zone()
            self.status.showMessage(f"警戒區已封閉並存檔（{len(self.zone_points)} 頂點）", 3000)
        else:
            QMessageBox.information(self, "提示", "至少要點 3 個點才能封閉警戒區")

    def on_clear_zone(self):
        self.zone_points = []
        self.zone_closed = False
        self.drawing_zone = False
        self.draw_zone_action.setChecked(False)
        self.draw_rect_action.setChecked(False)
        self.drawing_rect = False
        self.rect_start = self.rect_cur = None
        self._pending_zone_ratios = None
        self._save_zone()
        self.status.showMessage("已清除警戒區", 3000)

    def on_toggle_draw_rect(self, checked):
        self.drawing_rect = checked
        if checked:
            self.set_target_action.setChecked(False)
            self.setting_target_mode = False
            self.draw_zone_action.setChecked(False)
            self.drawing_zone = False
            self.zone_points = []
            self.zone_closed = False
            self.status.showMessage("請按住滑鼠左鍵拖曳框選警戒區", 3000)
        else:
            self.rect_start = self.rect_cur = None

    def on_about(self):
        QMessageBox.information(
            self,
            "關於",
            "「寶寶不可以喔！」\n幼童危險區域邊緣視覺偵測與主動干預系統\n\n萬潤2026創新創意競賽",
        )

    def on_video_click(self, event):
        x, y = self._label_pos_to_frame_pos(event.pos().x(), event.pos().y())
        if x is None:
            return

        if self.drawing_rect:
            self.rect_start = (x, y)
            self.rect_cur = (x, y)
            return

        if self.drawing_zone:
            self.zone_points.append((x, y))
            self.status.showMessage(f"新增警戒點：({x},{y})", 2000)
            return

        if self.setting_target_mode:
            for item in self.boxes:
                # 兼容 track_id, x1, y1, x2, y2, cls_id
                track_id, x1, y1, x2, y2, cls_id = item
                if x1 <= x <= x2 and y1 <= y <= y2:
                    self.target_id = track_id
                    self.target_cls = cls_id
                    self._reset_reid()
                    if self._current_raw_frame is not None:
                        self.target_color_hist = extract_color_hist(self._current_raw_frame, x1, y1, x2, y2)
                    name = self.model.names.get(cls_id, "目標")
                    self.status.showMessage(f"已鎖定 {name} (ID: {track_id})，特徵記憶完成", 3000)
                    return

    def on_video_move(self, event):
        if self.drawing_rect and self.rect_start is not None:
            x, y = self._label_pos_to_frame_pos(event.pos().x(), event.pos().y())
            if x is not None:
                self.rect_cur = (x, y)

    def on_video_release(self, event):
        if self.drawing_rect and self.rect_start is not None and self.rect_cur is not None:
            (x1, y1), (x2, y2) = self.rect_start, self.rect_cur
            left, right = min(x1, x2), max(x1, x2)
            top, bottom = min(y1, y2), max(y1, y2)
            if right - left > 10 and bottom - top > 10:
                self.zone_points = [(left, top), (right, top), (right, bottom), (left, bottom)]
                self.zone_closed = True
                self._save_zone()
                self.status.showMessage("矩形警戒區已設定並存檔", 3000)
            self.rect_start = self.rect_cur = None
            self.drawing_rect = False
            self.draw_rect_action.setChecked(False)

    def _label_pos_to_frame_pos(self, lx, ly):
        if self._last_frame_size is None:
            return None, None
        frame_w, frame_h = self._last_frame_size
        label_w, label_h = self.video_label.width(), self.video_label.height()
        if label_w == 0 or label_h == 0:
            return None, None

        scale = min(label_w / frame_w, label_h / frame_h)
        shown_w, shown_h = frame_w * scale, frame_h * scale
        offset_x = (label_w - shown_w) / 2
        offset_y = (label_h - shown_h) / 2

        fx = (lx - offset_x) / scale
        fy = (ly - offset_y) / scale
        if 0 <= fx < frame_w and 0 <= fy < frame_h:
            return int(fx), int(fy)
        return None, None

    def on_toggle_alarm(self, checked):
        if not checked:
            self.player.stop()
        self.status.showMessage("語音警報已" + ("啟用" if checked else "停用"), 3000)

    def on_choose_audio(self):
        start_dir = os.path.dirname(self.audio_path) if self.audio_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "選擇語音檔", start_dir, "音訊檔 (*.wav *.mp3 *.m4a *.ogg);;所有檔案 (*)"
        )
        if path and self._set_audio(path):
            self.status.showMessage(f"已設定語音檔：{os.path.basename(path)}", 3000)

    def _set_audio(self, path):
        if not os.path.isfile(path):
            return False
        self.audio_path = path
        self.player.setMedia(QMediaContent(QUrl.fromLocalFile(os.path.abspath(path))))
        self.audio_label.setText(f"語音檔：{os.path.basename(path)}")
        self.settings.setValue("audio_path", path)
        return True

    def _load_saved_audio(self):
        saved = self.settings.value("audio_path", "")
        if saved and self._set_audio(str(saved)):
            return
        base = os.path.dirname(os.path.abspath(__file__))
        for name in DEFAULT_AUDIO_NAMES:
            if self._set_audio(os.path.join(base, name)):
                return

    def on_test_audio(self):
        self._play_voice()

    def _play_voice(self):
        self._last_voice_time = time.monotonic()
        if self.audio_path is None:
            self.status.showMessage("尚未設定語音檔", 3000)
            return False
        self.player.stop()
        self.player.setPosition(0)
        self.player.play()
        return True

    def _on_player_error(self, *_):
        self.status.showMessage(f"語音播放失敗：{self.player.errorString()}", 6000)

    def _check_voice_alert(self, target_danger):
        if target_danger:
            self._in_zone_frames += 1
            self._out_zone_frames = 0
        else:
            self._out_zone_frames += 1
            if self._out_zone_frames >= ALERT_LEAVE_FRAMES:
                self._in_zone_frames = 0
            return

        if not self.alarm_enable_action.isChecked():
            return
        if self._in_zone_frames < ALERT_ENTER_FRAMES:
            return
        if self.player.state() == QMediaPlayer.PlayingState:
            return
        if time.monotonic() - self._last_voice_time < ALERT_REPLAY_SECONDS:
            return
        self._play_voice()

    # ------------------------------------------------------------------
    # 影像主迴圈
    # ------------------------------------------------------------------
    def update_frame(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read(timeout=0)
        if not ok:
            return

        if self.mirror:
            frame = cv2.flip(frame, 1)

        self._current_raw_frame = frame.copy()
        self._last_frame_size = (frame.shape[1], frame.shape[0])
        if self._pending_zone_ratios is not None:
            self._restore_pending_zone()

        # 展示模式：娃娃常被識別為 teddy bear 或其他物件，因此不限類別並放寬信心門檻
        is_demo = self.demo_mode_action.isChecked()
        results = self.model.track(
            frame,
            persist=True,
            tracker=TRACKER_CFG,
            classes=None if is_demo else [PERSON_CLASS_ID],
            conf=DETECT_CONF if is_demo else 0.25,
            verbose=False,
        )

        annotated = frame.copy()
        current_boxes = []
        target_in_zone = False
        target_found = False

        boxes = results[0].boxes
        if boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            track_ids = boxes.id.cpu().numpy().astype(int)
            class_ids = boxes.cls.cpu().numpy().astype(int)

            if self.target_id is not None:
                target_found = self.target_id in track_ids

            # 目標在場：記住同框其他人（避免之後跳到大人身上）
            if target_found:
                t_idx = list(track_ids).index(self.target_id)
                tbox = xyxy[t_idx]
                for box, t in zip(xyxy, track_ids):
                    if t != self.target_id and box_iou(box, tbox) < 0.3:
                        self._others_ids.add(int(t))
                self._reid_candidate = None
                self._reid_streak = 0

            # ---- 核心 Re-ID：若目標遺失，利用 HSV 顏色特徵鎖回 ----
            if self.target_id is not None and not target_found and self.target_color_hist is not None:
                best_score = -1.0
                best_id = None
                best_cls = None
                for (x1, y1, x2, y2), track_id, cls_id in zip(xyxy, track_ids, class_ids):
                    if track_id in self._others_ids:
                        continue
                    # 若為一般模式只比對同類別；展示模式則可全域比對
                    if not is_demo and self.target_cls is not None and cls_id != self.target_cls:
                        continue

                    hist = extract_color_hist(frame, int(x1), int(y1), int(x2), int(y2))
                    if hist is not None:
                        score = cv2.compareHist(self.target_color_hist, hist, cv2.HISTCMP_CORREL)
                        if score > best_score:
                            best_score = score
                            best_id = int(track_id)
                            best_cls = int(cls_id)

                if best_score >= REID_SIMILARITY_THRESHOLD:
                    if best_id == self._reid_candidate:
                        self._reid_streak += 1
                    else:
                        self._reid_candidate = best_id
                        self._reid_streak = 1

                    if self._reid_streak >= REID_CONFIRM_FRAMES:
                        self.target_id = best_id
                        self.target_cls = best_cls
                        target_found = True
                        self._reid_candidate = None
                        self._reid_streak = 0
                        self.status.showMessage(f"特徵比對成功！自動鎖定 ID {best_id} (相似度: {best_score:.2f})", 3000)
                else:
                    self._reid_candidate = None
                    self._reid_streak = 0

            # 繪製標記框與判定區域
            for (x1, y1, x2, y2), track_id, cls_id in zip(xyxy, track_ids, class_ids):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                track_id = int(track_id)
                cls_id = int(cls_id)
                current_boxes.append((track_id, x1, y1, x2, y2, cls_id))

                is_target = (track_id == self.target_id)
                is_person = (cls_id == PERSON_CLASS_ID)
                color = COLOR_TARGET if is_target else (COLOR_OTHER if is_person else COLOR_OBJECT)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3 if is_target else (2 if is_person else 1))

                cls_name = self.model.names.get(cls_id, "obj")
                label = f"TARGET {cls_name} id={track_id}" if is_target else f"{cls_name} id={track_id}"
                cv2.putText(annotated, label, (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

                foot_x, foot_y = get_foot_point(x1, y1, x2, y2)
                cv2.circle(annotated, (foot_x, foot_y), 5, COLOR_FOOT, -1)

                if is_target and self.zone_closed:
                    target_in_zone = is_inside_zone(self.zone_points, (foot_x, foot_y))

        # 危險判定：安全區模式離開為危險，危險區模式進入為危險
        target_danger = False
        if self.zone_closed and target_found:
            if self.zone_mode == ZONE_MODE_SAFE:
                target_danger = not target_in_zone
            else:
                target_danger = target_in_zone

        self.boxes = current_boxes
        self._draw_zone(annotated)
        self._draw_status_overlay(annotated, target_found, target_danger)
        self._show_frame(annotated)

        # 狀態面板燈號更新
        self._update_alert_indicator(target_found, target_danger)

        # 語音警報干預
        self._check_voice_alert(target_danger)

        # Discord 背景推播（達連續危險門檻時觸發）
        if target_danger and self._in_zone_frames >= ALERT_ENTER_FRAMES:
            send_parent_alert(annotated, self.target_id, self.zone_mode)

    def _draw_zone(self, annotated):
        if self.drawing_rect and self.rect_start and self.rect_cur:
            cv2.rectangle(annotated, self.rect_start, self.rect_cur, COLOR_ZONE, 2)

        if not self.zone_points:
            return
        zone_color = COLOR_SAFE_ZONE if self.zone_mode == ZONE_MODE_SAFE else COLOR_ZONE
        pts = np.array(self.zone_points, dtype=np.int32)
        if self.zone_closed and len(pts) >= 3:
            overlay = annotated.copy()
            cv2.fillPoly(overlay, [pts], zone_color)
            cv2.addWeighted(overlay, 0.25, annotated, 0.75, 0, dst=annotated)
            cv2.polylines(annotated, [pts], isClosed=True, color=zone_color, thickness=2)
        else:
            cv2.polylines(annotated, [pts], isClosed=False, color=zone_color, thickness=2)
        for px, py in self.zone_points:
            cv2.circle(annotated, (px, py), 4, zone_color, -1)

    def _draw_status_overlay(self, annotated, target_found, target_danger):
        safe_mode = self.zone_mode == ZONE_MODE_SAFE
        if self.drawing_rect:
            mode_text = "Drag to draw rect zone"
        elif self.drawing_zone:
            mode_text = f"Drawing zone... points={len(self.zone_points)}"
        elif self.zone_closed:
            mode_text = "Safe zone ready" if safe_mode else "Danger zone ready"
        else:
            mode_text = "No zone yet"
        cv2.putText(annotated, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if self.target_id is None:
            target_text = "No target locked"
        elif not target_found:
            target_text = f"Target ID {self.target_id} lost (Searching by Color...)"
        else:
            target_text = f"Target locked: ID {self.target_id}"
        cv2.putText(annotated, target_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if self.zone_closed and target_found:
            if target_danger:
                danger_text = "DANGER: TARGET LEFT SAFE ZONE!" if safe_mode else "DANGER: TARGET IN ZONE!"
                cv2.putText(annotated, danger_text, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            else:
                cv2.putText(annotated, "Safe", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    def _show_frame(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.video_label.width(),
            self.video_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.video_label.setPixmap(pixmap)

    def closeEvent(self, event):
        self.timer.stop()
        self.player.stop()
        if self.cap is not None:
            self.cap.stop()
        event.accept()


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
