"""
PyQt5 圖形介面整合版 － 操作者面板版（選單列保留 + 右側按鈕面板）
目標：
  把 Week1~3 的偵測、追蹤、目標鎖定、危險區域判定，整合進一個桌面視窗。
  這一版在原本「選單列」之外，新增右側「操作面板」，
  操作者可以直接點大按鈕完成所有操作，不用再開選單。

跟上一版的關係：
  - 偵測、追蹤、警戒區判定、鏡像、美肌、矩形框選的邏輯完全沒變。
  - 按鈕和選單共用同一組 QAction（單一事實來源），所以兩邊狀態永遠同步：
    在選單點「鏡像」，面板上的鏡像按鈕也會跟著亮起來，反之亦然。
  - 新增：大型狀態燈（待機 / 安全 / 目標遺失 / 危險閃爍）、目前模式提示、
    攝影機下拉選單。美肌固定開啟（沒有開關）。
  - 語音警報：幼童（目標）進入警戒區時，自動播放預錄的媽媽語音檔，主動介入勸阻。
    語音檔放在程式旁邊命名為 mom_voice.wav（或 .mp3）會自動載入，
    也可以在面板「語音警報 → 選擇語音檔」自行選擇，下次開啟會記住。

安裝需求：
  pip install PyQt5 opencv-python ultralytics numpy

用法：
  py gui_app_panel.py
"""

import os
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

from PyQt5.QtCore import QSettings, Qt, QTimer, QUrl
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtMultimedia import QMediaContent, QMediaPlayer
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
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

PERSON_CLASS_ID = 0

# 畫框用的顏色，OpenCV 是 BGR 順序（不是常見的 RGB），跟 week1~3 一致
COLOR_TARGET = (0, 0, 255)      # 紅色：鎖定的目標(幼童)
COLOR_OTHER = (0, 255, 0)       # 綠色：其他被偵測到但沒被鎖定的人
COLOR_ZONE = (0, 255, 255)      # 黃色：警戒區邊線
COLOR_FOOT = (255, 0, 255)      # 洋紅色：腳點標記

MODEL_NAME = "yolo11n.pt"

# ---- 語音警報參數（可依實測調整）----
ALERT_ENTER_FRAMES = 4        # 連續幾幀都在警戒區內，才觸發語音（避免單幀誤判）
ALERT_LEAVE_FRAMES = 10       # 連續幾幀都不在警戒區，才算「真的離開」（避免邊界抖動重複觸發）
ALERT_REPLAY_SECONDS = 2.0    # 小孩一直待在警戒區時，兩次語音開始播放之間的最短間隔
DEFAULT_AUDIO_NAMES = ("mom_voice.wav", "mom_voice.mp3")

# ---------------------------------------------------------------------------
# 操作面板的樣式（Qt 的 CSS，顏色是一般 RGB 十六進位，不是 OpenCV 的 BGR）
# ---------------------------------------------------------------------------
PANEL_STYLE = """
QWidget#panel {
    background: #f8fafc;
}
QGroupBox {
    font-size: 14px;
    font-weight: bold;
    color: #111827;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    margin-top: 20px;
    padding: 16px 8px 8px 8px;
    background: #ffffff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    top: 0px;
    padding: 1px 6px;
    background: #f8fafc;
    color: #111827;
}
QPushButton {
    background: #f1f5f9;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 4px 8px;
    font-size: 14px;
    font-weight: bold;
}
QPushButton:hover {
    background: #e2e8f0;
}
QPushButton:pressed {
    background: #cbd5e1;
}
QPushButton:checked {
    background: #2563eb;
    color: #ffffff;
    border: 1px solid #1d4ed8;
}
QPushButton#primary {
    background: #16a34a;
    color: #ffffff;
    border: 1px solid #15803d;
}
QPushButton#primary:hover {
    background: #15803d;
}
QPushButton#danger {
    background: #fee2e2;
    color: #b91c1c;
    border: 1px solid #fca5a5;
}
QPushButton#danger:hover {
    background: #fecaca;
}
QComboBox {
    background: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 14px;
}
QComboBox QAbstractItemView {
    background: #ffffff;
    color: #0f172a;
    font-size: 14px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}
"""

# 狀態燈：key -> (顯示文字, 背景色, 文字色)
ALERT_STYLES = {
    "idle": ("待機中\n尚未鎖定目標", "#e5e7eb", "#374151"),
    "nozone": ("目標已鎖定\n尚未設定警戒區", "#dbeafe", "#1e40af"),
    "lost": ("目標遺失\n畫面中找不到該幼童", "#fed7aa", "#9a3412"),
    "safe": ("安全\n幼童在警戒區外", "#bbf7d0", "#166534"),
    "danger_on": ("危險！\n幼童進入警戒區", "#dc2626", "#ffffff"),
    "danger_off": ("危險！\n幼童進入警戒區", "#fecaca", "#991b1b"),
}


# ---------------------------------------------------------------------------
# 這幾個函式跟 week3_zone_alert.py 一樣，直接搬過來用
# ---------------------------------------------------------------------------
def get_foot_point(x1, y1, x2, y2):
    """算「腳點」座標：框框正下方的中點。"""
    foot_x = (x1 + x2) // 2
    foot_y = y2
    return foot_x, foot_y


def is_inside_zone(zone_points, point):
    """用 cv2.pointPolygonTest() 判斷 point 是否在 zone_points 圍出的多邊形內。"""
    if len(zone_points) < 3:
        return False
    contour = np.array(zone_points, dtype=np.int32).reshape((-1, 1, 2))
    result = cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False)
    return result >= 0


def find_available_cameras(max_index=5):
    """
    依序測試攝影機編號 0 ~ max_index，回傳「打得開」的編號清單。
    """
    available = []
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available.append(i)
        cap.release()
    return available


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("寶寶不可以喔！幼童危險區域邊緣視覺偵測與主動干預系統")
        self.resize(1280, 760)

        # ---- 狀態變數（對應 week2/3 裡原本的 state 字典）----
        self.target_id = None
        self.boxes = []                  # 這一幀畫面上每個人的框: (track_id,x1,y1,x2,y2)
        self.drawing_zone = False
        self.zone_points = []
        self.zone_closed = False
        self.setting_target_mode = True  # True 時，點擊畫面 = 嘗試鎖定目標
        self._last_frame_size = None     # (frame_w, frame_h)，滑鼠座標換算要用

        # ---- 矩形框選警戒區 ----
        self.drawing_rect = False
        self.rect_start = None           # 影像座標
        self.rect_cur = None

        # ---- 鏡像（美肌固定開啟，沒有開關）----
        self.mirror = True

        # ---- 狀態燈 ----
        self._alert_key = None

        # ---- 語音警報 ----
        self._in_zone_frames = 0      # 目標連續在警戒區內的幀數
        self._out_zone_frames = 0     # 目標連續不在警戒區的幀數
        self._last_voice_time = 0.0   # 上一次開始播放的時間
        self.audio_path = None
        self.settings = QSettings("BaoBao", "GuiApp")  # 記住上次選的語音檔
        self.player = QMediaPlayer(self)
        self.player.setVolume(80)
        self.player.error.connect(self._on_player_error)

        # ---- YOLO 模型（只載入一次）----
        self.model = YOLO(MODEL_NAME)

        # ---- 攝影機 ----
        default_src = 0
        if "--source" in sys.argv:
            idx = sys.argv.index("--source")
            if idx + 1 < len(sys.argv):
                arg_val = sys.argv[idx + 1]
                default_src = int(arg_val) if arg_val.isdigit() else arg_val

        self.camera_index = default_src
        self.cap = None
        self.open_camera(self.camera_index)

        # ---- 顯示影像用的 QLabel ----
        self.video_label = QLabel("尚未開啟攝影機")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        # Ignored：避免 setPixmap 之後 QLabel 的最小尺寸被撐大，視窗縮不回去
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video_label.setStyleSheet(
            "background: #111827; color: #9ca3af; font-size: 16px; border-radius: 12px;"
        )
        self.video_label.mousePressEvent = self.on_video_click
        self.video_label.mouseMoveEvent = self.on_video_move
        self.video_label.mouseReleaseEvent = self.on_video_release

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("就緒")

        # 順序很重要：先建選單（建立所有 QAction），再建面板（按鈕要綁這些 QAction）
        self._build_menu()
        self._build_central()
        self._load_saved_audio()

        # ---- 定時器：取代原本的 while True，持續讀取畫面、偵測、更新畫面 ----
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)  # 約每 30ms 更新一次，接近 30fps

    # ------------------------------------------------------------------
    # 選單列（跟上一版一樣，保留）
    # ------------------------------------------------------------------
    def _build_menu(self):
        menubar = self.menuBar()

        # 檔案選單
        file_menu = menubar.addMenu("檔案(&F)")
        exit_action = QAction("離開程式", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 相機選單
        camera_menu = menubar.addMenu("相機(&C)")
        select_camera_action = QAction("選擇攝影機...", self)
        select_camera_action.triggered.connect(self.on_select_camera)
        camera_menu.addAction(select_camera_action)

        # 顯示選單
        view_menu = menubar.addMenu("顯示(&V)")
        self.mirror_action = QAction("鏡像畫面", self, checkable=True)
        self.mirror_action.setChecked(self.mirror)
        self.mirror_action.triggered.connect(self.on_toggle_mirror)
        view_menu.addAction(self.mirror_action)

        # 目標選單
        target_menu = menubar.addMenu("目標(&T)")
        self.set_target_action = QAction("設定目標模式（點擊畫面鎖定幼童）", self, checkable=True)
        self.set_target_action.setChecked(True)
        self.set_target_action.triggered.connect(self.on_toggle_target_mode)
        target_menu.addAction(self.set_target_action)

        self.clear_target_action = QAction("解除目標鎖定", self)
        self.clear_target_action.triggered.connect(self.on_clear_target)
        target_menu.addAction(self.clear_target_action)

        # 警戒區選單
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

        # 語音警報選單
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

        # 說明選單
        help_menu = menubar.addMenu("說明(&H)")
        about_action = QAction("關於本系統", self)
        about_action.triggered.connect(self.on_about)
        help_menu.addAction(about_action)

    # ------------------------------------------------------------------
    # 中央區域：左邊畫面 + 右邊操作面板
    # ------------------------------------------------------------------
    def _make_button(self, text, action, checkable=False, name=None, tip=None):
        """
        建立一顆綁定到 QAction 的按鈕。
        按鈕本身不做事，只是呼叫 action.trigger()，
        所以邏輯全部走原本選單用的 handler，按鈕和選單不會各說各話。
        """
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
        panel_layout.setSpacing(4)

        # ---- 大型狀態燈 ----
        self.alert_label = QLabel()
        self.alert_label.setAlignment(Qt.AlignCenter)
        self.alert_label.setWordWrap(True)
        self.alert_label.setMinimumHeight(90)
        panel_layout.addWidget(self.alert_label)

        # ---- 目前模式提示 ----
        self.mode_label = QLabel()
        self.mode_label.setWordWrap(True)
        self.mode_label.setStyleSheet(
            "color: #1e3a8a; background: #eff6ff; border-radius: 8px;"
            "padding: 6px 8px; font-size: 13px; font-weight: bold;"
        )
        panel_layout.addWidget(self.mode_label)

        # ---- 目標 ----
        target_box = QGroupBox("目標")
        target_layout = QVBoxLayout(target_box)
        self.btn_target = self._make_button(
            "鎖定幼童（點選畫面）", self.set_target_action, checkable=True,
            tip="開啟後，點擊畫面上的人框即可鎖定為目標",
        )
        self.btn_clear_target = self._make_button(
            "解除鎖定", self.clear_target_action, name="danger"
        )
        target_layout.addWidget(self.btn_target)
        target_layout.addWidget(self.btn_clear_target)
        panel_layout.addWidget(target_box)

        # ---- 警戒區 ----
        zone_box = QGroupBox("警戒區")
        zone_layout = QVBoxLayout(zone_box)
        self.btn_rect = self._make_button(
            "矩形框選（拖曳）", self.draw_rect_action, checkable=True,
            tip="按住左鍵在畫面上拖曳，放開即完成",
        )
        self.btn_poly = self._make_button(
            "多邊形（逐點點擊）", self.draw_zone_action, checkable=True,
            tip="依序點擊各頂點，至少 3 點，完成後按「封閉區域」",
        )
        zone_layout.addWidget(self.btn_rect)
        zone_layout.addWidget(self.btn_poly)
        zone_row = QHBoxLayout()
        self.btn_close_zone = self._make_button(
            "封閉區域", self.close_zone_action, name="primary"
        )
        self.btn_clear_zone = self._make_button(
            "清除", self.clear_zone_action, name="danger"
        )
        zone_row.addWidget(self.btn_close_zone)
        zone_row.addWidget(self.btn_clear_zone)
        zone_layout.addLayout(zone_row)
        panel_layout.addWidget(zone_box)

        # ---- 顯示 ----
        view_box = QGroupBox("顯示")
        view_layout = QHBoxLayout(view_box)
        self.btn_mirror = self._make_button("鏡像畫面", self.mirror_action, checkable=True)
        view_layout.addWidget(self.btn_mirror)
        panel_layout.addWidget(view_box)

        # ---- 語音警報 ----
        voice_box = QGroupBox("語音警報")
        voice_layout = QVBoxLayout(voice_box)
        self.btn_alarm = self._make_button(
            "啟用語音警報", self.alarm_enable_action, checkable=True,
            tip="幼童進入警戒區時，自動播放預錄的媽媽語音",
        )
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

        # ---- 攝影機 ----
        cam_box = QGroupBox("攝影機")
        cam_layout = QVBoxLayout(cam_box)
        self.camera_combo = QComboBox()
        self.camera_combo.addItem(f"攝影機 {self.camera_index}", self.camera_index)
        self.camera_combo.activated.connect(self.on_camera_combo_activated)
        self.btn_scan = QPushButton("重新掃描攝影機")
        self.btn_scan.setCursor(Qt.PointingHandCursor)
        self.btn_scan.setMinimumHeight(36)
        self.btn_scan.clicked.connect(self.on_scan_cameras)
        cam_layout.addWidget(self.camera_combo)
        cam_layout.addWidget(self.btn_scan)
        panel_layout.addWidget(cam_box)

        panel_layout.addStretch(1)

        # ---- 組合左右兩邊 ----
        container = QWidget()
        root = QHBoxLayout(container)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)
        # 面板放進捲動區：螢幕高度不夠時可以捲動，不會把按鈕和標題擠在一起
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # 寬度不寫死：用 3:1 的比例分配，面板固定佔整體的 1/4，最小 260 避免字被擠壞
        scroll.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        scroll.setMinimumWidth(260)
        scroll.setStyleSheet("QScrollArea { background: #f8fafc; border: none; }")
        root.addWidget(self.video_label, 3)
        root.addWidget(scroll, 1)
        self.setCentralWidget(container)

        # 按鈕都建好之後，才把 action 的 toggled 訊號接到同步函式
        # （不管是選單點的、按鈕點的、還是程式內部 setChecked，按鈕都會跟著更新）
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
        """讓按鈕的亮/暗狀態和 QAction 的勾選狀態一致，並更新「目前模式」提示。"""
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
            mode = "目前模式：鎖定目標\n點選畫面上的幼童"
        elif self.draw_rect_action.isChecked():
            mode = "目前模式：矩形框選\n在畫面上按住左鍵拖曳"
        elif self.draw_zone_action.isChecked():
            mode = "目前模式：多邊形\n逐點點擊，完成後按「封閉區域」"
        else:
            mode = "目前模式：待機"
        self.mode_label.setText(mode)

    # ------------------------------------------------------------------
    # 大型狀態燈
    # ------------------------------------------------------------------
    def _set_alert(self, key):
        if key == self._alert_key:
            return  # 沒變就不要重設樣式，省效能
        self._alert_key = key
        text, bg, fg = ALERT_STYLES[key]
        self.alert_label.setText(text)
        self.alert_label.setStyleSheet(
            f"background: {bg}; color: {fg}; border-radius: 14px;"
            "padding: 8px; font-size: 22px; font-weight: bold;"
        )

    def _update_alert_indicator(self, target_found, target_in_zone):
        if self.target_id is None:
            key = "idle"
        elif not self.zone_closed:
            key = "nozone"
        elif not target_found:
            key = "lost"
        elif target_in_zone:
            # 用時間決定閃爍，每秒約 3 次，不受 FPS 影響
            key = "danger_on" if int(time.monotonic() * 3) % 2 == 0 else "danger_off"
        else:
            key = "safe"
        self._set_alert(key)

    # ------------------------------------------------------------------
    # 攝影機
    # ------------------------------------------------------------------
    def open_camera(self, index):
        if self.cap is not None:
            self.cap.release()
        
        # 如果是數字字串就轉 int，如果是網址就保持字串
        src = int(index) if isinstance(index, str) and index.isdigit() else index
        self.cap = cv2.VideoCapture(src)
        
        # 縮減緩衝區以防串流延遲
        if isinstance(src, str) and (src.startswith("http") or src.startswith("rtsp")):
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            QMessageBox.warning(self, "錯誤", f"無法開啟影像來源：{index}")
            return False
        self.camera_index = index
        return True

    def on_select_camera(self):
        available = find_available_cameras()
        # 把實體攝影機編號列出來，並在最後加上「輸入 IP 串流網址」的選項
        items = [f"實體攝影機 {i}" for i in available]
        items.append("輸入 IP 串流網址...")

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

        if choice == "輸入 IP 串流網址...":
            # 彈出文字輸入框讓使用者貼網址
            url, ok_input = QInputDialog.getText(
                self,
                "輸入 IP 網址",
                "請輸入 RTSP 或 HTTP 串流網址：",
                text="http://" if not isinstance(self.camera_index, str) else str(self.camera_index),
            )
            if ok_input and url.strip():
                target = url.strip()
                if self.open_camera(target):
                    self._select_combo(target)
                    self.status.showMessage(f"已連線至網路串流：{target}", 3000)
        else:
            # 取出選擇的實體攝影機編號（例如 "實體攝影機 0" -> 0）
            cam_idx = int(choice.split()[-1])
            if self.open_camera(cam_idx):
                self._select_combo(cam_idx)
                self.status.showMessage(f"已切換至攝影機 {cam_idx}", 3000)
   
    def _select_combo(self, cam_index):
        """把下拉選單選到指定的攝影機編號（沒有這個項目就先加進去）。"""
        idx = self.camera_combo.findData(cam_index)
        if idx < 0:
            self.camera_combo.addItem(f"攝影機 {cam_index}", cam_index)
            idx = self.camera_combo.findData(cam_index)
        self.camera_combo.setCurrentIndex(idx)

    def on_camera_combo_activated(self, idx):
        """使用者從下拉選單選了另一支攝影機。"""
        cam = self.camera_combo.itemData(idx)
        if cam is None or cam == self.camera_index:
            return
        old = self.camera_index
        if self.open_camera(cam):
            # 不同攝影機的畫面座標不同，舊的目標與警戒區不再有意義
            self.target_id = None
            self.zone_points = []
            self.zone_closed = False
            self.status.showMessage(f"已切換至攝影機 {cam}，目標與警戒區已重置", 4000)
        else:
            # 打不開就退回原本那支
            self.open_camera(old)
            self._select_combo(old)

    def on_scan_cameras(self):
        """重新掃描可用攝影機。掃描前先釋放目前的攝影機，避免被自己佔用而掃不到。"""
        self.timer.stop()
        current = self.camera_index
        if self.cap is not None:
            self.cap.release()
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
            self.status.showMessage(f"找到 {len(available)} 支攝影機", 3000)
        else:
            QMessageBox.warning(self, "錯誤", "找不到可用的攝影機")
            self.status.showMessage("找不到可用的攝影機", 3000)

        self.timer.start(30)

    # ------------------------------------------------------------------
    # 顯示：鏡像 / 美肌
    # ------------------------------------------------------------------
    def on_toggle_mirror(self, checked):
        self.mirror = checked
        # 翻轉後座標系整個左右顛倒，舊的警戒區位置會不對，所以清掉
        self.zone_points = []
        self.zone_closed = False
        self.status.showMessage("鏡像已" + ("開啟" if checked else "關閉") + "，警戒區已清除，請重新設定", 4000)

    def beautify(self, frame, strength=0.6):
        """保邊磨皮 + 稍微提亮。只用在顯示用的底圖，YOLO 偵測仍用原圖。"""
        smooth = cv2.bilateralFilter(frame, 9, 50, 50)
        out = cv2.addWeighted(smooth, strength, frame, 1 - strength, 0)
        return cv2.convertScaleAbs(out, alpha=1.0, beta=8)

    # ------------------------------------------------------------------
    # 目標鎖定
    # ------------------------------------------------------------------
    def on_toggle_target_mode(self, checked):
        self.setting_target_mode = checked
        if checked:
            # 進入「設定目標」模式時，自動退出畫警戒區模式，避免兩種操作衝突
            self.draw_zone_action.setChecked(False)
            self.drawing_zone = False
            self.draw_zone_action.setText("開始畫警戒區")
            self.draw_rect_action.setChecked(False)
            self.drawing_rect = False

    def on_clear_target(self):
        self.target_id = None
        self.status.showMessage("已解除目標鎖定", 3000)

    # ------------------------------------------------------------------
    # 警戒區
    # ------------------------------------------------------------------
    def on_toggle_draw_zone(self, checked):
        self.drawing_zone = checked
        if checked:
            self.set_target_action.setChecked(False)
            self.setting_target_mode = False
            self.draw_rect_action.setChecked(False)
            self.drawing_rect = False
            if self.zone_closed:
                # 重新進入畫區模式，視為要畫一個新警戒區，先清掉舊的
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
            self.status.showMessage(f"警戒區已封閉，共 {len(self.zone_points)} 個頂點", 3000)
        else:
            QMessageBox.information(self, "提示", "至少要點 3 個點才能封閉警戒區")

    def on_clear_zone(self):
        self.zone_points = []
        self.zone_closed = False
        self.drawing_zone = False
        self.draw_zone_action.setChecked(False)
        self.draw_zone_action.setText("開始畫警戒區")
        # 一併取消矩形模式
        self.drawing_rect = False
        self.rect_start = self.rect_cur = None
        self.draw_rect_action.setChecked(False)
        self.status.showMessage("已清除警戒區", 3000)

    def on_toggle_draw_rect(self, checked):
        self.drawing_rect = checked
        if checked:
            # 跟其他模式互斥
            self.set_target_action.setChecked(False)
            self.setting_target_mode = False
            self.draw_zone_action.setChecked(False)
            self.drawing_zone = False
            self.draw_zone_action.setText("開始畫警戒區")
            self.zone_points = []
            self.zone_closed = False
            self.status.showMessage("請在畫面上按住左鍵拖曳框出警戒區", 3000)
        else:
            self.rect_start = self.rect_cur = None

    def on_about(self):
        QMessageBox.information(
            self,
            "關於",
            "「寶寶不可以喔！」\n"
            "幼童危險區域邊緣視覺偵測與主動干預系統\n\n"
            "萬潤2026創新創意競賽－大專組－工程學院",
        )

    # ------------------------------------------------------------------
    # 滑鼠事件（畫面）－ 對應 week2/3 的 on_mouse_click
    # ------------------------------------------------------------------
    def on_video_click(self, event):
        x, y = self._label_pos_to_frame_pos(event.pos().x(), event.pos().y())
        if x is None:
            return  # 點擊落在黑邊（letterbox）範圍，不是實際畫面上，忽略

        # 矩形框選模式 - 按下記錄起點
        if self.drawing_rect:
            self.rect_start = (x, y)
            self.rect_cur = (x, y)
            return

        if self.drawing_zone:
            self.zone_points.append((x, y))
            self.status.showMessage(
                f"新增警戒區頂點：({x},{y})，共 {len(self.zone_points)} 點", 2000
            )
            return

        if self.setting_target_mode:
            for track_id, x1, y1, x2, y2 in self.boxes:
                if x1 <= x <= x2 and y1 <= y <= y2:
                    self.target_id = track_id
                    self.status.showMessage(f"已鎖定目標 ID {track_id}", 2000)
                    return

    def on_video_move(self, event):
        """拖曳中更新矩形的另一個角。"""
        if self.drawing_rect and self.rect_start is not None:
            x, y = self._label_pos_to_frame_pos(event.pos().x(), event.pos().y())
            if x is not None:
                self.rect_cur = (x, y)

    def on_video_release(self, event):
        """放開滑鼠時，把矩形轉成 4 個頂點存進警戒區。"""
        if self.drawing_rect and self.rect_start is not None and self.rect_cur is not None:
            (x1, y1), (x2, y2) = self.rect_start, self.rect_cur
            left, right = min(x1, x2), max(x1, x2)
            top, bottom = min(y1, y2), max(y1, y2)
            if right - left > 10 and bottom - top > 10:
                self.zone_points = [(left, top), (right, top), (right, bottom), (left, bottom)]
                self.zone_closed = True
                self.status.showMessage("矩形警戒區已設定", 3000)
            else:
                self.status.showMessage("框太小，已取消", 3000)
            self.rect_start = self.rect_cur = None
            self.drawing_rect = False
            self.draw_rect_action.setChecked(False)

    def _label_pos_to_frame_pos(self, lx, ly):
        """
        QLabel 顯示畫面時是「等比例縮放＋置中」（見 _show_frame），
        跟原始攝影機畫面的座標不是 1:1，滑鼠點擊時要換算回原始影像座標，
        才能跟 YOLO 框框座標、警戒區座標對得上。
        """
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

    # ------------------------------------------------------------------
    # 語音警報：幼童進入警戒區 -> 播放媽媽預錄語音
    # ------------------------------------------------------------------
    def on_toggle_alarm(self, checked):
        if not checked:
            self.player.stop()
        self.status.showMessage("語音警報已" + ("啟用" if checked else "停用"), 3000)

    def on_choose_audio(self):
        start_dir = os.path.dirname(self.audio_path) if self.audio_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "選擇語音檔", start_dir,
            "音訊檔 (*.wav *.mp3 *.m4a *.ogg);;所有檔案 (*)",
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
        """啟動時：先找上次選的語音檔，沒有再找程式旁邊的 mom_voice.wav / .mp3。"""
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
        # 不論成功與否都記錄時間，避免沒有語音檔時每一幀都跳出提示
        self._last_voice_time = time.monotonic()
        if self.audio_path is None:
            self.status.showMessage("尚未設定語音檔，無法播放（請按「選擇語音檔」）", 4000)
            return False
        self.player.stop()
        self.player.setPosition(0)
        self.player.play()
        return True

    def _on_player_error(self, *_):
        self.status.showMessage(f"語音播放失敗：{self.player.errorString()}", 8000)

    def _check_voice_alert(self, target_in_zone):
        """
        每一幀呼叫一次。規則：
          1. 目標連續 ALERT_ENTER_FRAMES 幀都在警戒區內，才觸發（防單幀誤判）
          2. 語音正在播放時不重疊播放
          3. 小孩一直待在警戒區 -> 每隔 ALERT_REPLAY_SECONDS 秒再播一次
          4. 目標連續 ALERT_LEAVE_FRAMES 幀不在警戒區，才算離開，計數歸零
        """
        if target_in_zone:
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
    # 主要偵測迴圈（由 QTimer 觸發，取代 week1~3 的 while True）
    # ------------------------------------------------------------------
    def update_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return
        ok, frame = self.cap.read()
        if not ok:
            return

        # 鏡像要在偵測之前翻，框、警戒區、滑鼠座標才會一致
        if self.mirror:
            frame = cv2.flip(frame, 1)

        self._last_frame_size = (frame.shape[1], frame.shape[0])

        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[PERSON_CLASS_ID],
            verbose=False,
        )

        # 美肌固定開啟，只用在顯示底圖，偵測仍用原圖 frame
        annotated = self.beautify(frame)
        current_boxes = []
        target_in_zone = False
        target_found = False

        boxes = results[0].boxes
        if boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            track_ids = boxes.id.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), track_id in zip(xyxy, track_ids):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                current_boxes.append((track_id, x1, y1, x2, y2))

                is_target = track_id == self.target_id
                color = COLOR_TARGET if is_target else COLOR_OTHER
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3 if is_target else 2)
                label = f"TARGET id={track_id}" if is_target else f"id={track_id}"
                cv2.putText(
                    annotated, label, (x1, max(y1 - 10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
                )

                foot_x, foot_y = get_foot_point(x1, y1, x2, y2)
                cv2.circle(annotated, (foot_x, foot_y), 5, COLOR_FOOT, -1)

                if is_target:
                    target_found = True
                    if self.zone_closed:
                        target_in_zone = is_inside_zone(self.zone_points, (foot_x, foot_y))

        self.boxes = current_boxes
        self._draw_zone(annotated)
        self._draw_status_overlay(annotated, target_found, target_in_zone)
        self._show_frame(annotated)

        # 更新右側面板的大型狀態燈
        self._update_alert_indicator(target_found, target_in_zone)

        # 語音警報：幼童進入警戒區 -> 播放媽媽預錄語音
        self._check_voice_alert(target_in_zone)

    def _draw_zone(self, annotated):
        """跟 week3 的 draw_zone() 邏輯相同，另外加上矩形拖曳預覽。"""
        # 拖曳中的預覽框（要放在 zone_points 判斷之前，因為此時 zone_points 是空的）
        if self.drawing_rect and self.rect_start and self.rect_cur:
            cv2.rectangle(annotated, self.rect_start, self.rect_cur, COLOR_ZONE, 2)

        if not self.zone_points:
            return
        pts = np.array(self.zone_points, dtype=np.int32)
        if self.zone_closed and len(pts) >= 3:
            overlay = annotated.copy()
            cv2.fillPoly(overlay, [pts], COLOR_ZONE)
            cv2.addWeighted(overlay, 0.25, annotated, 0.75, 0, dst=annotated)
            cv2.polylines(annotated, [pts], isClosed=True, color=COLOR_ZONE, thickness=2)
        else:
            cv2.polylines(annotated, [pts], isClosed=False, color=COLOR_ZONE, thickness=2)
        for px, py in self.zone_points:
            cv2.circle(annotated, (px, py), 4, COLOR_ZONE, -1)

    def _draw_status_overlay(self, annotated, target_found, target_in_zone):
        """畫面上方的文字狀態列，邏輯跟 week3 相同。"""
        if self.drawing_rect:
            mode_text = "Drag to draw rect zone"
        elif self.drawing_zone:
            mode_text = f"Drawing zone... points={len(self.zone_points)}"
        elif self.zone_closed:
            mode_text = "Zone ready"
        else:
            mode_text = "No zone yet"
        cv2.putText(annotated, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if self.target_id is None:
            target_text = "No target locked"
        elif not target_found:
            target_text = f"Target ID {self.target_id} lost this frame"
        else:
            target_text = f"Target locked: ID {self.target_id}"
        cv2.putText(annotated, target_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if self.zone_closed and target_found:
            if target_in_zone:
                cv2.putText(
                    annotated, "DANGER: TARGET IN ZONE!", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3,
                )
            else:
                cv2.putText(
                    annotated, "Safe", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
                )

    def _show_frame(self, frame_bgr):
        """把 OpenCV 的 BGR frame 轉成 Qt 看得懂的 QImage/QPixmap，貼到 QLabel 上。"""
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
        """視窗關閉時記得釋放攝影機，跟 week1~3 結尾的 cap.release() 對應。"""
        self.timer.stop()
        self.player.stop()
        if self.cap is not None:
            self.cap.release()
        event.accept()


def main():
    # 高解析度筆電（Windows 縮放 125%/150%）下，讓介面字體與按鈕跟著系統縮放
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main() 
