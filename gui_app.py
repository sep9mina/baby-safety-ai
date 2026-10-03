"""
PyQt5 圖形介面整合版（持續整合中的競賽主程式）
目標：
  把 Week1~3 的偵測、追蹤、目標鎖定、危險區域判定，整合進一個有「選單列
  （Menu Bar）」的桌面視窗，取代原本純 cv2.imshow + 鍵盤快捷鍵的操作方式。
 「增加 menubar -> 選擇相機、離開程式、設定目標」等修改，都在這一版實作。

跟 week1~3 的關係：
  - Week1 的 YOLO 偵測、Week2 的 ByteTrack 追蹤 + 滑鼠鎖定目標、
    Week3 的腳點計算 + 多邊形警戒區判定，邏輯完全保留，只是把「主迴圈」
    從 while True 改成 QTimer 定時呼叫，把「cv2 視窗」改成 Qt 視窗。

安裝需求：
  pip install PyQt5 opencv-python ultralytics numpy

用法：
  py gui_app.py

操作（原本的鍵盤快捷鍵，現在都在選單列裡）：
  相機(C)  -> 選擇攝影機...              （原本沒有，新增功能）
  目標(T)  -> 設定目標模式 / 解除目標鎖定  （原本滑鼠點擊 / 按 r）
  警戒區(Z) -> 開始畫警戒區 / 矩形框選警戒區 / 封閉警戒區 / 清除警戒區
  顯示(V)  -> 鏡像畫面 / 美肌
  檔案(F)  -> 離開程式                   （原本按 q）
"""

import sys

import cv2
import numpy as np
from ultralytics import YOLO

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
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


# ---------------------------------------------------------------------------
# 這幾個函式跟 week3_zone_alert.py 完全一樣，直接搬過來重用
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
    這是新增的功能，week1~3 都是用 --source 命令列參數指定，
    現在改成選單裡直接列出可用清單讓使用者選。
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
        self.setWindowTitle("寶寶不可以喔！－ 學步期幼童危險行為偵測系統")
        self.resize(960, 720)

        # ---- 狀態變數（對應 week2/3 裡原本的 state 字典）----
        self.target_id = None
        self.boxes = []                  # 這一幀畫面上每個人的框: (track_id,x1,y1,x2,y2)
        self.drawing_zone = False
        self.zone_points = []
        self.zone_closed = False
        self.setting_target_mode = True  # True 時，點擊畫面 = 嘗試鎖定目標
        self._last_frame_size = None     # (frame_w, frame_h)，滑鼠座標換算要用

        # ---- 新增：矩形框選警戒區 ----
        self.drawing_rect = False
        self.rect_start = None           # 影像座標
        self.rect_cur = None

        # ---- 新增：鏡像 / 美肌 ----
        self.mirror = True
        self.beauty = True

        # ---- YOLO 模型（只載入一次）----
        self.model = YOLO(MODEL_NAME)

        # ---- 攝影機 ----
        self.camera_index = 0
        self.cap = None
        self.open_camera(self.camera_index)

        # ---- 顯示影像用的 QLabel ----
        self.video_label = QLabel("尚未開啟攝影機")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.mousePressEvent = self.on_video_click
        self.video_label.mouseMoveEvent = self.on_video_move
        self.video_label.mouseReleaseEvent = self.on_video_release

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.addWidget(self.video_label)
        self.setCentralWidget(container)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("就緒")

        self._build_menu()

        # ---- 定時器：取代原本的 while True，持續讀取畫面、偵測、更新畫面 ----
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)  # 約每 30ms 更新一次，接近 30fps

    # ------------------------------------------------------------------
    # 選單列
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

        # 顯示選單（新增）
        view_menu = menubar.addMenu("顯示(&V)")
        self.mirror_action = QAction("鏡像畫面", self, checkable=True)
        self.mirror_action.setChecked(self.mirror)
        self.mirror_action.triggered.connect(self.on_toggle_mirror)
        view_menu.addAction(self.mirror_action)

        self.beauty_action = QAction("美肌", self, checkable=True)
        self.beauty_action.setChecked(self.beauty)
        self.beauty_action.triggered.connect(self.on_toggle_beauty)
        view_menu.addAction(self.beauty_action)

        # 目標選單
        target_menu = menubar.addMenu("目標(&T)")
        self.set_target_action = QAction("設定目標模式（點擊畫面鎖定幼童）", self, checkable=True)
        self.set_target_action.setChecked(True)
        self.set_target_action.triggered.connect(self.on_toggle_target_mode)
        target_menu.addAction(self.set_target_action)

        clear_target_action = QAction("解除目標鎖定", self)
        clear_target_action.triggered.connect(self.on_clear_target)
        target_menu.addAction(clear_target_action)

        # 警戒區選單
        zone_menu = menubar.addMenu("警戒區(&Z)")
        self.draw_zone_action = QAction("開始畫警戒區", self, checkable=True)
        self.draw_zone_action.triggered.connect(self.on_toggle_draw_zone)
        zone_menu.addAction(self.draw_zone_action)

        # 新增：矩形框選
        self.draw_rect_action = QAction("矩形框選警戒區", self, checkable=True)
        self.draw_rect_action.triggered.connect(self.on_toggle_draw_rect)
        zone_menu.addAction(self.draw_rect_action)

        close_zone_action = QAction("封閉警戒區", self)
        close_zone_action.triggered.connect(self.on_close_zone)
        zone_menu.addAction(close_zone_action)

        clear_zone_action = QAction("清除警戒區", self)
        clear_zone_action.triggered.connect(self.on_clear_zone)
        zone_menu.addAction(clear_zone_action)

        # 說明選單
        help_menu = menubar.addMenu("說明(&H)")
        about_action = QAction("關於本系統", self)
        about_action.triggered.connect(self.on_about)
        help_menu.addAction(about_action)

    # ------------------------------------------------------------------
    # 攝影機
    # ------------------------------------------------------------------
    def open_camera(self, index):
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "錯誤", f"無法開啟攝影機 {index}")
            return False
        self.camera_index = index
        return True

    def on_select_camera(self):
        available = find_available_cameras()
        if not available:
            QMessageBox.warning(self, "錯誤", "找不到可用的攝影機")
            return
        items = [str(i) for i in available]
        current = str(self.camera_index) if self.camera_index in available else items[0]
        choice, ok = QInputDialog.getItem(
            self,
            "選擇攝影機",
            "偵測到以下可用攝影機，請選擇：",
            items,
            items.index(current) if current in items else 0,
            False,
        )
        if ok and choice:
            if self.open_camera(int(choice)):
                self.status.showMessage(f"已切換至攝影機 {choice}", 3000)

    # ------------------------------------------------------------------
    # 顯示：鏡像 / 美肌
    # ------------------------------------------------------------------
    def on_toggle_mirror(self, checked):
        self.mirror = checked
        # 翻轉後座標系整個左右顛倒，舊的警戒區位置會不對，所以清掉
        self.zone_points = []
        self.zone_closed = False
        self.status.showMessage("鏡像已" + ("開啟" if checked else "關閉") + "，警戒區已清除，請重新設定", 4000)

    def on_toggle_beauty(self, checked):
        self.beauty = checked
        self.status.showMessage("美肌已" + ("開啟" if checked else "關閉"), 2000)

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
            # 新增：同時退出矩形框選模式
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
            # 新增：同時退出矩形框選模式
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
        # 新增：一併取消矩形模式
        self.drawing_rect = False
        self.rect_start = self.rect_cur = None
        self.draw_rect_action.setChecked(False)
        self.status.showMessage("已清除警戒區", 3000)

    # ---- 新增：矩形框選警戒區 ----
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
            "主動式學步期幼童危險行為辨識與雙向即時警示系統\n\n"
            "萬潤2026創新創意競賽－大專組－工程學院",
        )

    # ------------------------------------------------------------------
    # 滑鼠點擊（畫面）－ 對應 week2/3 的 on_mouse_click
    # ------------------------------------------------------------------
    def on_video_click(self, event):
        x, y = self._label_pos_to_frame_pos(event.pos().x(), event.pos().y())
        if x is None:
            return  # 點擊落在黑邊（letterbox）範圍，不是實際畫面上，忽略

        # 新增：矩形框選模式 - 按下記錄起點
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
        """新增：拖曳中更新矩形的另一個角。"""
        if self.drawing_rect and self.rect_start is not None:
            x, y = self._label_pos_to_frame_pos(event.pos().x(), event.pos().y())
            if x is not None:
                self.rect_cur = (x, y)

    def on_video_release(self, event):
        """新增：放開滑鼠時，把矩形轉成 4 個頂點存進警戒區。"""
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
    # 主要偵測迴圈（由 QTimer 觸發，取代 week1~3 的 while True）
    # ------------------------------------------------------------------
    def update_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return
        ok, frame = self.cap.read()
        if not ok:
            return

        # 新增：鏡像要在偵測之前翻，框、警戒區、滑鼠座標才會一致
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

        # 新增：美肌只用在顯示底圖，偵測仍用原圖 frame
        annotated = self.beautify(frame) if self.beauty else frame.copy()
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

        # TODO（下一階段）：target_in_zone 從 False -> True 且連續 3~5 幀成立時，
        # 在這裡觸發本地預錄語音播放（例如用 playsound 或 pygame.mixer），
        # 並可透過 self.status.showMessage(...) 或另開一個燈號 QLabel 顯示警報狀態。

    def _draw_zone(self, annotated):
        """跟 week3 的 draw_zone() 邏輯相同，另外加上矩形拖曳預覽。"""
        # 新增：拖曳中的預覽框（要放在 zone_points 判斷之前，因為此時 zone_points 是空的）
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
        """畫面上方的文字狀態列，邏輯跟 week3 相同，只是文字內容一致地搬過來。"""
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
        if self.cap is not None:
            self.cap.release()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
