"""
Week 4：連續幀確認 + 離開解除 + 冷卻 + 本地語音 + 事件記錄

這支程式是 Week 3-1(危險區 / 安全區)的下一步，把「進區就閃警報」變成穩定、
不重複、會出聲的警示。判斷邏輯都放在 alert_engine.py(不碰畫面與聲音)，
這支程式只負責：攝影機 / 影片、YOLO 追蹤、畫面、滑鼠鍵盤、播放語音、寫記錄。

規則(與構想書一致，數值可用參數或 config.json 調整)：
  - 腳點連續違規 confirm_frames(預設 4)幀才觸發警報
  - 目標漏偵測 grace_frames(預設 2)幀以內不歸零
  - 恢復正常持續 release_seconds(預設 1 秒)才解除；1 秒內回來算同一次事件
  - 每次觸發後 cooldown_seconds(預設 5 秒)冷卻，冷卻結束仍違規會再觸發一次
  - 危險區(danger)：不可進入；安全區(safe)：不可離開。兩種各自一組狀態

用法：
  py week4_alert_voice.py                              攝影機 0
  py week4_alert_voice.py --source my_video.mp4        影片檔
  py week4_alert_voice.py --config config.json         指定設定檔(預設就是 Code/config.json)

批次驗證(不開視窗，適合對一批測試影片統計)：
  py week4_alert_voice.py --source s1.mp4 --no-window --no-audio --config s1_config.json --events logs/s1.csv
  (config 裡要有 lock_point，程式才知道要鎖定畫面上哪一個人)

操作(視窗模式)：
  按 d / s     -> 開始畫「危險區 / 安全區」(再按一次暫停)
  滑鼠左鍵     -> (畫區模式)新增頂點；(其他時候)點人的框鎖定為目標 TARGET
  按 c         -> 封閉目前的多邊形，完成一個區域(至少 3 點)
  按 u         -> 刪除最後一個區域        按 x -> 清除全部區域
  按 r         -> 解除目標鎖定            按 q -> 離開
  區域畫好或修改後會自動存回設定檔。

輸出：
  events.csv  每個事件一行(欄位說明見 alert_engine.py)，預設存在 logs/ 資料夾。
  ALERT 那一行的 note 欄會有 decision_to_play_ms：判定成立到播放指令送出花的毫秒數，
  這就是構想書「< 100 ms」要量的數字(不含連續幀確認的時間)。
"""

import argparse
import os
import time
from dataclasses import replace

import cv2
import numpy as np

from alert_engine import (
    ZONE_DANGER, ZONE_SAFE, EV_ALERT, EV_TARGET_LOCKED, AlertEngine, Event,
    EventLogger, load_config, save_config,
)

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PERSON_CLASS_ID = 0

# 顏色(BGR)
COLOR_TARGET = (0, 0, 255)
COLOR_OTHER = (0, 255, 0)
COLOR_FOOT = (255, 0, 255)
ZONE_COLORS = {ZONE_DANGER: (0, 255, 255), ZONE_SAFE: (255, 128, 0)}
ZONE_LABELS = {ZONE_DANGER: "DANGER", ZONE_SAFE: "SAFE"}
ALERT_TEXT = {ZONE_DANGER: "ALERT: ENTERED DANGER ZONE!", ZONE_SAFE: "ALERT: LEFT SAFE ZONE!"}
BANNER_SECONDS = 2.0   # 觸發後，紅字警報在畫面上停留多久


# --------------------------------------------------------------------------
# 語音：pygame.mixer 非阻塞播放
# --------------------------------------------------------------------------
class VoicePlayer:
    """
    用 pygame.mixer 播放預錄語音。重點：
      - play() 只是「送出播放指令」就立刻返回，聲音在背景播放，不會卡住影像迴圈
        (不要用 playsound，它預設會卡住主迴圈)。
      - buffer 設小(512)，降低出聲延遲。
      - 同一時間只放一個聲音，前一個還沒播完就不疊音。
    語音檔：audio/danger.wav、audio/safe.wav。沒有檔案或沒裝 pygame 會提示，程式照常執行。
    """

    def __init__(self, audio_dir, enabled=True):
        self.sounds = {}
        self.channel = None
        if not enabled:
            print("語音：已關閉(--no-audio)")
            return
        try:
            import pygame
            pygame.mixer.pre_init(44100, -16, 1, 512)
            pygame.mixer.init()
            self.channel = pygame.mixer.Channel(0)
            for zt in (ZONE_DANGER, ZONE_SAFE):
                path = os.path.join(audio_dir, f"{zt}.wav")
                if os.path.exists(path):
                    self.sounds[zt] = pygame.mixer.Sound(path)
                else:
                    print(f"語音：找不到 {path}(可先執行 py tools/make_placeholder_audio.py)")
        except Exception as e:  # noqa: BLE001 - 沒有音效裝置也要讓程式能跑
            print(f"語音：無法初始化({e})，之後不會出聲")
            self.channel = None

    def play(self, zone_type):
        """回傳一段給 note 欄用的說明文字"""
        if self.channel is None or zone_type not in self.sounds:
            return "no_audio"
        if self.channel.get_busy():
            return "audio_busy_skipped"
        self.channel.play(self.sounds[zone_type])
        return "played"


# --------------------------------------------------------------------------
# 座標與繪圖
# --------------------------------------------------------------------------
def zones_to_pixels(zones, w, h):
    return [{"type": z["type"], "points": [(int(x * w), int(y * h)) for x, y in z["points"]]} for z in zones]


def draw_zones(img, zones_px, drawing_points, drawing_type):
    for z in zones_px:
        color = ZONE_COLORS[z["type"]]
        pts = np.array(z["points"], dtype=np.int32)
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.25, img, 0.75, 0, dst=img)
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)
        for px, py in z["points"]:
            cv2.circle(img, (px, py), 4, color, -1)
        cv2.putText(img, ZONE_LABELS[z["type"]], (int(pts[:, 0].min()), max(int(pts[:, 1].min()) - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if drawing_points:
        color = ZONE_COLORS.get(drawing_type, (255, 255, 255))
        pts = np.array(drawing_points, dtype=np.int32)
        cv2.polylines(img, [pts], isClosed=False, color=color, thickness=2)
        for px, py in drawing_points:
            cv2.circle(img, (px, py), 4, color, -1)


def on_mouse_click(event, x, y, flags, state):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if state["drawing_type"] is not None:
        state["zone_points"].append((x, y))
        print(f"新增頂點：({x}, {y})，目前共 {len(state['zone_points'])} 點")
        return
    for track_id, x1, y1, x2, y2 in state["boxes"]:
        if x1 <= x <= x2 and y1 <= y <= y2:
            state["pending_lock"] = track_id
            return


def pick_lock_by_point(boxes, lock_point, w, h):
    """批次模式用：回傳框住 lock_point(比例座標)的第一個人的 ID"""
    px, py = lock_point[0] * w, lock_point[1] * h
    for track_id, x1, y1, x2, y2 in boxes:
        if x1 <= px <= x2 and y1 <= py <= y2:
            return track_id
    return None


# --------------------------------------------------------------------------
# 主程式
# --------------------------------------------------------------------------
def build_params(cfg_params, args):
    """CLI 參數優先於 config.json；回傳這次執行實際使用的參數(不會寫回設定檔)"""
    p = replace(cfg_params)
    if args.confirm_frames is not None:
        p.confirm_frames = args.confirm_frames
    if args.grace_frames is not None:
        p.grace_frames = args.grace_frames
    if args.release_seconds is not None:
        p.release_seconds = args.release_seconds
    if args.cooldown_seconds is not None:
        p.cooldown_seconds = args.cooldown_seconds
    if args.no_repeat:
        p.repeat_after_cooldown = False
    return p


def default_events_path(source):
    stem = os.path.splitext(os.path.basename(str(source)))[0] if not str(source).isdigit() else f"camera{source}"
    return os.path.join(SCRIPT_DIR, "logs", f"events_{stem}_{time.strftime('%Y%m%d_%H%M%S')}.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="攝影機編號(預設0)或影片檔路徑")
    default_model = os.path.join(SCRIPT_DIR, "yolo11n.pt")
    parser.add_argument("--model", default=default_model if os.path.exists(default_model) else "yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=None, help="YOLO 輸入大小(FPS 太低時可調小，例如 480)")
    parser.add_argument("--config", default=os.path.join(SCRIPT_DIR, "config.json"))
    parser.add_argument("--events", default=None, help="events.csv 輸出路徑(預設存在 logs/)")
    parser.add_argument("--audio-dir", default=os.path.join(SCRIPT_DIR, "audio"))
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--no-window", action="store_true", help="不開視窗(批次模式)")
    parser.add_argument("--target-id", type=int, default=None, help="直接指定要鎖定的追蹤 ID")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--confirm-frames", type=int, default=None)
    parser.add_argument("--grace-frames", type=int, default=None)
    parser.add_argument("--release-seconds", type=float, default=None)
    parser.add_argument("--cooldown-seconds", type=float, default=None)
    parser.add_argument("--no-repeat", action="store_true", help="冷卻結束後不再重播")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    is_file = not isinstance(source, int)
    show = not args.no_window

    cfg = load_config(args.config)
    params = build_params(cfg.params, args)
    engine = AlertEngine(cfg.zones, params)
    voice = VoicePlayer(args.audio_dir, enabled=not args.no_audio)
    logger = EventLogger(args.events or default_events_path(source))
    print(f"事件記錄：{logger.path}")
    print(f"參數：確認 {params.confirm_frames} 幀 / 容許漏偵測 {params.grace_frames} 幀 / "
          f"解除 {params.release_seconds}s / 冷卻 {params.cooldown_seconds}s / 冷卻後重播 {params.repeat_after_cooldown}")

    from ultralytics import YOLO
    model = YOLO(args.model)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"無法開啟影像來源：{args.source}")
        return
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    state = {"target_id": args.target_id, "boxes": [], "pending_lock": None,
             "drawing_type": None, "zone_points": []}
    window_name = "Week4 - Alert + Voice"
    if show:
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, on_mouse_click, state)
        print("d=畫危險區 s=畫安全區 c=封閉 u=刪最後一個 x=清除全部 r=解除鎖定 q=離開；非畫區時點人框鎖定目標")

    frame_idx = 0
    fps_ema = 0.0
    alert_banner = {}          # {zone_type: 到什麼時間為止要顯示}
    alert_counts = {ZONE_DANGER: 0, ZONE_SAFE: 0}
    started = time.perf_counter()
    last_t = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("讀不到畫面了(影片結束或攝影機中斷)，結束")
                break
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break
            h, w = frame.shape[:2]

            # 這一幀的時間：影片檔用「影格編號 / 影片 FPS」(每次跑結果才一致，也不受電腦快慢影響)，
            # 攝影機用真實時間
            t = frame_idx / video_fps if is_file else time.monotonic()

            kwargs = {"persist": True, "tracker": "bytetrack.yaml", "classes": [PERSON_CLASS_ID], "verbose": False}
            if args.imgsz:
                kwargs["imgsz"] = args.imgsz
            results = model.track(frame, **kwargs)

            boxes = results[0].boxes
            current = []
            if boxes.id is not None:
                for (x1, y1, x2, y2), tid in zip(boxes.xyxy.cpu().numpy(), boxes.id.cpu().numpy().astype(int)):
                    current.append((int(tid), int(x1), int(y1), int(x2), int(y2)))
            state["boxes"] = current

            # ---- 鎖定目標(滑鼠點選 / --target-id / config 的 lock_point)----
            new_lock = state["pending_lock"]
            state["pending_lock"] = None
            if new_lock is None and state["target_id"] is None and cfg.lock_point and frame_idx >= cfg.lock_frame:
                new_lock = pick_lock_by_point(current, cfg.lock_point, w, h)
            if new_lock is not None and new_lock != state["target_id"]:
                state["target_id"] = new_lock
                engine.reset()      # 換目標：狀態機(計數、冷卻)重新開始
                logger.log(Event(t, frame_idx, EV_TARGET_LOCKED), fps_ema, new_lock)
                print(f"已鎖定目標 ID {new_lock}")

            # ---- 腳點 -> 引擎 ----
            foot = None
            target_box = None
            for tid, x1, y1, x2, y2 in current:
                if tid == state["target_id"]:
                    target_box = (x1, y1, x2, y2)
                    foot = (((x1 + x2) / 2) / w, y2 / h)   # 框框正下方中點，換成 0~1 比例座標
            events = engine.update(t, frame_idx, foot, target_locked=state["target_id"] is not None)
            t_decision = time.perf_counter()

            # ---- 處理事件：語音、記錄、畫面提示 ----
            for ev in events:
                note = ""
                if ev.event == EV_ALERT:
                    status = voice.play(ev.zone_type)
                    ms = (time.perf_counter() - t_decision) * 1000
                    note = f"decision_to_play_ms={ms:.2f};{status}"
                    alert_counts[ev.zone_type] += 1
                    alert_banner[ev.zone_type] = t + BANNER_SECONDS
                    print(f"[{t:8.2f}s] ALERT {ev.zone_type}  ({note})")
                logger.log(ev, fps_ema, state["target_id"], note)

            # ---- FPS ----
            now = time.perf_counter()
            inst = 1.0 / max(now - last_t, 1e-6)
            last_t = now
            fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst

            # ---- 畫面 ----
            if show:
                annotated = frame.copy()
                for tid, x1, y1, x2, y2 in current:
                    is_target = tid == state["target_id"]
                    color = COLOR_TARGET if is_target else COLOR_OTHER
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3 if is_target else 2)
                    cv2.putText(annotated, f"TARGET id={tid}" if is_target else f"id={tid}",
                                (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.circle(annotated, (int((x1 + x2) / 2), y2), 5, COLOR_FOOT, -1)

                draw_zones(annotated, zones_to_pixels(engine.zones, w, h), state["zone_points"], state["drawing_type"])

                if state["drawing_type"] is not None:
                    mode = f"Drawing {ZONE_LABELS[state['drawing_type']]} zone... points={len(state['zone_points'])} (c to close)"
                elif engine.zones:
                    n_d = sum(1 for z in engine.zones if z["type"] == ZONE_DANGER)
                    mode = f"Zones: {n_d} danger, {len(engine.zones) - n_d} safe"
                else:
                    mode = "No zone yet (d = danger, s = safe)"
                cv2.putText(annotated, mode, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

                if state["target_id"] is None:
                    ttext = "No target - click a person to lock"
                elif target_box is None:
                    ttext = f"Target ID {state['target_id']} lost this frame"
                else:
                    ttext = f"Target locked: ID {state['target_id']}"
                cv2.putText(annotated, ttext, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(annotated, f"FPS {fps_ema:4.1f}", (w - 130, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

                y = 75
                for zt, st, text in engine.status_text(t):
                    cv2.putText(annotated, f"{ZONE_LABELS[zt]}: {text}", (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (0, 0, 255) if st == "ACTIVE" else (0, 255, 0) if st == "NORMAL" else (0, 165, 255), 2)
                    y += 22
                y += 12
                for zt, until in list(alert_banner.items()):
                    if t <= until:
                        # 深色底，避免紅字疊在框框標籤上看不清楚
                        (tw, th), _ = cv2.getTextSize(ALERT_TEXT[zt], cv2.FONT_HERSHEY_SIMPLEX, 0.9, 3)
                        cv2.rectangle(annotated, (6, y - th - 6), (14 + tw, y + 8), (0, 0, 0), -1)
                        cv2.putText(annotated, ALERT_TEXT[zt], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
                        y += 36

                cv2.imshow(window_name, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    state["target_id"] = None
                    engine.reset()
                    print("已解除目標鎖定")
                elif key in (ord("d"), ord("s")):
                    wanted = ZONE_DANGER if key == ord("d") else ZONE_SAFE
                    if state["drawing_type"] == wanted:
                        state["drawing_type"] = None
                        print("畫區模式：暫停")
                    else:
                        state["drawing_type"] = wanted
                        print(f"畫區模式：{ZONE_LABELS[wanted]} 區")
                elif key == ord("c"):
                    if state["drawing_type"] is not None and len(state["zone_points"]) >= 3:
                        cfg.zones.append({"type": state["drawing_type"],
                                          "points": [[px / w, py / h] for px, py in state["zone_points"]]})
                        engine.set_zones(cfg.zones)
                        save_config(args.config, cfg)
                        print(f"{ZONE_LABELS[state['drawing_type']]} 區已封閉並存到 {args.config}，目前共 {len(cfg.zones)} 個區域")
                        state["zone_points"] = []
                        state["drawing_type"] = None
                    else:
                        print("要在畫區模式下、至少點 3 個點才能封閉區域")
                elif key == ord("u"):
                    if cfg.zones:
                        cfg.zones.pop()
                        engine.set_zones(cfg.zones)
                        save_config(args.config, cfg)
                        print("已刪除最後一個區域")
                elif key == ord("x"):
                    cfg.zones.clear()
                    state["zone_points"] = []
                    state["drawing_type"] = None
                    engine.set_zones(cfg.zones)
                    save_config(args.config, cfg)
                    print("已清除全部區域")

            frame_idx += 1
    finally:
        cap.release()
        logger.close()
        if show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started
    print("-" * 50)
    print(f"共處理 {frame_idx} 幀，耗時 {elapsed:.1f} 秒，平均 {frame_idx / max(elapsed, 1e-6):.1f} FPS")
    print(f"警報次數：危險區 {alert_counts[ZONE_DANGER]} 次、離開安全區 {alert_counts[ZONE_SAFE]} 次")
    print(f"事件記錄已存：{logger.path}")


if __name__ == "__main__":
    main()
