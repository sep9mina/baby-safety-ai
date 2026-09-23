"""
Week 3: 底部腳點 + 警戒區判定

目標：
  1. 用滑鼠在畫面上點出警戒區的多邊形頂點(模擬「危險區域」，例如馬路、
     樓梯口、水池邊)。
  2. 算出每個人的「腳點」座標：不是框框中心，而是框框正下方中點
     (foot_x, foot_y) = ((x1+x2)/2, y2)。人如果踩進危險區域，腳的位置
     才是真正該判斷的地方；用框框中心點會有誤差(例如人站在區域外緣，
     但因為人比較高、框框也比較高，中心點反而落在區域內，誤判成已經
     踩進去)。
  3. 用 cv2.pointPolygonTest() 判斷鎖定目標的腳點是否落在警戒區「裡面」，
     在裡面就顯示警告文字(紅字 DANGER)。Week 4 才會接上語音播放跟
     連續幀確認/冷卻時間，這週先確定「進區判斷」本身是準的。

這支程式是接續 Week 2 的追蹤+鎖定目標功能繼續往下做，鎖定目標的操作方式
跟 Week 2 完全一樣。

用法：
  py week3_zone_alert.py
  py week3_zone_alert.py --source my_video.mp4

操作：
  按 d                            -> 切換「畫警戒區」模式(開始畫/暫停畫)
  (畫警戒區模式下) 滑鼠左鍵點擊   -> 新增一個多邊形頂點
  按 c                            -> 封閉目前的多邊形，完成畫警戒區(至少3個點)
  按 x                            -> 清除警戒區，重新畫
  (非畫警戒區模式下) 滑鼠左鍵點擊某人的框 -> 鎖定為目標(TARGET)
  按 r                            -> 解除目標鎖定
  按 q                            -> 離開
"""

import argparse

import cv2
import numpy as np
from ultralytics import YOLO

PERSON_CLASS_ID = 0

# 畫框用的顏色，OpenCV 是 BGR 順序（不是常見的 RGB）
COLOR_TARGET = (0, 0, 255)      # 紅色：鎖定的目標(幼童)
COLOR_OTHER = (0, 255, 0)       # 綠色：其他被偵測到但沒被鎖定的人
COLOR_ZONE = (0, 255, 255)      # 黃色：警戒區邊線
COLOR_FOOT = (255, 0, 255)      # 洋紅色：腳點標記


def on_mouse_click(event, x, y, flags, state):
    """
    滑鼠事件的回呼函式(callback)。跟 Week 2 一樣，用 state 這個字典在
    「主迴圈」和「滑鼠事件」之間共享資料。

    這裡多了一個分支：如果目前是「畫警戒區模式」(state["drawing_zone"]
    為 True)，滑鼠左鍵點擊代表要新增一個多邊形頂點；否則維持 Week 2
    的行為，點擊是要鎖定目標。兩種模式共用同一個滑鼠按鍵，用
    state["drawing_zone"] 這個開關來決定現在點下去要做哪件事。
    """
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if state["drawing_zone"]:
        state["zone_points"].append((x, y))
        print(f"新增警戒區頂點：({x}, {y})，目前共 {len(state['zone_points'])} 點")
        return

    # 跟 Week 2 相同：檢查滑鼠點擊座標落在哪個人的框框裡，鎖定成目標
    for track_id, x1, y1, x2, y2 in state["boxes"]:
        if x1 <= x <= x2 and y1 <= y <= y2:
            state["target_id"] = track_id
            print(f"已鎖定目標 ID {track_id}")
            return


def get_foot_point(x1, y1, x2, y2):
    """
    算「腳點」座標：框框正下方的中點。
    x 方向取中間 (x1+x2)/2，y 方向直接取框框最下緣 y2，
    因為 bounding box 的下緣通常就是人的腳/鞋子接觸地面的位置。
    """
    foot_x = (x1 + x2) // 2
    foot_y = y2
    return foot_x, foot_y


def is_inside_zone(zone_points, point):
    """
    用 cv2.pointPolygonTest() 判斷 point 是否在 zone_points 圍出來的
    多邊形「裡面」。

    cv2.pointPolygonTest(contour, point, measureDist) 回傳：
      > 0  點在多邊形內部
      = 0  點剛好在邊上
      < 0  點在多邊形外部
    這裡不需要知道距離多遠，所以 measureDist 傳 False，回傳值只會是
    1、0、-1 其中一個，用 >= 0 判斷「在裡面或壓線」都算踩進警戒區。

    contour 必須是 numpy 陣列，形狀為 (N, 1, 2)，所以用 reshape 轉一下。
    """
    if len(zone_points) < 3:
        return False
    contour = np.array(zone_points, dtype=np.int32).reshape((-1, 1, 2))
    result = cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False)
    return result >= 0


def draw_zone(annotated, zone_points, zone_closed):
    """
    畫出目前的警戒區：
      - 還沒封閉：只畫點跟點之間的連線(開放的折線)，方便使用者確認目前畫到哪。
      - 已封閉：用 cv2.polylines 畫出完整多邊形外框，並疊一層半透明黃色
        方便一眼看出「這一塊是危險區域」。
    """
    if len(zone_points) == 0:
        return

    pts = np.array(zone_points, dtype=np.int32)

    if zone_closed and len(pts) >= 3:
        overlay = annotated.copy()
        cv2.fillPoly(overlay, [pts], COLOR_ZONE)
        cv2.addWeighted(overlay, 0.25, annotated, 0.75, 0, dst=annotated)
        cv2.polylines(annotated, [pts], isClosed=True, color=COLOR_ZONE, thickness=2)
    else:
        cv2.polylines(annotated, [pts], isClosed=False, color=COLOR_ZONE, thickness=2)

    for px, py in zone_points:
        cv2.circle(annotated, (px, py), 4, COLOR_ZONE, -1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="攝影機編號(預設0)或影片檔路徑")
    parser.add_argument("--model", default="yolo11n.pt", help="模型權重檔")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source

    model = YOLO(args.model)
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"無法開啟影像來源：{args.source}")
        return

    # state 用來在主迴圈與滑鼠事件之間共享資料：
    #   target_id     -> 目前鎖定的追蹤 ID，None 代表還沒鎖定
    #   boxes         -> 這一幀畫面上每個人的框框，給滑鼠點擊比對用
    #   drawing_zone  -> 是否處於「畫警戒區」模式
    #   zone_points   -> 使用者點出來的警戒區頂點座標列表
    #   zone_closed   -> 警戒區多邊形是否已經封閉完成
    state = {
        "target_id": None,
        "boxes": [],
        "drawing_zone": False,
        "zone_points": [],
        "zone_closed": False,
    }

    window_name = "Week3 - Zone Alert"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse_click, state)

    print("按 d 進入畫警戒區模式，滑鼠左鍵點出多邊形頂點，按 c 封閉；")
    print("非畫區模式下點選人像可鎖定目標，按 r 解除鎖定，按 q 離開。")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("讀不到畫面了，結束")
            break

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[PERSON_CLASS_ID],
            verbose=False,
        )

        annotated = frame.copy()
        current_boxes = []
        target_in_zone = False
        target_found_this_frame = False

        boxes = results[0].boxes
        if boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            track_ids = boxes.id.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), track_id in zip(xyxy, track_ids):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                current_boxes.append((track_id, x1, y1, x2, y2))

                is_target = track_id == state["target_id"]
                color = COLOR_TARGET if is_target else COLOR_OTHER
                thickness = 3 if is_target else 2
                label = f"TARGET id={track_id}" if is_target else f"id={track_id}"

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(y1 - 10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )

                foot_x, foot_y = get_foot_point(x1, y1, x2, y2)
                cv2.circle(annotated, (foot_x, foot_y), 5, COLOR_FOOT, -1)

                if is_target:
                    target_found_this_frame = True
                    if state["zone_closed"]:
                        target_in_zone = is_inside_zone(
                            state["zone_points"], (foot_x, foot_y)
                        )

        state["boxes"] = current_boxes

        draw_zone(annotated, state["zone_points"], state["zone_closed"])

        # 畫面上方顯示狀態：目前模式、鎖定狀態、是否踩進警戒區
        if state["drawing_zone"]:
            mode_text = f"Drawing zone... points={len(state['zone_points'])} (press c to close)"
        elif state["zone_closed"]:
            mode_text = "Zone ready"
        else:
            mode_text = "No zone yet (press d to draw)"
        cv2.putText(
            annotated, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2
        )

        if state["target_id"] is None:
            target_text = "No target locked - click a person to lock"
        elif not target_found_this_frame:
            target_text = f"Target ID {state['target_id']} lost this frame"
        else:
            target_text = f"Target locked: ID {state['target_id']}"
        cv2.putText(
            annotated, target_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2
        )

        if state["zone_closed"] and target_found_this_frame:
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

        cv2.imshow(window_name, annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            state["target_id"] = None
            print("已解除目標鎖定")
        elif key == ord("d"):
            state["drawing_zone"] = not state["drawing_zone"]
            if state["drawing_zone"] and state["zone_closed"]:
                # 重新進入畫區模式代表要畫一個新的警戒區，先清掉舊的
                state["zone_points"] = []
                state["zone_closed"] = False
            print("畫警戒區模式：開啟" if state["drawing_zone"] else "畫警戒區模式：暫停")
        elif key == ord("c"):
            if state["drawing_zone"] and len(state["zone_points"]) >= 3:
                state["zone_closed"] = True
                state["drawing_zone"] = False
                print(f"警戒區已封閉，共 {len(state['zone_points'])} 個頂點")
            else:
                print("至少要點 3 個點才能封閉警戒區")
        elif key == ord("x"):
            state["zone_points"] = []
            state["zone_closed"] = False
            state["drawing_zone"] = False
            print("已清除警戒區")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
