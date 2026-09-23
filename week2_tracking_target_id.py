"""
Week 2: 多目標追蹤 + 指定幼童 Target ID
目標：
  1. 每個被偵測到的人都會有一個持續存在的追蹤編號(ID)，
     人在畫面裡走動，即使中途稍微被擋住，ID 通常也能維持不變。
  2. 用滑鼠點擊某個人的框框，把他「鎖定」成我們要保護的目標(模擬家長指定幼童)，
     鎖定的目標會用不同顏色特別標示出來，之後 Week 3 才能只針對這個目標判斷
     有沒有進入危險區域。

用法：
  py week2_tracking_target_id.py
  py week2_tracking_target_id.py --source my_video.mp4

操作：
  滑鼠左鍵點擊要鎖定的人           -> 鎖定為目標(TARGET)
  按 r                          -> 解除鎖定，重新選擇
  按 q                          -> 離開
"""

import argparse
import cv2
from ultralytics import YOLO

PERSON_CLASS_ID = 0

# 畫框用的顏色，OpenCV 是 BGR 順序（不是常見的 RGB）
COLOR_TARGET = (0, 0, 255)      # 紅色：鎖定的目標(幼童)
COLOR_OTHER = (0, 255, 0)       # 綠色：其他被偵測到但沒被鎖定的人


def on_mouse_click(event, x, y, flags, state):
    """
    滑鼠事件的回呼函式(callback)：只要滑鼠在視窗上有動作(移動、點擊...)，
    OpenCV 就會自動呼叫這個函式，並告訴我們發生了什麼事件(event)、
    滑鼠當下座標(x, y)。

    state 是我們自己傳進來的一個字典，用來在「主迴圈」和「滑鼠事件」
    之間共享資料，因為這個函式是被 OpenCV 在背景呼叫的，沒辦法直接
    存取 main() 裡的區域變數，所以才需要靠 state 傳遞、記錄目前每個人
    的框框位置，以及使用者鎖定了哪個 ID。
    """
    if event != cv2.EVENT_LBUTTONDOWN:
        # 我們只在意「按下左鍵」這個事件，滑鼠移動、右鍵等等都忽略
        return

    # state["boxes"] 是主迴圈每一幀更新的「目前畫面上每個人的框框」清單，
    # 每一筆是 (track_id, x1, y1, x2, y2)。
    # 這裡要檢查滑鼠點擊的座標 (x, y) 落在哪一個框框裡面，
    # 代表使用者是想點選那個人。
    for track_id, x1, y1, x2, y2 in state["boxes"]:
        if x1 <= x <= x2 and y1 <= y <= y2:
            state["target_id"] = track_id
            print(f"已鎖定目標 ID {track_id}")
            return  # 找到第一個符合的框就停止，避免框框重疊時誤判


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

    # state 用來在主迴圈與滑鼠事件之間共享資料，見 on_mouse_click() 的說明。
    # target_id = None 代表「還沒有鎖定任何人」。
    state = {"target_id": None, "boxes": []}

    window_name = "Week2 - Tracking + Target ID"
    cv2.namedWindow(window_name)
    # 把 on_mouse_click 註冊成這個視窗的滑鼠事件處理函式，
    # 並把 state 一起傳進去，這樣它才能讀寫同一份資料。
    cv2.setMouseCallback(window_name, on_mouse_click, state)

    print("偵測+追蹤中，滑鼠點選要鎖定的人，按 r 重新選擇，按 q 離開...")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("讀不到畫面了，結束")
            break

        # 這裡改用 model.track() 而不是 Week1 的 model()。
        # track() 除了偵測之外，還會利用 ByteTrack 演算法，
        # 把「這一幀的人」跟「前面幾幀看過的人」互相比對配對，
        # 讓同一個人在連續幀之間保持同一個 track_id，而不是每幀重新從 0 開始編號。
        #
        # persist=True 是關鍵參數：它告訴 ultralytics「這次呼叫不是獨立的一張圖，
        # 是同一段連續影片的一部分，請保留上一幀的追蹤記憶」。
        # 如果漏掉 persist=True，每一幀都會被當成全新的畫面，ID 會一直從頭編號，
        # 追蹤功能就完全失效了。
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",  # ultralytics 內建的 ByteTrack 設定檔，不用自己刻
            classes=[PERSON_CLASS_ID],
            verbose=False,
        )

        annotated = frame.copy()
        current_boxes = []

        boxes = results[0].boxes
        # boxes.id 在追蹤還沒穩定建立(例如影片剛開始的第一幀)時可能是 None，
        # 這種情況先跳過畫框，避免程式出錯。
        if boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()      # 每個框的座標 [x1, y1, x2, y2]
            track_ids = boxes.id.cpu().numpy().astype(int)  # 每個框對應的追蹤 ID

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
                    (x1, max(y1 - 10, 15)),  # 文字畫在框框上方；避免框太靠近畫面頂端時文字跑到畫面外
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )

        # 把這一幀偵測到的所有框框，更新進 state，
        # 這樣滑鼠點擊事件觸發時，才知道目前畫面上有哪些框可以選。
        state["boxes"] = current_boxes

        # 畫面上方顯示目前的鎖定狀態，方便確認操作有沒有生效
        status = (
            f"Target locked: ID {state['target_id']}"
            if state["target_id"] is not None
            else "No target locked - click a person to lock"
        )
        cv2.putText(
            annotated, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2
        )

        cv2.imshow(window_name, annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            state["target_id"] = None
            print("已解除鎖定")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
