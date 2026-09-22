"""
Week 1: 環境建置 + 基礎人物偵測
目標：讓 YOLO 把畫面中的人框出來

用法：
  用電腦內建/USB攝影機即時偵測：
    py week1_basic_detection.py
  改用影片檔測試（把路徑換成你的影片檔）：
    py week1_basic_detection.py --source my_video.mp4
按 q 離開視窗。
"""

import argparse
import cv2
from ultralytics import YOLO

# YOLO 用的是 COCO 資料集，裡面定義了 80 種物件類別（人、車、狗、椅子...）
# 每種類別都有一個固定編號，"person"（人）的編號是 0。
# 之後呼叫模型時指定 classes=[PERSON_CLASS_ID]，就是告訴模型：
# 「只要把偵測到的『人』回傳給我，其他類別（車子、寵物等）都不用理」。
PERSON_CLASS_ID = 0


def main():
    # argparse 讓我們可以在執行程式時，用 --source 這種參數來改變設定，
    # 不用每次要換攝影機或換影片就進來改程式碼。
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="0",
        help="影像來源：攝影機編號(預設0，代表第一支攝影機)，或是影片檔案路徑",
    )
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="模型權重檔名稱。n 代表 nano，是體積最小、速度最快的版本，"
        "第一次執行時會自動從網路下載這個檔案。",
    )
    args = parser.parse_args()

    # --source 傳進來的一律是文字字串。
    # 如果整串都是數字（例如 "0"），代表使用者是要指定攝影機編號，
    # 要轉成 int 之後 OpenCV 才看得懂；如果不是純數字（例如 "my_video.mp4"），
    # 就直接當成檔案路徑使用。
    source = int(args.source) if args.source.isdigit() else args.source

    # 建立 YOLO 模型物件。這一步會把權重檔(.pt)讀進記憶體，準備好可以做偵測。
    model = YOLO(args.model)

    # VideoCapture 負責幫我們持續從攝影機或影片檔抓畫面。
    # 可以把它想成「打開一台攝影機/播放器」的動作。
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        # 常見原因：攝影機被其他程式（視訊會議軟體等）占用、影片路徑打錯、
        # 或是根本沒有攝影機裝置。
        print(f"無法開啟影像來源：{args.source}")
        return

    print("偵測中，按 q 離開...")

    # 這是整支程式的核心：一個不斷重複的迴圈。
    # 攝影機/影片其實就是「一張一張的靜止畫面（frame）連續播放」，
    # 每跑一次迴圈，就處理一張畫面，這樣連續跑起來，看起來就像即時影像。
    while True:
        # cap.read() 會抓「下一張畫面」。
        # ok：這張畫面有沒有成功讀到（True/False）
        # frame：真正的畫面內容，是一個影像陣列（可以想成一張數位照片的像素資料）
        ok, frame = cap.read()
        if not ok:
            # 影片播完了，或攝影機斷線，就跳出迴圈結束程式
            print("讀不到畫面了，結束")
            break

        # 把這一張畫面丟給 YOLO 模型做偵測。
        # classes=[PERSON_CLASS_ID] 限定只找「人」，verbose=False 是關掉模型
        # 每次推論都印一堆文字訊息，避免洗版。
        # 回傳的 results 是一個清單，因為理論上可以一次丟很多張畫面進去，
        # 但我們一次只丟一張，所以永遠只看 results[0] 就好。
        results = model(frame, classes=[PERSON_CLASS_ID], verbose=False)

        # results[0].boxes 裡面存放這張畫面偵測到的「每一個人」的框框資訊
        # （座標、信心分數等）。.plot() 是 ultralytics 內建的方便函式，
        # 會自動把這些框框連同標籤畫在畫面副本上，回傳一張「已經畫好框的畫面」，
        # 這樣我們就不用自己一個一個算座標去畫矩形。
        annotated = results[0].plot()

        # len(results[0].boxes) 就是這張畫面裡框框的數量，等於偵測到的人數。
        person_count = len(results[0].boxes)

        # 把目前偵測到的人數，用文字寫在畫面左上角，方便邊測試邊確認結果。
        # (10, 30) 是文字左下角在畫面上的座標（x, y），數字愈大代表愈靠右/愈下面。
        cv2.putText(
            annotated,
            f"Person count: {person_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,  # 字型
            1.0,  # 字體大小倍數
            (0, 255, 0),  # 文字顏色，OpenCV 用的是 BGR 順序，這是綠色
            2,  # 文字筆畫粗細
        )

        # 把處理好的畫面顯示在一個視窗裡，視窗標題是 "Week1 - Person Detection"。
        cv2.imshow("Week1 - Person Detection", annotated)

        # waitKey(1) 會暫停 1 毫秒等待鍵盤輸入，同時也是讓視窗有機會刷新畫面，
        # 如果沒有這行，視窗會卡住、看不到任何東西。
        # & 0xFF 是為了讓不同作業系統回傳的按鍵碼格式一致；
        # 只要按下的是小寫 q，就跳出迴圈結束程式。
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # 迴圈結束後，記得釋放攝影機資源、關掉所有 OpenCV 開的視窗，
    # 不然攝影機可能會被「卡住」，下次要用就打不開了。
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
