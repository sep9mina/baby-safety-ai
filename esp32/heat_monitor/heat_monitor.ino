/*
 * 爐邊溫度監測（ESP32 + DHT11）
 *
 * 把 ESP32 與 DHT11 放在爐子 / 危險區旁邊，每 2 秒量一次溫濕度，送一行 JSON 給電腦上的寶寶守護系統：
 *   {"id":"5F0FF0","t":25.0,"h":60.0}   正常讀值（t = 攝氏溫度，h = 相對濕度 %）
 *   {"id":"5F0FF0","err":"read"}        DHT11 讀取失敗（多半是接線鬆脫）
 * id 是晶片 MAC 位址末 6 碼，每塊板子不同；電腦端用它分辨多個感測器，並讓使用者取名（例如「電鍋」）。
 * 電腦端判斷「爐火使用中」後，孩子靠近危險區時警報會升級。
 *
 * 傳送方式（兩種同時進行，電腦端哪邊收到都可以）
 *   1. USB 序列埠 115200
 *   2. Wi-Fi：以 UDP 廣播到同網段的 4210 埠（不用知道電腦 IP；電腦要連在同一個 Wi-Fi）
 *
 * Wi-Fi 設定（不用改程式、不用重新燒錄）
 *   - 開機先連「上次記住的 Wi-Fi」
 *   - 連不上時自己開設定熱點「BaoBao-Stove-Setup」（密碼 baobao123），藍燈快閃；
 *     手機連上後會跳出設定頁，選 Wi-Fi、輸入密碼、儲存即可
 *   - 想換 Wi-Fi：按住板上 BOOT 鍵 3 秒 → 清除記住的 Wi-Fi，重新進入設定模式
 *   ESP32 只支援 2.4GHz Wi-Fi。設定模式中溫度仍照常從 USB 送出。
 *
 * 接線（DHT11 模組三支腳）
 *   VCC  → ESP32 3V3
 *   GND  → ESP32 GND
 *   DATA → ESP32 GPIO4（板上標 D4 或 4；不要接到 GPIO12，會開不了機）
 *
 * 燒錄：arduino-cli compile --fqbn esp32:esp32:esp32 esp32/heat_monitor
 *       arduino-cli upload  --fqbn esp32:esp32:esp32 -p COMx esp32/heat_monitor
 * 需要函式庫：DHT sensor library（Adafruit）、Adafruit Unified Sensor、WiFiManager（tzapu）
 */
#include <DHT.h>
#include <WiFi.h>
#include <WiFiManager.h>
#include <WiFiUdp.h>

const int DHT_PIN = 4;
const int LED_PIN = 2;                   // 板上藍燈：正常時每次讀取閃一下；設定模式快閃
const int SETUP_BUTTON_PIN = 0;          // 板上 BOOT 鍵（按下為 LOW）；BOOT_PIN 這個名稱已被 ESP32 核心使用
const unsigned long INTERVAL_MS = 2000;  // DHT11 讀太快會失敗，2 秒一次最穩
const unsigned long RESET_HOLD_MS = 3000;
const uint16_t UDP_PORT = 4210;
const char *SETUP_AP_NAME = "BaoBao-Stove-Setup";
const char *SETUP_AP_PASS = "baobao123";

DHT dht(DHT_PIN, DHT11);
WiFiUDP udp;
WiFiManager wm;
bool wifiAnnounced = false;
char sensorId[7] = "";  // MAC 末 6 碼，例如 5F0FF0

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  pinMode(SETUP_BUTTON_PIN, INPUT_PULLUP);
  dht.begin();

  WiFi.mode(WIFI_STA);
  // 讀晶片出廠燒在 eFuse 的 MAC（WiFi.macAddress() 在 Wi-Fi 尚未啟動時會讀到全 0）
  uint64_t mac = ESP.getEfuseMac();  // 低位元組 = MAC 第 1 碼
  snprintf(sensorId, sizeof(sensorId), "%02X%02X%02X",
           (uint8_t)(mac >> 24), (uint8_t)(mac >> 32), (uint8_t)(mac >> 40));

  wm.setConfigPortalBlocking(false);  // 等人設定時，溫度照樣量、照樣從 USB 送
  wm.setConnectTimeout(20);
  wm.setTitle("寶寶守護 爐溫計 Wi-Fi 設定");
  if (!wm.autoConnect(SETUP_AP_NAME, SETUP_AP_PASS)) {
    Serial.printf("{\"wifi\":\"setup\",\"ap\":\"%s\"}\n", SETUP_AP_NAME);
  }
}

void send(const char *line) {
  Serial.println(line);
  if (WiFi.status() == WL_CONNECTED) {
    udp.beginPacket(WiFi.broadcastIP(), UDP_PORT);
    udp.print(line);
    udp.endPacket();
  }
}

// 按住 BOOT 鍵 3 秒：忘記 Wi-Fi 並重開，重新進入設定模式
void checkResetButton() {
  static unsigned long pressedAt = 0;
  if (digitalRead(SETUP_BUTTON_PIN) == LOW) {
    if (pressedAt == 0) {
      pressedAt = millis();
    } else if (millis() - pressedAt > RESET_HOLD_MS) {
      Serial.println("{\"wifi\":\"reset\"}");
      wm.resetSettings();
      delay(300);
      ESP.restart();
    }
  } else {
    pressedAt = 0;
  }
}

void loop() {
  wm.process();
  checkResetButton();

  bool up = WiFi.status() == WL_CONNECTED;
  if (up && !wifiAnnounced) {
    // 連上時在序列埠報一次 IP，方便除錯（電腦端會忽略這行）
    Serial.printf("{\"wifi\":\"connected\",\"ssid\":\"%s\",\"ip\":\"%s\"}\n",
                  WiFi.SSID().c_str(), WiFi.localIP().toString().c_str());
  }
  wifiAnnounced = up;

  // 設定模式：藍燈快閃，一眼看出在等手機設定
  bool portal = wm.getConfigPortalActive();
  if (portal) {
    digitalWrite(LED_PIN, (millis() / 150) % 2);
  }

  static unsigned long last = 0;
  if (millis() - last < INTERVAL_MS) {
    return;
  }
  last = millis();

  float t = dht.readTemperature();
  float h = dht.readHumidity();
  char line[64];
  if (isnan(t) || isnan(h)) {
    snprintf(line, sizeof(line), "{\"id\":\"%s\",\"err\":\"read\"}", sensorId);
  } else {
    snprintf(line, sizeof(line), "{\"id\":\"%s\",\"t\":%.1f,\"h\":%.1f}", sensorId, t, h);
  }
  if (!portal) {
    digitalWrite(LED_PIN, HIGH);
  }
  send(line);
  if (!portal) {
    delay(50);
    digitalWrite(LED_PIN, LOW);
  }
}
