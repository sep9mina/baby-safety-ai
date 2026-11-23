/*
 * 爐邊溫度監測（ESP32 + DHT11）
 *
 * 把 ESP32 與 DHT11 放在爐子 / 危險區旁邊，每 2 秒量一次溫濕度，送一行 JSON 給電腦上的寶寶守護系統：
 *   {"t":25.0,"h":60.0}   正常讀值（t = 攝氏溫度，h = 相對濕度 %）
 *   {"err":"read"}        DHT11 讀取失敗（多半是接線鬆脫）
 * 電腦端判斷「爐火使用中」後，孩子靠近危險區時警報會升級。
 *
 * 傳送方式（兩種同時進行，電腦端哪邊收到都可以）
 *   1. USB 序列埠 115200
 *   2. Wi-Fi：連上 wifi_secrets.h 設定的熱點後，以 UDP 廣播到同網段的 4210 埠
 *      （不用知道電腦 IP；電腦要連在同一個 Wi-Fi，例如手機熱點）
 *      沒有 wifi_secrets.h 時只走 USB。
 *
 * Wi-Fi 設定：複製 wifi_secrets.example.h 為 wifi_secrets.h 並填入熱點名稱與密碼。
 *   wifi_secrets.h 已列入 .gitignore，不會上傳到 GitHub。ESP32 只支援 2.4GHz Wi-Fi。
 *
 * 接線（DHT11 模組三支腳）
 *   VCC  → ESP32 3V3
 *   GND  → ESP32 GND
 *   DATA → ESP32 GPIO4（板上標 D4 或 4）
 *
 * 燒錄：arduino-cli compile --fqbn esp32:esp32:esp32 esp32/heat_monitor
 *       arduino-cli upload  --fqbn esp32:esp32:esp32 -p COMx esp32/heat_monitor
 * 需要函式庫：DHT sensor library（Adafruit）、Adafruit Unified Sensor
 */
#include <DHT.h>
#include <WiFi.h>
#include <WiFiUdp.h>

#if __has_include("wifi_secrets.h")
#include "wifi_secrets.h"
#endif
#ifndef WIFI_SSID
#define WIFI_SSID ""
#define WIFI_PASSWORD ""
#endif

const int DHT_PIN = 4;
const int LED_PIN = 2;                   // 板上藍燈：每讀一次閃一下，不接電腦也看得出有在運作
const unsigned long INTERVAL_MS = 2000;  // DHT11 讀太快會失敗，2 秒一次最穩
const uint16_t UDP_PORT = 4210;

DHT dht(DHT_PIN, DHT11);
WiFiUDP udp;
bool wifiEnabled = false;
bool wifiAnnounced = false;

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  dht.begin();
  wifiEnabled = strlen(WIFI_SSID) > 0;
  if (wifiEnabled) {
    WiFi.mode(WIFI_STA);
    WiFi.setAutoReconnect(true);  // 熱點暫時斷線會自己接回
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  }
}

void send(const char *line) {
  Serial.println(line);
  if (wifiEnabled && WiFi.status() == WL_CONNECTED) {
    udp.beginPacket(WiFi.broadcastIP(), UDP_PORT);
    udp.print(line);
    udp.endPacket();
  }
}

void loop() {
  // Wi-Fi 連上時在序列埠報一次 IP，方便除錯（電腦端會忽略這行）
  if (wifiEnabled) {
    bool up = WiFi.status() == WL_CONNECTED;
    if (up && !wifiAnnounced) {
      Serial.printf("{\"wifi\":\"connected\",\"ip\":\"%s\"}\n", WiFi.localIP().toString().c_str());
    }
    wifiAnnounced = up;
  }

  static unsigned long last = 0;
  if (millis() - last < INTERVAL_MS) {
    return;
  }
  last = millis();

  float t = dht.readTemperature();
  float h = dht.readHumidity();
  char line[48];
  digitalWrite(LED_PIN, HIGH);
  if (isnan(t) || isnan(h)) {
    snprintf(line, sizeof(line), "{\"err\":\"read\"}");
  } else {
    snprintf(line, sizeof(line), "{\"t\":%.1f,\"h\":%.1f}", t, h);
  }
  send(line);
  delay(50);
  digitalWrite(LED_PIN, LOW);
}
