/*
 * 爐邊溫度監測（ESP32 + DHT11）
 *
 * 把 ESP32 與 DHT11 放在爐子 / 危險區旁邊，每 2 秒量一次溫濕度，
 * 經 USB 序列埠（115200）送一行 JSON 給電腦上的寶寶守護系統：
 *   {"t":25.0,"h":60.0}   正常讀值（t = 攝氏溫度，h = 相對濕度 %）
 *   {"err":"read"}        DHT11 讀取失敗（多半是接線鬆脫）
 * 電腦端判斷「爐火使用中」後，孩子靠近危險區時警報會升級。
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

const int DHT_PIN = 4;
const int LED_PIN = 2;                   // 板上藍燈：每讀一次閃一下，不接電腦也看得出有在運作
const unsigned long INTERVAL_MS = 2000;  // DHT11 讀太快會失敗，2 秒一次最穩

DHT dht(DHT_PIN, DHT11);

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  dht.begin();
}

void loop() {
  static unsigned long last = 0;
  if (millis() - last < INTERVAL_MS) {
    return;
  }
  last = millis();

  float t = dht.readTemperature();
  float h = dht.readHumidity();
  digitalWrite(LED_PIN, HIGH);
  if (isnan(t) || isnan(h)) {
    Serial.println("{\"err\":\"read\"}");
  } else {
    Serial.printf("{\"t\":%.1f,\"h\":%.1f}\n", t, h);
  }
  delay(50);
  digitalWrite(LED_PIN, LOW);
}
