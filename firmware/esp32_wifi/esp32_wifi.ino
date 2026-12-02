// ESP32 Wi-Fi AP + INMP441 + DS18B20 -> HTTP binary packet stream (contract v1)
// Packet: 0xA5 0x5A | type u8 (0=audio int16 LE, 1=temp float32 LE degC) | len u16 LE | payload
#include <Arduino.h>
#include <WiFi.h>
#include <driver/i2s.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <math.h>

#define SELFTEST_SINE 0   // 1 = send 1 kHz sine instead of mic (no mic needed)

// Wi-Fi Access Point credentials
static const char *WIFI_SSID = "AcoustiWell-AP";
static const char *WIFI_PASS = "acoustiwell123";
static const IPAddress AP_IP(192, 168, 4, 1);
static const IPAddress AP_GW(192, 168, 4, 1);
static const IPAddress AP_MASK(255, 255, 255, 0);

// Sensor pins (PIN_SD = 33 matches your wiring; change to 22 if wired per docs/wiring.md)
static const int PIN_SCK = 26, PIN_WS = 25, PIN_SD = 33, PIN_OW = 4;

static const uint32_t SAMPLE_RATE = 16000;
static const size_t FRAME = 256;                         // samples per packet (16 ms)
static const uint32_t SETTLE_SAMPLES = SAMPLE_RATE / 2;  // discard 500 ms on boot
static const i2s_port_t I2S_PORT = I2S_NUM_0;

static const size_t MAX_PKT_BYTES = 5 + FRAME * sizeof(int16_t);
static const size_t TX_QUEUE_LEN = 48;                   // ~768 ms jitter buffer

struct PacketMsg {
  uint16_t len;
  uint8_t data[MAX_PKT_BYTES];
};

static QueueHandle_t txQueue;
static WiFiServer server(80);
static WiFiClient streamClient;

static portMUX_TYPE tempMux = portMUX_INITIALIZER_UNLOCKED;
static float latestTempC = NAN;
static bool hasTemp = false;

static void enqueuePacket(uint8_t type, const void *payload, uint16_t payloadLen) {
  if (5 + payloadLen > MAX_PKT_BYTES) return;
  PacketMsg msg;
  msg.len = (uint16_t)(5 + payloadLen);
  msg.data[0] = 0xA5;
  msg.data[1] = 0x5A;
  msg.data[2] = type;
  msg.data[3] = (uint8_t)(payloadLen & 0xFF);
  msg.data[4] = (uint8_t)(payloadLen >> 8);
  memcpy(msg.data + 5, payload, payloadLen);
  xQueueSend(txQueue, &msg, 0);  // never block I2S audio capture
}

static bool writeAll(WiFiClient &client, const uint8_t *buf, size_t len) {
  size_t sent = 0;
  while (sent < len && client.connected()) {
    size_t n = client.write(buf + sent, len - sent);
    if (n == 0) {
      delay(1);
      if (!client.connected()) return false;
      n = client.write(buf + sent, len - sent);
      if (n == 0) return false;
    }
    sent += n;
  }
  return sent == len;
}

static void i2sStart() {
  i2s_config_t cfg = {};
  cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX);
  cfg.sample_rate = SAMPLE_RATE;
  cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT;
  cfg.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;
  cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
  cfg.dma_buf_count = 8;
  cfg.dma_buf_len = FRAME;
  cfg.use_apll = false;
  i2s_pin_config_t pins = {};
  pins.mck_io_num = I2S_PIN_NO_CHANGE;
  pins.bck_io_num = PIN_SCK;
  pins.ws_io_num = PIN_WS;
  pins.data_out_num = I2S_PIN_NO_CHANGE;
  pins.data_in_num = PIN_SD;
  i2s_driver_install(I2S_PORT, &cfg, 0, NULL);
  i2s_set_pin(I2S_PORT, &pins);
  i2s_zero_dma_buffer(I2S_PORT);
}

static size_t readFrame(int32_t *raw) {
#if SELFTEST_SINE
  static uint32_t k = 0;
  static TickType_t last = xTaskGetTickCount();
  vTaskDelayUntil(&last, pdMS_TO_TICKS(16));
  static const float lut[16] = {0, 0.3827f, 0.7071f, 0.9239f, 1, 0.9239f, 0.7071f, 0.3827f,
                                0, -0.3827f, -0.7071f, -0.9239f, -1, -0.9239f, -0.7071f, -0.3827f};
  for (size_t i = 0; i < FRAME; i++) raw[i] = (int32_t)(8000.0f * lut[(k++) & 15]) * 65536;
  return FRAME;
#else
  size_t bytes = 0;
  i2s_read(I2S_PORT, raw, FRAME * sizeof(int32_t), &bytes, portMAX_DELAY);
  return bytes / sizeof(int32_t);
#endif
}

static void audioTask(void *) {
  static int32_t raw[FRAME];
  static int16_t pcm[FRAME];
  uint32_t toSkip = SETTLE_SAMPLES;
  for (;;) {
    size_t n = readFrame(raw), start = 0;
    if (toSkip) {
      size_t d = min((size_t)toSkip, n);
      toSkip -= d;
      start = d;
    }
    size_t m = n - start;
    if (!m) continue;
    for (size_t i = 0; i < m; i++) pcm[i] = (int16_t)(raw[start + i] >> 16);
    enqueuePacket(0, pcm, (uint16_t)(m * sizeof(int16_t)));
  }
}

static void tempTask(void *) {
  OneWire ow(PIN_OW);
  DallasTemperature ds(&ow);
  ds.begin();
  ds.setResolution(12);
  ds.setWaitForConversion(false);
  for (;;) {
    ds.requestTemperatures();
    vTaskDelay(pdMS_TO_TICKS(800));
    float t = ds.getTempCByIndex(0);
    if (t > -55.0f && t < 84.0f) {
      portENTER_CRITICAL(&tempMux);
      latestTempC = t;
      hasTemp = true;
      portEXIT_CRITICAL(&tempMux);
      enqueuePacket(1, &t, sizeof(t));
    }
    vTaskDelay(pdMS_TO_TICKS(200));
  }
}

static void sendStatusResponse(WiFiClient &client) {
  portENTER_CRITICAL(&tempMux);
  bool okTemp = hasTemp;
  float t = latestTempC;
  portEXIT_CRITICAL(&tempMux);

  char tempBuf[24];
  if (okTemp && !isnan(t)) {
    snprintf(tempBuf, sizeof(tempBuf), "%.2f", t);
  } else {
    snprintf(tempBuf, sizeof(tempBuf), "null");
  }

  char body[256];
  snprintf(
      body, sizeof(body),
      "{\"status\":\"ok\",\"device\":\"acoustiwell-esp32\",\"ssid\":\"%s\","
      "\"ip\":\"192.168.4.1\",\"sample_rate\":%lu,\"temp_c\":%s,\"streaming\":%s}",
      WIFI_SSID, (unsigned long)SAMPLE_RATE, tempBuf,
      (streamClient && streamClient.connected()) ? "true" : "false");

  client.printf(
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: application/json\r\n"
      "Cache-Control: no-store\r\n"
      "Content-Length: %u\r\n"
      "Connection: close\r\n\r\n%s",
      (unsigned)strlen(body), body);
  client.stop();
}

static void handleIncomingClient() {
  WiFiClient incoming = server.available();
  if (!incoming) return;
  incoming.setTimeout(300);
  String reqLine = incoming.readStringUntil('\n');
  reqLine.trim();
  for (int i = 0; i < 32 && incoming.connected(); i++) {
    String hdr = incoming.readStringUntil('\n');
    if (hdr.length() <= 1) break;  // blank \r\n line ends HTTP headers
  }

  if (reqLine.startsWith("GET /status")) {
    sendStatusResponse(incoming);
    return;
  }

  if (reqLine.startsWith("GET /stream")) {
    if (streamClient) {
      streamClient.stop();
    }
    streamClient = incoming;
    streamClient.setNoDelay(true);
    streamClient.print(
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/octet-stream\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n\r\n");

    xQueueReset(txQueue);  // flush stale audio captured before this connection

    portENTER_CRITICAL(&tempMux);
    bool okTemp = hasTemp;
    float t = latestTempC;
    portEXIT_CRITICAL(&tempMux);
    if (okTemp && !isnan(t)) {
      enqueuePacket(1, &t, sizeof(t));
    }
    return;
  }

  incoming.print("HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n");
  incoming.stop();
}

void setup() {
  Serial.begin(115200);
  txQueue = xQueueCreate(TX_QUEUE_LEN, sizeof(PacketMsg));

  WiFi.mode(WIFI_AP);
  WiFi.setSleep(false);  // keep Wi-Fi awake for low-latency audio packets
  WiFi.softAPConfig(AP_IP, AP_GW, AP_MASK);
  WiFi.softAP(WIFI_SSID, WIFI_PASS);

#if !SELFTEST_SINE
  i2sStart();
#endif

  xTaskCreatePinnedToCore(audioTask, "audio", 4096, NULL, 3, NULL, 1);
  xTaskCreatePinnedToCore(tempTask, "temp", 4096, NULL, 1, NULL, 0);

  server.begin();
  Serial.printf("AcoustiWell AP started: SSID=%s IP=%s\n", WIFI_SSID, WiFi.softAPIP().toString().c_str());
}

void loop() {
  handleIncomingClient();

  if (streamClient && streamClient.connected()) {
    PacketMsg msg;
    int pumped = 0;
    while (pumped < 8 && xQueueReceive(txQueue, &msg, pdMS_TO_TICKS(5)) == pdTRUE) {
      if (!writeAll(streamClient, msg.data, msg.len)) {
        streamClient.stop();
        break;
      }
      pumped++;
    }
    if (pumped == 0) {
      delay(2);
    }
  } else {
    if (streamClient) streamClient.stop();
    delay(10);
  }
}
