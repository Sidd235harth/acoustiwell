// ESP32 + INMP441 + DS18B20 -> USB serial packets (contract v1)
// Packet: 0xA5 0x5A | type u8 (0=audio int16 LE, 1=temp float32 LE degC) | len u16 LE | payload
#include <Arduino.h>
#include <driver/i2s.h>
#include <OneWire.h>
#include <DallasTemperature.h>

#define SELFTEST_SINE 0   // 1 = send 1 kHz sine instead of mic (no mic needed)

static const int PIN_SCK = 26, PIN_WS = 25, PIN_SD = 22, PIN_OW = 4;
static const uint32_t SAMPLE_RATE = 16000;
static const size_t FRAME = 256;                  // samples per packet
static const uint32_t SETTLE_SAMPLES = SAMPLE_RATE / 2;  // discard 500 ms
static const i2s_port_t I2S_PORT = I2S_NUM_0;

static SemaphoreHandle_t txMutex;

static void sendPacket(uint8_t type, const void *payload, uint16_t len) {
  const uint8_t hdr[5] = {0xA5, 0x5A, type, (uint8_t)(len & 0xFF), (uint8_t)(len >> 8)};
  xSemaphoreTake(txMutex, portMAX_DELAY);
  Serial.write(hdr, sizeof(hdr));
  Serial.write((const uint8_t *)payload, len);
  xSemaphoreGive(txMutex);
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

// Fills raw[] with 32-bit left-justified samples; returns sample count.
static size_t readFrame(int32_t *raw) {
#if SELFTEST_SINE
  static uint32_t k = 0;
  static TickType_t last = xTaskGetTickCount();
  vTaskDelayUntil(&last, pdMS_TO_TICKS(16));      // 256 samples at 16 kHz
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
    sendPacket(0, pcm, (uint16_t)(m * sizeof(int16_t)));
  }
}

static void tempTask(void *) {
  OneWire ow(PIN_OW);
  DallasTemperature ds(&ow);
  ds.begin();
  ds.setResolution(12);
  ds.setWaitForConversion(false);                 // never block audio
  for (;;) {
    ds.requestTemperatures();
    vTaskDelay(pdMS_TO_TICKS(800));               // 12-bit conversion needs 750 ms
    float t = ds.getTempCByIndex(0);
    if (t > -55.0f && t < 84.0f) sendPacket(1, &t, sizeof(t));  // skips -127 (missing) and 85 (reset)
    vTaskDelay(pdMS_TO_TICKS(200));
  }
}

void setup() {
  Serial.setTxBufferSize(8192);
  Serial.begin(921600);
  txMutex = xSemaphoreCreateMutex();
#if !SELFTEST_SINE
  i2sStart();
#endif
  xTaskCreatePinnedToCore(audioTask, "audio", 4096, NULL, 3, NULL, 1);
  xTaskCreatePinnedToCore(tempTask, "temp", 4096, NULL, 1, NULL, 0);
}

void loop() { vTaskDelay(pdMS_TO_TICKS(1000)); }
