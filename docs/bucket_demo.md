# AcoustiWell bucket demo

## Hardware

- ESP32, INMP441 I2S microphone, and DS18B20 temperature probe.
- INMP441: VDD 3V3, GND GND, L/R GND, SCK GPIO26, WS GPIO25, SD GPIO22 (change `PIN_SD` to `33` in `esp32_wifi.ino` if wired to GPIO33).
- DS18B20: VDD 3V3, GND GND, DATA GPIO4 with a 4.7 kOhm pull-up to 3V3.
- Keep the ESP32 dry and keep the microphone near the bucket opening. Use one measured drop height consistently.

## Flash and run

1. Install Arduino ESP32 core 2.0.x plus OneWire and DallasTemperature libraries.
2. Open `firmware/esp32_wifi/esp32_wifi.ino` for wireless mode or `firmware/esp32_mic/esp32_mic.ino` for USB serial. Keep `SELFTEST_SINE` set to `0`.
3. Select the ESP32 board and port, then upload. Wireless mode starts `AcoustiWell-AP` (password `acoustiwell123`); USB mode streams at 921600 baud.
4. On the laptop, from the repository folder run `python -m pip install -e .` once, then `python -m streamlit run app/streamlit_app.py`.
5. Connect with Wi-Fi URL `http://192.168.4.1/stream`, or choose the ESP32 COM port for USB.
6. Pick a ground-truth water depth at or above 15 cm (`0.15 m`, no hardcoded maximum). The dashboard displays cm below 1.0 m and m at or above 1.0 m.
7. Click **Drop Stone · 2s Countdown** once. Drop the stone when the countdown reaches zero. The app starts the timer automatically, detects the splash, computes depth, and displays Estimated Depth, Water Temperature, and the waveform.
8. Repeat with the same release height and compare estimates. Reduce background noise and avoid clipping.

## Calibration and limitations

There is no DNB water-level ADC sensor in this repository (`docs/wiring.md`). Temperature is read from the DS18B20 and used for sound speed and free-fall calculations.
