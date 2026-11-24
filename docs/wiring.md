# Wiring table

| From | To | Note |
|---|---|---|
| INMP441 VDD | ESP32 3V3 | **3.3 V only, never 5 V** |
| INMP441 GND | GND | |
| INMP441 L/R | GND | left channel |
| INMP441 SCK | GPIO26 | I2S BCLK |
| INMP441 WS | GPIO25 | I2S LRCLK |
| INMP441 SD | GPIO22 | I2S data in |
| DS18B20 red (VDD) | 3V3 | |
| DS18B20 black (GND) | GND | |
| DS18B20 yellow (DATA) | GPIO4 | 4.7 kOhm between DATA and 3V3 |

Keep mic wires under 15 cm. Common GND for both parts.
