#include <Arduino.h>
// Arduino Uno R3. Открыть монитор порта на 115200 бод.
// Для повтора нажать RESET. Входы — четыре фиксированных спектрограммы.
#include "inference.h"
#include "examples.h"

void setup() {
  Serial.begin(115200);
  delay(1200);
  Serial.println(F("0=silence 1=unknown 2=yes 3=no"));
  Serial.println(F("true,predicted,us"));
  for (uint8_t i=0; i<4; ++i) {
    int32_t logits[4];
    Serial.flush();
    const unsigned long start = micros();
    uint8_t result = classify(EXAMPLES + (uint16_t)i*1960, logits);
    const unsigned long elapsed = micros() - start;
    Serial.print(i);
    Serial.print(',');
    Serial.print(result);
    Serial.print(',');
    Serial.println(elapsed);
  }
}
void loop() {}
