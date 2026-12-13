#include <Arduino.h>

void setup() {
  Serial.begin(500000);
  // A0, AVcc reference. Faster ADC clock trades some precision for speed.
  ADMUX = _BV(REFS0);
  ADCSRA = _BV(ADEN) | _BV(ADPS2) | _BV(ADPS0);
  ADCSRA |= _BV(ADSC);
  while (ADCSRA & _BV(ADSC)) {}
  TCCR1A = 0;
  TCCR1B = _BV(CS10); // 16 MHz, 1000 ticks per sample
}

void loop() {
  int cmd = Serial.read();
  if (cmd == '?') Serial.println(F("VOICE16"));
  if (cmd != 'R') return;
  uint16_t late = 0;
  uint16_t next = TCNT1 + 1000;
  for (uint16_t i=0; i<32000; ++i) {
    while ((int16_t)(TCNT1-next) < 0) {}
    if ((uint16_t)(TCNT1-next) >= 1000) ++late;
    ADCSRA |= _BV(ADSC);
    next += 1000;
    while (ADCSRA & _BV(ADSC)) {}
    uint16_t x = ADC;
    Serial.write((uint8_t)x);
    Serial.write((uint8_t)((i & 63) << 2 | (x >> 8)));
  }
  Serial.println(late);
}
