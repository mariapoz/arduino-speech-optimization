#pragma once
#include <stdint.h>
#ifdef __AVR__
#include <avr/pgmspace.h>
static inline int8_t read8(const int8_t *p) { return (int8_t)pgm_read_byte(p); }
static inline int32_t read32(const int32_t *p) { return (int32_t)pgm_read_dword(p); }
#else
#define PROGMEM
static inline int8_t read8(const int8_t *p) { return *p; }
static inline int32_t read32(const int32_t *p) { return *p; }
#endif
#include "weights.h"

// Вычисляем один выход Conv, сразу добавляем его вклад в четыре логита.
// Вход для демонстрации хранится во Flash. Большой массив активаций не нужен.
static uint8_t classify(const int8_t *input, int32_t *scores) {
  for (uint8_t c=0; c<4; ++c) scores[c] = read32(BIAS_DENSE+c);
  uint16_t pos = 0;
  for (int16_t t=0; t<25; ++t) {
    for (int16_t f=0; f<20; ++f) {
      for (uint8_t k=0; k<4; ++k) {
        int32_t acc = read32(BIAS_CONV+k);
        for (int16_t dt=0; dt<10; ++dt) {
          const int16_t row = 2*t+dt-4;
          if (row<0 || row>=49) continue;
          for (int16_t df=0; df<8; ++df) {
            const int16_t col = 2*f+df-3;
            if (col<0 || col>=40) continue;
            const int8_t x = read8(input + row*40 + col);
            const int8_t w = read8(KERNEL + (dt*8+df)*4 + k);
            acc += (int16_t)x * w;
          }
        }
        int32_t h = (acc>0) ? (acc+DIVISOR/2)/DIVISOR : 0;
        if (h>127) h=127;
        for (uint8_t c=0; c<4; ++c) {
          scores[c] += (int16_t)h * read8(DENSE + pos++);
        }
      }
    }
  }
  uint8_t best=0;
  for (uint8_t c=1; c<4; ++c) if (scores[c]>scores[best]) best=c;
  return best;
}
