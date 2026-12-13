// Проверка общей с Uno функции на компьютере, где вход читается из RAM.
#include <cstdio>
#include "../UnoSpeech/inference.h"
#include "../UnoSpeech/examples.h"
int main() {
  int8_t x[1960];
  int32_t z[4];
  for (int i=0; i<4; ++i) {
    auto c=classify(EXAMPLES+i*1960,z);
    std::fprintf(stderr, "%d -> %u\n",i,(unsigned)c);
  }
  while (std::fread(x,1,sizeof(x),stdin)==sizeof(x)) {
    classify(x,z);
    if (std::fwrite(z,sizeof(int32_t),4,stdout)!=4) return 1;
  }
  return std::ferror(stdin)?1:0;
}
