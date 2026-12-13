// CPU benchmark on already prepared windows. Same loop order for both FP32 models.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "../hw2/UnoSpeech_PIO/src/inference.h"

template<class T> void load(T& obj) {
    if (std::fread(&obj, 1, sizeof obj, stdin) != sizeof obj) std::exit(2);
}
template<int C> struct Net {
    float kernel[80][C], bias[C], dense[500][C][4], out[4];
    int predict(const float* x) const {
        float scores[4];
        std::copy(out, out+4, scores);
        for (int t=0; t<25; ++t) for (int f=0; f<20; ++f)
            for (int k=0; k<C; ++k) {
                float a=bias[k];
                for (int i=0; i<10; ++i) {
                    int r=2*t+i-4;
                    if (r<0 || r>=49) continue;
                    for (int j=0; j<8; ++j) {
                        int b=2*f+j-3;
                        if (b>=0 && b<40) a+=x[r*40+b]*kernel[i*8+j][k];
                    }
                }
                for (int c=0; c<4; ++c)
                    scores[c]+=std::max(0.f,a)*dense[t*20+f][k][c];
            }
        return std::max_element(scores,scores+4)-scores;
    }
};
static Net<8> base;
static Net<4> ft;
static float fp[96][1960];
static int8_t q[96][1960];
static volatile int sink;
int infer(int m, int i) {
    int32_t scores[4];
    if (m==0) return base.predict(fp[i]);
    if (m==1) return ft.predict(fp[i]);
    return classify(q[i], scores);
}
int main() {
    load(base); load(ft); load(fp); load(q);
    std::mt19937 rng(2026);
    std::array<int,3> models={0,1,2};
    std::array<int,96> ids{};
    for(int i=0;i<96;++i) ids[i]=i;
    for(int m:models) for(int i=0;i<40;++i) sink=infer(m,i);
    std::puts("repeat,test_row,model,prediction,ns");
    const char* names[]={"base8","ft4","ft4_int8"};
    for(int rep=0;rep<10;++rep){
        std::shuffle(ids.begin(),ids.end(),rng);
        for(int i:ids) {
            std::shuffle(models.begin(),models.end(),rng);
            for(int m:models) {
                using Clock=std::chrono::steady_clock;
                auto start=Clock::now();
                int pred=infer(m,i);
                auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start);
                std::printf("%d,%d,%s,%d,%lld\n",rep,i,names[m],pred,(long long)ns.count());
            }
        }
    }
}
