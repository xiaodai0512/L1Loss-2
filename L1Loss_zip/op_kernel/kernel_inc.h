#include "kernel_operator.h"
using namespace AscendC;
using std::is_same_v;

constexpr uint64_t BUFFER_NUM(2);

#define DUMP(tensor)     DumpTensor(tensor, __LINE__, 64)
#define DUMPN(tensor, n) DumpTensor(tensor, __LINE__, n)
#define PRINTF(fmt, ...)                                                                           \
    printf("================LINE %d================\n" fmt, __LINE__, ##__VA_ARGS__);

#define SCAST         static_cast
#define VCAST(T, vec) vec.template ReinterpretCast<T>()
#define ALLOC(T, que) que.template AllocTensor<T>()
constexpr int MAX_SHAPE(4);
constexpr int DIM_LAST(MAX_SHAPE - 1);

template <class T> struct block {
    constexpr static int64_t value = 32 / sizeof(T);
};
template <class T> constexpr static int64_t block_n = block<T>::value;

template <class T> __aicore__ inline float cast_fp32(T x) { return SCAST<float>(x); }
template <> __aicore__ inline float cast_fp32(bfloat16_t x) { return ToFloat(x); }
