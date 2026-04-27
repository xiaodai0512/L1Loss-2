#include "kernel_inc.h"

template <class T> class KernelL1Loss {
  public:
    __aicore__ inline KernelL1Loss() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR other, GM_ADDR out, int64_t iterations,
                                int64_t tile_len, int64_t iter_per_vec, int64_t vec_per_iter,
                                int64_t real_res, int64_t pad_res, uint8_t *cast, int64_t *shape,
                                char reduction) {

        this->tile_len     = tile_len;
        this->iterations   = iterations;
        this->iter_per_vec = iter_per_vec;
        this->vec_per_iter = vec_per_iter;
        this->real_res     = real_res;
        this->pad_res      = pad_res;
        this->reduction    = reduction;

        PRINTF("tile_len     = %d\n"
               "iterations   = %d\n"
               "iter_per_vec = %d\n"
               "vec_per_iter = %d\n"
               "real_res     = %d\n"
               "pad_res      = %d\n"
               "reduction = %d\n",
               tile_len, iterations, iter_per_vec, vec_per_iter, real_res, pad_res, reduction);

        int64_t xprod = 1, yprod = 1, oprod = 1;
        for (int i = 0; i < MAX_SHAPE; i++) {
            input_stride[i] = cast[i] & 1;
            other_stride[i] = (cast[i] >> 1) & 1;
        }

        for (int i = DIM_LAST - 1; i >= 0; i--) {
            input_prod[i] = xprod;
            other_prod[i] = yprod;
            out_prod[i]   = oprod;

            if (input_stride[i]) xprod *= shape[i];
            if (other_stride[i]) yprod *= shape[i];
            oprod *= shape[i];
        }

        input_prod[DIM_LAST] = input_stride[DIM_LAST] ? shape[DIM_LAST] : 1;
        other_prod[DIM_LAST] = other_stride[DIM_LAST] ? shape[DIM_LAST] : 1;
        out_prod[DIM_LAST]   = shape[DIM_LAST];

        int64_t tile_num  = vec_per_iter ? vec_per_iter : 1;
        int64_t input_buf = input_stride[DIM_LAST] ? tile_len * sizeof(T) : 32 * tile_num;
        int64_t other_buf = other_stride[DIM_LAST] ? tile_len * sizeof(T) : 32 * tile_num;

        PRINTF("input_prod   = {%d %d %d %d}\n"
               "other_prod   = {%d %d %d %d}\n"
               "input_stride = {%d %d %d %d}\n"
               "other_stride = {%d %d %d %d}\n"
               "out_prod     = {%d %d %d %d}\n",
               input_prod[0], input_prod[1], input_prod[2], input_prod[3], other_prod[0],
               other_prod[1], other_prod[2], other_prod[3], input_stride[0], input_stride[1],
               input_stride[2], input_stride[3], other_stride[0], other_stride[1], other_stride[2],
               other_stride[3], out_prod[0], out_prod[1], out_prod[2], out_prod[3]);

        pipe.InitBuffer(input_que, BUFFER_NUM, input_buf);
        pipe.InitBuffer(other_que, BUFFER_NUM, other_buf);
        if (reduction == 'n') pipe.InitBuffer(out_que, BUFFER_NUM, tile_len * sizeof(T));
        res = 0;

        if constexpr (is_same_v<T, bfloat16_t>) {
            if (input_stride[DIM_LAST]) pipe.InitBuffer(cast_buf_x, tile_len * sizeof(float));
            if (other_stride[DIM_LAST]) pipe.InitBuffer(cast_buf_y, tile_len * sizeof(float));
        }
        pipe.InitBuffer(cast_buf_out, 32);

        total_len       = oprod * out_prod[DIM_LAST];
        int64_t out_buf = (reduction == 'n') ? total_len : 1;
        input_global.SetGlobalBuffer((__gm__ T *)input, xprod * input_prod[DIM_LAST]);
        other_global.SetGlobalBuffer((__gm__ T *)other, yprod * other_prod[DIM_LAST]);
        out_global.SetGlobalBuffer((__gm__ T *)out, out_buf);
        out_inf.SetGlobalBuffer((__gm__ uint16_t *)out, out_buf);
    }
    __aicore__ inline void Process() {
        int64_t input_id, other_id;
        if (vec_per_iter) {
            for (int64_t iter = 0; iter < iterations; iter++) {
                int64_t vec  = vec_per_iter * iter;
                int64_t tile = (iter == iterations - 1) ? real_res : vec_per_iter;

                CopyIn(tile, vec, 0, pad_res);
                Compute(tile, pad_res, out_prod[DIM_LAST]);
                if (reduction == 'n') CopyOut(tile, vec, 0, pad_res, out_prod[DIM_LAST]);
            }
        } else {
            for (int64_t iter = 0; iter < iterations; iter++) {
                int64_t vec  = iter / iter_per_vec;
                int64_t tile = iter % iter_per_vec;

                bool    is_last  = (tile == iter_per_vec - 1);
                int64_t cur_len  = is_last ? pad_res : tile_len;
                int64_t real_len = is_last ? real_res : tile_len;
                int64_t offset   = tile * tile_len;

                CopyIn(1, vec, offset, cur_len);
                Compute(1, cur_len, real_len);
                if (reduction == 'n') CopyOut(1, vec, offset, cur_len, real_len);
            }
        }
        if (reduction != 'n') {
            if constexpr (is_same_v<T, bfloat16_t>) {
                auto tmp_local = cast_buf_out.Get<T>();
                auto tttmp     = VCAST(float, tmp_local);
                tttmp(0)       = res;
                Cast(tmp_local, tttmp, RoundMode::CAST_ROUND, block_n<float>);
                out_global(0) = tmp_local(0);
            } else if constexpr (is_same_v<T, float16_t>) {
                if (res <= 65504) {
                    auto tmp_local = cast_buf_out.Get<T>();
                    auto tttmp     = VCAST(float, tmp_local);
                    tttmp(0)       = res;
                    Cast(tmp_local, tttmp, RoundMode::CAST_ROUND, block_n<float>);
                    out_global(0) = tmp_local(0);
                } else out_inf(0) = 0x7C00;
            } else {
                out_global(0) = res;
            }
        }
    }

  private:
    __aicore__ inline void calc_id(int64_t out_id, int64_t &input_id, int64_t &other_id) {
        input_id = 0, other_id = 0;
        for (int i = 0; i < DIM_LAST; i++) {
            int64_t id = out_id / out_prod[i];
            out_id %= out_prod[i];
            input_id += input_prod[i] * id * input_stride[i];
            other_id += other_prod[i] * id * other_stride[i];
        }
    };
    __aicore__ inline void CopyIn(int64_t tile, int64_t vec, int64_t offset, int64_t cur_len) {
        auto    input_local = ALLOC(T, input_que);
        auto    other_local = ALLOC(T, other_que);
        int64_t input_len   = input_stride[DIM_LAST] ? cur_len : block_n<T>;
        int64_t other_len   = other_stride[DIM_LAST] ? cur_len : block_n<T>;

        static int64_t input_id, other_id;
        for (int64_t i = 0; i < tile; i++) {
            calc_id(vec + i, input_id, other_id);
            int64_t input_pos = input_id * input_prod[DIM_LAST] + offset * input_stride[DIM_LAST];
            int64_t other_pos = other_id * other_prod[DIM_LAST] + offset * other_stride[DIM_LAST];

            PRINTF("Read input[%d] to local[%d], len %d(%d)\n"
                   "Read other[%d] to local[%d], len %d(%d)\n",
                   input_pos, i * input_len, input_len, input_stride[DIM_LAST], other_pos,
                   i * other_len, other_len, other_stride[DIM_LAST]);

            DataCopy(input_local[i * input_len], input_global[input_pos], input_len);
            DataCopy(other_local[i * other_len], other_global[other_pos], other_len);
        }
        input_que.EnQue(input_local);
        other_que.EnQue(other_local);
    }
    __aicore__ inline void Compute(int64_t tile, int64_t cur_len, int64_t real_len) {
        auto input_local = input_que.DeQue<T>();
        auto other_local = other_que.DeQue<T>();
        auto out_local   = input_stride[DIM_LAST] ? input_local : other_local;
        if (reduction == 'n') out_local = ALLOC(T, out_que);

#define CALC_CAST(out, x, y, TX, TY)                                                               \
    do {                                                                                           \
        for (int64_t i = 0; i < tile; i++)                                                         \
            Adds(out[i * cur_len], x[i * cur_len], SCAST<TX>(-cast_fp32<TY>(y(i * block_n<TY>))),  \
                 cur_len);                                                                         \
        Abs(out, out, cur_len * tile);                                                             \
    } while (false)

#define SUM(out, TO)                                                                               \
    do {                                                                                           \
        if (reduction == 'm')                                                                      \
            Muls(out, out, SCAST<TO>(1 / SCAST<float>(total_len)), tile * cur_len);                \
        DUMPN(out, 128);                                                                           \
        for (int64_t i = 0; i < tile; i++) {                                                       \
            ReduceSum(out[i * cur_len], out[i * cur_len], out[i * cur_len], real_len);             \
            float val = SCAST<float>(out(i * cur_len));                                            \
            res += val;                                                                            \
            PRINTF("Calc length od %d(%d)\n"                                                       \
                   "Current res: %f(%f)\n",                                                        \
                   cur_len, real_len, res, val);                                                   \
        }                                                                                          \
    } while (false)

#define CALC_FULL(out, x, y)                                                                       \
    do {                                                                                           \
        Sub(out, x, y, cur_len * tile);                                                            \
        Abs(out, out, cur_len * tile);                                                             \
    } while (false)

        if constexpr (is_same_v<T, bfloat16_t>) {
            LocalTensor<float> out_float;
            if (input_stride[DIM_LAST]) {
                auto input_float = cast_buf_x.Get<float>();
                Cast(input_float, input_local, RoundMode::CAST_NONE, tile * cur_len);
                out_float = input_float;
                if (other_stride[DIM_LAST]) {
                    auto other_float = cast_buf_y.Get<float>();
                    Cast(other_float, other_local, RoundMode::CAST_NONE, tile * cur_len);
                    CALC_FULL(out_float, input_float, other_float);
                } else CALC_CAST(out_float, input_float, other_local, float, T);
            } else {
                auto other_float = cast_buf_y.Get<float>();
                Cast(other_float, other_local, RoundMode::CAST_NONE, tile * cur_len);
                out_float = other_float;
                CALC_CAST(out_float, other_float, input_local, float, T);
            }
            if (reduction == 'n') Cast(out_local, out_float, RoundMode::CAST_ROUND, tile * cur_len);
            else SUM(out_float, float);
        } else {
            if (input_stride[DIM_LAST] && other_stride[DIM_LAST])
                CALC_FULL(out_local, input_local, other_local);
            else if (input_stride[DIM_LAST]) CALC_CAST(out_local, input_local, other_local, T, T);
            else CALC_CAST(out_local, other_local, input_local, T, T);
            if (reduction != 'n') SUM(out_local, T);
        }

#undef CALC_CAST
#undef SUM
#undef CALC_FULL

        if (reduction == 'n') out_que.EnQue<T>(out_local);
        input_que.FreeTensor(input_local);
        other_que.FreeTensor(other_local);
    }
    __aicore__ inline void CopyOut(int64_t tile, int64_t vec, int64_t offset, int64_t cur_len,
                                   int64_t real_len) {
        auto out_local = out_que.DeQue<T>();

        int64_t contentSize = real_len * sizeof(T);
        int64_t alignSize   = cur_len * sizeof(T);
        int64_t srcStride   = (alignSize - (contentSize + 31) / 32 * 32) / 32;
        int64_t pos         = vec * out_prod[DIM_LAST] + offset;

        PRINTF("CopyOut %d nums to out_global[%d], %d times\n", real_len, pos, tile);

        DataCopyExtParams copyParams{SCAST<uint16_t>(tile), SCAST<uint32_t>(contentSize),
                                     SCAST<uint32_t>(srcStride), 0, 0};
        DataCopyPad(out_global[pos], out_local, copyParams);

        out_que.FreeTensor(out_local);
    }

  private:
    TPipe                      pipe;
    GlobalTensor<T>            input_global, other_global;
    GlobalTensor<T>            out_global;
    GlobalTensor<uint16_t>     out_inf;
    TQue<TPosition::VECIN, 1>  input_que, other_que;
    TQue<TPosition::VECOUT, 1> out_que;
    TBuf<TPosition::VECCALC>   cast_buf_x, cast_buf_y, cast_buf_out;

    int64_t tile_len;
    int64_t iterations;
    int64_t iter_per_vec, vec_per_iter;
    int64_t real_res, pad_res, total_len;
    char    reduction;
    float   res;
    int64_t out_prod[MAX_SHAPE], input_prod[MAX_SHAPE], other_prod[MAX_SHAPE];
    int8_t  input_stride[MAX_SHAPE], other_stride[MAX_SHAPE];
};

extern "C" __global__ __aicore__ void l1_loss(GM_ADDR x, GM_ADDR target, GM_ADDR y,
                                              GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KernelL1Loss<DTYPE_X> op;
    op.Init(x, target, y, tiling_data.iterations, tiling_data.tile_length,
            tiling_data.iter_per_vector, tiling_data.vector_per_iter, tiling_data.real_residue,
            tiling_data.pad_residue, tiling_data.cast_status, tiling_data.kernel_shape,
            tiling_data.reduction);
    op.Process();
}