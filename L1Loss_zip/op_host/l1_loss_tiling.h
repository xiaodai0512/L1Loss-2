
#include "register/tilingdata_base.h"
constexpr int MAX_SHAPE(4);

namespace optiling {
BEGIN_TILING_DATA_DEF(L1LossTilingData)
TILING_DATA_FIELD_DEF(int64_t, iterations);
TILING_DATA_FIELD_DEF(int64_t, tile_length);
TILING_DATA_FIELD_DEF(int64_t, iter_per_vector);
TILING_DATA_FIELD_DEF(int64_t, vector_per_iter);
TILING_DATA_FIELD_DEF(int64_t, real_residue);
TILING_DATA_FIELD_DEF(int64_t, pad_residue);
TILING_DATA_FIELD_DEF(char, reduction);

TILING_DATA_FIELD_DEF_ARR(int64_t, MAX_SHAPE, kernel_shape);
TILING_DATA_FIELD_DEF_ARR(uint8_t, MAX_SHAPE, cast_status);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(L1Loss, L1LossTilingData)
} // namespace optiling
