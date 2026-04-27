
#include "l1_loss_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

constexpr int64_t BLOCK_SIZE(256);
constexpr int64_t BUFFER_NUM(2);
constexpr int64_t PRESERVED_UB(8224);

#define CEIL(x, y)  (((x) + (y) - 1) / (y))
#define FLOOR(x, y) ((x) / (y))
#define RES(x, y)   (((x) - 1) % (y) + 1)

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {

    L1LossTilingData tiling;

    const gert::Shape input_shape = context->GetInputShape(0)->GetStorageShape();
    const gert::Shape other_shape = context->GetInputShape(1)->GetStorageShape();
    const gert::Shape out_shape   = context->GetOutputShape(0)->GetStorageShape();
    const char       *reduction   = (context->GetAttrs()->GetStr(0));
    // printf("%s\n", reduction);
    // const char reduction = 'm';

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    int64_t core_num = 1;

    const ge::DataType data_type      = context->GetInputTensor(0)->GetDataType();
    int64_t            data_type_size = ge::GetSizeByDataType(data_type);

    int64_t input_num = input_shape.GetDimNum();
    int64_t other_num = other_shape.GetDimNum();
    int64_t out_num   = std::max(input_num, other_num);

    uint8_t pre_cast = 0xff;
    uint8_t casts[MAX_SHAPE];
    int64_t shape[MAX_SHAPE], len = 0, cnt = 1;
    for (int64_t i = 0; i < MAX_SHAPE; i++) shape[i] = 1, casts[i] = 0;
    for (int64_t i = 0; i < out_num; i++) {
        int64_t input_dim = 1, other_dim = 1;
        uint8_t cast = 0;
        if (i < input_num) input_dim = input_shape.GetDim(input_num - i - 1);
        if (i < other_num) other_dim = other_shape.GetDim(other_num - i - 1);
        int64_t out_dim = std::max(input_dim, other_dim);

        if (input_dim == out_dim) cast |= 1;
        if (other_dim == out_dim) cast |= 2;

        if (pre_cast != 0xff && cast != pre_cast) {
            casts[len]   = pre_cast;
            shape[len++] = cnt;
            cnt          = 1;
        }
        cnt *= out_dim;
        pre_cast = cast;
    }
    casts[len]   = pre_cast;
    shape[len++] = cnt;

    int64_t cast_cnt = 1 + (casts[0] & 1) + ((casts[0] >> 1) & 1);
    int64_t cccnt = (casts[0] & 1) + ((casts[0] >> 1) & 1);
    if (reduction[0] != 'n') cast_cnt--;

    uint64_t ub_size;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    ub_size -= PRESERVED_UB;

    int64_t ub_per_length[ge::DataType::DT_MAX];
    ub_per_length[ge::DataType::DT_FLOAT]   = (4 * cast_cnt * BUFFER_NUM);
    ub_per_length[ge::DataType::DT_FLOAT16] = (2 * cast_cnt * BUFFER_NUM);
    ub_per_length[ge::DataType::DT_BF16]    = (2 * cast_cnt * BUFFER_NUM + 4 * cccnt);

    int64_t vector_length = shape[0];
    int64_t vector_count  = 1;
    for (int64_t i = 1; i < len; i++) vector_count *= shape[i];

    std::reverse(shape, shape + MAX_SHAPE);
    std::reverse(casts, casts + MAX_SHAPE);

    if (cast_cnt < 3) {
        int64_t length_per_block = FLOOR(BLOCK_SIZE, data_type_size);
        int64_t ub_per_block     = length_per_block * ub_per_length[data_type];
        int64_t block_per_iter   = FLOOR(ub_size, ub_per_block);
        int64_t block_per_vector = CEIL(vector_length, length_per_block);
        int64_t vector_per_iter =
            std::min(FLOOR(block_per_iter, block_per_vector), CEIL(vector_count, core_num));
        int64_t tile_num = vector_per_iter ? vector_per_iter : 1;
        ub_size -= tile_num * 32;
    }

    int64_t length_per_block = FLOOR(BLOCK_SIZE, data_type_size);
    int64_t ub_per_block     = length_per_block * ub_per_length[data_type];
    int64_t block_per_iter   = FLOOR(ub_size, ub_per_block);
    int64_t block_per_vector = CEIL(vector_length, length_per_block);

    int64_t iter_per_vector = CEIL(block_per_vector, block_per_iter);
    int64_t vector_per_iter =
        std::min(FLOOR(block_per_iter, block_per_vector), CEIL(vector_count, core_num));

    int64_t iterations        = vector_count * iter_per_vector;
    int64_t length_per_iter   = length_per_block * block_per_iter;
    int64_t length_per_vector = length_per_block * block_per_vector;

    int64_t pad_residue  = RES(length_per_vector, length_per_iter);
    int64_t real_residue = RES(vector_length, length_per_iter);
    if (vector_per_iter) {
        iterations   = CEIL(vector_count, vector_per_iter);
        real_residue = RES(vector_count, vector_per_iter);
        pad_residue  = length_per_vector;
    }

    tiling.set_iterations(iterations);
    tiling.set_tile_length(length_per_iter);
    tiling.set_iter_per_vector(iter_per_vector);
    tiling.set_vector_per_iter(vector_per_iter);
    tiling.set_real_residue(real_residue);
    tiling.set_pad_residue(pad_residue);
    tiling.set_kernel_shape(shape);
    tiling.set_cast_status(casts);
    tiling.set_reduction(reduction[0]);

    context->SetBlockDim(core_num);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
    const gert::Shape *input_shape = context->GetInputShape(0);
    const gert::Shape *other_shape = context->GetInputShape(1);
    gert::Shape       *out_shape   = context->GetOutputShape(0);

    const char *reduction = (context->GetAttrs()->GetStr(0));
    // const char reduction = 'm';

    if (reduction[0] != 'n') {
        out_shape->SetDimNum(1);
        out_shape->SetDim(0, 1);
        return GRAPH_SUCCESS;
    }

    int64_t input_num = input_shape->GetDimNum();
    int64_t other_num = other_shape->GetDimNum();
    int64_t out_num   = std::max(input_num, other_num);

    out_shape->SetDimNum(out_num);
    for (int64_t i = 0; i < out_num; i++) {
        int64_t input_dim = 1, other_dim = 1;
        if (i < input_num) input_dim = input_shape->GetDim(input_num - i - 1);
        if (i < other_num) other_dim = other_shape->GetDim(other_num - i - 1);
        int64_t out_dim = input_dim > other_dim ? input_dim : other_dim;
        out_shape->SetDim(out_num - i - 1, out_dim);
    }

    *out_shape = *input_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class L1Loss : public OpDef {
  public:
    explicit L1Loss(const char *name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("target")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("reduction").AttrType(REQUIRED).String("mean");

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend310b");
        // this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(L1Loss);
} // namespace ops
