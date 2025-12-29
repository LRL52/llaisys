#include "llaisys/models/qwen2.h"

#include "llaisys_tensor.hpp"

#include "../core/llaisys_core.hpp"
#include "../utils.hpp"

#include <vector>

namespace {
llaisysTensor_t create_tensor(const std::vector<size_t> &shape,
                              llaisysDataType_t dtype,
                              llaisysDeviceType_t device,
                              int device_id) {
    return new LlaisysTensor{llaisys::Tensor::create(shape, dtype, device, device_id)};
}

void destroy_tensor(llaisysTensor_t tensor) {
    if (tensor != nullptr) {
        delete tensor;
    }
}
} // namespace

struct LlaisysQwen2Model {
    LlaisysQwen2Meta meta;
    llaisysDeviceType_t device;
    int device_id;
    LlaisysQwen2Weights weights;
    llaisysTensor_t *k_cache;
    llaisysTensor_t *v_cache;
};

__C {
struct LlaisysQwen2Model *llaisysQwen2ModelCreate(const LlaisysQwen2Meta *meta,
                                                  llaisysDeviceType_t device,
                                                  int *device_ids,
                                                  int ndevice) {
    CHECK_ARGUMENT(meta != nullptr, "Qwen2ModelCreate: meta is null");
    CHECK_ARGUMENT(ndevice > 0, "Qwen2ModelCreate: ndevice must be > 0");

    auto model = new LlaisysQwen2Model{};
    model->meta = *meta;
    model->device = device;
    model->device_id = device_ids ? device_ids[0] : 0;

    const auto nlayer = meta->nlayer;
    const auto hs = meta->hs;
    const auto nkvh = meta->nkvh;
    const auto dh = meta->dh;
    const auto di = meta->di;
    const auto maxseq = meta->maxseq;
    const auto voc = meta->voc;

    model->weights.in_embed = create_tensor({voc, hs}, meta->dtype, device, model->device_id);
    model->weights.out_embed = create_tensor({voc, hs}, meta->dtype, device, model->device_id);
    model->weights.out_norm_w = create_tensor({hs}, meta->dtype, device, model->device_id);

    model->weights.attn_norm_w = new llaisysTensor_t[nlayer];
    model->weights.attn_q_w = new llaisysTensor_t[nlayer];
    model->weights.attn_q_b = new llaisysTensor_t[nlayer];
    model->weights.attn_k_w = new llaisysTensor_t[nlayer];
    model->weights.attn_k_b = new llaisysTensor_t[nlayer];
    model->weights.attn_v_w = new llaisysTensor_t[nlayer];
    model->weights.attn_v_b = new llaisysTensor_t[nlayer];
    model->weights.attn_o_w = new llaisysTensor_t[nlayer];
    model->weights.mlp_norm_w = new llaisysTensor_t[nlayer];
    model->weights.mlp_gate_w = new llaisysTensor_t[nlayer];
    model->weights.mlp_up_w = new llaisysTensor_t[nlayer];
    model->weights.mlp_down_w = new llaisysTensor_t[nlayer];

    model->k_cache = new llaisysTensor_t[nlayer];
    model->v_cache = new llaisysTensor_t[nlayer];

    const size_t qkv_out = nkvh * dh;
    for (size_t i = 0; i < nlayer; ++i) {
        model->weights.attn_norm_w[i] = create_tensor({hs}, meta->dtype, device, model->device_id);
        model->weights.attn_q_w[i] = create_tensor({hs, hs}, meta->dtype, device, model->device_id);
        model->weights.attn_q_b[i] = create_tensor({hs}, meta->dtype, device, model->device_id);
        model->weights.attn_k_w[i] = create_tensor({qkv_out, hs}, meta->dtype, device, model->device_id);
        model->weights.attn_k_b[i] = create_tensor({qkv_out}, meta->dtype, device, model->device_id);
        model->weights.attn_v_w[i] = create_tensor({qkv_out, hs}, meta->dtype, device, model->device_id);
        model->weights.attn_v_b[i] = create_tensor({qkv_out}, meta->dtype, device, model->device_id);
        model->weights.attn_o_w[i] = create_tensor({hs, hs}, meta->dtype, device, model->device_id);
        model->weights.mlp_norm_w[i] = create_tensor({hs}, meta->dtype, device, model->device_id);
        model->weights.mlp_gate_w[i] = create_tensor({di, hs}, meta->dtype, device, model->device_id);
        model->weights.mlp_up_w[i] = create_tensor({di, hs}, meta->dtype, device, model->device_id);
        model->weights.mlp_down_w[i] = create_tensor({hs, di}, meta->dtype, device, model->device_id);

        model->k_cache[i] = create_tensor({maxseq, nkvh, dh}, meta->dtype, device, model->device_id);
        model->v_cache[i] = create_tensor({maxseq, nkvh, dh}, meta->dtype, device, model->device_id);
    }

    return model;
}

void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model *model) {
    if (!model) {
        return;
    }

    const auto nlayer = model->meta.nlayer;

    destroy_tensor(model->weights.in_embed);
    destroy_tensor(model->weights.out_embed);
    destroy_tensor(model->weights.out_norm_w);

    for (size_t i = 0; i < nlayer; ++i) {
        destroy_tensor(model->weights.attn_norm_w[i]);
        destroy_tensor(model->weights.attn_q_w[i]);
        destroy_tensor(model->weights.attn_q_b[i]);
        destroy_tensor(model->weights.attn_k_w[i]);
        destroy_tensor(model->weights.attn_k_b[i]);
        destroy_tensor(model->weights.attn_v_w[i]);
        destroy_tensor(model->weights.attn_v_b[i]);
        destroy_tensor(model->weights.attn_o_w[i]);
        destroy_tensor(model->weights.mlp_norm_w[i]);
        destroy_tensor(model->weights.mlp_gate_w[i]);
        destroy_tensor(model->weights.mlp_up_w[i]);
        destroy_tensor(model->weights.mlp_down_w[i]);
        destroy_tensor(model->k_cache[i]);
        destroy_tensor(model->v_cache[i]);
    }

    delete[] model->weights.attn_norm_w;
    delete[] model->weights.attn_q_w;
    delete[] model->weights.attn_q_b;
    delete[] model->weights.attn_k_w;
    delete[] model->weights.attn_k_b;
    delete[] model->weights.attn_v_w;
    delete[] model->weights.attn_v_b;
    delete[] model->weights.attn_o_w;
    delete[] model->weights.mlp_norm_w;
    delete[] model->weights.mlp_gate_w;
    delete[] model->weights.mlp_up_w;
    delete[] model->weights.mlp_down_w;
    delete[] model->k_cache;
    delete[] model->v_cache;

    delete model;
}

struct LlaisysQwen2Weights *llaisysQwen2ModelWeights(struct LlaisysQwen2Model *model) {
    return model ? &model->weights : nullptr;
}

llaisysTensor_t llaisysQwen2ModelKCache(struct LlaisysQwen2Model *model, size_t layer) {
    if (!model || layer >= model->meta.nlayer) {
        return nullptr;
    }
    return model->k_cache[layer];
}

llaisysTensor_t llaisysQwen2ModelVCache(struct LlaisysQwen2Model *model, size_t layer) {
    if (!model || layer >= model->meta.nlayer) {
        return nullptr;
    }
    return model->v_cache[layer];
}

int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model * /*model*/, int64_t * /*token_ids*/, size_t /*ntoken*/) {
    TO_BE_IMPLEMENTED();
    return 0;
}
}
