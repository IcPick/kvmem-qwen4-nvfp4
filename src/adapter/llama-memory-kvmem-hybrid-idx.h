#pragma once

#include "llama-memory-hybrid-idx.h"
#include "llama-memory-kvmem.h"

#include <memory>

// llama_memory_hybrid_idx adapter for sparse/hybrid architectures such as
// Qwen4 (LLM_ARCH_QWEN4EXP: 30x Gated DeltaNet + PLE conv1d + 10x QSA).
//
// The attention half is backed by a KVMem slot-pool (paging 1M+ logical
// history in host RAM / SSD). The indexer cache is intentionally omitted
// (filter_idx = nullptr), so qwen4exp.cpp's build_layer_attn natively runs
// full FlashAttention over the KVMem-selected active GPU window while keeping
// the 30x GDN + PLE conv1d states in stock llama_memory_recurrent.
class llama_memory_kvmem_hybrid_idx : public llama_memory_hybrid_idx {
public:
    llama_memory_kvmem_hybrid_idx(
            const llama_model & model,
            const llama_memory_params & params,
            const llama_cparams & cparams);

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    bool get_can_shift() const override { return false; }

    void clear(bool data) override;

    bool seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) override;

    llama_memory_kvmem * attn_kvmem() { return attn_kvmem_.get(); }

private:
    std::unique_ptr<llama_memory_kvmem> attn_kvmem_;
};
