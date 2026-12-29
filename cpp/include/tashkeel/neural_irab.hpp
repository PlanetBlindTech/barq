#pragma once

#include "bit_fst.hpp"
#include "cpu_check.hpp"
#include "format.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace tashkeel {

struct NeuralIrabTokInput {
    uint32_t word_id;
    uint16_t hashes[4];
    uint8_t part_id;
    uint8_t pos_id;
    uint8_t hard_boundary; // 1 if start of a new hard sentence (BK_HARD or idx==0)
    uint8_t need_core;     // 1 iff the word has several readings to choose from
    uint8_t need_pron;     // 1 iff n>=2, last char is S_KAF/S_HEH, and any candidate has CF_SUFFIX
    float dense[48];
};

// One reading (inner vowelling) of a word, as the reading head sees it.
struct CoreCand {
    uint16_t core_h;   // compute_core_hash of the reading
    uint16_t pat;      // hash of its vowel pattern
    uint8_t vf;        // verb / passive / suffix bits
    uint8_t pos;       // part of speech
    float prior;       // score so far, relative to the best reading, in nats
    float lex;         // lexical score, relative to the best reading, in nats
};

struct NeuralIrabWorkspace {
    std::vector<float> core_q;    // [W, CORE_DIM], words with need_core only
    std::vector<float> h_cur;     // [L, D]
    std::vector<float> h_norm;    // [L, D]
    std::vector<float> qkv;       // [L, 2*D] (glru_in: [u_fwd, u_bwd, g_fwd, g_bwd])
    std::vector<float> attn_out;  // [L, D]   (glru_rec output / conv_pw out)
    std::vector<float> ffn_mid;   // [L, D_FF]
    std::vector<float> attn_sc;   // [L]      (per-token act scales)
    std::vector<uint8_t> act_u8;  // [L * max(D, D_FF)]
    std::vector<float> end_logp;  // [W, 15]
    std::vector<float> fam_logp;  // [W, 5]
    std::vector<float> tan_logp;  // [W, 2]
    std::vector<float> pron_logp; // [W, 4]
};

// BARQ-Lightning V8 (LightningBiIrab, NRAB version=2):
// Pure O(L) L2-resident Dilated Depthwise-Conv + Bidirectional Gated Linear Recurrence (Bi-GLRU)
// with tiled 4-token AVX2 INT8 GEMM (zero exp/tanh in backbone).
class NeuralIrabModel {
public:
    static constexpr size_t D_WORD = 32;
    static constexpr size_t D_HASH = 32;
    static constexpr size_t D_FEAT = 32;
    static constexpr size_t D_PART = 16;
    static constexpr size_t D_POS  = 16;
    static constexpr size_t D_FEAT_IN = 48 + D_PART + D_POS; // 80
    static constexpr size_t D_MODEL_V2 = D_WORD + D_HASH + D_FEAT; // 96
    static constexpr size_t D_REC_V2 = 48;
    static constexpr size_t CORE_DIM = 32;
    static constexpr size_t MAX_CHUNK = 256;
    static constexpr size_t CHUNK_STRIDE = 224;

    struct QuantLinear {
        size_t in_dim = 0;
        size_t out_dim = 0;
        const int8_t* w = nullptr;        // [out_dim, in_dim], values clamped to [-64, 63]
        const float* scale = nullptr;     // [out_dim]
        const int32_t* zp_sum = nullptr;  // [out_dim] = 128 * sum_k w[r, k]
        const float* bias = nullptr;      // [out_dim]
        const int8_t* packed = nullptr;   // the weights in the order of the AVX2 and dotprod kernels
    };

    struct Layer {
        const float* norm1_g = nullptr;
        const float* dw_conv_w = nullptr; // [CONV_K, D]
        const float* dw_conv_b = nullptr; // [D]
        QuantLinear conv_pw;              // D -> D
        const float* norm2_g = nullptr;
        QuantLinear glru_in;              // D -> 2*D ([u_fwd, u_bwd, g_fwd, g_bwd])
        QuantLinear glru_out;             // D -> D
        const float* norm3_g = nullptr;
        QuantLinear ffn_up;               // D -> D_FF
        QuantLinear ffn_down;             // D_FF -> D
        bool conv = true;                 // light layers leave out the convolution, the widening part, or both
        size_t ff = 0;                    // width of the widening part, 0 = none
    };

    void clear() {
        valid_ = false;
        layers_.clear();
        packed_.reset();
        wid_to_row_ = nullptr;
        w2r_bits_ = nullptr;
        w2r_super_ = nullptr;
        w2r_nz_ = nullptr;
        w2r_nz_count_ = 0;
        crf_trans_ = nullptr;
        core_emb_ = nullptr;
        hash_mask_ = 0;
    }

    bool valid() const { return valid_; }
    const float* crf_trans() const { return crf_trans_; }
    bool has_core() const { return core_emb_ != nullptr; }

    template <typename Tag>
    friend struct NeuralIrabKernel;

    static constexpr size_t BLOCK = 32;
#if BARQ_PACKED
    static void pack_weights(const int8_t* w, size_t in_d, size_t out_d, int8_t* o) {
        for (size_t r = 0; r < out_d; r += BLOCK) {
            for (size_t k = 0; k < in_d; k += 4) {
                for (size_t q = 0; q < BLOCK; ++q, o += 4) std::memcpy(o, w + (r + q) * in_d + k, 4);
            }
        }
    }
#endif

    // Log-probabilities of the n readings of word number i (defined after NeuralIrabKernel).
    inline void score_cores(const NeuralIrabWorkspace& ws, size_t i, uint32_t word_id, const uint16_t* hashes,
                            const CoreCand* c, int n, float* logp) const;

    bool init(const uint8_t* blob, size_t blob_size) {
        clear();
        if (!blob || blob_size < sizeof(NeuralIrabHeader)) return false;
        const auto* hdr = reinterpret_cast<const NeuralIrabHeader*>(blob);
        if (hdr->magic != NEURAL_IRAB_MAGIC || hdr->version != 2) return false;
        d_model_ = hdr->d_model;
        n_layers_ = hdr->n_layers;
        d_rec_ = hdr->n_heads;
        d_ff_ = hdr->d_ff;
        conv_k_ = hdr->conv_kernel;
        vocab_size_ = hdr->vocab_size;
        word_emb_rows_ = hdr->word_emb_rows;
        hash_buckets_ = hdr->hash_buckets;
        hash_mask_ = (hash_buckets_ > 0u && (hash_buckets_ & (hash_buckets_ - 1u)) == 0u)
                         ? static_cast<uint32_t>(hash_buckets_ - 1u)
                         : 0u;
        n_dense_ = hdr->n_dense_feat;

        if (d_model_ != D_MODEL_V2 || d_rec_ != D_REC_V2 || d_ff_ == 0 || d_ff_ > 4096u || (d_ff_ % 32) != 0) return false;
        if (conv_k_ != 5 || n_dense_ != 48 || n_layers_ == 0 || n_layers_ > 16u) return false;
        if (word_emb_rows_ == 0 || hash_buckets_ == 0) return false;

        uint64_t off = 64;
        const uint64_t blob_sz = static_cast<uint64_t>(blob_size);
        auto align64 = [](uint64_t x) -> uint64_t { return (x + 63ull) & ~uint64_t(63ull); };
        auto take = [&](uint64_t bytes) -> const uint8_t* {
            off = align64(off);
            if (off > blob_sz || bytes > blob_sz - off) return nullptr;
            const uint8_t* p = blob + static_cast<size_t>(off);
            off += bytes;
            return p;
        };
        auto take_f32 = [&](uint64_t cnt) -> const float* {
            return reinterpret_cast<const float*>(take(cnt * sizeof(float)));
        };
        auto take_ql = [&](QuantLinear& ql, size_t in_d, size_t out_d) -> bool {
            ql.in_dim = in_d;
            ql.out_dim = out_d;
            ql.w = reinterpret_cast<const int8_t*>(take(static_cast<uint64_t>(out_d) * in_d));
            ql.scale = take_f32(static_cast<uint64_t>(out_d));
            ql.zp_sum = reinterpret_cast<const int32_t*>(take(static_cast<uint64_t>(out_d) * sizeof(int32_t)));
            ql.bias = take_f32(static_cast<uint64_t>(out_d));
            return ql.w && ql.scale && ql.zp_sum && ql.bias;
        };

        if ((hdr->reserved & NRAB_FLAG_SPARSE_W2R) != 0u) {
            const auto* sh = reinterpret_cast<const SparseW2RHeader*>(take(sizeof(SparseW2RHeader)));
            if (!sh || static_cast<uint64_t>(sh->bitmap_words) * 64u < vocab_size_ ||
                static_cast<uint64_t>(sh->super_blocks) * 256u < vocab_size_) {
                clear();
                return false;
            }
            w2r_bits_ = reinterpret_cast<const uint64_t*>(take(static_cast<uint64_t>(sh->bitmap_words) * sizeof(uint64_t)));
            w2r_super_ = reinterpret_cast<const uint32_t*>(take(static_cast<uint64_t>(sh->super_blocks) * sizeof(uint32_t)));
            w2r_nz_ = reinterpret_cast<const uint16_t*>(take(static_cast<uint64_t>(sh->num_nonzero) * sizeof(uint16_t)));
            w2r_nz_count_ = sh->num_nonzero;
            wid_to_row_ = nullptr;
            if (!w2r_bits_ || !w2r_super_ || !w2r_nz_) {
                clear();
                return false;
            }
        } else {
            wid_to_row_ = reinterpret_cast<const uint16_t*>(take(static_cast<uint64_t>(vocab_size_) * sizeof(uint16_t)));
            if (!wid_to_row_) {
                clear();
                return false;
            }
        }
        const float* ws = take_f32(1);
        word_emb_ = reinterpret_cast<const int8_t*>(take(static_cast<uint64_t>(word_emb_rows_) * D_WORD));
        const float* hs = take_f32(1);
        hash_emb_ = reinterpret_cast<const int8_t*>(take(static_cast<uint64_t>(hash_buckets_) * D_HASH));
        part_emb_ = take_f32(32 * D_PART);
        pos_emb_  = take_f32(16 * D_POS);
        feat_w_   = take_f32(D_FEAT * D_FEAT_IN);
        feat_b_   = take_f32(D_FEAT);
        if (!ws || !word_emb_ || !hs || !hash_emb_ || !part_emb_ || !pos_emb_ || !feat_w_ || !feat_b_) {
            clear();
            return false;
        }
        word_emb_scale_ = *ws;
        hash_emb_scale_ = *hs;

        layers_.resize(n_layers_);
        for (size_t l = 0; l < n_layers_; ++l) {
            Layer& ly = layers_[l];
            ly.ff = d_ff_;
            if ((hdr->reserved & NRAB_FLAG_LAYERS) != 0u) {
                uint16_t v = 0;
                std::memcpy(&v, blob + NRAB_LAYERS_AT + 2u * l, 2);
                ly.conv = (v & NRAB_LAYER_NO_CONV) == 0u;
                ly.ff = v & static_cast<uint16_t>(~NRAB_LAYER_NO_CONV);
                if (ly.ff > d_ff_ || (ly.ff % 32) != 0) { clear(); return false; }
            }
            if (ly.conv) {
                ly.norm1_g = take_f32(d_model_);
                ly.dw_conv_w = take_f32(conv_k_ * d_model_);
                ly.dw_conv_b = take_f32(d_model_);
                if (!ly.norm1_g || !ly.dw_conv_w || !ly.dw_conv_b) { clear(); return false; }
                if (!take_ql(ly.conv_pw, d_model_, d_model_)) { clear(); return false; }
            }
            ly.norm2_g = take_f32(d_model_);
            if (!ly.norm2_g) { clear(); return false; }
            if (!take_ql(ly.glru_in, d_model_, 2 * d_model_)) { clear(); return false; }
            if (!take_ql(ly.glru_out, d_model_, d_model_)) { clear(); return false; }
            if (ly.ff == 0) continue;
            ly.norm3_g = take_f32(d_model_);
            if (!ly.norm3_g) { clear(); return false; }
            if (!take_ql(ly.ffn_up, d_model_, ly.ff)) { clear(); return false; }
            if (!take_ql(ly.ffn_down, ly.ff, d_model_)) { clear(); return false; }
        }

#if BARQ_PACKED
        size_t need = 0;
#if defined(BARQ_RUNTIME_AVX2) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__AVX2__)
        if (cpu_has_x86_64_v3()) {
#elif !defined(__AVX2__)
        if (dot_kind() != 0) {
#else
        {
#endif
        auto each = [&](auto&& f) {
            for (Layer& ly : layers_) for (QuantLinear* q : {&ly.conv_pw, &ly.glru_in, &ly.glru_out, &ly.ffn_up, &ly.ffn_down}) if (q->w != nullptr) f(*q);
        };
        each([&](QuantLinear& q) { need += q.in_dim * q.out_dim; });
        packed_.reset(new PackedBlock[need / sizeof(PackedBlock)]);
        int8_t* at = packed_[0].b;
        each([&](QuantLinear& q) {
            pack_weights(q.w, q.in_dim, q.out_dim, at);
            q.packed = at;
            at += q.in_dim * q.out_dim;
        });
        }
#endif

        norm_final_g_ = take_f32(d_model_);
        w_end_  = take_f32(NUM_DIACRITICS * d_model_);
        b_end_  = take_f32(NUM_DIACRITICS);
        w_fam_  = take_f32(5 * d_model_);
        b_fam_  = take_f32(5);
        w_tan_  = take_f32(2 * d_model_);
        b_tan_  = take_f32(2);
        w_pron_ = take_f32(4 * d_model_);
        b_pron_ = take_f32(4);
        crf_trans_ = take_f32(NUM_DIACRITICS * NUM_DIACRITICS);

        if (!norm_final_g_ || !w_end_ || !b_end_ || !w_fam_ || !b_fam_ || !w_tan_ || !b_tan_ || !w_pron_ || !b_pron_ || !crf_trans_) {
            clear();
            return false;
        }
        if ((hdr->reserved & NRAB_FLAG_CORE) != 0u) {
            const uint32_t* rows = reinterpret_cast<const uint32_t*>(take(sizeof(uint32_t)));
            if (!rows || *rows == 0u || (*rows & (*rows - 1u)) != 0u) { clear(); return false; }
            core_mask_ = *rows - 1u;
            core_letters_ = (hdr->reserved & NRAB_FLAG_LETTERS) != 0u;
            core_scale_ = take_f32(7);   // four tables, bias, weights of the two priors
            w_core_ = take_f32(CORE_DIM * d_model_);
            b_core_ = take_f32(CORE_DIM);
            core_bias_ = reinterpret_cast<const int8_t*>(take(*rows));
            pat_emb_ = reinterpret_cast<const int8_t*>(take(static_cast<uint64_t>(CORE_PAT_ROWS) * CORE_DIM));
            vf_emb_ = reinterpret_cast<const int8_t*>(take(256u * CORE_DIM));
            cpos_emb_ = reinterpret_cast<const int8_t*>(take(16u * CORE_DIM));
            const uint8_t* ce = take(static_cast<uint64_t>(*rows) * (CORE_DIM / 2u));
            if (!core_scale_ || !w_core_ || !b_core_ || !core_bias_ || !pat_emb_ || !vf_emb_ || !cpos_emb_ || !ce) { clear(); return false; }
            core_emb_ = ce;
        }
        valid_ = true;
        return true;
    }

    // Run forward pass (defined after NeuralIrabKernel).
    inline void forward(const NeuralIrabTokInput* toks, size_t W, NeuralIrabWorkspace& ws) const;

private:
    bool valid_ = false;
    size_t d_model_ = 0;
    size_t n_layers_ = 0;
    size_t d_rec_ = 0;
    size_t d_ff_ = 0;
    size_t conv_k_ = 0;
    uint32_t vocab_size_ = 0;
    uint16_t word_emb_rows_ = 0;
    uint16_t hash_buckets_ = 0;
    uint32_t hash_mask_ = 0;
    uint16_t n_dense_ = 0;

    const uint16_t* wid_to_row_ = nullptr;
    const uint64_t* w2r_bits_ = nullptr;
    const uint32_t* w2r_super_ = nullptr;
    const uint16_t* w2r_nz_ = nullptr;
    uint32_t w2r_nz_count_ = 0;
    float word_emb_scale_ = 0.0f;
    const int8_t* word_emb_ = nullptr;
    float hash_emb_scale_ = 0.0f;
    const int8_t* hash_emb_ = nullptr;
    const float* part_emb_ = nullptr;
    const float* pos_emb_ = nullptr;
    const float* feat_w_ = nullptr;
    const float* feat_b_ = nullptr;

    std::vector<Layer> layers_;
    struct alignas(64) PackedBlock { int8_t b[64]; };
    std::unique_ptr<PackedBlock[]> packed_;
    const float* norm_final_g_ = nullptr;
    const float* w_end_ = nullptr;
    const float* b_end_ = nullptr;
    const float* w_fam_ = nullptr;
    const float* b_fam_ = nullptr;
    const float* w_tan_ = nullptr;
    const float* b_tan_ = nullptr;
    const float* w_pron_ = nullptr;
    const float* b_pron_ = nullptr;
    const float* crf_trans_ = nullptr;

    // Reading head
    static constexpr uint32_t CORE_PAT_ROWS = 4096;
    uint32_t core_mask_ = 0;
    bool core_letters_ = false;
    const float* core_scale_ = nullptr;
    const float* w_core_ = nullptr;
    const float* b_core_ = nullptr;
    const int8_t* core_bias_ = nullptr;
    const uint8_t* core_emb_ = nullptr;   // signed 4-bit values, column k with column k + 16
    const int8_t* pat_emb_ = nullptr;
    const int8_t* vf_emb_ = nullptr;
    const int8_t* cpos_emb_ = nullptr;
};

struct NeuralBaseTag {};
struct NeuralAvx2Tag {};

#if defined(BARQ_RUNTIME_AVX2) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__AVX2__)
void neural_forward_segment_avx2(const NeuralIrabModel& m, const NeuralIrabTokInput* toks,
                                 size_t L, size_t keep_s, size_t keep_e,
                                 size_t global_off, NeuralIrabWorkspace& ws);
void neural_score_cores_avx2(const NeuralIrabModel& m, const NeuralIrabWorkspace& ws,
                             size_t i, uint32_t word_id, const uint16_t* hashes,
                             const CoreCand* c, int n, float* logp);
#endif

} // namespace tashkeel

#if !defined(BARQ_NEURAL_AVX2_TU)
#include "neural_irab_ops.hpp"

namespace tashkeel {

inline void NeuralIrabModel::score_cores(const NeuralIrabWorkspace& ws, size_t i, uint32_t word_id,
                                         const uint16_t* hashes, const CoreCand* c, int n, float* logp) const {
#if defined(BARQ_RUNTIME_AVX2) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__AVX2__)
    if (cpu_has_x86_64_v3()) {
        neural_score_cores_avx2(*this, ws, i, word_id, hashes, c, n, logp);
        return;
    }
#endif
    NeuralIrabKernel<NeuralBaseTag>::score_cores(*this, ws, i, word_id, hashes, c, n, logp);
}

inline void NeuralIrabModel::forward(const NeuralIrabTokInput* toks, size_t W, NeuralIrabWorkspace& ws) const {
    if (!valid_ || W == 0) return;
    ws.end_logp.resize(W * NUM_DIACRITICS);
    ws.fam_logp.resize(W * 5);
    ws.tan_logp.resize(W * 2);
    ws.pron_logp.resize(W * 4);
    if (has_core()) ws.core_q.resize(W * CORE_DIM);

#if defined(BARQ_RUNTIME_AVX2) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__AVX2__)
    const bool use_avx2 = cpu_has_x86_64_v3();
#endif
    auto run_seg = [&](const NeuralIrabTokInput* seg, size_t L, size_t ks, size_t ke, size_t goff) {
#if defined(BARQ_RUNTIME_AVX2) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__AVX2__)
        if (use_avx2) {
            neural_forward_segment_avx2(*this, seg, L, ks, ke, goff, ws);
            return;
        }
#endif
        NeuralIrabKernel<NeuralBaseTag>::forward_segment(*this, seg, L, ks, ke, goff, ws);
    };

    size_t s = 0;
    while (s < W) {
        size_t e = s + 1;
        while (e < W && !toks[e].hard_boundary) ++e;
        const size_t seg_len = e - s;
        if (seg_len <= MAX_CHUNK) {
            run_seg(toks + s, seg_len, 0, seg_len, s);
        } else {
            size_t cur = 0;
            while (cur < seg_len) {
                size_t wlen = std::min<size_t>(MAX_CHUNK, seg_len - cur);
                size_t keep_s = (cur == 0) ? 0 : (MAX_CHUNK - CHUNK_STRIDE) / 2;
                size_t keep_e = (cur + wlen >= seg_len) ? wlen : (wlen - (MAX_CHUNK - CHUNK_STRIDE) / 2);
                run_seg(toks + s + cur, wlen, keep_s, keep_e, s + cur);
                if (cur + wlen >= seg_len) break;
                cur += CHUNK_STRIDE;
            }
        }
        s = e;
    }
}

} // namespace tashkeel
#endif
