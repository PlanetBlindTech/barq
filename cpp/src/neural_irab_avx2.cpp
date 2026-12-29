#if defined(BARQ_RUNTIME_AVX2) && (defined(__x86_64__) || defined(_M_X64))

#define BARQ_NEURAL_AVX2_TU 1
#include "tashkeel/neural_irab.hpp"
#include "tashkeel/neural_irab_ops.hpp"

namespace tashkeel {

void neural_forward_segment_avx2(const NeuralIrabModel& m, const NeuralIrabTokInput* toks,
                                 size_t L, size_t keep_s, size_t keep_e,
                                 size_t global_off, NeuralIrabWorkspace& ws) {
    NeuralIrabKernel<NeuralAvx2Tag>::forward_segment(m, toks, L, keep_s, keep_e, global_off, ws);
}

void neural_score_cores_avx2(const NeuralIrabModel& m, const NeuralIrabWorkspace& ws,
                             size_t i, uint32_t word_id, const uint16_t* hashes,
                             const CoreCand* c, int n, float* logp) {
    NeuralIrabKernel<NeuralAvx2Tag>::score_cores(m, ws, i, word_id, hashes, c, n, logp);
}

} // namespace tashkeel

#endif
