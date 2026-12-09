#include "rtp_llm/cpp/testing/RejectionSamplingOpTest.hpp"

#include <cmath>

class CudaRejectionSamplingOpTest: public RejectionSamplingOpTest {};

TEST_F(CudaRejectionSamplingOpTest, referenceCases) {
    runReferenceCases();
}

TEST_F(CudaRejectionSamplingOpTest, zeroAndOneSpeculativeTokenCases) {
    runZeroAndOneSpeculativeTokenCases();
}

TEST_F(CudaRejectionSamplingOpTest, rejectsInvalidTensorMetadata) {
    runRejectsInvalidTensorMetadata();
}

TEST_F(CudaRejectionSamplingOpTest, blockVerificationHandlesMixedRowsAndCompactTokenIds) {
    constexpr int B = 8, K = 2, V = 4;
    auto          lengths = cudaIntTensor({B}, {2, 2, 2, 2, 1, 0, 2, 2});
    for (bool compact : {false, true}) {
        SCOPED_TRACE(compact);
        // Compact IDs lie outside [0,V). Draft candidates are stored in
        // reverse order to exercise the production alignment before verification.
        auto id         = [compact](int slot) { return compact ? 10 * (slot + 1) : slot; };
        auto candidates = cudaIntTensor({V}, {id(0), id(1), id(2), id(3)});
        auto q          = cudaFloatTensor({K, V}, {0.5f, 0.5f, 0, 0, 0.625f, 0.0625f, 0.15625f, 0.15625f});
        auto p =
            cudaFloatTensor({K + 1, V}, {0.25f, 0.5f, 0.125f, 0.125f, 0.125f, 0.15625f, 0.28125f, 0.4375f, 0, 0, 1, 0});

        RejectionSamplingParams params;
        params.draft_probs_d           = (compact ? q.flip({1}) : q).repeat({B, 1, 1});
        params.target_probs_d          = p.repeat({B, 1, 1});
        params.draft_token_ids_d       = torch::full({B, K}, id(0), lengths.options());
        params.draft_token_ids_d[0][1] = id(3);
        params.target_token_ids_d      = cudaIntTensor({K + 1, 2}, {-7, id(1), -7, id(1), -7, id(2)}).repeat({B, 1});
        params.uniform_samples_d =
            cudaFloatTensor({B, K + 1},
                            {
                                0.9f, 0.8f, 0.9f,  // Whole-block acceptance despite a first-position deficit.
                                0.1f, 0.8f, 0.3f,  // Interior stop, upper residual bucket.
                                0.1f, 0.8f, 0.1f,  // Interior stop, lower residual bucket.
                                0.3f, 0.8f, 0.9f,  // Back off to the beginning.
                                0.2f, 0.8f, 0.9f,  // One valid draft, accepted.
                                0.3f, 0.8f, 0.9f,  // Zero valid drafts.
                                0.3f, 0.8f, 0.9f,  // Greedy mismatch.
                                0.3f, 0.8f, 0.9f,  // Forced all-accept.
                            });
        params.do_sample_d                 = cudaBoolTensor({true, true, true, true, true, true, false, true});
        params.force_mask_d                = cudaBoolTensor({false, false, false, false, false, false, false, true});
        params.finalize_outputs            = true;
        params.valid_draft_lengths_d       = lengths;
        params.output_token_ids_d          = torch::empty({B, K + 1}, lengths.options());
        params.output_accepted_token_num_d = torch::empty_like(lengths);
        params.output_verified_draft_lengths_d = torch::empty_like(lengths);
        if (compact) {
            params.draft_probs_indices_d  = candidates.flip({0}).repeat({B, K, 1});
            params.target_probs_indices_d = candidates.repeat({B, K + 1, 1});
        }

        // TV rejects row 0 at its first draft, where p(x)/q(x) = 1/2.
        rejectionSampling(params);
        EXPECT_EQ(params.output_accepted_token_num_d[0].item<int>(), 1);
        EXPECT_EQ(params.output_token_ids_d[0][0].item<int>(), id(3));

        params.block_verification = true;
        rejectionSampling(params);
        // Row 0 recovers from h1=1/2 to h2=1. Rows 1-3 fail the full-block
        // draw. At i=1 the residual is [0,1/64,0,4/64], giving a stop
        // probability of 5/37. Rows 1 and 2 stop and use the independent
        // final draw for correction; row 3 retreats to the first position.
        auto expected = cudaIntTensor({B, K + 1},
                                      {
                                          id(0), id(3), id(2),  // Whole block + bonus.
                                          id(0), id(3), 0,      // Scaled residual skips slot 2.
                                          id(0), id(1), 0,      // The same residual with a different draw.
                                          id(3), 0,     0,      // Correction at the first position.
                                          id(0), id(1), 0,      // Bonus at the bounded length.
                                          id(1), 0,     0,      // Bonus at length zero.
                                          id(1), 0,     0,      // Greedy target token.
                                          id(0), id(0), id(2),  // Force override.
                                      });
        EXPECT_TRUE(torch::equal(params.output_token_ids_d, expected)) << params.output_token_ids_d;
        EXPECT_TRUE(torch::equal(params.output_accepted_token_num_d, cudaIntTensor({B}, {3, 2, 2, 1, 2, 1, 1, 3})));
        EXPECT_TRUE(torch::equal(params.output_verified_draft_lengths_d, lengths));
    }
}

TEST_F(CudaRejectionSamplingOpTest, blockVerificationResidualCdfRoundingStaysOnPositiveSupport) {
    RejectionSamplingParams params;
    params.draft_probs_d     = cudaFloatTensor({1, 1, 8}, {1, 0, 0, 0, 0, 0, 0, 0});
    params.draft_token_ids_d = cudaIntTensor({1, 1}, {0});
    // The FP32 reduction and scan round differently on this row. Even the
    // largest possible residual draw must land on slot 3, the final positive
    // bucket, when the remaining four vocabulary slots all have zero mass.
    params.target_probs_d = cudaFloatTensor(
        {1, 2, 8},
        {0, 0.004603698384016752f, 0.9284407496452332f, 0.06695560365915298f, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0});
    params.uniform_samples_d           = cudaFloatTensor({1, 2}, {0.5f, std::nextafter(1.0f, 0.0f)});
    params.target_token_ids_d          = cudaIntTensor({2, 1}, {2, 0});
    params.output_token_ids_d          = torch::empty_like(params.target_token_ids_d).view({1, 2});
    params.output_accepted_token_num_d = cudaIntTensor({1}, {-1});
    params.do_sample_d                 = cudaBoolTensor({true});
    params.block_verification          = true;
    rejectionSampling(params);
    EXPECT_EQ(params.output_accepted_token_num_d.item<int>(), 1);
    EXPECT_EQ(params.output_token_ids_d[0][0].item<int>(), 3);
}

TEST_F(CudaRejectionSamplingOpTest, blockVerificationHandlesZeroProposalMassAndAbsorbingTargetZero) {
    constexpr int B = 3, K = 3, V = 4;
    // Inject sampled IDs with zero mass in the materialized FP32 probabilities.
    auto q = torch::tensor({{0.5f, 0.25f, 0.25f, 0.f}, {0.f, 0.25f, 0.75f, 0.f}, {0.f, 0.25f, 0.75f, 0.f}},
                           torch::device(torch::kCUDA));
    auto p = torch::tensor(
        {{0.25f, 0.f, 0.75f, 0.f}, {0.5f, 0.f, 0.5f, 0.f}, {0.5f, 0.25f, 0.25f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
        q.options());
    for (bool compact : {false, true}) {
        SCOPED_TRACE(compact);
        const auto              id         = [compact](int slot) { return compact ? slot + 10 : slot; };
        auto                    candidates = cudaIntTensor({V}, {id(0), id(1), id(2), id(3)});
        RejectionSamplingParams params;
        params.draft_probs_d     = q.repeat({B, 1, 1});
        params.target_probs_d    = p.repeat({B, 1, 1});
        params.draft_token_ids_d = torch::tensor(
            {
                {id(0), id(0), id(1)},  // 1/2 -> 1 (positive P, zero Q) -> 1.
                {id(1), id(0), id(0)},  // Zero P, then two positive P with zero Q.
                {id(2), id(3), id(0)},  // Both P and Q zero after an accepted prefix.
            },
            candidates.options());
        params.target_token_ids_d          = cudaIntTensor({K + 1, 1}, {id(2), id(0), id(1), id(3)}).repeat({B, 1});
        params.uniform_samples_d           = torch::full({B, K + 1}, 0.875f, q.options());
        params.do_sample_d                 = cudaBoolTensor({true, true, true});
        params.output_token_ids_d          = torch::empty({B, K + 1}, candidates.options());
        params.output_accepted_token_num_d = torch::empty({B}, candidates.options());
        params.block_verification          = true;
        if (compact) {
            params.draft_probs_indices_d  = candidates.repeat({B, K, 1});
            params.target_probs_indices_d = candidates.repeat({B, K + 1, 1});
        }
        rejectionSampling(params);
        auto expected = torch::tensor(
            {
                {id(0), id(0), id(1), id(3)},  // Entire block plus bonus.
                {id(2), -1, -1, -1},           // Correct the first position.
                {id(2), id(0), -1, -1},        // Correct the second position.
            },
            candidates.options());
        EXPECT_TRUE(torch::equal(params.output_accepted_token_num_d, cudaIntTensor({B}, {4, 1, 2})));
        EXPECT_TRUE(torch::equal(params.output_token_ids_d, expected)) << params.output_token_ids_d;
    }
}
