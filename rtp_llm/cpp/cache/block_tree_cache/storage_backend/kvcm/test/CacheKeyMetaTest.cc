#include <gtest/gtest.h>

#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/kvcm/CacheKeyMeta.h"

namespace rtp_llm::kvcm {

TEST(CacheKeyMetaTest, ReturnsOnlyTheAdoptedSuffixAndPreservesUnknown) {
    using O = CacheBlockOrigin;
    const std::vector<O> origins{O::Prefill, O::Decode, O::Unknown, O::Prefill};
    const auto wire = encodeCacheKeyMetas(origins, 3);
    EXPECT_EQ(wire, (std::vector<std::string>{"P", "D", ""}));
    EXPECT_EQ(decodeCacheKeyMetas(wire, 1, 2), (std::vector<O>{O::Decode, O::Unknown}));
    EXPECT_TRUE(decodeCacheKeyMetas(wire, 2, 3).empty());
    EXPECT_EQ(decodeCacheKeyMetas({"future", "PD", "P"}, 0, 3),
              (std::vector<O>{O::Unknown, O::Unknown, O::Prefill}));
}

TEST(CacheKeyMetaTest, DecodeRepublishKeepsConsumedPrefillPrefixAndOwnsTheTailItCompletes) {
    using O = CacheBlockOrigin;
    // Prefill consumes the earlier Decode prefix through token count ten.
    // Decode finishes only the third four-token block.
    std::vector<O> origins;
    for (size_t i = 0; i < 3; ++i) {
        origins.push_back(blockComputeOrigin(i, 4, 10));
    }
    const auto wire = encodeCacheKeyMetas(origins, 3);
    EXPECT_EQ(wire, (std::vector<std::string>{"P", "P", "D"}));
    EXPECT_EQ(remoteDecodeCacheKeys({101, 102, 103}, 0, 3, decodeCacheKeyMetas(wire, 0, 3)),
              (std::vector<int64_t>{103}));
}

}  // namespace rtp_llm::kvcm
