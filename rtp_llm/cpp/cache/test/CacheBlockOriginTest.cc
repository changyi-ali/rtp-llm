#include "rtp_llm/cpp/cache/CacheBlockOrigin.h"
#include <gtest/gtest.h>

namespace rtp_llm {
TEST(CacheBlockOriginTest, AttributesCrossingBlockToDecode) {
    EXPECT_EQ(blockComputeOrigin(0, 4, 6), CacheBlockOrigin::Prefill);
    EXPECT_EQ(blockComputeOrigin(1, 4, 6), CacheBlockOrigin::Decode);
    EXPECT_EQ(blockComputeOrigin(1, 4, 8), CacheBlockOrigin::Prefill);
    EXPECT_EQ(blockComputeOrigin(1, 4, -1), CacheBlockOrigin::Unknown);
}

TEST(CacheBlockOriginTest, CountsOnlyAdoptedBlocksAndPreservesUnknown) {
    using Origin = CacheBlockOrigin;
    const std::vector<Origin> origins{Origin::Prefill, Origin::Decode, Origin::Unknown, Origin::Decode};
    const auto prefix = countBlockOrigins(origins, 4, 8);
    EXPECT_EQ(prefix.prefill, 4);
    EXPECT_EQ(prefix.decode, 4);
    EXPECT_EQ(prefix.unknown, 0);
    const auto all = countBlockOrigins(origins, 4, 20);
    EXPECT_EQ(all.prefill, 4);
    EXPECT_EQ(all.decode, 8);
    EXPECT_EQ(all.unknown, 8);
}
TEST(CacheBlockOriginTest, SuccessfulPrefillConsumesDecodeIncludingDecodePreloadedPrefix) {
    using Origin = CacheBlockOrigin;
    CacheReuseOriginPrefix old{8, 4, std::string(2, static_cast<char>(Origin::Decode))};
    CacheHandoffOrigins handoff{10, old, old};
    EXPECT_EQ(handoff.origin(0, 4), Origin::Prefill);
    EXPECT_EQ(handoff.origin(1, 4), Origin::Prefill);
    EXPECT_EQ(handoff.origin(2, 4), Origin::Decode);
    EXPECT_EQ(handoff.origin(0, 8), Origin::Prefill);
    // Legacy handoffs without an origin snapshot still establish completion.
    handoff.prefill.reset();
    EXPECT_EQ(handoff.origin(0, 4), Origin::Prefill);
    EXPECT_EQ(old.project(0, 4), Origin::Decode); // read snapshot is immutable
}
}  // namespace rtp_llm
