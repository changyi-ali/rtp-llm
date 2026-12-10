#include "rtp_llm/cpp/cache/CacheBlockOrigin.h"
#include <gtest/gtest.h>

namespace rtp_llm {
TEST(CacheBlockOriginTest, AttributesCrossingBlockToDecode) {
    EXPECT_EQ(blockComputeOrigin(0, 4, 6), CacheBlockOrigin::Prefill);
    EXPECT_EQ(blockComputeOrigin(1, 4, 6), CacheBlockOrigin::Decode);
    EXPECT_EQ(blockComputeOrigin(1, 4, 8), CacheBlockOrigin::Prefill);
    EXPECT_EQ(blockComputeOrigin(1, 4, -1), CacheBlockOrigin::Unknown);
}

TEST(CacheBlockOriginTest, SelectsOnlyRemoteDecodeKeysWithinTheMatchedPrefix) {
    using O = CacheBlockOrigin;
    const std::vector<int64_t> keys{10, 20, 30, 40, 50, 60};
    const std::vector<O> suffix{O::Decode, O::Unknown, O::Prefill, O::Decode};
    EXPECT_EQ(remoteDecodeCacheKeys(keys, 1, 5, suffix), (std::vector<int64_t>{20, 50}));
    EXPECT_EQ(remoteDecodeCacheKeys(keys, 1, 4, suffix), (std::vector<int64_t>{20}));
    EXPECT_TRUE(remoteDecodeCacheKeys(keys, 1, 1, suffix).empty());
    EXPECT_TRUE(remoteDecodeCacheKeys(keys, 1, 5, {}).empty());
}
}  // namespace rtp_llm
