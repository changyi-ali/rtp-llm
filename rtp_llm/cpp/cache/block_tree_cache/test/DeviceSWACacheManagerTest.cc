#include <gtest/gtest.h>
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "rtp_llm/cpp/cache/OpaqueKVCacheSpec.h"
#include "rtp_llm/cpp/cache/SWACacheManager.h"
#include "rtp_llm/cpp/cache/test/BlockPoolTestHelper.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/config/StaticConfig.h"

namespace rtp_llm {
namespace test {

using DeviceSWACacheManager = SWACacheManager;

namespace {

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const char* value): name_(name) {
        const char* old_value = std::getenv(name_);
        if (old_value != nullptr) {
            old_value_ = old_value;
            had_value_ = true;
        }
        setenv(name_, value, 1);
    }

    ~ScopedEnvVar() {
        if (had_value_) {
            setenv(name_, old_value_.c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }

private:
    const char* name_;
    std::string old_value_;
    bool        had_value_ = false;
};

std::shared_ptr<FixedStateCacheSpec> makeDsv4StateSpec(int seq_size_per_block) {
    return makeTestFixedStateSpec(static_cast<uint32_t>(seq_size_per_block));
}

CacheGroupPolicy makePolicy(bool enable_prefix_reuse = true) {
    auto policy                = defaultCacheGroupPolicy(CacheGroupType::SWA);
    policy.enable_prefix_reuse = enable_prefix_reuse;
    if (!enable_prefix_reuse) {
        policy.active_tail_blocks   = 1;
        policy.validate_tail_blocks = false;
    }
    return policy;
}

size_t validBlockCount(const BlockIndicesType& blocks) {
    return static_cast<size_t>(
        std::count_if(blocks.begin(), blocks.end(), [](BlockIdxType block) { return !isNullBlockIdx(block); }));
}

}  // namespace

class DeviceSWACacheManagerTest: public ::testing::Test {
protected:
    void SetUp() override {
        old_core_dump_on_exception_                  = StaticConfig::user_ft_core_dump_on_exception;
        StaticConfig::user_ft_core_dump_on_exception = false;
        block_pool_                                  = createDeviceBlockPool();
        block_pool_->init();
        total_blocks_ = block_pool_->freeBlocksNum();
    }

    void TearDown() override {
        StaticConfig::user_ft_core_dump_on_exception = old_core_dump_on_exception_;
    }

    DeviceSWACacheManager makeGroup(int seq_size_per_block) {
        auto spec                = std::make_shared<MHAKVCacheSpec>();
        spec->seq_size_per_block = seq_size_per_block;
        return DeviceSWACacheManager({}, spec, block_pool_, 0);
    }

    DeviceSWACacheManager makeReusableGroup(int seq_size_per_block) {
        auto spec                = std::make_shared<MHAKVCacheSpec>();
        spec->seq_size_per_block = seq_size_per_block;
        return DeviceSWACacheManager({}, spec, block_pool_, 0, makePolicy(), 2);
    }

    DeviceBlockPoolPtr block_pool_;
    size_t             total_blocks_ = 0;
    bool               old_core_dump_on_exception_{false};
};

TEST_F(DeviceSWACacheManagerTest, DefaultPolicyDrivesBehaviorInterfaces) {
    auto spec                = std::make_shared<MHAKVCacheSpec>();
    spec->seq_size_per_block = 4;
    DeviceSWACacheManager group({}, spec, block_pool_, 0);

    EXPECT_FALSE(group.prefixReusable());
    EXPECT_TRUE(group.hasSparseSlots());
    EXPECT_FALSE(group.hasKernelBlockSubdiv());
    EXPECT_TRUE(group.transferTailBlocks());
    EXPECT_TRUE(group.isReservable());
    EXPECT_NE(group.memoryPlacement(), CacheMemoryPlacement::HOST_PINNED);
}

// ==================== needBlocksNum ====================

TEST_F(DeviceSWACacheManagerTest, NeedBlocksNum_Basic) {
    auto group = makeGroup(4);
    EXPECT_EQ(group.needBlocksNum(1, 0), 1);
    EXPECT_EQ(group.needBlocksNum(4, 0), 1);
    EXPECT_EQ(group.needBlocksNum(5, 0), 2);
    EXPECT_EQ(group.needBlocksNum(8, 0), 2);
    EXPECT_EQ(group.needBlocksNum(9, 0), 3);
}

TEST_F(DeviceSWACacheManagerTest, NeedBlocksNum_WithCurrentBlocks) {
    auto group = makeGroup(4);
    EXPECT_EQ(group.needBlocksNum(10, 1), 2);
    EXPECT_EQ(group.needBlocksNum(10, 3), 0);
    EXPECT_EQ(group.needBlocksNum(10, 5), 0);
}

TEST_F(DeviceSWACacheManagerTest, NeedBlocksNum_WithReserveStep) {
    auto group = makeGroup(4);
    // reserve_step formula: ceil((seq_len + reserve_step) / block_size) - current
    EXPECT_EQ(group.needBlocksNum(8, 0, 0), 2);  // ceil((8+0)/4) = 2
    EXPECT_EQ(group.needBlocksNum(8, 0, 1), 3);  // ceil((8+1)/4) = 3
    EXPECT_EQ(group.needBlocksNum(8, 0, 2), 3);  // ceil((8+2)/4) = 3
    EXPECT_EQ(group.needBlocksNum(8, 0, 5), 4);  // ceil((8+5)/4) = 4
}

TEST_F(DeviceSWACacheManagerTest, EstimatePeakCountsTailInsteadOfHistoricalHoles) {
    auto group = makeGroup(16);
    EXPECT_EQ(group.estimatePeakNeedBlocks(160, {}, 0, 0, false), 2);
    EXPECT_EQ(group.estimateInitialBatchPeakNeedBlocks(160, 160, 0, 0, false, 1), 2);
    EXPECT_EQ(group.estimateInitialBatchPeakNeedBlocks(160, 160, 1600, 0, false, 1), 3);

    BlockIds blocks;
    ASSERT_TRUE(group.malloc(blocks, 160));
    ASSERT_EQ(blocks.blocksNum(), 10u);
    EXPECT_EQ(group.estimatePeakNeedBlocks(160, blocks.blocks(), 0, 0, false), 0);
    EXPECT_EQ(group.estimatePeakNeedBlocks(160, blocks.blocks(), 16, 0, false), 1);
    EXPECT_EQ(group.estimatePeakNeedBlocks(160, blocks.blocks(), 1600, 0, false), 1);
    group.unreference(blocks.blocks());
}

TEST_F(DeviceSWACacheManagerTest, EstimatePeakMatchesActualAllocationBeforeCleanup) {
    struct Case {
        int block_size;
        int seq_len;
        int remaining_tokens;
        int reserve_step;
    };
    const std::vector<Case> cases = {{16, 160, 0, 0},
                                     {16, 160, 1, 0},
                                     {16, 160, 160, 0},
                                     {4, 39, 1, 0},
                                     {4, 39, 2, 0},
                                     {4, 1, 32, 0},
                                     {1, 10, 10, 3},
                                     {4, 40, 32, 3},
                                     {4, 39, 33, 1},
                                     {16, 160, 32, 1},
                                     {4, 0, 0, 0},
                                     {4, 0, 16, 3},
                                     {4, 160, 0, 3}};
    for (int tail_blocks : {1, 2, 3}) {
        for (bool reuse : {false, true}) {
            for (const auto& c : cases) {
                SCOPED_TRACE(::testing::Message()
                             << "tail=" << tail_blocks << " reuse=" << reuse << " block_size=" << c.block_size
                             << " seq=" << c.seq_len << " remaining=" << c.remaining_tokens
                             << " reserve=" << c.reserve_step);
                auto spec                 = std::make_shared<MHAKVCacheSpec>();
                spec->seq_size_per_block  = c.block_size;
                auto policy               = makePolicy();
                policy.active_tail_blocks = tail_blocks;
                DeviceSWACacheManager group({}, spec, block_pool_, 0, policy, tail_blocks);
                const int             fresh_peak =
                    group.estimatePeakNeedBlocks(c.seq_len, {}, c.remaining_tokens, c.reserve_step, reuse);
                BlockIds blocks;
                ASSERT_TRUE(group.malloc(blocks, c.seq_len, reuse, c.reserve_step));
                const int initial_blocks = static_cast<int>(total_blocks_ - block_pool_->freeBlocksNum());
                const int extra_peak =
                    group.estimatePeakNeedBlocks(c.seq_len, blocks.blocks(), c.remaining_tokens, c.reserve_step, reuse);
                int observed_peak = initial_blocks;
                for (int step = 1; step <= c.remaining_tokens; ++step) {
                    ASSERT_TRUE(group.mallocForDecode(blocks, c.seq_len + step, reuse, c.reserve_step));
                    observed_peak =
                        std::max(observed_peak, static_cast<int>(total_blocks_ - block_pool_->freeBlocksNum()));
                    group.removeSkippedBlocks(blocks, reuse, c.reserve_step);
                }
                if (c.reserve_step <= c.block_size) {
                    EXPECT_EQ(fresh_peak, observed_peak);
                    EXPECT_EQ(extra_peak, observed_peak - initial_blocks);
                } else {
                    EXPECT_GE(fresh_peak, observed_peak);
                    EXPECT_GE(extra_peak, observed_peak - initial_blocks);
                }
                group.unreference(blocks.blocks());
                ASSERT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
            }
        }
    }
}

TEST_F(DeviceSWACacheManagerTest, EstimatePeakIncludesFirstDecodeReserveBeforeReleasingOldBlocks) {
    auto     group = makeGroup(1);
    BlockIds blocks;
    ASSERT_TRUE(group.malloc(blocks, 10, false, 0, nullptr, {0}));
    ASSERT_EQ(total_blocks_ - block_pool_->freeBlocksNum(), 3u);
    EXPECT_EQ(group.estimatePeakNeedBlocks(10, blocks.blocks(), 1, 3, false), 4);
    ASSERT_TRUE(group.mallocForDecode(blocks, 11, false, 3));
    EXPECT_EQ(total_blocks_ - block_pool_->freeBlocksNum(), 7u);
    group.removeSkippedBlocks(blocks, false, 3);
    EXPECT_EQ(total_blocks_ - block_pool_->freeBlocksNum(), 5u);
    group.unreference(blocks.blocks());
}

TEST_F(DeviceSWACacheManagerTest, EstimatePeakCoversMultipleAcceptedTokensBeforeCleanup) {
    auto     group = makeGroup(1);
    BlockIds blocks;
    ASSERT_TRUE(group.mallocForDecode(blocks, 10, false, 3));
    ASSERT_EQ(total_blocks_ - block_pool_->freeBlocksNum(), 5u);
    EXPECT_EQ(group.estimatePeakNeedBlocks(10, blocks.blocks(), 6, 3, false), 3);
    EXPECT_EQ(group.estimateInitialBatchPeakNeedBlocks(10, 10, 6, 3, false, 1), 8);
    for (int seq_len : {13, 16}) {
        ASSERT_TRUE(group.mallocForDecode(blocks, seq_len, false, 3));
        EXPECT_EQ(total_blocks_ - block_pool_->freeBlocksNum(), 8u);
        group.removeSkippedBlocks(blocks, false, 3);
        EXPECT_EQ(total_blocks_ - block_pool_->freeBlocksNum(), 5u);
    }
    group.unreference(blocks.blocks());
}

TEST_F(DeviceSWACacheManagerTest, EstimateInitialBatchPeakMatchesSharedPrefixAndPrivateTails) {
    struct Case {
        int seq_len;
        int common_seq_len;
        int remaining_tokens;
        int reserve_step;
        int batch_size;
    };
    const std::vector<Case> cases = {{40, 40, 0, 0, 2},
                                     {40, 20, 0, 0, 2},
                                     {40, 20, 17, 0, 2},
                                     {40, 40, 17, 0, 2},
                                     {40, 0, 17, 0, 2},
                                     {39, 20, 17, 1, 2},
                                     {39, 36, 17, 1, 2},
                                     {40, 20, 17, 1, 2},
                                     {1, 1, 17, 0, 2},
                                     {1, 0, 17, 1, 2},
                                     {0, 0, 0, 0, 2},
                                     {40, 20, 17, 1, 1}};
    for (int tail_blocks : {1, 2}) {
        for (const auto& c : cases) {
            SCOPED_TRACE(::testing::Message() << "tail=" << tail_blocks << " seq=" << c.seq_len
                                              << " common=" << c.common_seq_len << " remaining=" << c.remaining_tokens
                                              << " reserve=" << c.reserve_step << " batch=" << c.batch_size);
            auto spec                 = std::make_shared<MHAKVCacheSpec>();
            spec->seq_size_per_block  = 4;
            auto policy               = makePolicy();
            policy.active_tail_blocks = tail_blocks;
            DeviceSWACacheManager group({}, spec, block_pool_, 0, policy, tail_blocks);
            const int             estimated_peak = group.estimateInitialBatchPeakNeedBlocks(
                c.seq_len, c.common_seq_len, c.remaining_tokens, c.reserve_step, true, c.batch_size);
            std::vector<BlockIds> batches(c.batch_size);
            ASSERT_TRUE(group.malloc(batches[0], c.common_seq_len, true));
            for (int batch = 1; batch < c.batch_size; ++batch) {
                group.reference(batches[batch], batches[0].blocks());
            }
            for (auto& blocks : batches) {
                ASSERT_TRUE(group.malloc(blocks, c.seq_len, true, c.reserve_step));
            }
            int observed_peak = static_cast<int>(total_blocks_ - block_pool_->freeBlocksNum());
            EXPECT_EQ(group.estimateInitialBatchPeakNeedBlocks(
                          c.seq_len, c.common_seq_len, 0, c.reserve_step, true, c.batch_size),
                      observed_peak);
            for (int step = 1; step <= c.remaining_tokens; ++step) {
                for (auto& blocks : batches) {
                    ASSERT_TRUE(group.mallocForDecode(blocks, c.seq_len + step, true, c.reserve_step));
                }
                observed_peak = std::max(observed_peak, static_cast<int>(total_blocks_ - block_pool_->freeBlocksNum()));
                for (auto& blocks : batches) {
                    group.removeSkippedBlocks(blocks, true, c.reserve_step);
                }
            }
            EXPECT_EQ(estimated_peak, observed_peak);
            for (auto& blocks : batches) {
                group.unreference(blocks.blocks());
            }
            ASSERT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
        }
    }
}

// ==================== getNeedBlocks ====================

TEST_F(DeviceSWACacheManagerTest, GetNeedBlocks_SeqLenZero) {
    auto group = makeGroup(4);
    auto need  = group.getNeedBlocks(0, 0, 0, 0, false);
    EXPECT_EQ(need.common_blocks, 0);
    EXPECT_EQ(need.extra_blocks, 0);
}

TEST_F(DeviceSWACacheManagerTest, GetNeedBlocks_ReuseDisabledCountsActiveTail) {
    auto group = makeReusableGroup(4);
    // seq_len=12 => seq_slots=3, reuse disabled => last two active tail blocks.
    auto need = group.getNeedBlocks(0, 12, 0, 0, false);
    EXPECT_EQ(need.common_blocks, 0);
    EXPECT_EQ(need.extra_blocks, 2);
}

TEST_F(DeviceSWACacheManagerTest, GetNeedBlocks_ReuseEnabledUsesSparse) {
    auto group = makeReusableGroup(4);
    // seq_len=12 => seq_slots=3
    auto need = group.getNeedBlocks(0, 12, 0, 0, true);
    EXPECT_EQ(need.common_blocks, 0);
    EXPECT_EQ(need.extra_blocks, 2);
}

TEST_F(DeviceSWACacheManagerTest, GetNeedBlocks_HCAStateReuseEnabledCountsTailOnly) {
    auto spec  = makeDsv4StateSpec(4);
    auto group = DeviceSWACacheManager({}, spec, block_pool_, 5, makePolicy(false));
    // would keep positions 2/5/8 plus tail position 9. HCA_STATE skips reuse and keeps only tail 9.
    auto need = group.getNeedBlocks(0, 40, 0, 0, true);
    EXPECT_EQ(need.common_blocks, 0);
    EXPECT_EQ(need.extra_blocks, 1);
}

TEST_F(DeviceSWACacheManagerTest, GetNeedBlocks_CSAStateReuseEnabledCountsTailOnly) {
    auto spec  = makeDsv4StateSpec(4);
    auto group = DeviceSWACacheManager({}, spec, block_pool_, 4, makePolicy(), 2);

    auto need = group.getNeedBlocks(0, 40, 0, 0, true);
    EXPECT_EQ(need.common_blocks, 0);
    EXPECT_EQ(need.extra_blocks, 2);
}

TEST_F(DeviceSWACacheManagerTest, GetNeedBlocks_WithReserveStep) {
    auto group = makeReusableGroup(4);
    // Prefill ignores decode reserve.
    auto need = group.getNeedBlocks(0, 8, 2, 0, false);
    EXPECT_EQ(need.extra_blocks, 2);
}

TEST_F(DeviceSWACacheManagerTest, GetNeedBlocks_ReusePartialOverlap) {
    auto group = makeReusableGroup(4);
    // seq_len=12 => seq_slots=3
    auto need = group.getNeedBlocks(0, 12, 0, 2, true);
    EXPECT_EQ(need.extra_blocks, 1);
}

TEST_F(DeviceSWACacheManagerTest, GetNeedBlocks_ReuseFullOverlap) {
    auto group = makeReusableGroup(4);
    // seq_len=12 => seq_slots=3
    auto need = group.getNeedBlocks(0, 12, 0, 3, true);
    EXPECT_EQ(need.extra_blocks, 0);
}

TEST_F(DeviceSWACacheManagerTest, GetNeedBlocks_PartitionsCommonPrefixAndClampsToSequence) {
    auto group = makeGroup(4);
    auto need1 = group.getNeedBlocks(0, 20, 0, 0, false);
    auto need2 = group.getNeedBlocks(20, 20, 0, 0, false);
    auto need3 = group.getNeedBlocks(100, 20, 0, 0, false);
    EXPECT_EQ(need1.common_blocks, 0);
    EXPECT_EQ(need1.extra_blocks, 2);
    EXPECT_EQ(need2.common_blocks, 2);
    EXPECT_EQ(need2.extra_blocks, 0);
    EXPECT_EQ(need3.common_blocks, need2.common_blocks);
    EXPECT_EQ(need3.extra_blocks, need2.extra_blocks);
}

TEST_F(DeviceSWACacheManagerTest, GetNeedBlocksCountsSharedPrefixOnce) {
    auto group = makeGroup(4);
    auto need  = group.getNeedBlocks(20, 40, 3, 0, false);
    EXPECT_EQ(need.common_blocks, 2);
    EXPECT_EQ(need.extra_blocks, 2);
    need = group.getNeedBlocks(100, 20, 0, 0, false);
    EXPECT_EQ(need.common_blocks, 2);
    EXPECT_EQ(need.extra_blocks, 0);
}

TEST_F(DeviceSWACacheManagerTest, Malloc_ShortSeq_OnlyOneBlock) {
    auto     group = makeGroup(4);
    BlockIds block_ids(1);
    ASSERT_TRUE(group.malloc(block_ids, 3));
    EXPECT_EQ(block_ids.blocksNum(), 1u);
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[0]));
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_ - 1);
}

TEST_F(DeviceSWACacheManagerTest, Malloc_ManyBlocks_LastTwoActiveBlocksReal) {
    auto     group = makeGroup(4);
    BlockIds block_ids(1);
    ASSERT_TRUE(group.malloc(block_ids, 20));
    // reuse_cache=false still keeps the last two active blocks.
    ASSERT_EQ(block_ids.blocksNum(), 5u);
    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[i])) << "position " << i << " should be NULL";
    }
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[3]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[4]));
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_ - 2);
}

TEST_F(DeviceSWACacheManagerTest, Malloc_DSV4PromptTailKeepsPenultimateBlock) {
    auto     group = makeGroup(256);
    BlockIds block_ids(1);

    ASSERT_TRUE(group.malloc(block_ids, 5121, /*enable_reuse_cache=*/false, /*reserve_step=*/0));

    ASSERT_EQ(block_ids.blocksNum(), 21u);
    for (int i = 0; i < 19; ++i) {
        EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[i])) << "position " << i << " should be NULL";
    }
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[19]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[20]));
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_ - 2);
}

TEST_F(DeviceSWACacheManagerTest, Malloc_NoOpWhenEnoughBlocks) {
    auto     group = makeGroup(4);
    BlockIds block_ids(1);
    ASSERT_TRUE(group.malloc(block_ids, 8));
    size_t free_after_first = block_pool_->freeBlocksNum();

    ASSERT_TRUE(group.malloc(block_ids, 8));
    EXPECT_EQ(block_ids.blocksNum(), 2u);
    EXPECT_EQ(block_pool_->freeBlocksNum(), free_after_first);
}

TEST_F(DeviceSWACacheManagerTest, Malloc_DSV4TrapSkipsHCAStateNullTail) {
    ScopedEnvVar env("DSV4_TRAP_INVALID_KV_ACCESS", "1");
    auto         spec  = makeDsv4StateSpec(4);
    auto         group = DeviceSWACacheManager({}, spec, block_pool_, 5, makePolicy(false));
    BlockIds     block_ids(1);
    block_ids.assign(BlockIndicesType{NULL_BLOCK_IDX, NULL_BLOCK_IDX, NULL_BLOCK_IDX});

    EXPECT_NO_THROW((void)group.malloc(block_ids, 12));
}

TEST_F(DeviceSWACacheManagerTest, Malloc_HCAStateReuseEnabledAllocatesTailOnly) {
    auto     spec  = makeDsv4StateSpec(4);
    auto     group = DeviceSWACacheManager({}, spec, block_pool_, 5, makePolicy(false));
    BlockIds block_ids(1);

    ASSERT_TRUE(group.malloc(block_ids, 40, /*enable_reuse_cache=*/true, /*reserve_step=*/0));

    ASSERT_EQ(block_ids.blocksNum(), 10u);
    EXPECT_EQ(validBlockCount(block_ids.blocks()), 1u);
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[8]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[9]));
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_ - 1);
}

TEST_F(DeviceSWACacheManagerTest, Malloc_CSAStateReuseEnabledKeepsTailOnly) {
    auto     spec  = makeDsv4StateSpec(4);
    auto     group = DeviceSWACacheManager({}, spec, block_pool_, 4, makePolicy(), 2);
    BlockIds block_ids(1);

    ASSERT_TRUE(group.malloc(block_ids, 40, /*enable_reuse_cache=*/true, /*reserve_step=*/0));

    ASSERT_EQ(block_ids.blocksNum(), 10u);
    EXPECT_EQ(validBlockCount(block_ids.blocks()), 2u);
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[2]));
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[5]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[8]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[9]));
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_ - 2);
}

TEST_F(DeviceSWACacheManagerTest, Malloc_DSV4TrapChecksSWAKVNullTail) {
    ScopedEnvVar env("DSV4_TRAP_INVALID_KV_ACCESS", "1");
    auto         spec  = makeDsv4StateSpec(4);
    auto         group = DeviceSWACacheManager({}, spec, block_pool_, 6, makePolicy());
    BlockIds     block_ids(1);
    block_ids.assign(BlockIndicesType{NULL_BLOCK_IDX, NULL_BLOCK_IDX, NULL_BLOCK_IDX});

    EXPECT_THROW((void)group.malloc(block_ids, 12), std::exception);
}

TEST_F(DeviceSWACacheManagerTest, Malloc_DSV4TrapChecksNonSkipStateNullTail) {
    ScopedEnvVar env("DSV4_TRAP_INVALID_KV_ACCESS", "1");
    auto         spec  = makeDsv4StateSpec(4);
    auto         group = DeviceSWACacheManager({}, spec, block_pool_, 4, makePolicy(), 2);
    BlockIds     block_ids(1);
    block_ids.assign(BlockIndicesType{NULL_BLOCK_IDX, NULL_BLOCK_IDX, NULL_BLOCK_IDX});

    EXPECT_THROW((void)group.malloc(block_ids, 12), std::exception);
}

TEST_F(DeviceSWACacheManagerTest, Decode_WithReserveStep) {
    auto     group = makeGroup(4);
    BlockIds block_ids(1);
    // index 0: seq_tail => REAL, index 1: reserve => REAL
    ASSERT_TRUE(group.mallocForDecode(block_ids, 4, false, 2));
    ASSERT_EQ(block_ids.blocksNum(), 2u);
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[0]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[1]));
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_ - 2);
}

TEST_F(DeviceSWACacheManagerTest, Malloc_FailsWhenPoolExhausted) {
    auto                  group = makeGroup(4);
    std::vector<BlockIds> holders;
    for (size_t i = 0; i < total_blocks_; ++i) {
        holders.emplace_back(1);
        if (!group.malloc(holders.back(), 4)) {
            break;
        }
    }
    EXPECT_EQ(block_pool_->freeBlocksNum(), 0u);

    BlockIds block_ids(1);
    EXPECT_FALSE(group.malloc(block_ids, 4));
}

TEST_F(DeviceSWACacheManagerTest, Malloc_WithTail_ReuseEnabled) {
    auto     group = makeReusableGroup(4);
    BlockIds block_ids(1);
    ASSERT_TRUE(group.malloc(block_ids, 16, /*enable_reuse_cache=*/true));
    ASSERT_EQ(block_ids.blocksNum(), 4u);
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[0]));
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[1]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[2]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[3]));
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_ - 2);
}

TEST_F(DeviceSWACacheManagerTest, Malloc_WithTail_ReuseDisabled) {
    auto     group = makeReusableGroup(4);
    BlockIds block_ids(1);
    // seq_len=16 => 4 slots, reuse_cache=false => active tail indices 2 and 3.
    ASSERT_TRUE(group.malloc(block_ids, 16, /*enable_reuse_cache=*/false));
    ASSERT_EQ(block_ids.blocksNum(), 4u);
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[0]));
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[1]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[2]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[3]));
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_ - 2);
}

TEST_F(DeviceSWACacheManagerTest, Decode_WithTail_ReserveAllocated) {
    auto     group = makeReusableGroup(4);
    BlockIds block_ids(1);
    // reuse disabled: active tail(2,3) and reserve(4) allocated
    ASSERT_TRUE(group.mallocForDecode(block_ids, 16, /*enable_reuse_cache=*/false, /*reserve_step=*/2));
    ASSERT_EQ(block_ids.blocksNum(), 5u);
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[0]));
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[1]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[2]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[3]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[4]));
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_ - 3);
}

TEST_F(DeviceSWACacheManagerTest, MallocRequiredPositionsBackfillsPolicySkippedSlot) {
    auto group = makeReusableGroup(4);

    BlockIds block_ids(1);
    block_ids.assign({NULL_BLOCK_IDX, NULL_BLOCK_IDX, NULL_BLOCK_IDX, NULL_BLOCK_IDX});
    std::vector<size_t> backfilled_positions;
    ASSERT_TRUE(group.malloc(block_ids,
                             /*seq_len=*/16,
                             /*enable_reuse_cache=*/false,
                             /*reserve_step=*/0,
                             &backfilled_positions,
                             /*required_positions=*/{1, 2, 3}));

    ASSERT_EQ(block_ids.blocksNum(), 4u);
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[0]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[1]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[2]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[3]));
    EXPECT_EQ(backfilled_positions, (std::vector<size_t>{1, 2, 3}));
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_ - 3);

    group.unreference(block_ids.blocks());
}

// ==================== removeSkippedBlocks ====================

TEST_F(DeviceSWACacheManagerTest, RemoveSkippedBlocks_TwoOrFewer_NoOp) {
    auto     group = makeGroup(4);
    BlockIds block_ids(1);
    ASSERT_TRUE(group.malloc(block_ids, 5));
    ASSERT_EQ(block_ids.blocksNum(), 2u);

    group.removeSkippedBlocks(block_ids);
    EXPECT_EQ(block_ids.blocksNum(), 2u);
}

TEST_F(DeviceSWACacheManagerTest, RemoveSkippedBlocks_FreesNonTailReal) {
    auto     group = makeReusableGroup(4);
    BlockIds block_ids(1);
    ASSERT_TRUE(group.malloc(block_ids, 5, true));
    ASSERT_TRUE(group.malloc(block_ids, 20, true));
    ASSERT_EQ(block_ids.blocksNum(), 5u);
    size_t free_before = block_pool_->freeBlocksNum();

    group.removeSkippedBlocks(block_ids, true);

    EXPECT_EQ(block_pool_->freeBlocksNum(), free_before + 2);
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[0]));
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[1]));
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[2]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[3]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[4]));
}

TEST_F(DeviceSWACacheManagerTest, RemoveSkippedBlocks_FreesAllOutsideTail) {
    auto block_pool = createDeviceBlockPool();
    ASSERT_TRUE(block_pool->init());
    ASSERT_EQ(block_pool->freeBlocksNum(), 9u);

    auto spec                = std::make_shared<MHAKVCacheSpec>();
    spec->seq_size_per_block = 4;
    DeviceSWACacheManager group({}, spec, block_pool, 0, makePolicy());

    auto allocated = block_pool->malloc(6).value();
    ASSERT_EQ(allocated.size(), 6u);
    block_pool->incRef(allocated);
    BlockIds blocks;
    blocks.assign(allocated);

    const size_t free_before = block_pool->freeBlocksNum();
    group.removeSkippedBlocks(blocks, true);

    ASSERT_EQ(blocks.blocksNum(), 6u);
    EXPECT_TRUE(isNullBlockIdx(blocks.blocks()[0]));
    EXPECT_TRUE(isNullBlockIdx(blocks.blocks()[1]));
    EXPECT_TRUE(isNullBlockIdx(blocks.blocks()[2]));
    EXPECT_TRUE(isNullBlockIdx(blocks.blocks()[3]));
    EXPECT_FALSE(isNullBlockIdx(blocks.blocks()[4]));
    EXPECT_FALSE(isNullBlockIdx(blocks.blocks()[5]));

    EXPECT_EQ(block_pool->freeBlocksNum(), free_before + 4);
}

TEST_F(DeviceSWACacheManagerTest, RemoveSkippedBlocks_HCAStateReuseEnabledKeepsTailOnly) {
    auto block_pool = createDeviceBlockPool();
    ASSERT_TRUE(block_pool->init());
    ASSERT_EQ(block_pool->freeBlocksNum(), 9u);

    auto spec  = makeDsv4StateSpec(4);
    auto group = DeviceSWACacheManager({}, spec, block_pool, 5, makePolicy(false));

    auto allocated = block_pool->malloc(6).value();
    ASSERT_EQ(allocated.size(), 6u);
    block_pool->incRef(allocated);
    BlockIds blocks;
    blocks.assign(allocated);

    const size_t free_before = block_pool->freeBlocksNum();
    group.removeSkippedBlocks(blocks, /*enable_reuse_cache=*/true);

    ASSERT_EQ(blocks.blocksNum(), 6u);
    for (int i = 0; i < 5; ++i) {
        EXPECT_TRUE(isNullBlockIdx(blocks.blocks()[i])) << "position " << i << " should be freed";
    }
    EXPECT_FALSE(isNullBlockIdx(blocks.blocks()[5]));
    EXPECT_EQ(block_pool->freeBlocksNum(), free_before + 5);
}

TEST_F(DeviceSWACacheManagerTest, RemoveSkippedBlocks_WithReserveStep) {
    auto block_pool = createDeviceBlockPool();
    ASSERT_TRUE(block_pool->init());
    ASSERT_EQ(block_pool->freeBlocksNum(), 9u);

    auto spec                = std::make_shared<MHAKVCacheSpec>();
    spec->seq_size_per_block = 4;
    DeviceSWACacheManager group({}, spec, block_pool, 0);

    auto allocated = block_pool->malloc(6).value();
    ASSERT_EQ(allocated.size(), 6u);
    block_pool->incRef(allocated);
    BlockIds blocks;
    blocks.assign(allocated);

    const size_t free_before = block_pool->freeBlocksNum();
    group.removeSkippedBlocks(blocks, false, 1);
    // loop from i=block_size-3-1=2 down:
    //   i=2: free, i=1: free, i=0: free
    ASSERT_EQ(blocks.blocksNum(), 6u);
    EXPECT_TRUE(isNullBlockIdx(blocks.blocks()[0]));
    EXPECT_TRUE(isNullBlockIdx(blocks.blocks()[1]));
    EXPECT_TRUE(isNullBlockIdx(blocks.blocks()[2]));
    EXPECT_FALSE(isNullBlockIdx(blocks.blocks()[3]));
    EXPECT_FALSE(isNullBlockIdx(blocks.blocks()[4]));
    EXPECT_FALSE(isNullBlockIdx(blocks.blocks()[5]));

    EXPECT_EQ(block_pool->freeBlocksNum(), free_before + 3);
}

// ==================== free ====================

TEST_F(DeviceSWACacheManagerTest, Free_ReleasesRealBlocks) {
    auto     group = makeGroup(4);
    BlockIds block_ids(1);
    ASSERT_TRUE(group.malloc(block_ids, 20));
    EXPECT_LT(block_pool_->freeBlocksNum(), total_blocks_);

    group.unreference(block_ids.blocks());
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
}

TEST_F(DeviceSWACacheManagerTest, Free_Empty) {
    auto group = makeGroup(4);
    group.unreference({});
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
}

TEST_F(DeviceSWACacheManagerTest, Free_SkipsNullBlocks) {
    auto     group = makeGroup(4);
    BlockIds block_ids(1);
    ASSERT_TRUE(group.malloc(block_ids, 20));
    EXPECT_LT(block_pool_->freeBlocksNum(), total_blocks_);

    group.unreference(block_ids.blocks());
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
}

// ==================== reference ====================

TEST_F(DeviceSWACacheManagerTest, Reference_AddsAndRefsBlocks) {
    auto     group = makeGroup(4);
    BlockIds block_ids(1);
    ASSERT_TRUE(group.malloc(block_ids, 5));
    auto original = block_ids.blocks();

    BlockIds block_ids2(1);
    group.reference(block_ids2, original);
    EXPECT_EQ(block_ids2.blocksNum(), original.size());
    EXPECT_EQ(block_ids2.blocks(), original);
}

TEST_F(DeviceSWACacheManagerTest, Reference_NullBlocksNotReffed) {
    auto     group = makeGroup(4);
    BlockIds block_ids(1);
    ASSERT_TRUE(group.malloc(block_ids, 20));
    auto original = block_ids.blocks();

    BlockIds block_ids2(1);
    group.reference(block_ids2, original);
    EXPECT_EQ(block_ids2.blocksNum(), original.size());
}

// ==================== batch allocation atomicity (regression: mid-loop leak) ====================

// Reproduces the historical bug where DeviceSWACacheManager::malloc called block_pool_->malloc(1)
// repeatedly inside a loop. If a later iteration failed (e.g. concurrent allocators raced for
// the last free blocks), the previously allocated blocks were leaked because they had only
// been recorded in a stack-local vector and were never written back to block_ids; the upper
// rollback in CoordinatorCacheManager::initMallocForCommonLen could not see them.
//
// After the fix, DeviceSWACacheManager::malloc performs a single atomic batch malloc on the pool,
// so a failed allocation must leave the pool's free counter unchanged.
TEST_F(DeviceSWACacheManagerTest, Malloc_FailsAtomicallyWithoutLeak) {
    auto group = makeReusableGroup(4);

    auto pre_alloc = block_pool_->malloc(8).value();
    ASSERT_EQ(pre_alloc.size(), 8u);
    block_pool_->incRef(pre_alloc);
    const size_t free_before = block_pool_->freeBlocksNum();
    ASSERT_EQ(free_before, total_blocks_ - 8);

    BlockIds block_ids(1);
    EXPECT_FALSE(group.malloc(block_ids, 16, /*enable_reuse_cache=*/true));

    EXPECT_EQ(block_pool_->freeBlocksNum(), free_before);
    EXPECT_EQ(block_ids.blocksNum(), 0u);

    block_pool_->decRef(pre_alloc);
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
}

// Allocate the tail in a single pool transaction.
TEST_F(DeviceSWACacheManagerTest, Malloc_AllocatesAtomicallyAsBatch) {
    auto         group       = makeReusableGroup(4);
    const size_t free_before = block_pool_->freeBlocksNum();
    BlockIds     block_ids(1);
    ASSERT_TRUE(group.malloc(block_ids, 16, /*enable_reuse_cache=*/true));
    ASSERT_EQ(block_ids.blocksNum(), 4u);
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[0]));
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[1]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[2]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[3]));

    // The pool's free count must drop by exactly the number of physical blocks (2).
    EXPECT_EQ(block_pool_->freeBlocksNum(), free_before - 2);

    group.unreference(block_ids.blocks());
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
}
// Only the final two logical slots receive physical blocks.
TEST_F(DeviceSWACacheManagerTest, Malloc_BatchPlacementMatchesShouldAllocate) {
    auto         group       = makeReusableGroup(4);
    const size_t free_before = block_pool_->freeBlocksNum();

    BlockIds block_ids(1);
    ASSERT_TRUE(group.malloc(block_ids, 24, /*enable_reuse_cache=*/true));
    ASSERT_EQ(block_ids.blocksNum(), 6u);
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[0]));
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[1]));
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[2]));
    EXPECT_TRUE(isNullBlockIdx(block_ids.blocks()[3]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[4]));
    EXPECT_FALSE(isNullBlockIdx(block_ids.blocks()[5]));

    std::vector<BlockIdxType> reals = {block_ids.blocks()[4], block_ids.blocks()[5]};
    std::sort(reals.begin(), reals.end());
    EXPECT_EQ(std::adjacent_find(reals.begin(), reals.end()), reals.end());

    EXPECT_EQ(block_pool_->freeBlocksNum(), free_before - 2);

    group.unreference(block_ids.blocks());
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
}

TEST_F(DeviceSWACacheManagerTest, PrefillTailDependsOnRequestAndGroupReuse) {
    for (const bool group_reuse : {false, true}) {
        for (const bool request_reuse : {false, true}) {
            for (const int tail : {1, 3, std::numeric_limits<int>::max()}) {
                SCOPED_TRACE(::testing::Message() << group_reuse << "/" << request_reuse << " tail=" << tail);
                auto policy               = makePolicy(group_reuse);
                policy.active_tail_blocks = 2;
                DeviceSWACacheManager group({}, makeDsv4StateSpec(4), block_pool_, 0, policy, tail);
                const int             expected = group_reuse && request_reuse ? std::min(tail, 6) : 2;
                BlockIds              blocks;
                const auto            need = group.getNeedBlocks(24, 24, 4, 0, request_reuse);
                EXPECT_EQ(need.common_blocks, expected);
                EXPECT_EQ(need.extra_blocks, 0);
                EXPECT_EQ(group.estimatePeakNeedBlocks(24, {}, 0, 4, request_reuse), expected);
                EXPECT_EQ(group.estimateInitialBatchPeakNeedBlocks(24, 24, 0, 4, request_reuse, 1), expected);
                ASSERT_TRUE(group.malloc(blocks, 24, request_reuse, 4));
                ASSERT_EQ(blocks.blocksNum(), 6u);
                EXPECT_EQ(validBlockCount(blocks.blocks()), expected);
                for (int slot = 0; slot < 6; ++slot) {
                    EXPECT_EQ(!isNullBlockIdx(blocks.blocks()[slot]), slot >= 6 - expected);
                }
                ASSERT_TRUE(group.mallocForDecode(blocks, 25, request_reuse));
                group.removeSkippedBlocks(blocks, request_reuse);
                EXPECT_EQ(validBlockCount(blocks.blocks()), 2u);
                group.unreference(blocks.blocks());
                ASSERT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
            }
        }
    }
}

TEST_F(DeviceSWACacheManagerTest, PrefillReusesHitAndAllocatesOnlyFollowingTail) {
    for (const int reuse_slots : {2, 4, 5, 6}) {
        for (const bool remote_load : {false, true}) {
            auto policy               = makePolicy();
            policy.active_tail_blocks = 1;
            DeviceSWACacheManager group({}, makeDsv4StateSpec(4), block_pool_, 0, policy, 3);
            BlockIds              blocks;
            blocks.resize(reuse_slots);
            RequiredPositions required;
            BlockIdxType      reused = NULL_BLOCK_IDX;
            if (remote_load) {
                required.insert(reuse_slots - 1);
            } else {
                const auto allocated = block_pool_->malloc(1).value();
                block_pool_->incRef(allocated);
                reused = allocated.front();
                blocks.setAt(reuse_slots - 1, reused);
            }
            const int  new_blocks = std::min(3, 6 - reuse_slots);
            const auto need       = group.getNeedBlocks(24, 24, 4, reuse_slots, true, required);
            EXPECT_EQ(need.common_blocks, new_blocks + static_cast<int>(remote_load));
            EXPECT_EQ(need.extra_blocks, 0);
            ASSERT_TRUE(group.malloc(blocks, 24, true, 4, nullptr, required));
            EXPECT_EQ(validBlockCount(blocks.blocks()), new_blocks + 1);
            for (int slot = 0; slot < 6; ++slot) {
                EXPECT_EQ(!isNullBlockIdx(blocks.blocks()[slot]), slot == reuse_slots - 1 || slot >= 6 - new_blocks);
            }
            if (!remote_load) {
                EXPECT_EQ(blocks.blocks()[reuse_slots - 1], reused);
            }
            group.unreference(blocks.blocks());
            ASSERT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
        }
    }
}

TEST_F(DeviceSWACacheManagerTest, DecodeRestoresActiveTailAfterOneBlockPrefill) {
    DeviceSWACacheManager group({}, makeDsv4StateSpec(4), block_pool_, 0, makePolicy(), 1);
    BlockIds              blocks;
    ASSERT_TRUE(group.malloc(blocks, 21, true));
    ASSERT_EQ(validBlockCount(blocks.blocks()), 1u);
    EXPECT_EQ(group.estimatePeakNeedBlocks(21, blocks.blocks(), 1, 0, true), 1);
    EXPECT_EQ(group.estimateInitialBatchPeakNeedBlocks(21, 21, 1, 0, true, 1), 2);
    std::vector<size_t> backfilled;
    ASSERT_TRUE(group.mallocForDecode(blocks, 22, true, 0, &backfilled));
    EXPECT_EQ(backfilled, (std::vector<size_t>{4}));
    group.removeSkippedBlocks(blocks, true);
    EXPECT_EQ(validBlockCount(blocks.blocks()), 2u);
    group.unreference(blocks.blocks());
}

TEST_F(DeviceSWACacheManagerTest, RetainedDecodeBlocksMatchesSafetyBounds) {
    // DSV4.1 (B=256, swa=128, active_tail_blocks=2, gamma=3 => max_mtp_advance=4, reserve=9):
    // alloc_span = 9 + 2*4 = 17 => R_alloc = 2 + ceil(17/256) = 3,
    // R_async = 1 + ceil((128 + 17 + 2)/256) = 2 => 3.
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(2, 256, 128, 9, 4), 3);
    // DSV4.1 (B=256, swa=128, tail=2, gamma=5 => max_mtp_advance=6, reserve=15):
    // alloc_span = 15 + 12 = 27 => R_alloc = 3, R_async = 2 => 3.
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(2, 256, 128, 15, 6), 3);
    // Partial-acceptance safety bound (B=256, swa=128, tail=2, gamma=65 => advance=66, reserve=195):
    // alloc_span = 195 + 2*66 = 327 => R_alloc = 2 + ceil(327/256) = 4 (prevents backfill churn),
    // R_async = 1 + ceil((128 + 327 + 2)/256) = 3 => 4.
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(2, 256, 128, 195, 66), 4);
    // Async bound dominates on valid prefill-covered topology (B=16, swa=16, tail=2, gamma=6 => advance=7, reserve=18):
    // alloc_span = 18 + 14 = 32 => R_alloc = 2 + 2 = 4, R_async = 1 + ceil((16 + 32 + 2)/16) = 5 => 5.
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(2, 16, 16, 18, 7), 5);
    // Unbounded/zero sliding_window_size falls back to history_tokens = block_size inside retainedDecodeBlocks.
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(2, 16, 0, 18, 7), 5);
    // Extreme overflow inputs saturate cleanly without signed UB.
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(
                  2, 1, 128, std::numeric_limits<int64_t>::max(), 4),
              std::numeric_limits<int>::max());
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(
                  2, 256, 128, 9, std::numeric_limits<int64_t>::max()),
              std::numeric_limits<int>::max());
    // Synchronous decode without MTP (max_mtp_advance=0): unvalidated single-block scratch state keeps
    // tail + ceil(reserve/B); bounded attention groups (validate_tail_blocks or tail>1, sliding_window_size>0)
    // also keep the full sliding window plus reserve lookahead.
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(1, 256, 0, 0, 0), 1);
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(1, 256, 128, 0, 0, 0, false), 1);
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(1, 256, 128, 0, 0, 0, true), 2);
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(2, 4, 8, 0, 0), 3);
    // Synchronous bounded attention: with B=64, swa=128, reserve=9 -> 1 + ceil(137/64) = 4;
    // with B=256, swa=128, reserve=9 -> ceil(137/256) = 1 -> retained = max(2 + 1, 2) = 3.
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(2, 64, 128, 9, 0), 4);
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(1, 64, 128, 9, 0, 0, true), 4);
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(1, 64, 128, 9, 0, 0, false), 2);
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(2, 256, 128, 9, 0), 3);
    // DSV4.1 hca_state under async MTP retains 2 blocks so the active block is protected during concurrent reads.
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(1, 256, 128, 9, 4), 2);
    // Larger active_tail_blocks is preserved.
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(4, 256, 128, 9, 4), 5);
    // Prefix-reusable groups with mixed decode publication span (unit=512 across swa_kv=256 and csa_state=512)
    // retain enough slots so the latest aligned checkpoint stays covered until the next publication boundary.
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(2, 256, 128, 9, 4, 512), 4);
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(1, 512, 128, 9, 4, 512), 3);
    EXPECT_EQ(DeviceSWACacheManager::retainedDecodeBlocks(1, 512, 128, 9, 4, 0), 2);
}

TEST_F(DeviceSWACacheManagerTest, RemoveSkippedBlocks_SynchronousWindowFloorAndMixedPublicationCheckpoint) {
    // Synchronous bounded attention with B=64, swa=128, reserve=9: prefill at seq_len=183 populates
    // slots [0,1,2] covering [55..182], then decode at seq_len=184 allocates slot 3 and keeps slot 0 live.
    for (const int active_tail : {2, 1}) {
        auto policy                = makePolicy(false);
        policy.active_tail_blocks  = active_tail;
        policy.validate_tail_blocks = true;
        policy.sliding_window_size = 128;
        DeviceSWACacheManager group({}, makeDsv4StateSpec(64), block_pool_, 0, policy, 2, /*max_mtp_advance=*/0);
        ASSERT_EQ(group.retainedDecodeBlocks(9), 4);

        BlockIds blocks;
        ASSERT_TRUE(group.malloc(blocks, 183, false, 0));
        ASSERT_EQ(blocks.blocksNum(), 3u);
        ASSERT_EQ(validBlockCount(blocks.blocks()), 3u);
        const BlockIdxType slot0_block = blocks.blocks()[0];
        ASSERT_FALSE(isNullBlockIdx(slot0_block));

        ASSERT_TRUE(group.mallocForDecode(blocks, 184, false, 9));
        group.removeSkippedBlocks(blocks, false, 9);
        ASSERT_EQ(blocks.blocksNum(), 4u);
        EXPECT_EQ(blocks.blocks()[0], slot0_block);
        EXPECT_EQ(validBlockCount(blocks.blocks()), 4u);
        group.unreference(blocks.blocks());
        EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
    }

    // Ineligible requests (enable_reuse_cache == false) do not retain extra blocks for decode publication.
    {
        auto policy                = makePolicy(true);
        policy.active_tail_blocks  = 2;
        policy.sliding_window_size = 128;
        DeviceSWACacheManager group({}, makeDsv4StateSpec(256), block_pool_, 0, policy, 2, 0, /*decode_publication_unit=*/512);
        EXPECT_EQ(group.retainedDecodeBlocks(0, /*enable_reuse_cache=*/true), 3);
        EXPECT_EQ(group.retainedDecodeBlocks(0, /*enable_reuse_cache=*/false), 2);
    }

    // DSV4.1 mixed SWA spans under decode publication (unit=512): swa_kv (B=256, tail=2) must keep slot 1
    // at seq_len=1017 so checkpoint 512 remains intact, while csa_state (B=512, tail=1) must keep slot 0.
    {
        auto swa_policy                = makePolicy(true);
        swa_policy.active_tail_blocks  = 2;
        swa_policy.sliding_window_size = 128;
        DeviceSWACacheManager swa_group({}, makeDsv4StateSpec(256), block_pool_, 0, swa_policy, 2, 4, 512);
        ASSERT_EQ(swa_group.retainedDecodeBlocks(9, true), 4);

        BlockIds swa_blocks;
        ASSERT_TRUE(swa_group.malloc(swa_blocks, 512, true, 0));
        ASSERT_EQ(swa_blocks.blocksNum(), 2u);
        const BlockIdxType swa_slot1 = swa_blocks.blocks()[1];
        ASSERT_FALSE(isNullBlockIdx(swa_slot1));
        for (int len : {768, 769, 1017}) {
            ASSERT_TRUE(swa_group.mallocForDecode(swa_blocks, len, true, 9));
            swa_group.removeSkippedBlocks(swa_blocks, true, 9);
        }
        ASSERT_EQ(swa_blocks.blocksNum(), 5u);
        EXPECT_EQ(swa_blocks.blocks()[1], swa_slot1);
        EXPECT_EQ(validBlockCount(swa_blocks.blocks()), 4u);
        swa_group.unreference(swa_blocks.blocks());

        auto state_policy                = makePolicy(false);
        state_policy.enable_prefix_reuse = true;
        state_policy.sliding_window_size = 128;
        DeviceSWACacheManager state_group({}, makeDsv4StateSpec(512), block_pool_, 1, state_policy, 1, 4, 512);
        ASSERT_EQ(state_group.retainedDecodeBlocks(9, true), 3);

        BlockIds state_blocks;
        ASSERT_TRUE(state_group.malloc(state_blocks, 512, true, 0));
        ASSERT_EQ(state_blocks.blocksNum(), 1u);
        const BlockIdxType state_slot0 = state_blocks.blocks()[0];
        ASSERT_FALSE(isNullBlockIdx(state_slot0));
        for (int len : {513, 1017}) {
            ASSERT_TRUE(state_group.mallocForDecode(state_blocks, len, true, 9));
            state_group.removeSkippedBlocks(state_blocks, true, 9);
        }
        ASSERT_EQ(state_blocks.blocksNum(), 3u);
        EXPECT_EQ(state_blocks.blocks()[0], state_slot0);
        EXPECT_EQ(validBlockCount(state_blocks.blocks()), 3u);
        state_group.unreference(state_blocks.blocks());
        EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
    }
}

TEST_F(DeviceSWACacheManagerTest, RemoveSkippedBlocks_SynchronousHcaStateRetainsSingleActiveBlock) {
    auto spec                   = makeDsv4StateSpec(256);
    auto policy                 = makePolicy(false);
    policy.active_tail_blocks   = 1;
    policy.validate_tail_blocks = false;
    policy.sliding_window_size  = 128;
    DeviceSWACacheManager group({}, spec, block_pool_, 0, policy, 2, /*max_mtp_advance=*/0);
    ASSERT_EQ(group.retainedDecodeBlocks(0), 1);

    BlockIds blocks;
    ASSERT_TRUE(group.malloc(blocks, 256, false, 0));
    ASSERT_EQ(validBlockCount(blocks.blocks()), 1u);

    ASSERT_TRUE(group.mallocForDecode(blocks, 257, false, 0));
    group.removeSkippedBlocks(blocks, false, 0);
    ASSERT_EQ(blocks.blocks().size(), 2u);
    EXPECT_TRUE(isNullBlockIdx(blocks.blocks()[0]));
    EXPECT_FALSE(isNullBlockIdx(blocks.blocks()[1]));
    EXPECT_EQ(validBlockCount(blocks.blocks()), 1u);

    ASSERT_TRUE(group.mallocForDecode(blocks, 513, false, 0));
    group.removeSkippedBlocks(blocks, false, 0);
    ASSERT_EQ(blocks.blocks().size(), 3u);
    EXPECT_TRUE(isNullBlockIdx(blocks.blocks()[0]));
    EXPECT_TRUE(isNullBlockIdx(blocks.blocks()[1]));
    EXPECT_FALSE(isNullBlockIdx(blocks.blocks()[2]));
    EXPECT_EQ(validBlockCount(blocks.blocks()), 1u);

    group.unreference(blocks.blocks());
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
}

TEST_F(DeviceSWACacheManagerTest, RemoveSkippedBlocks_DecodeRetainedWindowZeroThrashingAndSafeAsyncMargin) {
    struct Case {
        int block_size;
        int sliding_window;
        int reserve_step;
        int max_mtp_advance;
        int expected_retained;
    };
    const std::vector<Case> cases = {
        {256, 128, 9, 4, 3},  // Allocator bound (3) dominates async bound (2)
        {16, 16, 18, 7, 5},   // Async bound (5) dominates allocator bound (4), prefill tail=2 covers swa=16
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(::testing::Message()
                     << "block_size=" << c.block_size << " swa=" << c.sliding_window
                     << " reserve=" << c.reserve_step << " max_mtp_advance=" << c.max_mtp_advance);
        auto spec                  = makeDsv4StateSpec(c.block_size);
        auto policy                = makePolicy(false);
        policy.active_tail_blocks  = 2;
        policy.sliding_window_size = c.sliding_window;
        DeviceSWACacheManager group({}, spec, block_pool_, 0, policy, 2, c.max_mtp_advance);
        EXPECT_EQ(group.retainedDecodeBlocks(c.reserve_step), c.expected_retained);

        // Start on a misaligned prompt length so prefill-to-decode coverage is exercised too.
        const int start_len      = c.block_size * 2 + 1;
        const int total_grow     = c.block_size * 6 + c.block_size / 2;
        const int estimated_peak = group.estimatePeakNeedBlocks(start_len, {}, total_grow, c.reserve_step, false);
        const int batch_est_peak =
            group.estimateInitialBatchPeakNeedBlocks(start_len, start_len, total_grow, c.reserve_step, false, 1);
        EXPECT_EQ(estimated_peak, batch_est_peak);

        BlockIds blocks;
        ASSERT_TRUE(group.malloc(blocks, start_len, false, 0));
        int       observed_peak   = static_cast<int>(total_blocks_ - block_pool_->freeBlocksNum());
        bool      observed_pruned = false;
        const int history_tokens  = c.sliding_window > 0 ? c.sliding_window : c.block_size;

        // Exercise step-by-step growth across block/reserve boundaries and multi-token advances.
        std::vector<int> seq_lens;
        for (int b = 2; b < 9; ++b) {
            const int boundary = b * c.block_size;
            for (int delta = -c.reserve_step - 1; delta <= 2; ++delta) {
                const int candidate = boundary + delta;
                if (candidate >= start_len + 1 && candidate <= start_len + total_grow
                    && (seq_lens.empty() || candidate > seq_lens.back())) {
                    seq_lens.push_back(candidate);
                }
            }
        }
        seq_lens.push_back(start_len + total_grow);

        for (size_t idx = 0; idx < seq_lens.size(); ++idx) {
            const int           seq_len = seq_lens[idx];
            std::vector<size_t> backfilled;
            ASSERT_TRUE(group.mallocForDecode(blocks, seq_len, false, c.reserve_step, &backfilled));
            EXPECT_TRUE(backfilled.empty()) << "thrashing backfill at seq_len=" << seq_len;
            observed_peak = std::max(observed_peak, static_cast<int>(total_blocks_ - block_pool_->freeBlocksNum()));
            group.removeSkippedBlocks(blocks, false, c.reserve_step);

            const auto&  row      = blocks.blocks();
            const size_t live_cnt = validBlockCount(row);
            EXPECT_LE(live_cnt, static_cast<size_t>(c.expected_retained));

            size_t first_live_slot = row.size();
            for (size_t slot = 0; slot < row.size(); ++slot) {
                if (!isNullBlockIdx(row[slot])) {
                    first_live_slot = std::min(first_live_slot, slot);
                } else if (slot + static_cast<size_t>(c.expected_retained) < row.size()) {
                    observed_pruned = true;
                }
            }
            if (observed_pruned && first_live_slot < row.size()) {
                EXPECT_LE(static_cast<int64_t>(first_live_slot) * c.block_size,
                          static_cast<int64_t>(seq_len) - 2LL * c.max_mtp_advance - history_tokens - 2);
            }
        }
        EXPECT_TRUE(observed_pruned);
        EXPECT_GE(estimated_peak, observed_peak);

        group.unreference(blocks.blocks());
        EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
    }
}

TEST_F(DeviceSWACacheManagerTest, RemoveSkippedBlocks_PartialAcceptanceAfterAsyncUpperBoundHasZeroBackfillChurn) {
    auto spec                  = makeDsv4StateSpec(256);
    auto policy                = makePolicy(false);
    policy.active_tail_blocks  = 2;
    policy.sliding_window_size = 128;
    constexpr int kReserveStep = 195;  // gamma=65 in DSpARK
    constexpr int kMaxAdvance  = 66;
    DeviceSWACacheManager group({}, spec, block_pool_, 0, policy, 2, kMaxAdvance);
    ASSERT_EQ(group.retainedDecodeBlocks(kReserveStep), 4);

    BlockIds blocks;
    ASSERT_TRUE(group.mallocForDecode(blocks, 1020, false, kReserveStep));
    group.removeSkippedBlocks(blocks, false, kReserveStep);

    // Two async upper-bound reservations without intervening host commit: 1020 -> 1086 -> 1152.
    std::vector<size_t> backfilled;
    ASSERT_TRUE(group.mallocForDecode(blocks, 1020 + kMaxAdvance, false, kReserveStep, &backfilled));
    EXPECT_TRUE(backfilled.empty());
    group.removeSkippedBlocks(blocks, false, kReserveStep);

    ASSERT_TRUE(group.mallocForDecode(blocks, 1020 + 2 * kMaxAdvance, false, kReserveStep, &backfilled));
    EXPECT_TRUE(backfilled.empty());
    group.removeSkippedBlocks(blocks, false, kReserveStep);

    // Partial acceptance commits only +2 tokens (1022); active tail [2, 3] must remain materialized.
    ASSERT_TRUE(group.mallocForDecode(blocks, 1022, false, kReserveStep, &backfilled));
    EXPECT_TRUE(backfilled.empty());
    EXPECT_FALSE(isNullBlockIdx(blocks.blocks()[2]));
    EXPECT_FALSE(isNullBlockIdx(blocks.blocks()[3]));
    group.removeSkippedBlocks(blocks, false, kReserveStep);
    EXPECT_EQ(validBlockCount(blocks.blocks()), 4u);

    group.unreference(blocks.blocks());
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
}

TEST_F(DeviceSWACacheManagerTest, EstimatePeakIncludesShortHorizonAsyncUpperBound) {
    auto spec                  = makeDsv4StateSpec(256);
    auto policy                = makePolicy(false);
    policy.active_tail_blocks  = 2;
    policy.sliding_window_size = 128;

    // Synchronous speculative execution (max_mtp_advance=0): 501 + 2 + 9 = 512 fits in the existing 2 blocks.
    DeviceSWACacheManager sync_group({}, spec, block_pool_, 0, policy, 2, /*max_mtp_advance=*/0);
    BlockIds              sync_blocks;
    ASSERT_TRUE(sync_group.malloc(sync_blocks, 501, false, 0));
    ASSERT_EQ(validBlockCount(sync_blocks.blocks()), 2u);
    EXPECT_EQ(
        sync_group.estimatePeakNeedBlocks(501, sync_blocks.blocks(), /*remaining_tokens=*/2, /*reserve_step=*/9, false),
        0);
    EXPECT_EQ(
        sync_group.estimateInitialBatchPeakNeedBlocks(501, 501, /*remaining_tokens=*/2, /*reserve_step=*/9, false, 1),
        2);
    sync_group.unreference(sync_blocks.blocks());
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);

    // Async speculative reservation (max_mtp_advance=4): an un-joined upper bound can advance to
    // 505 and reserve up to 514 (3rd block).
    DeviceSWACacheManager async_group({}, spec, block_pool_, 0, policy, 2, /*max_mtp_advance=*/4);
    BlockIds              async_blocks;
    ASSERT_TRUE(async_group.malloc(async_blocks, 501, false, 0));
    ASSERT_EQ(validBlockCount(async_blocks.blocks()), 2u);
    EXPECT_EQ(
        async_group.estimatePeakNeedBlocks(501, async_blocks.blocks(), /*remaining_tokens=*/2, /*reserve_step=*/9, false),
        1);
    EXPECT_EQ(
        async_group.estimateInitialBatchPeakNeedBlocks(501, 501, /*remaining_tokens=*/2, /*reserve_step=*/9, false, 1),
        3);

    async_group.unreference(async_blocks.blocks());
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
}

TEST_F(DeviceSWACacheManagerTest, PrefillAndMallocHandleExtremeTailAndReserveWithoutOverflow) {
    auto spec                  = makeDsv4StateSpec(1);
    auto policy                = makePolicy(false);
    policy.active_tail_blocks  = std::numeric_limits<uint32_t>::max();
    policy.sliding_window_size = 1;
    DeviceSWACacheManager group({}, spec, block_pool_, 0, policy, 2, /*max_mtp_advance=*/0);

    // UINT32_MAX active_tail_blocks must normalize cleanly to INT_MAX instead of wrapping to -1.
    BlockIds prefill_blocks;
    ASSERT_TRUE(group.malloc(prefill_blocks, 3, false, 0));
    EXPECT_EQ(validBlockCount(prefill_blocks.blocks()), 3u);
    group.unreference(prefill_blocks.blocks());
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);

    // Extreme reserve_step causing total_slots > INT_MAX must return false cleanly in mallocForDecode
    // and return INT_MAX immediately in both peak estimators without OOM or signed overflow.
    BlockIds decode_blocks;
    ASSERT_TRUE(group.malloc(decode_blocks, 2, false, 0));
    EXPECT_FALSE(group.mallocForDecode(decode_blocks, 2, false, 2147483646));
    EXPECT_EQ(group.estimatePeakNeedBlocks(2, decode_blocks.blocks(), /*remaining_tokens=*/1, 2147483646, false),
              std::numeric_limits<int>::max());
    EXPECT_EQ(group.estimateInitialBatchPeakNeedBlocks(2, 2, /*remaining_tokens=*/1, 2147483646, false, 1),
              std::numeric_limits<int>::max());
    group.unreference(decode_blocks.blocks());
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);

    // Extreme reserve_step within INT_MAX slot range (B=2, seq_len=2, 1 existing block, reserve=2147483646 -> ~1.07e9
    // reserve slots) must fail fast against pool capacity arithmetically without hanging or mutating blocks.
    auto small_spec                  = makeDsv4StateSpec(2);
    auto small_policy                = makePolicy(false);
    small_policy.active_tail_blocks  = 2;
    small_policy.sliding_window_size = 2;
    DeviceSWACacheManager small_group({}, small_spec, block_pool_, 0, small_policy, 2, /*max_mtp_advance=*/0);
    BlockIds              extreme_blocks;
    ASSERT_TRUE(small_group.malloc(extreme_blocks, 2, false, 0));
    ASSERT_EQ(extreme_blocks.blocksNum(), 1u);
    EXPECT_FALSE(small_group.mallocForDecode(extreme_blocks, 2, false, 2147483646));
    EXPECT_EQ(extreme_blocks.blocksNum(), 1u);
    EXPECT_EQ(validBlockCount(extreme_blocks.blocks()), 1u);

    // Extreme async MTP advance (715827882) with reserve_step=2147483646 (~1.79e9 retained slots) must finish
    // in O(1) via direct pre-window jump instead of stepping 1 slot per iteration.
    DeviceSWACacheManager extreme_horizon_group({}, small_spec, block_pool_, 0, small_policy, 2, /*max_mtp_advance=*/715827882);
    EXPECT_EQ(extreme_horizon_group.estimateInitialBatchPeakNeedBlocks(2, 2, /*remaining_tokens=*/1, 2147483646, false, 1),
              1789569707);
    EXPECT_EQ(extreme_horizon_group.estimatePeakNeedBlocks(2, extreme_blocks.blocks(), /*remaining_tokens=*/1, 2147483646, false),
              1789569706);
    EXPECT_EQ(extreme_horizon_group.estimateInitialBatchPeakNeedBlocks(2, 2, /*remaining_tokens=*/5, 2147483646, false, 1),
              1789569709);
    EXPECT_EQ(extreme_horizon_group.estimatePeakNeedBlocks(2, extreme_blocks.blocks(), /*remaining_tokens=*/5, 2147483646, false),
              1789569708);

    small_group.unreference(extreme_blocks.blocks());
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);

    // uint32_t block spans > INT_MAX (e.g. 2^31) must remain positive in int64_t calculations.
    auto large_spec                = std::make_shared<MHAKVCacheSpec>();
    large_spec->seq_size_per_block = static_cast<uint32_t>(std::numeric_limits<int>::max()) + 1u;
    auto large_policy              = makePolicy(false);
    DeviceSWACacheManager large_group({}, large_spec, block_pool_, 0, large_policy, 2, /*max_mtp_advance=*/0);
    EXPECT_EQ(large_group.needBlocksNum(2, 0, 0), 1);
    BlockIds large_blocks;
    ASSERT_TRUE(large_group.malloc(large_blocks, 2, false, 0));
    EXPECT_EQ(validBlockCount(large_blocks.blocks()), 1u);
    large_group.unreference(large_blocks.blocks());
    EXPECT_EQ(block_pool_->freeBlocksNum(), total_blocks_);
}

}  // namespace test
}  // namespace rtp_llm

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
