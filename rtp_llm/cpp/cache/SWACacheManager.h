#pragma once

#include <memory>
#include <limits>

#include "rtp_llm/cpp/cache/SingleTypeCacheManager.h"

namespace rtp_llm {

class SWACacheManager: public SingleTypeCacheManager {
public:
    SWACacheManager(GroupBase          cache_group,
                    DeviceBlockPoolPtr block_pool,
                    int                group_id,
                    int                tail_blocks            = std::numeric_limits<int>::max(),
                    int                max_mtp_advance        = 0,
                    int64_t            decode_publication_unit = 0):
        SingleTypeCacheManager(std::move(cache_group), std::move(block_pool), group_id),
        tail_blocks_(tail_blocks),
        max_mtp_advance_(max_mtp_advance),
        decode_publication_unit_(decode_publication_unit) {
        RTP_LLM_CHECK_WITH_INFO(tail_blocks > 0, "reuse cache tail blocks must be positive");
        RTP_LLM_CHECK_WITH_INFO(
            max_mtp_advance >= 0, "SWA max_mtp_advance must be non-negative: %d", max_mtp_advance);
        RTP_LLM_CHECK_WITH_INFO(decode_publication_unit >= 0,
                                "SWA decode_publication_unit must be non-negative: %ld",
                                decode_publication_unit);
    }

    // Transition-only overload.
    SWACacheManager(const LayerIdsType&          layer_ids,
                    std::shared_ptr<KVCacheSpec> kvcache_spec,
                    DeviceBlockPoolPtr           block_pool,
                    int                          group_id,
                    CacheGroupPolicy             policy                  = defaultCacheGroupPolicy(CacheGroupType::SWA),
                    int                          tail_blocks             = std::numeric_limits<int>::max(),
                    int                          max_mtp_advance         = 0,
                    int64_t                      decode_publication_unit = 0):
        SingleTypeCacheManager(layer_ids, kvcache_spec, block_pool, group_id, policy),
        tail_blocks_(tail_blocks),
        max_mtp_advance_(max_mtp_advance),
        decode_publication_unit_(decode_publication_unit) {
        RTP_LLM_CHECK_WITH_INFO(tail_blocks > 0, "reuse cache tail blocks must be positive");
        RTP_LLM_CHECK_WITH_INFO(
            max_mtp_advance >= 0, "SWA max_mtp_advance must be non-negative: %d", max_mtp_advance);
        RTP_LLM_CHECK_WITH_INFO(decode_publication_unit >= 0,
                                "SWA decode_publication_unit must be non-negative: %ld",
                                decode_publication_unit);
    }

    static int activeTailBlockCount(const CacheGroupPolicy& policy);
    // Minimum decode tail pages to retain so both active/reserved decode slots stay materialized
    // (including across partial acceptance after async MTP upper-bound growth), bounded SWA attention
    // windows (including synchronous reserve lookahead and async MTP consumers within
    // sliding_window + 2 * max_mtp_advance) remain covered, and prefix-reusable groups preserve
    // their latest decode publication checkpoint across mixed group block spans.
    static int retainedDecodeBlocks(int     active_tail_blocks,
                                    int64_t block_size,
                                    int64_t sliding_window_size,
                                    int64_t reserve_step,
                                    int64_t max_mtp_advance         = 0,
                                    int64_t decode_publication_unit = 0,
                                    bool    validate_tail_blocks    = true);
    int        retainedDecodeBlocks(int reserve_step, bool enable_reuse_cache = true) const;

    bool malloc(BlockIds&                block_ids,
                int                      seq_len,
                bool                     enable_reuse_cache   = false,
                int                      reserve_step         = 0,
                std::vector<size_t>*     backfilled_positions = nullptr,
                const RequiredPositions& required_positions   = {}) override;
    bool           mallocForDecode(BlockIds&            block_ids,
                                   int                  seq_len,
                                   bool                 enable_reuse_cache   = false,
                                   int                  reserve_step         = 0,
                                   std::vector<size_t>* backfilled_positions = nullptr) override;
    void removeSkippedBlocks(BlockIds& block_ids, bool enable_reuse_cache = false, int reserve_step = 0) override;
    int  needBlocksNum(int seq_len, int current_blocks, int reserve_step = 0) const override;
    int  estimatePeakNeedBlocks(int                     seq_len,
                                const BlockIndicesType& current_block_indices,
                                int                     remaining_tokens,
                                int                     reserve_step,
                                bool                    enable_reuse_cache) const override;
    int  estimateInitialBatchPeakNeedBlocks(int  seq_len,
                                            int  common_seq_len,
                                            int  remaining_tokens,
                                            int  reserve_step,
                                            bool enable_reuse_cache,
                                            int  target_batch_size) const override;
    NeedBlocksInfo getNeedBlocks(int                      common_seq_len,
                                 int                      seq_len,
                                 int                      reserve_step,
                                 int                      reuse_blocks_len,
                                 bool                     reuse_enabled      = false,
                                 const RequiredPositions& required_positions = {}) const override;

private:
    int64_t blockSizeTokens() const;
    int     prefillWindowTailBlocks(int seq_len, bool enable_reuse_cache) const;
    void    filterValidBlocks(const BlockIndicesType& in, BlockIndicesType& out) const;
    int  activeTailBlockCount() const;
    bool shouldCheckSWATailBlockIds() const;
    void checkSWATailBlockIds(const BlockIds& block_ids, const char* caller, int tail_blocks) const;
    bool mallocImpl(BlockIds&                block_ids,
                    int                      seq_len,
                    int                      reserve_step,
                    int                      tail_blocks,
                    bool                     is_prefill,
                    std::vector<size_t>*     backfilled_positions,
                    const RequiredPositions& required_positions);

    int     tail_blocks_;
    int     max_mtp_advance_{0};
    int64_t decode_publication_unit_{0};
};

using SWACacheManagerPtr = std::shared_ptr<SWACacheManager>;

}  // namespace rtp_llm
