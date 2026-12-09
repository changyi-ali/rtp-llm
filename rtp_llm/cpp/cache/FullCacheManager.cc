#include "rtp_llm/cpp/cache/FullCacheManager.h"
#include "rtp_llm/cpp/utils/Logger.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace rtp_llm {

namespace {

int64_t ceilDivPositive(int64_t numerator, int64_t denominator) {
    if (numerator <= 0 || denominator <= 0) {
        return 0;
    }
    return (numerator - 1) / denominator + 1;
}

int clampToInt(int64_t value) {
    return static_cast<int>(
        std::clamp<int64_t>(value, 0, static_cast<int64_t>(std::numeric_limits<int>::max())));
}

int64_t totalSlotsForTokens(int64_t total_tokens, int64_t block_size) {
    return ceilDivPositive(std::max<int64_t>(total_tokens, 0), std::max<int64_t>(block_size, 1));
}

}  // namespace

int FullCacheManager::needBlocksNum(int seq_len, int current_blocks, int reserve_step) const {
    const int64_t block_size   = static_cast<int64_t>(config().seqSizePerBlock());
    const int64_t total_tokens = std::max<int64_t>(seq_len, 0) + std::max<int64_t>(reserve_step, 0);
    const int64_t total_slots  = totalSlotsForTokens(total_tokens, block_size);
    return clampToInt(total_slots - static_cast<int64_t>(std::max(current_blocks, 0)));
}

int FullCacheManager::estimatePeakNeedBlocks(int                     seq_len,
                                             const BlockIndicesType& current_block_indices,
                                             int                     remaining_tokens,
                                             int                     reserve_step,
                                             bool                    enable_reuse_cache) const {
    (void)enable_reuse_cache;
    const int64_t block_size   = static_cast<int64_t>(config().seqSizePerBlock());
    const int64_t total_tokens = std::max<int64_t>(seq_len, 0) + std::max<int64_t>(remaining_tokens, 0)
                                 + std::max<int64_t>(reserve_step, 0);
    const int64_t total_slots    = totalSlotsForTokens(total_tokens, block_size);
    const int64_t current_blocks = static_cast<int64_t>(current_block_indices.size());
    return clampToInt(total_slots - current_blocks);
}

int FullCacheManager::estimateInitialBatchPeakNeedBlocks(int  seq_len,
                                                         int  common_seq_len,
                                                         int  remaining_tokens,
                                                         int  reserve_step,
                                                         bool enable_reuse_cache,
                                                         int  target_batch_size) const {
    (void)enable_reuse_cache;
    const int64_t block_size    = static_cast<int64_t>(config().seqSizePerBlock());
    const int64_t batch_size    = static_cast<int64_t>(std::max(target_batch_size, 1));
    const int64_t common_blocks = totalSlotsForTokens(std::max<int64_t>(common_seq_len, 0), block_size);
    const int64_t peak_tokens   = std::max<int64_t>(seq_len, 0) + std::max<int64_t>(remaining_tokens, 0)
                                + std::max<int64_t>(reserve_step, 0);
    const int64_t peak_blocks  = totalSlotsForTokens(peak_tokens, block_size);
    const int64_t delta_blocks = std::max<int64_t>(peak_blocks - common_blocks, 0);
    const int64_t int_max      = static_cast<int64_t>(std::numeric_limits<int>::max());
    if (delta_blocks > 0 && batch_size > (int_max - common_blocks) / delta_blocks) {
        return std::numeric_limits<int>::max();
    }
    return clampToInt(common_blocks + batch_size * delta_blocks);
}

NeedBlocksInfo FullCacheManager::getNeedBlocks(int                      common_seq_len,
                                               int                      seq_len,
                                               int                      reserve_step,
                                               int                      reuse_blocks_len,
                                               bool                     reuse_enabled,
                                               const RequiredPositions& required_positions) const {
    NeedBlocksInfo info;
    const int      common_slots        = needBlocksNum(common_seq_len, /*current_blocks=*/0);
    const int      total_slots         = needBlocksNum(seq_len, /*current_blocks=*/0, reserve_step);
    const int      reused_common_slots = reuse_enabled ? std::min(std::max(reuse_blocks_len, 0), common_slots) : 0;
    info.common_blocks                 = std::max(common_slots - reused_common_slots, 0);
    info.extra_blocks                  = std::max(total_slots - common_slots, 0);
    if (reuse_enabled) {
        for (const size_t position : required_positions) {
            if (position < static_cast<size_t>(reused_common_slots)) {
                ++info.common_blocks;
            }
        }
    }
    return info;
}

bool FullCacheManager::malloc(BlockIds&            block_ids,
                              int                  seq_len,
                              bool                 enable_reuse_cache,
                              int                  reserve_step,
                              std::vector<size_t>* backfilled_positions,
                              const RequiredPositions& /*required_positions*/) {
    if (backfilled_positions != nullptr) {
        backfilled_positions->clear();
    }
    (void)enable_reuse_cache;
    const int64_t block_size     = static_cast<int64_t>(config().seqSizePerBlock());
    const int64_t total_tokens   = std::max<int64_t>(seq_len, 0) + std::max<int64_t>(reserve_step, 0);
    const int64_t total_slots_64 = totalSlotsForTokens(total_tokens, block_size);
    const int64_t existing_num   = static_cast<int64_t>(block_ids.blocksNum());
    if (existing_num > static_cast<int64_t>(std::numeric_limits<int>::max())
        || total_slots_64 > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        RTP_LLM_LOG_WARNING("Requested full KV slots exceed INT_MAX: total_slots=%lld existing_blocks=%lld",
                            static_cast<long long>(total_slots_64),
                            static_cast<long long>(existing_num));
        return false;
    }
    const int total_slots = static_cast<int>(total_slots_64);

    std::vector<size_t> positions_to_backfill;
    const auto&         existing_blocks = block_ids.blocks();
    const size_t        existing_scan   = std::min(existing_blocks.size(), static_cast<size_t>(total_slots));
    for (size_t i = 0; i < existing_scan; ++i) {
        if (isNullBlockIdx(existing_blocks[i])) {
            positions_to_backfill.push_back(i);
        }
    }

    const int new_slots       = std::max(total_slots - static_cast<int>(existing_num), 0);
    const int need_blocks_num = static_cast<int>(positions_to_backfill.size()) + new_slots;
    if (need_blocks_num == 0) {
        return true;
    }
    auto free_blocks_num = freeBlocksNum();
    if (free_blocks_num < need_blocks_num) {
        if (!ensureFreeBlocks(need_blocks_num)) {
            RTP_LLM_LOG_WARNING(
                "Insufficient free blocks for common part: need %d, have %zu", need_blocks_num, free_blocks_num);
            return false;
        }
    }

    auto result = block_pool_->malloc(static_cast<size_t>(need_blocks_num));
    if (!result.has_value() || result->size() != static_cast<size_t>(need_blocks_num)) {
        return false;
    }
    block_pool_->incRef(*result);

    size_t allocated_index = 0;
    for (const size_t position : positions_to_backfill) {
        block_ids.setAt(position, (*result)[allocated_index++]);
    }
    if (backfilled_positions != nullptr) {
        *backfilled_positions = positions_to_backfill;
    }

    BlockIndicesType new_blocks;
    new_blocks.reserve(static_cast<size_t>(new_slots));
    for (int i = 0; i < new_slots; ++i) {
        new_blocks.push_back((*result)[allocated_index++]);
    }
    if (!new_blocks.empty()) {
        block_ids.add(new_blocks);
    }
    RTP_LLM_CHECK_WITH_INFO(allocated_index == result->size(),
                            "full kv allocation accounting mismatch, used=%zu allocated=%zu",
                            allocated_index,
                            result->size());
    return true;
}

void FullCacheManager::removeSkippedBlocks(BlockIds& /*block_ids*/, bool /*enable_reuse_cache*/, int /*reserve_step*/) {
}

}  // namespace rtp_llm
