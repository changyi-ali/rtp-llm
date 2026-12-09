#include "rtp_llm/cpp/cache/SWACacheManager.h"

#include <algorithm>
#include <limits>
#include <numeric>

#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

namespace {

int64_t saturatingAddNonNeg(int64_t a, int64_t b) {
    if (a <= 0) {
        return std::max<int64_t>(0, b);
    }
    if (b <= 0) {
        return a;
    }
    return a > std::numeric_limits<int64_t>::max() - b ? std::numeric_limits<int64_t>::max() : a + b;
}

int64_t ceilDivPositive(int64_t numerator, int64_t denominator) {
    if (numerator <= 0 || denominator <= 0) {
        return 0;
    }
    return 1 + (numerator - 1) / denominator;
}

int64_t totalSlotsForTokens(int64_t seq_len, int64_t reserve_step, int64_t block_size) {
    int64_t total_tokens = 0;
    if (reserve_step >= 0 && seq_len > std::numeric_limits<int64_t>::max() - reserve_step) {
        total_tokens = std::numeric_limits<int64_t>::max();
    } else if (reserve_step < 0 && seq_len < std::numeric_limits<int64_t>::min() - reserve_step) {
        return 0;
    } else {
        total_tokens = seq_len + reserve_step;
    }
    if (total_tokens <= 0) {
        return 0;
    }
    return ceilDivPositive(total_tokens, block_size);
}

int clampSlotsToInt(int64_t slots) {
    return static_cast<int>(std::clamp<int64_t>(slots, 0, std::numeric_limits<int>::max()));
}

bool isActiveTailBlock(int block_idx, int seq_slots, int active_tail_blocks) {
    if (seq_slots <= 0 || block_idx >= seq_slots) {
        return false;
    }
    return block_idx >= std::max(seq_slots - active_tail_blocks, 0);
}

bool shouldAllocateBlock(int block_idx, int seq_slots, int reserve_step, int active_tail_blocks) {
    const bool is_reserve = reserve_step > 0 && block_idx >= seq_slots;
    return is_reserve || isActiveTailBlock(block_idx, seq_slots, active_tail_blocks);
}

int estimatePeakFromSlotCosts(std::vector<int> block_costs,
                              int              first_decode_slots,
                              int              first_decode_tail_start,
                              int              first_decode_peak_slots,
                              int              final_slots,
                              int              max_decode_growth,
                              int              new_slot_cost,
                              int              retained_tail_blocks) {
    const int64_t init_size       = static_cast<int64_t>(block_costs.size());
    int64_t       physical_blocks = std::accumulate(block_costs.begin(), block_costs.end(), int64_t{0});
    int64_t       peak_blocks     = physical_blocks;
    for (int64_t slot = first_decode_tail_start; slot < std::min<int64_t>(first_decode_slots, init_size); ++slot) {
        if (block_costs[static_cast<size_t>(slot)] == 0) {
            block_costs[static_cast<size_t>(slot)] = new_slot_cost;
            physical_blocks += new_slot_cost;
        }
    }
    int64_t logical_size    = init_size;
    int64_t next_to_release = 0;
    auto    advance         = [&](int64_t slots) {
        if (slots > logical_size) {
            physical_blocks += (slots - logical_size) * new_slot_cost;
            logical_size = slots;
        }
        peak_blocks = std::max(peak_blocks, physical_blocks);
        const int64_t tail_start = logical_size - std::min<int64_t>(retained_tail_blocks, logical_size);
        while (next_to_release < std::min(tail_start, init_size)) {
            physical_blocks -= block_costs[static_cast<size_t>(next_to_release)];
            block_costs[static_cast<size_t>(next_to_release++)] = 0;
        }
        if (next_to_release < tail_start) {
            physical_blocks -= (tail_start - next_to_release) * new_slot_cost;
            next_to_release = tail_start;
        }
    };
    peak_blocks = std::max(
        peak_blocks,
        physical_blocks + std::max<int64_t>(first_decode_peak_slots - logical_size, 0) * new_slot_cost);
    advance(first_decode_slots);
    if (logical_size < final_slots && logical_size < retained_tail_blocks) {
        // While logical_size < retained_tail_blocks, tail_start remains 0 (no slots are released)
        // and physical_blocks increases monotonically by new_slot_cost per slot.
        advance(std::min<int64_t>(final_slots, retained_tail_blocks));
    }
    while (logical_size < final_slots) {
        // A speculative decode may append several slots before any old blocks are released.
        const int64_t growth = std::min<int64_t>(max_decode_growth, final_slots - logical_size);
        peak_blocks          = std::max(peak_blocks, physical_blocks + growth * new_slot_cost);
        // Once all pre-existing slots are behind the retained window and at least retained_tail_blocks
        // exist, every remaining slot has uniform cost new_slot_cost and physical_blocks is steady.
        if (next_to_release >= init_size && logical_size >= retained_tail_blocks) {
            break;
        }
        advance(logical_size + 1);
    }
    return static_cast<int>(std::min<int64_t>(peak_blocks, std::numeric_limits<int>::max()));
}

}  // namespace

bool SWACacheManager::shouldCheckSWATailBlockIds() const {
    return policy().validate_tail_blocks;
}

int SWACacheManager::activeTailBlockCount(const CacheGroupPolicy& policy) {
    const uint32_t clamped = std::min<uint32_t>(
        std::max(1u, policy.active_tail_blocks), static_cast<uint32_t>(std::numeric_limits<int>::max()));
    return static_cast<int>(clamped);
}

int SWACacheManager::activeTailBlockCount() const {
    return activeTailBlockCount(policy());
}

int SWACacheManager::retainedDecodeBlocks(int     active_tail_blocks,
                                          int64_t block_size,
                                          int64_t sliding_window_size,
                                          int64_t reserve_step,
                                          int64_t max_mtp_advance,
                                          int64_t decode_publication_unit,
                                          bool    validate_tail_blocks) {
    constexpr int64_t kIntMax                      = std::numeric_limits<int>::max();
    const int64_t     tail                         = std::max<int64_t>(1, active_tail_blocks);
    const bool        is_single_tail_scratch_state = (tail == 1 && !validate_tail_blocks);
    const int64_t     clamped_reserve              = std::max<int64_t>(0, reserve_step);
    const int64_t     advance_margin  = max_mtp_advance > 0 ? saturatingAddNonNeg(max_mtp_advance, max_mtp_advance) : 0;
    const int64_t     alloc_span      = saturatingAddNonNeg(clamped_reserve, advance_margin);
    if (block_size <= 0) {
        return static_cast<int>(std::min(saturatingAddNonNeg(tail, alloc_span), kIntMax));
    }

    int64_t retained = saturatingAddNonNeg(tail, ceilDivPositive(alloc_span, block_size));

    if (max_mtp_advance > 0) {
        const int64_t history_tokens  = sliding_window_size > 0 ? sliding_window_size : block_size;
        const int64_t required_tokens = saturatingAddNonNeg(saturatingAddNonNeg(history_tokens, alloc_span), 2);
        const int64_t async_retained  = saturatingAddNonNeg(1, ceilDivPositive(required_tokens, block_size));
        retained                      = std::max(retained, async_retained);
    } else if (!is_single_tail_scratch_state && sliding_window_size > 0) {
        // Bounded attention SWA groups (except single-block scratch state with validate_tail_blocks == false)
        // must keep the full sliding window covered in synchronous mode when reserve lookahead allocates future slots.
        const int64_t sync_required = saturatingAddNonNeg(sliding_window_size, clamped_reserve);
        const int64_t sync_retained = saturatingAddNonNeg(1, ceilDivPositive(sync_required, block_size));
        retained                    = std::max(retained, sync_retained);
    }

    if (decode_publication_unit > 0) {
        // Prefix-reusable groups can have a publication unit wider than this group's block size
        // (e.g., swa_kv=256 alongside csa_state=512). Retain enough slots to keep the latest
        // aligned checkpoint and its window covered until the next publication boundary.
        const int64_t state_blocks    = sliding_window_size > 0 ? ceilDivPositive(sliding_window_size, block_size) : 1;
        const int64_t checkpoint_span = saturatingAddNonNeg(decode_publication_unit - 1, alloc_span);
        const int64_t pub_retained    = saturatingAddNonNeg(state_blocks, ceilDivPositive(checkpoint_span, block_size));
        retained                      = std::max(retained, pub_retained);
    }
    return static_cast<int>(std::min(retained, kIntMax));
}

int64_t SWACacheManager::blockSizeTokens() const {
    return static_cast<int64_t>(config().seqSizePerBlock());
}

int SWACacheManager::prefillWindowTailBlocks(int seq_len, bool enable_reuse_cache) const {
    int           tail                         = prefillTailBlocks(tail_blocks_, enable_reuse_cache);
    const int     active_tail                  = activeTailBlockCount();
    const bool    is_single_tail_scratch_state = (active_tail == 1 && !policy().validate_tail_blocks);
    const int64_t block_size                   = blockSizeTokens();
    if (!is_single_tail_scratch_state && policy().sliding_window_size > 0 && block_size > 0 && seq_len > 0) {
        const int64_t seq_slots          = totalSlotsForTokens(seq_len, 0, block_size);
        const int64_t first_window_token = std::max<int64_t>(0, static_cast<int64_t>(seq_len) - policy().sliding_window_size);
        const int64_t first_window_slot  = first_window_token / block_size;
        tail                             = std::max(tail, clampSlotsToInt(seq_slots - first_window_slot));
    }
    return tail;
}

int SWACacheManager::retainedDecodeBlocks(int reserve_step, bool enable_reuse_cache) const {
    const int64_t pub_unit = (enable_reuse_cache && policy().enable_prefix_reuse) ? decode_publication_unit_ : 0;
    return retainedDecodeBlocks(activeTailBlockCount(),
                                blockSizeTokens(),
                                policy().sliding_window_size,
                                reserve_step,
                                max_mtp_advance_,
                                pub_unit,
                                policy().validate_tail_blocks);
}

void SWACacheManager::checkSWATailBlockIds(const BlockIds& block_ids, const char* caller, int tail_blocks) const {
    if (!shouldCheckSWATailBlockIds()) {
        return;
    }

    const auto& blocks = block_ids.blocks();
    if (blocks.empty()) {
        return;
    }

    const size_t block_num = blocks.size();
    RTP_LLM_CHECK_WITH_INFO(!isNullBlockIdx(blocks[block_num - 1]),
                            "%s invalid SWA block ids: tail block is NULL, block_num=%zu",
                            caller,
                            block_num);
    if (tail_blocks >= 2 && block_num >= 2) {
        RTP_LLM_CHECK_WITH_INFO(!isNullBlockIdx(blocks[block_num - 2]),
                                "%s invalid SWA block ids: tail-1 block is NULL, block_num=%zu",
                                caller,
                                block_num);
    }
}

void SWACacheManager::filterValidBlocks(const BlockIndicesType& in, BlockIndicesType& out) const {
    out.clear();
    out.reserve(in.size());
    for (auto b : in) {
        if (!isNullBlockIdx(b)) {
            out.push_back(b);
        }
    }
}

int SWACacheManager::needBlocksNum(int seq_len, int current_blocks, int reserve_step) const {
    const int64_t total_blocks = totalSlotsForTokens(seq_len, reserve_step, blockSizeTokens());
    const int64_t cur          = std::max<int64_t>(0, current_blocks);
    const int64_t needed       = std::max<int64_t>(0, total_blocks - cur);
    return clampSlotsToInt(needed);
}

int SWACacheManager::estimatePeakNeedBlocks(int                     seq_len,
                                            const BlockIndicesType& current_block_indices,
                                            int                     remaining_tokens,
                                            int                     reserve_step,
                                            bool                    enable_reuse_cache) const {
    const int64_t block_size          = blockSizeTokens();
    const int     active_tail_blocks  = activeTailBlockCount();
    const int     prefill_tail_blocks = prefillWindowTailBlocks(seq_len, enable_reuse_cache);
    const bool    has_remaining       = remaining_tokens > 0;
    int64_t       first_decode_slots  = 0;
    int64_t       first_decode_peak   = 0;
    int64_t       final_slots         = 0;
    int64_t       decode_tokens       = 1;
    if (has_remaining) {
        const int64_t async_horizon =
            max_mtp_advance_ > 0 ? saturatingAddNonNeg(max_mtp_advance_, max_mtp_advance_) : 0;
        const int64_t effective_remaining = saturatingAddNonNeg(remaining_tokens, async_horizon);
        decode_tokens =
            std::max<int64_t>({1, static_cast<int64_t>(reserve_step), static_cast<int64_t>(max_mtp_advance_)});
        first_decode_slots = totalSlotsForTokens(saturatingAddNonNeg(seq_len, 1), reserve_step, block_size);
        first_decode_peak  = totalSlotsForTokens(
            saturatingAddNonNeg(seq_len, std::min(effective_remaining, decode_tokens)), reserve_step, block_size);
        final_slots =
            totalSlotsForTokens(saturatingAddNonNeg(seq_len, effective_remaining), reserve_step, block_size);
        constexpr int64_t kIntMax = std::numeric_limits<int>::max();
        if (first_decode_slots > kIntMax || first_decode_peak > kIntMax || final_slots > kIntMax) {
            return std::numeric_limits<int>::max();
        }
    }

    std::vector<int> block_costs;
    int              allocated_blocks = 0;
    if (current_block_indices.empty()) {
        const int seq_slots   = needBlocksNum(seq_len, 0);
        const int total_slots = seq_slots;
        block_costs.reserve(total_slots);
        for (int slot = 0; slot < total_slots; ++slot) {
            block_costs.push_back(isActiveTailBlock(slot, seq_slots, prefill_tail_blocks) ? 1 : 0);
        }
    } else {
        block_costs.reserve(current_block_indices.size());
        for (const auto block_index : current_block_indices) {
            const int cost = !isNullBlockIdx(block_index);
            block_costs.push_back(cost);
            allocated_blocks += cost;
        }
    }
    if (!has_remaining) {
        const int64_t total = std::accumulate(block_costs.begin(), block_costs.end(), int64_t{0});
        return clampSlotsToInt(total - allocated_blocks);
    }
    const int peak_blocks = estimatePeakFromSlotCosts(
        std::move(block_costs),
        clampSlotsToInt(first_decode_slots),
        std::max(clampSlotsToInt(totalSlotsForTokens(saturatingAddNonNeg(seq_len, 1), 0, block_size)) - active_tail_blocks,
                 0),
        clampSlotsToInt(first_decode_peak),
        clampSlotsToInt(final_slots),
        clampSlotsToInt(ceilDivPositive(decode_tokens, block_size)),
        1,
        retainedDecodeBlocks(reserve_step, enable_reuse_cache));
    return std::max(peak_blocks - allocated_blocks, 0);
}

int SWACacheManager::estimateInitialBatchPeakNeedBlocks(int  seq_len,
                                                        int  common_seq_len,
                                                        int  remaining_tokens,
                                                        int  reserve_step,
                                                        bool enable_reuse_cache,
                                                        int  target_batch_size) const {
    const int64_t block_size          = blockSizeTokens();
    const int     clamped_common      = std::clamp(common_seq_len, 0, seq_len);
    const int     common_tail_blocks  = prefillWindowTailBlocks(clamped_common, enable_reuse_cache);
    const int     prefill_tail_blocks = prefillWindowTailBlocks(seq_len, enable_reuse_cache);
    const int     batch_size          = std::max(target_batch_size, 1);
    const int     active_tail_blocks  = activeTailBlockCount();
    const bool    has_remaining       = remaining_tokens > 0;
    int64_t       first_decode_slots  = 0;
    int64_t       first_decode_peak   = 0;
    int64_t       final_slots         = 0;
    int64_t       decode_tokens       = 1;
    if (has_remaining) {
        const int64_t async_horizon =
            max_mtp_advance_ > 0 ? saturatingAddNonNeg(max_mtp_advance_, max_mtp_advance_) : 0;
        const int64_t effective_remaining = saturatingAddNonNeg(remaining_tokens, async_horizon);
        decode_tokens =
            std::max<int64_t>({1, static_cast<int64_t>(reserve_step), static_cast<int64_t>(max_mtp_advance_)});
        first_decode_slots = totalSlotsForTokens(saturatingAddNonNeg(seq_len, 1), reserve_step, block_size);
        first_decode_peak  = totalSlotsForTokens(
            saturatingAddNonNeg(seq_len, std::min(effective_remaining, decode_tokens)), reserve_step, block_size);
        final_slots =
            totalSlotsForTokens(saturatingAddNonNeg(seq_len, effective_remaining), reserve_step, block_size);
        constexpr int64_t kIntMax = std::numeric_limits<int>::max();
        if (first_decode_slots > kIntMax || first_decode_peak > kIntMax || final_slots > kIntMax) {
            return std::numeric_limits<int>::max();
        }
    }

    const int        common_slots = needBlocksNum(std::clamp(common_seq_len, 0, seq_len), 0);
    const int        seq_slots    = needBlocksNum(seq_len, 0);
    const int        total_slots  = seq_slots;
    std::vector<int> block_costs;
    block_costs.reserve(total_slots);
    for (int slot = 0; slot < common_slots; ++slot) {
        block_costs.push_back(isActiveTailBlock(slot, common_slots, common_tail_blocks) ? 1 : 0);
    }
    for (int slot = common_slots; slot < total_slots; ++slot) {
        block_costs.push_back(isActiveTailBlock(slot, seq_slots, prefill_tail_blocks) ? batch_size : 0);
    }
    if (!has_remaining) {
        return clampSlotsToInt(std::accumulate(block_costs.begin(), block_costs.end(), int64_t{0}));
    }
    return estimatePeakFromSlotCosts(
        std::move(block_costs),
        clampSlotsToInt(first_decode_slots),
        std::max(clampSlotsToInt(totalSlotsForTokens(saturatingAddNonNeg(seq_len, 1), 0, block_size)) - active_tail_blocks,
                 0),
        clampSlotsToInt(first_decode_peak),
        clampSlotsToInt(final_slots),
        clampSlotsToInt(ceilDivPositive(decode_tokens, block_size)),
        batch_size,
        retainedDecodeBlocks(reserve_step, enable_reuse_cache));
}

NeedBlocksInfo SWACacheManager::getNeedBlocks(int                      common_seq_len,
                                              int                      seq_len,
                                              int                      reserve_step,
                                              int                      reuse_blocks_len,
                                              bool                     reuse_enabled,
                                              const RequiredPositions& required_positions) const {
    (void)reserve_step;
    const int      clamped_common     = std::clamp(common_seq_len, 0, seq_len);
    const int      common_tail_blocks = prefillWindowTailBlocks(clamped_common, reuse_enabled);
    const int      tail_blocks        = prefillWindowTailBlocks(seq_len, reuse_enabled);
    const int      reuse_slots        = reuse_enabled ? reuse_blocks_len : 0;
    const int      common_slots       = needBlocksNum(clamped_common, 0);
    const int      total_slots        = needBlocksNum(seq_len, 0);
    NeedBlocksInfo info;
    for (int pos = 0; pos < common_slots; ++pos) {
        if ((pos >= reuse_slots && isActiveTailBlock(pos, common_slots, common_tail_blocks))
            || required_positions.count(static_cast<size_t>(pos)) != 0) {
            ++info.common_blocks;
        }
    }
    for (int pos = common_slots; pos < total_slots; ++pos) {
        if ((pos >= reuse_slots && isActiveTailBlock(pos, total_slots, tail_blocks))
            || required_positions.count(static_cast<size_t>(pos)) != 0) {
            ++info.extra_blocks;
        }
    }
    return info;
}

bool SWACacheManager::malloc(BlockIds&                block_ids,
                             int                      seq_len,
                             bool                     enable_reuse_cache,
                             int                      reserve_step,
                             std::vector<size_t>*     backfilled_positions,
                             const RequiredPositions& required_positions) {
    (void)reserve_step;
    return mallocImpl(block_ids,
                      seq_len,
                      0,
                      prefillWindowTailBlocks(seq_len, enable_reuse_cache),
                      true,
                      backfilled_positions,
                      required_positions);
}

bool SWACacheManager::mallocForDecode(BlockIds&            block_ids,
                                      int                  seq_len,
                                      bool                 enable_reuse_cache,
                                      int                  reserve_step,
                                      std::vector<size_t>* backfilled_positions) {
    (void)enable_reuse_cache;
    return mallocImpl(block_ids, seq_len, reserve_step, activeTailBlockCount(), false, backfilled_positions, {});
}

bool SWACacheManager::mallocImpl(BlockIds&                block_ids,
                                 int                      seq_len,
                                 int                      reserve_step,
                                 int                      tail_blocks,
                                 bool                     is_prefill,
                                 std::vector<size_t>*     backfilled_positions,
                                 const RequiredPositions& required_positions) {
    if (backfilled_positions != nullptr) {
        backfilled_positions->clear();
    }
    if (block_ids.blocksNum() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        RTP_LLM_LOG_WARNING("SWA block row size exceeds int range: %zu", block_ids.blocksNum());
        return false;
    }
    const int64_t target_slots = totalSlotsForTokens(seq_len, reserve_step, blockSizeTokens());
    if (target_slots > std::numeric_limits<int>::max()) {
        RTP_LLM_LOG_WARNING(
            "SWA target slots exceed int range: seq_len=%d reserve_step=%d block_size=%ld",
            seq_len,
            reserve_step,
            blockSizeTokens());
        return false;
    }
    const int current_blocks_len = static_cast<int>(block_ids.blocksNum());
    const int seq_slots          = needBlocksNum(seq_len, 0, 0);
    const int end_slot           = static_cast<int>(target_slots);
    const int loop_end           = std::max(current_blocks_len, end_slot);
    const int new_blocks_len     = loop_end - current_blocks_len;

    if (is_prefill && required_positions.empty() && new_blocks_len == 0) {
        checkSWATailBlockIds(block_ids, "SWACacheManager::malloc", std::min(tail_blocks, activeTailBlockCount()));
        return true;
    }

    auto is_required = [&](int pos) {
        return required_positions.find(static_cast<size_t>(pos)) != required_positions.end();
    };
    auto should_allocate = [&](int pos) {
        return shouldAllocateBlock(pos, seq_slots, reserve_step, tail_blocks) || is_required(pos);
    };

    std::vector<size_t> positions_to_backfill;
    if (!is_prefill || !required_positions.empty()) {
        const auto& existing_blocks = block_ids.blocks();
        const int   existing_scan   = std::min(current_blocks_len, needBlocksNum(seq_len, 0, reserve_step));
        for (int i = 0; i < existing_scan; ++i) {
            if ((is_required(i) || (!is_prefill && should_allocate(i)))
                && isNullBlockIdx(existing_blocks[static_cast<size_t>(i)])) {
                positions_to_backfill.push_back(static_cast<size_t>(i));
            }
        }
    }

    int64_t need_alloc_blocks_64 = static_cast<int64_t>(positions_to_backfill.size());
    if (loop_end > current_blocks_len) {
        const int tail_start = seq_slots > tail_blocks ? seq_slots - tail_blocks : 0;
        const int tail_begin = std::max(current_blocks_len, tail_start);
        const int tail_end   = seq_slots > 0 ? std::min(loop_end, seq_slots) : tail_begin;
        if (tail_end > tail_begin) {
            need_alloc_blocks_64 += static_cast<int64_t>(tail_end - tail_begin);
        }
        if (reserve_step > 0) {
            const int reserve_begin = std::max(current_blocks_len, seq_slots);
            if (loop_end > reserve_begin) {
                need_alloc_blocks_64 += static_cast<int64_t>(loop_end - reserve_begin);
            }
        }
        for (const size_t pos : required_positions) {
            if (pos >= static_cast<size_t>(current_blocks_len) && pos < static_cast<size_t>(loop_end)
                && !shouldAllocateBlock(static_cast<int>(pos), seq_slots, reserve_step, tail_blocks)) {
                ++need_alloc_blocks_64;
            }
        }
    }
    const int need_alloc_blocks = static_cast<int>(need_alloc_blocks_64);

    if (need_alloc_blocks > 0) {
        const auto free_blocks_num = freeBlocksNum();
        if (free_blocks_num < static_cast<size_t>(need_alloc_blocks)) {
            if (!ensureFreeBlocks(need_alloc_blocks)) {
                RTP_LLM_LOG_WARNING("Insufficient free blocks for SWACacheManager: need %d, have %zu",
                                    need_alloc_blocks,
                                    free_blocks_num);
                return false;
            }
        }
    }

    BlockIndicesType allocated_blocks;
    if (need_alloc_blocks > 0) {
        auto allocated = block_pool_->malloc(static_cast<size_t>(need_alloc_blocks));
        if (!allocated.has_value()) {
            return false;
        }
        allocated_blocks = std::move(*allocated);
        block_pool_->incRef(allocated_blocks);
    }

    size_t allocated_idx = 0;
    for (size_t pos : positions_to_backfill) {
        block_ids.setAt(pos, allocated_blocks[allocated_idx++]);
    }
    if (backfilled_positions != nullptr) {
        *backfilled_positions = positions_to_backfill;
    }

    BlockIndicesType new_ids;
    new_ids.reserve(static_cast<size_t>(new_blocks_len));
    for (int i = current_blocks_len; i < loop_end; i++) {
        if (should_allocate(i)) {
            new_ids.push_back(allocated_blocks[allocated_idx++]);
        } else {
            new_ids.push_back(NULL_BLOCK_IDX);
        }
    }
    block_ids.add(new_ids);
    checkSWATailBlockIds(block_ids, "SWACacheManager::malloc", std::min(tail_blocks, activeTailBlockCount()));
    return true;
}

void SWACacheManager::removeSkippedBlocks(BlockIds& block_ids, bool enable_reuse_cache, int reserve_step) {
    const auto& block_indices = block_ids.blocks();
    if (block_indices.empty()) {
        checkSWATailBlockIds(block_ids, "SWACacheManager::removeSkippedBlocks", activeTailBlockCount());
        return;
    }
    const int retained_blocks = retainedDecodeBlocks(reserve_step, enable_reuse_cache);
    const int block_size      = static_cast<int>(block_indices.size());

    BlockIndicesType    blocks_to_free;
    std::vector<size_t> pos_to_remove;
    for (int i = block_size - std::min(retained_blocks, block_size) - 1; i >= 0; i--) {
        if (isNullBlockIdx(block_indices[i])) {
            continue;
        }
        blocks_to_free.push_back(block_indices[i]);
        pos_to_remove.push_back(static_cast<size_t>(i));
    }
    if (!blocks_to_free.empty()) {
        block_pool_->decRef(blocks_to_free);
        block_ids.remove(pos_to_remove);
    }
    checkSWATailBlockIds(block_ids, "SWACacheManager::removeSkippedBlocks", activeTailBlockCount());
}

}  // namespace rtp_llm
