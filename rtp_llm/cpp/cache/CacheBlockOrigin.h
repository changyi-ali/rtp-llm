#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rtp_llm {

enum class CacheBlockOrigin : uint8_t { Unknown = 0, Prefill = 1, Decode = 2 };

// A complete block up to the Prefill boundary was produced by Prefill. Decode
// owns the first crossing block and any complete blocks that follow it.
inline CacheBlockOrigin blockComputeOrigin(size_t block_index, size_t block_tokens, int64_t prefill_end) {
    if (prefill_end < 0 || block_tokens == 0) {
        return CacheBlockOrigin::Unknown;
    }
    return block_index < static_cast<uint64_t>(prefill_end) / block_tokens ?
               CacheBlockOrigin::Prefill : CacheBlockOrigin::Decode;
}

// Match metadata starts at the first remote key. Local hits have no remote stage.
inline std::vector<int64_t> remoteDecodeCacheKeys(const std::vector<int64_t>& keys,
                                                 size_t local_blocks,
                                                 size_t matched_blocks,
                                                 const std::vector<CacheBlockOrigin>& remote_origins) {
    std::vector<int64_t> result;
    const size_t end = std::min(keys.size(), matched_blocks);
    for (size_t index = local_blocks; index < end && index - local_blocks < remote_origins.size(); ++index) {
        if (remote_origins[index - local_blocks] == CacheBlockOrigin::Decode) {
            result.push_back(keys[index]);
        }
    }
    return result;
}
}  // namespace rtp_llm
