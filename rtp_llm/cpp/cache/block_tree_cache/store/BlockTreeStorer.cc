#include "rtp_llm/cpp/cache/block_tree_cache/store/BlockTreeStorer.h"

#include <algorithm>
#include <utility>

#include "rtp_llm/cpp/cache/CacheBlockOrigin.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {

BlockTreeStorer::BlockTreeStorer(BlockTree*                      tree,
                                 BlockTreeEvictor&               evictor,
                                 BlockTreeCacheMetricsReporter&  metrics_reporter,
                                 std::shared_ptr<StorageBackend> storage_backend,
                                 SettledFn                       settled):
    tree_(tree),
    evictor_(evictor),
    metrics_reporter_(metrics_reporter),
    storage_backend_(std::move(storage_backend)),
    settled_(std::move(settled)) {}

StorageWriteTask BlockTreeStorer::storeLocked(const CacheKeysType&                              cache_keys,
                                              const std::vector<std::vector<GroupSetResource>>& resources,
                                              Tier                                              target_tier,
                                              bool                                              is_resident,
                                              size_t&                                           resident_prefix_length,
                                              std::optional<int64_t>                            request_id,
                                              size_t                                            remote_reuse_begin,
                                              size_t                                            remote_reuse_end,
                                              std::optional<size_t>                             remote_prefill_blocks,
                                              const std::unordered_set<CacheKeyType>*           adopted_remote_decode_keys) {
    resident_prefix_length = 0;
    RTP_LLM_CHECK_WITH_INFO(target_tier == Tier::DEVICE, "unsupported store target tier: %s", tierName(target_tier));
    publishDeviceLocked(cache_keys, resources, is_resident, resident_prefix_length);
    if (!storage_backend_) {
        return {};
    }
    return storage_backend_->prepareWrite(makeStorageRequest(
        cache_keys, resources, request_id, remote_reuse_begin, remote_reuse_end, remote_prefill_blocks,
        adopted_remote_decode_keys));
}

void BlockTreeStorer::publishDeviceLocked(const CacheKeysType&                              cache_keys,
                                          const std::vector<std::vector<GroupSetResource>>& resources,
                                          bool                                              is_resident,
                                          size_t&                                           resident_prefix_length) {
    const BlockTreeInsertResult insert_result = tree_->insertNode(cache_keys, resources, false, is_resident);
    if (insert_result.hard_stop) {
        metrics_reporter_.reportInsertHardStop();
    }
    const bool resources_inserted = !insert_result.inserted_nodes.empty() || !insert_result.adopted_nodes.empty();
    if (resources_inserted || !insert_result.newly_resident_nodes.empty()) {
        evictor_.onInserted(insert_result);
    }
    if (resources_inserted) {
        settled_(true);
    }
    resident_prefix_length = insert_result.resident_prefix_length;
}

StorageRequest BlockTreeStorer::makeStorageRequest(const CacheKeysType&                              cache_keys,
                                                   const std::vector<std::vector<GroupSetResource>>& resources,
                                                   const std::optional<int64_t>&                     request_id,
                                                   size_t                                            remote_reuse_begin,
                                                   size_t                                            remote_reuse_end,
                                                   std::optional<size_t>                             remote_prefill_blocks,
                                                   const std::unordered_set<CacheKeyType>*           adopted_remote_decode_keys) const {
    RTP_LLM_CHECK(remote_reuse_begin <= remote_reuse_end && remote_reuse_end <= cache_keys.size());
    RTP_LLM_CHECK(resources.size() == cache_keys.size());
    const size_t refresh_end = std::clamp(remote_prefill_blocks.value_or(0), remote_reuse_begin, remote_reuse_end);
    const size_t refresh_capacity =
        adopted_remote_decode_keys ? std::min(adopted_remote_decode_keys->size(), refresh_end - remote_reuse_begin) : 0;
    const size_t capacity = cache_keys.size() - (remote_reuse_end - remote_reuse_begin) + refresh_capacity;
    auto         keys     = std::make_shared<CacheKeysType>();
    keys->reserve(capacity);
    StorageRequest request;
    request.request_id = request_id;
    request.handles.reserve(capacity);
    if (remote_prefill_blocks) {
        request.block_origins.reserve(capacity);
    }
    const auto append_key = [&](size_t key_index) {
        keys->push_back(cache_keys[key_index]);
        if (remote_prefill_blocks) {
            request.block_origins.push_back(key_index < *remote_prefill_blocks ? CacheBlockOrigin::Prefill :
                                                                                 CacheBlockOrigin::Decode);
        }
        auto& key_handles = request.handles.emplace_back();
        for (size_t group_set = 0; group_set < tree_->groupSets().size(); ++group_set) {
            const auto& resource = resources[key_index][group_set];
            if (!resource.hasCompleteDeviceValue()) {
                continue;
            }
            const auto& group = *tree_->groupSets()[group_set];
            appendDeviceGroup(key_handles, group.groupTags().data(), resource.device_blocks.data(),
                              group.groupTags().size());
        }
    };
    for (size_t i = 0; i < remote_reuse_begin; ++i) {
        append_key(i);
    }
    // Refresh only adopted D hits whose complete blocks now belong to Prefill.
    if (refresh_capacity != 0) {
        for (size_t i = remote_reuse_begin; i < refresh_end; ++i) {
            if (adopted_remote_decode_keys->count(cache_keys[i])) {
                append_key(i);
            }
        }
    }
    for (size_t i = remote_reuse_end; i < cache_keys.size(); ++i) {
        append_key(i);
    }
    request.keys = std::move(keys);
    return request;
}

void BlockTreeStorer::appendDeviceGroup(std::vector<StorageBlockHandle>& handles,
                                        const std::string* tags, const BlockIdxType* blocks, size_t count) {
    for (size_t member = 0; member < count; ++member)
        handles.push_back({tags[member], blocks[member]});
}

}  // namespace rtp_llm
