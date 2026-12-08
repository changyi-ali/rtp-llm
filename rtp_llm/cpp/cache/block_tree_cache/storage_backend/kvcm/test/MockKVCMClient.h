#pragma once

#include <gmock/gmock.h>

#include <memory>

#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/kvcm/ClientFactory.h"
#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/kvcm/Subscriber.h"

namespace kv_cache_manager {

// New SDKs add a storage replica requirement to StartWrite. Keep existing
// six-argument expectations usable with both SDK signatures.
template<typename Derived, typename Signature>
class MetaClientStartWriteBase: public MetaClient {};

template<typename Derived, typename ReplicaRequirement>
class MetaClientStartWriteBase<
    Derived,
    std::pair<ClientErrorCode, WriteLocation> (MetaClient::*)(const std::string&,
                                                             const std::vector<int64_t>&,
                                                             const std::vector<int64_t>&,
                                                             const std::vector<std::string>&,
                                                             int64_t,
                                                             int32_t,
                                                             ReplicaRequirement)>: public MetaClient {
public:
    std::pair<ClientErrorCode, WriteLocation> StartWrite(const std::string& trace_id,
                                                        const std::vector<int64_t>& keys,
                                                        const std::vector<int64_t>& tokens,
                                                        const std::vector<std::string>& spec_groups,
                                                        int64_t timeout,
                                                        int32_t min_replica_count,
                                                        ReplicaRequirement requirement) override {
        // These tests exercise the legacy request path, which has no constraint.
        // Fail explicitly if a future caller starts using a nonempty requirement.
        EXPECT_FALSE(requirement.has_value());
        return static_cast<Derived*>(this)->StartWrite(
            trace_id, keys, tokens, spec_groups, timeout, min_replica_count);
    }
};

class MockMetaClient: public MetaClientStartWriteBase<MockMetaClient, decltype(&MetaClient::StartWrite)> {
public:
    MOCK_METHOD((std::pair<ClientErrorCode, Locations>),
                MatchLocation,
                (const std::string&,
                 QueryType,
                 const std::vector<int64_t>&,
                 const std::vector<int64_t>&,
                 const BlockMask&,
                 int32_t,
                 const std::vector<std::string>&),
                (override));
    MOCK_METHOD((std::pair<ClientErrorCode, WriteLocation>),
                StartWrite,
                (const std::string&,
                 const std::vector<int64_t>&,
                 const std::vector<int64_t>&,
                 const std::vector<std::string>&,
                 int64_t,
                 int32_t),
                ());
    MOCK_METHOD(ClientErrorCode,
                FinishWrite,
                (const std::string&, const std::string&, const BlockMask&, const Locations&),
                (override));
    MOCK_METHOD(
        (std::pair<ClientErrorCode, Metas>),
        MatchMeta,
        (const std::string&, const std::vector<int64_t>&, const std::vector<int64_t>&, const BlockMask&, int32_t),
        (override));
    MOCK_METHOD((std::pair<ClientErrorCode, int64_t>),
                MatchLocationLen,
                (const std::string&, QueryType, const std::vector<int64_t>&, const std::vector<int64_t>&, int32_t),
                (override));
    MOCK_METHOD((std::pair<ClientErrorCode, std::vector<std::vector<BackendLocation>>>),
                GetCacheLocationsByBackend,
                (const std::string&,
                 const std::vector<int64_t>&,
                 const std::vector<int64_t>&,
                 const BlockMask&,
                 const std::vector<std::string>&,
                 StorageType,
                 BackendSelectStrategy),
                (override));
    MOCK_METHOD((std::pair<ClientErrorCode, std::vector<HostCacheMatch>>),
                GetHostCacheState,
                (const std::string&, QueryType, const std::vector<int64_t>&, const std::vector<std::string>&, int32_t),
                ());
    // The selected SDK exposes either the legacy five-argument API or the new
    // backend-aware API. Its matching overload implements the pure virtual.
    MOCK_METHOD((std::pair<ClientErrorCode, std::vector<HostCacheMatch>>),
                GetHostCacheState,
                (const std::string&, QueryType, const std::vector<int64_t>&, const std::vector<std::string>&, int32_t,
                 const std::vector<StorageType>&),
                ());
    MOCK_METHOD(ClientErrorCode,
                RemoveCache,
                (const std::string&, const std::vector<int64_t>&, const std::vector<int64_t>&, const BlockMask&),
                (override));
    MOCK_METHOD(const std::string&, GetStorageConfig, (), (const, override));

private:
    MOCK_METHOD(ClientErrorCode, Init, (const std::string&, const InitParams&), (override));
    MOCK_METHOD(void, Shutdown, (), (override));
};

class MockTransferClient: public TransferClient {
public:
    explicit MockTransferClient(std::shared_ptr<int> destruction_count):
        destruction_count_(std::move(destruction_count)) {}
    ~MockTransferClient() override {
        ++*destruction_count_;
    }

    MOCK_METHOD(ClientErrorCode,
                LoadKvCaches,
                (const UriStrVec&, const BlockBuffers&, std::shared_ptr<TransferTraceInfo>),
                (override));
    MOCK_METHOD((std::pair<ClientErrorCode, UriStrVec>),
                SaveKvCaches,
                (const UriStrVec&, const BlockBuffers&, std::shared_ptr<TransferTraceInfo>),
                (override));

private:
    MOCK_METHOD(ClientErrorCode, Init, (const std::string&, const InitParams&), (override));
    std::shared_ptr<int> destruction_count_;
};

}  // namespace kv_cache_manager

namespace rtp_llm {
namespace kvcm {

class MockSubscriber: public Subscriber {
public:
    MOCK_METHOD(bool, init, (const std::vector<std::string>&), (override));
    MOCK_METHOD(bool, getAddresses, (std::vector<std::string>&), (const, override));
};

class MockClientFactory: public ClientFactory {
public:
    MOCK_METHOD(std::string, getLeaderAddress, (const std::string&, const std::string&, uint32_t), (const, override));
    MOCK_METHOD(std::unique_ptr<kv_cache_manager::MetaClient>,
                createMetaClient,
                (const std::string&, const kv_cache_manager::InitParams&),
                (const, override));
    MOCK_METHOD(std::unique_ptr<kv_cache_manager::TransferClient>,
                createTransferClient,
                (const std::string&, const kv_cache_manager::InitParams&),
                (const, override));
    MOCK_METHOD(std::unique_ptr<kv_cache_manager::TransferClient>,
                createTransferClientWithMemory,
                (const std::string&,
                 const kv_cache_manager::InitParams&,
                 const kv_cache_manager::ClientMemoryRegistrations&),
                (const, override));
    MOCK_METHOD(std::unique_ptr<Subscriber>, createSubscriber, (bool), (const, override));
};

}  // namespace kvcm
}  // namespace rtp_llm
