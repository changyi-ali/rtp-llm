#include "rtp_llm/cpp/utils/DecodePublicationTest.h"

#include "gtest/gtest.h"
#include "gmock/gmock.h"
#include <chrono>
#include <future>
#include <functional>
#include <mutex>
#include <numeric>
#include <thread>
#if USING_CUDA
#include <c10/cuda/CUDAStream.h>
#endif

#include "kmonitor/client/MetricsReporter.h"
#include "kmonitor/client/core/MetricsData.h"

#define private public
#define protected public
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/test/mock/MockCoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/test/MockAsyncContext.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/stream/StreamCacheResource.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/cpp/config/ConfigModules.h"

using namespace std;

namespace rtp_llm {

namespace {

thread_local const AsyncContext* tracked_abort_context = nullptr;
thread_local size_t              tracked_abort_count   = 0;

void expectQps(kmonitor::MutableMetric* metric, const kmonitor::MetricsTags& tags, double expected) {
    ASSERT_NE(metric, nullptr);
    auto* series = metric->DeclareMetric(&tags);
    ASSERT_NE(series, nullptr);
    kmonitor::MetricsRecord record(nullptr, nullptr, 0);
    series->Snapshot(&record, 1000);
    EXPECT_TRUE(metric->UndeclareMetric(series));
    ASSERT_EQ(record.Values().size(), 1u);
    EXPECT_DOUBLE_EQ(std::stod(record.Values().front()->Value()), expected);
}

}  // namespace

// KVCacheManager::abortPendingLoad is intentionally non-virtual. This target-local
// GNU ld --wrap seam counts only the AsyncContext selected by the current test
// and forwards every call to the real implementation. The Itanium ABI symbol is
// _ZN7rtp_llm14KVCacheManager16abortPendingLoadERKSt10shared_ptrINS_12AsyncContextEE.
extern "C" bool
realKVCacheManagerAbortPendingLoad(KVCacheManager* manager, const std::shared_ptr<AsyncContext>& context) asm(
    "__real__ZN7rtp_llm14KVCacheManager16abortPendingLoadERKSt10shared_ptrINS_12AsyncContextEE");

extern "C" bool
wrappedKVCacheManagerAbortPendingLoad(KVCacheManager* manager, const std::shared_ptr<AsyncContext>& context) asm(
    "__wrap__ZN7rtp_llm14KVCacheManager16abortPendingLoadERKSt10shared_ptrINS_12AsyncContextEE");

extern "C" bool wrappedKVCacheManagerAbortPendingLoad(KVCacheManager*                      manager,
                                                      const std::shared_ptr<AsyncContext>& context) {
    if (context.get() == tracked_abort_context) {
        ++tracked_abort_count;
    }
    return realKVCacheManagerAbortPendingLoad(manager, context);
}

class GenerateStreamStateTest: public DeviceTestBase {
protected:
    GenerateStreamStateTest(): perf_scope("PERF_TEST", "1") {
        // 降低显存配置以避免 OOM
        max_seq_len_ = 2048;
    }

    CacheConfig init_config() {
        return test::makeSimpleMhaCacheConfig(
            /*layer_num=*/3, /*block_num=*/9, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_INT8);
    }

    GenerateStreamPtr createStream(const std::vector<int>&           input_tokens = {1, 2, 3, 4, 5, 6},
                                   bool                              reuse_cache  = false,
                                   RoleType                          role_type    = RoleType::PDFUSION,
                                   const CacheConfig*                cache_config = nullptr,
                                   const SpeculativeExecutionConfig& sp_config    = SpeculativeExecutionConfig{},
                                   bool enable_swa_async_mtp_reservation          = false) {
        PDSepConfig pd_sep_config;
        pd_sep_config.role_type = role_type;
        cache_manager_ = std::make_shared<KVCacheManager>(cache_config ? *cache_config : init_config(),
                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          KVCacheConfig{},
                                                          ParallelismConfig{},
                                                          RuntimeConfig{},
                                                          sp_config,
                                                          pd_sep_config,
                                                          CacheStoreConfig{},
                                                          /*use_device_malloc_block_pool=*/false,
                                                          enable_swa_async_mtp_reservation);
        EXPECT_TRUE(cache_manager_->init());
        ResourceContext resource_context;
        resource_context.cache_manager = cache_manager_;
        resource_context.reuse_cache   = reuse_cache;
        resource_context.role_type     = role_type;

        std::shared_ptr<GenerateInput>  generate_input(new GenerateInput());
        std::shared_ptr<GenerateConfig> generate_config(new GenerateConfig());
        generate_config->num_return_sequences = 1;
        generate_input->input_ids =
            torch::tensor(std::vector<int32_t>(input_tokens.begin(), input_tokens.end()), torch::kInt32);
        generate_input->generate_config = generate_config;
        ModelConfig   model_config;
        RuntimeConfig runtime_config;
        model_config.max_seq_len = 2048;
        return std::make_shared<NormalGenerateStream>(
            generate_input, model_config, runtime_config, resource_context, nullptr);
    }

    std::shared_ptr<testing::NiceMock<MockCoordinatorCacheManager>> installRetryableInitMalloc() {
        auto allocator = std::make_shared<testing::NiceMock<MockCoordinatorCacheManager>>(cache_manager_->config_);
        ON_CALL(*allocator, totalBlocksNum()).WillByDefault(testing::Return(64));
        ON_CALL(*allocator, getNeedBlocks(testing::_)).WillByDefault(testing::Return(1));
        ON_CALL(*allocator, initMallocForCommonLen(testing::_))
            .WillByDefault(testing::Return(MallocResult{false, 0, 0, MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED}));
        cache_manager_->coordinator_manager_ = allocator;
        return allocator;
    }

protected:
    autil::EnvGuard                 perf_scope;
    std::shared_ptr<KVCacheManager> cache_manager_;
};

// ============================================================================
// 1. Initial state and basic state checks
// ============================================================================

TEST_F(GenerateStreamStateTest, SubmissionAloneDefersSchedulerReleaseUntilItsHandoffEnds) {
    autil::EnvGuard enabled("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", "1");
    test::withDecodePublicationStartup([&] {
        for (bool cancelled : {false, true}) {
            SCOPED_TRACE(cancelled);
            auto stream = createStream({1, 2, 3, 4}, false, RoleType::DECODE);
            stream->generate_status_->status = StreamState::RUNNING;
            auto& resource = stream->streamCacheResource();
            ASSERT_TRUE(resource.initKVBlock().ok());
            ASSERT_EQ(cache_manager_->coordinator_manager_->groupBlockPools().size(), 1u);
            auto pool = cache_manager_->coordinator_manager_->groupBlockPools().front();
            const auto blocks = resource.kvCache().blocks(0, "default");
            ASSERT_FALSE(blocks.empty());
            ASSERT_FALSE(stream->hasPendingAsyncBookkeeping());
            ASSERT_TRUE(stream->beginExecutionStep());
            auto submission = std::shared_ptr<void>(nullptr, [stream](void*) {
                stream->endExecutionStep();
            }); // Also drains the test-only claim after a fatal assertion.
            if (cancelled) stream->reportError(ErrorCode::CANCELLED, "cancel during handoff");
            else stream->reportEvent(StreamEvents::GenerateDone);
            EXPECT_EQ(stream->moveToNext(), StreamState::FINISHED);
            EXPECT_FALSE(resource.isResourceReleased());
            EXPECT_TRUE(stream->isDeferredReleasePending());
            stream->releaseResource(); // No bookkeeping wait; the submission still protects the pages.
            EXPECT_FALSE(resource.isResourceReleased());
            EXPECT_EQ(resource.kvCache().blocks(0, "default"), blocks);
            for (auto block : blocks) {
                EXPECT_TRUE(pool->isAllocated(block));
                EXPECT_GT(pool->refCount(block), 0u);
            }
            submission.reset(); // The actual end-submission path now performs the deferred release.
            EXPECT_TRUE(resource.isResourceReleased());
            for (auto block : blocks) EXPECT_FALSE(pool->isAllocated(block));
            stream->releaseResource();
        }
    }, [&] { TearDown(); cache_manager_.reset(); });
}

TEST_F(GenerateStreamStateTest, UnknownWriterReleasesOrdinaryResourcesButKeepsNativeFrozenPagesAndTensorOwner) {
    autil::EnvGuard enabled("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", "1");
    test::withDecodePublicationStartup([&] {
        auto config = init_config();
        config.finalizeBlockNums(32, RuntimeConfig{}); // Preserve the native frozen-ratio guard.
        for (bool cancelled : {false, true}) for (bool pending_worker : {false, true})
        for (bool externally_frozen : {false, true}) for (bool pending_submission : {false, true}) {
            SCOPED_TRACE(cancelled);
            SCOPED_TRACE(pending_worker);
            SCOPED_TRACE(externally_frozen);
            SCOPED_TRACE(pending_submission);
            auto stream = createStream({1, 2, 3, 4}, false, RoleType::DECODE, &config);
            stream->generate_status_->status = StreamState::RUNNING;
            auto& resource = stream->streamCacheResource();
            ASSERT_TRUE(resource.initKVBlock().ok());
            ASSERT_EQ(cache_manager_->coordinator_manager_->groupBlockPools().size(), 1u);
            auto pool = cache_manager_->coordinator_manager_->groupBlockPools().front();
            const auto blocks = resource.kvCache().blocks(0, "default");
            ASSERT_FALSE(blocks.empty());
            if (externally_frozen) for (auto block : blocks) pool->freezeBlock(block, "independent operation");
            // No executor or GPU writer is submitted in this test. Only this
            // test-owned proof permits clearing its simulated UNKNOWN at scope
            // exit; no production reset/quiescence API is added.
            auto release_frozen = pool->prepareFrozenReferenceRelease(blocks);
            auto mock_quiescence = std::shared_ptr<void>(nullptr, [stream, pool, blocks, release_frozen](void*) {
                bool all_frozen = true;
                for (auto block : blocks) all_frozen = all_frozen && pool->isFrozen(block);
                if (all_frozen) release_frozen(); // Preserve assertion diagnostics if freezing regresses.
                {
                    std::lock_guard<std::mutex> lock(*stream->mutex_);
                    stream->async_bookkeeping_->unknown_gpu_use = false;
                    stream->async_bookkeeping_->unknown_gpu_kv_frozen = false;
                    stream->unknown_gpu_self_hold_.owner.reset();
                }
                stream->releaseResource();
            });
            std::shared_ptr<void> worker;
            std::shared_ptr<void> submission;
            if (pending_submission) {
                ASSERT_TRUE(stream->beginExecutionStep());
                submission = std::shared_ptr<void>(nullptr, [stream](void*) {
                    stream->endExecutionStep();
                });
            }
            if (pending_worker) {
                stream->incPendingAsyncBookkeeping();
                worker = std::shared_ptr<void>(nullptr, [stream](void*) {
                    stream->decPendingAsyncBookkeepingAndMaybeRelease();
                });
            }
            auto external_recovery = std::shared_ptr<void>(nullptr, [pool, blocks, externally_frozen](void*) {
                if (externally_frozen)
                    for (auto block : blocks) pool->decTreeRef(block, BlockTreeRefType::FROZEN);
            }); // Drops before mock_quiescence on assertion early return.
            if (cancelled) stream->reportError(ErrorCode::CANCELLED, "original cancellation");
            stream->retainUnknownGpuUse(stream);
            const auto expected = cancelled ? ErrorCode::CANCELLED : ErrorCode::EXECUTION_EXCEPTION;
            EXPECT_TRUE(stream->hasError());
            EXPECT_TRUE(stream->hasEvent(StreamEvents::Error));
            auto output = stream->nextOutput(/*wait_timeout_ms=*/1);
            EXPECT_FALSE(output.ok());
            EXPECT_EQ(output.status().code(), expected);
            if (cancelled) {
                EXPECT_EQ(output.status().ToString(), "original cancellation");
            }
            worker.reset(); // Native FROZEN must protect pages after ordinary host users retire.
            ASSERT_FALSE(stream->hasPendingAsyncBookkeeping());
            EXPECT_EQ(stream->moveToNext(), StreamState::FINISHED);
            EXPECT_EQ(resource.isResourceReleased(), !pending_submission);
            EXPECT_EQ(stream->isDeferredReleasePending(), pending_submission);
            stream->releaseResource();
            EXPECT_EQ(resource.isResourceReleased(), !pending_submission);
            submission.reset();
            EXPECT_TRUE(resource.isResourceReleased());
            EXPECT_FALSE(stream->beginExecutionStep());
            ASSERT_TRUE(stream->async_bookkeeping_->unknown_gpu_use);
            EXPECT_EQ(stream->unknown_gpu_self_hold_.owner.get(), stream.get());
            EXPECT_TRUE(resource.kvCache().blocks(0, "default").empty());
            EXPECT_EQ(pool->referencedBlocksNum(DeviceBlockRefType::REQUEST), 0u);
            EXPECT_EQ(pool->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR), 0u);
            for (auto block : blocks) {
                EXPECT_TRUE(pool->isAllocated(block));
                EXPECT_EQ(pool->refCount(block), 1u); // Aggregate native tree hold, not an ordinary pin.
            }
            stream->retainUnknownGpuUse(stream); // Duplicate notification preserves the first error/hold.
            EXPECT_EQ(stream->statusInfo().code(), expected);
            external_recovery.reset(); // Another operation's recovery must not remove this writer's protection.
            for (auto block : blocks) {
                EXPECT_TRUE(pool->isFrozen(block));
                EXPECT_EQ(pool->treeRefCount(block), 1u);
            }
            mock_quiescence.reset();
            EXPECT_TRUE(resource.isResourceReleased());
            for (auto block : blocks) EXPECT_FALSE(pool->isAllocated(block));
            std::weak_ptr<GenerateStream> weak = stream;
            stream.reset();
            EXPECT_TRUE(weak.expired()); // Test cleanup broke only its simulated hold.
        }
        // Idle DP streams own placeholder zero IDs, never allocated pages.
        auto fake = createStream({1, 2}, false, RoleType::DECODE);
        fake->streamCacheResource().fakeInitKVBlock(2);
        auto mock_quiescence = std::shared_ptr<void>(nullptr, [fake](void*) {
            fake->async_bookkeeping_->unknown_gpu_use = false; // No real writer exists in this test.
            fake->async_bookkeeping_->unknown_gpu_kv_frozen = false;
            fake->unknown_gpu_self_hold_.owner.reset();
            fake->releaseResource();
        });
        fake->retainUnknownGpuUse(fake);
        EXPECT_TRUE(fake->hasError());
        for (const auto& pool : cache_manager_->coordinator_manager_->groupBlockPools())
            EXPECT_EQ(pool->referencedBlocksNum(BlockTreeRefType::FROZEN), 0u);
    }, [&] { TearDown(); cache_manager_.reset(); });
}

TEST_F(GenerateStreamStateTest, UnknownWriterFreezesRetainedEndpointPagesOutsideTheCurrentTableOnce) {
    autil::EnvGuard enabled("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", "1");
    test::withDecodePublicationStartup([&] {
        auto config = init_config();
        config.finalizeBlockNums(32, RuntimeConfig{});
        auto stream = createStream({1, 2}, false, RoleType::DECODE, &config);
        stream->generate_status_->status = StreamState::RUNNING;
        auto& resource = stream->streamCacheResource();
        ASSERT_TRUE(resource.initKVBlock().ok());
        auto pool = cache_manager_->coordinator_manager_->groupBlockPools().front();
        const auto current = resource.kvCache().blocks(0, "default");
        ASSERT_FALSE(current.empty());
        const auto extra = pool->malloc();
        ASSERT_TRUE(extra);
        pool->incRef(*extra);
        auto extra_requests = std::shared_ptr<void>(nullptr, [pool, confirmed = *extra](void*) {
            pool->decRef(confirmed);
        });
        auto endpoint = std::make_shared<DecodeEndpoint>();
        // A retained endpoint can own a physical page no longer in the current
        // table (STATE/SWA), and share other pages with the current candidate.
        auto protected_blocks = current;
        protected_blocks.push_back(*extra);
        for (auto block : protected_blocks) {
            auto page = std::make_shared<DecodeEndpoint::PageHold>();
            page->pool = pool;
            page->block = block;
            page->pin = pool->pinForRemotePublication(block);
            endpoint->pages["default"].push_back(std::move(page));
        }
        stream->kvCacheMutable().decode_endpoint = endpoint;
        endpoint.reset();
        extra_requests.reset(); // The out-of-table allocations now have only their endpoint pins.
        std::vector<std::function<void()>> releases;
        for (auto block : protected_blocks)
            releases.push_back(pool->prepareFrozenReferenceRelease({block}));
        auto mock_quiescence = std::shared_ptr<void>(nullptr, [stream, pool, protected_blocks, releases](void*) {
            // No real writer was submitted. Recover only this test's native holds.
            for (size_t i = 0; i < protected_blocks.size(); ++i)
                if (pool->isAllocated(protected_blocks[i]) && pool->isFrozen(protected_blocks[i])) releases[i]();
            stream->async_bookkeeping_->unknown_gpu_use = false;
            stream->async_bookkeeping_->unknown_gpu_kv_frozen = false;
            stream->unknown_gpu_self_hold_.owner.reset();
            stream->releaseResource();
        });
        ASSERT_TRUE(stream->beginExecutionStep());
        auto submission = std::shared_ptr<void>(nullptr, [stream](void*) { stream->endExecutionStep(); });
        stream->retainUnknownGpuUse(stream);
        stream->releaseResource();
        EXPECT_FALSE(resource.isResourceReleased());
        submission.reset();
        EXPECT_TRUE(resource.isResourceReleased());
        EXPECT_EQ(pool->referencedBlocksNum(DeviceBlockRefType::REQUEST), 0u);
        EXPECT_EQ(pool->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR), 0u);
        for (auto block : protected_blocks) {
            EXPECT_TRUE(pool->isAllocated(block));
            EXPECT_TRUE(pool->isFrozen(block));
            EXPECT_EQ(pool->treeRefCount(block), 1u); // Current endpoint and table references deduplicate.
            EXPECT_EQ(pool->refCount(block), 1u);
        }
        stream->retainUnknownGpuUse(stream);
        for (auto block : protected_blocks) EXPECT_EQ(pool->treeRefCount(block), 1u);
        EXPECT_FALSE(stream->beginExecutionStep());
        ASSERT_TRUE(stream->async_bookkeeping_->unknown_gpu_use);
        EXPECT_EQ(stream->unknown_gpu_self_hold_.owner.get(), stream.get());
        mock_quiescence.reset();
        for (auto block : protected_blocks) EXPECT_FALSE(pool->isAllocated(block));
    }, [&] { TearDown(); cache_manager_.reset(); });
}

TEST_F(GenerateStreamStateTest, UnknownWriterWithoutNativeCustodyKeepsOrdinaryResources) {
    autil::EnvGuard enabled("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", "1");
    test::withDecodePublicationStartup([&] {
        for (bool missing_manager : {false, true}) {
            SCOPED_TRACE(missing_manager);
            auto stream = createStream({1, 2}, false, RoleType::DECODE);
            stream->generate_status_->status = StreamState::RUNNING;
            auto& resource = stream->streamCacheResource();
            ASSERT_TRUE(resource.initKVBlock().ok());
            auto manager = cache_manager_;
            auto pool = manager->coordinator_manager_->groupBlockPools().front();
            const auto blocks = resource.kvCache().blocks(0, "default");
            auto restore = std::shared_ptr<void>(nullptr, [&, stream, manager](void*) {
                // No real writer was submitted; restore this test's altered
                // context before releasing its simulated UNKNOWN ordinary refs.
                resource.resource_context_.cache_manager = manager;
                stream->async_bookkeeping_->unknown_gpu_use = false;
                stream->async_bookkeeping_->unknown_gpu_kv_frozen = false;
                stream->unknown_gpu_self_hold_.owner.reset();
                stream->releaseResource();
            });
            if (missing_manager) resource.resource_context_.cache_manager.reset();
            else {
                ParallelismConfig non_owner;
                non_owner.tp_size = 2;
                non_owner.tp_rank = 1;
                non_owner.role_type = RoleType::DECODE;
                // Use a separately constructed immutable configuration; no
                // mutation of the real allocation owner's const topology.
                resource.resource_context_.cache_manager = std::make_shared<KVCacheManager>(
                    manager->cacheConfig(), false, nullptr, KVCacheConfig{}, non_owner);
            }
            stream->retainUnknownGpuUse(stream);
            EXPECT_FALSE(stream->async_bookkeeping_->unknown_gpu_kv_frozen);
            stream->releaseResource();
            stream->tryReleaseResourceAfterBookkeeping();
            EXPECT_FALSE(resource.isResourceReleased());
            EXPECT_TRUE(stream->isDeferredReleasePending());
            EXPECT_EQ(resource.kvCache().blocks(0, "default"), blocks);
            for (auto block : blocks) {
                EXPECT_TRUE(pool->isAllocated(block));
                EXPECT_FALSE(pool->isFrozen(block));
                EXPECT_GT(pool->refCount(block), 0u);
            }
            EXPECT_FALSE(stream->beginExecutionStep());
            restore.reset();
            EXPECT_TRUE(resource.isResourceReleased());
            for (auto block : blocks) EXPECT_FALSE(pool->isAllocated(block));
        }
    }, [&] { TearDown(); cache_manager_.reset(); });
}

TEST_F(GenerateStreamStateTest, UnknownWriterFreezeFailureSurvivesAndKeepsOrdinaryResources) {
    autil::EnvGuard enabled("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", "1");
    test::withDecodePublicationStartup([&] {
        auto stream = createStream({1, 2, 3, 4, 5, 6}, false, RoleType::DECODE);
        stream->generate_status_->status = StreamState::RUNNING;
        auto& resource = stream->streamCacheResource();
        ASSERT_TRUE(resource.initKVBlock().ok());
        auto manager = cache_manager_;
        auto pool = manager->coordinator_manager_->groupBlockPools().front();
        const auto blocks = resource.kvCache().blocks(0, "default");
        ASSERT_GE(blocks.size(), 2u);
        ASSERT_NE(blocks[0], blocks[1]);

        size_t hook_calls = 0;
        manager->freeze_page_hook_for_test_ = [&hook_calls]() {
            if (++hook_calls == 2) {
                throw std::bad_alloc();
            }
        };
        auto restore = std::shared_ptr<void>(nullptr, [&, stream, manager](void*) {
            manager->freeze_page_hook_for_test_ = nullptr;
            stream->async_bookkeeping_->unknown_gpu_use = false;
            stream->async_bookkeeping_->unknown_gpu_kv_frozen = false;
            stream->unknown_gpu_self_hold_.owner.reset();
            stream->releaseResource();
        });

        EXPECT_NO_THROW(stream->retainUnknownGpuUse(stream));
        EXPECT_EQ(hook_calls, 2u);
        EXPECT_TRUE(stream->async_bookkeeping_->unknown_gpu_use);
        EXPECT_FALSE(stream->async_bookkeeping_->unknown_gpu_kv_frozen);
        EXPECT_EQ(stream->unknown_gpu_self_hold_.owner.get(), stream.get());

        stream->releaseResource();
        stream->tryReleaseResourceAfterBookkeeping();
        EXPECT_FALSE(resource.isResourceReleased());
        EXPECT_TRUE(stream->isDeferredReleasePending());
        EXPECT_EQ(resource.kvCache().blocks(0, "default"), blocks);
        for (auto block : blocks) {
            EXPECT_TRUE(pool->isAllocated(block));
            EXPECT_FALSE(pool->isFrozen(block));
            EXPECT_GT(pool->refCount(block), 0u);
        }
        EXPECT_FALSE(stream->beginExecutionStep());
        restore.reset();
        EXPECT_TRUE(resource.isResourceReleased());
        for (auto block : blocks) EXPECT_FALSE(pool->isAllocated(block));
    }, [&] { TearDown(); cache_manager_.reset(); });
}

TEST_F(GenerateStreamStateTest, UnclaimedPrefillAndDecodeStillReleaseWithPublicationOnOrOff) {
    for (const char* value : {"0", "1"}) {
        autil::EnvGuard enabled("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", value);
        test::withDecodePublicationStartup([&] {
            for (auto role : {RoleType::PREFILL, RoleType::DECODE}) {
                SCOPED_TRACE(value);
                SCOPED_TRACE(role);
                auto stream = createStream({1, 2, 3, 4}, false, role);
                stream->generate_status_->status = StreamState::RUNNING;
                auto& resource = stream->streamCacheResource();
                ASSERT_TRUE(resource.initKVBlock().ok());
                ASSERT_FALSE(stream->hasPendingAsyncBookkeeping());
                ASSERT_FALSE(stream->async_bookkeeping_->unknown_gpu_use);
                stream->reportEvent(StreamEvents::GenerateDone);
                EXPECT_EQ(stream->moveToNext(), StreamState::FINISHED);
                EXPECT_TRUE(resource.isResourceReleased());
                stream->releaseResource();
            }
        }, [&] { TearDown(); cache_manager_.reset(); });
    }
}

TEST_F(GenerateStreamStateTest, testInitialStateIsWaiting) {
    auto stream = createStream();
    ASSERT_TRUE(stream->getStatus() == StreamState::WAITING);
    ASSERT_FALSE(stream->isFinished());
    ASSERT_FALSE(stream->getStatus() == StreamState::RUNNING);
    ASSERT_FALSE(stream->getStatus() == StreamState::LOADING_CACHE);
}

TEST_F(GenerateStreamStateTest, testMtpSnapshotSkipsBookkeepingJoinWithinReservedCapacity) {
    auto stream = createStream({1, 2, 3});
    stream->setReserveStep(0);
    stream->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
    stream->setIsContextStream(false);

    GenerateStream::MtpAsyncDeviceState state;
    state.next_seq_len_upper_bound          = 4;
    const auto cuda_i32                     = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    state.next_kv_cache_block_id_gpu        = torch::ones({1, 1, 2}, cuda_i32);
    state.next_kv_cache_kernel_block_id_gpu = torch::ones({1, 1, 2}, cuda_i32);
    stream->setMtpAsyncDeviceState(std::move(state));
    stream->incPendingAsyncBookkeeping();
    auto pending_guard =
        std::shared_ptr<void>(nullptr, [stream](void*) { stream->decPendingAsyncBookkeepingAndMaybeRelease(); });

    ASSERT_EQ(stream->streamCacheResource().singleBatchNeedBlocks(4, 0), 0);
    ASSERT_FALSE(stream->needsAsyncBookkeepingJoinForKvReservation());
    EXPECT_EQ(stream->moveToNext(), StreamState::RUNNING);
    EXPECT_TRUE(stream->hasPendingAsyncBookkeeping());
    EXPECT_TRUE(stream->hasMtpCacheSnapshot());
    EXPECT_EQ(stream->seqLength(), 3);

    // A terminal transition still defers physical release until the pending
    // worker has stopped touching the stream, even on this scheduling path.
    stream->reportError(ErrorCode::CANCELLED, "cancel overlapped decode");
    EXPECT_EQ(stream->moveToNext(), StreamState::FINISHED);
    EXPECT_TRUE(stream->isDeferredReleasePending());
    EXPECT_FALSE(stream->streamCacheResource().isResourceReleased());
    pending_guard.reset();
    EXPECT_TRUE(stream->streamCacheResource().isResourceReleased());
}

TEST_F(GenerateStreamStateTest, testMtpSnapshotJoinsBookkeepingAtCapacityBoundary) {
    auto stream = createStream({1, 2, 3});
    stream->setReserveStep(0);
    stream->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
    stream->setIsContextStream(false);

    GenerateStream::MtpAsyncDeviceState state;
    state.next_seq_len_upper_bound          = 5;
    const auto cuda_i32                     = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    state.next_kv_cache_block_id_gpu        = torch::ones({1, 1, 2}, cuda_i32);
    state.next_kv_cache_kernel_block_id_gpu = torch::ones({1, 1, 2}, cuda_i32);
    stream->setMtpAsyncDeviceState(std::move(state));
    stream->incPendingAsyncBookkeeping();
    auto pending_guard =
        std::shared_ptr<void>(nullptr, [stream](void*) { stream->decPendingAsyncBookkeepingAndMaybeRelease(); });
    ASSERT_GT(stream->streamCacheResource().singleBatchNeedBlocks(5, 0), 0);
    ASSERT_TRUE(stream->needsAsyncBookkeepingJoinForKvReservation());

    auto next = std::async(std::launch::async, [stream] { return stream->moveToNext(); });
    EXPECT_EQ(next.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    // The join must happen before taking the stream mutex, so a worker can
    // commit its accepted length and release its claim without deadlocking.
    {
        std::lock_guard<std::mutex> lock(*stream->mutex_);
        stream->setSeqLength(5);
    }
    pending_guard.reset();
    ASSERT_EQ(next.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(next.get(), StreamState::RUNNING);
    EXPECT_FALSE(stream->hasMtpCacheSnapshot());
    EXPECT_EQ(stream->streamCacheResource().singleBatchNeedBlocks(5, 0), 0);
}

TEST_F(GenerateStreamStateTest, testMtpUpperBoundReservationKeepsEpochAndDeviceMetadata) {
    auto stream = createStream({1, 2, 3});
    stream->setReserveStep(0);
    stream->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
    stream->setIsContextStream(false);

    const auto                          cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    GenerateStream::MtpAsyncDeviceState state;
    state.allow_async_cache_reservation     = true;
    state.max_mtp_advance                   = 2;
    state.previous_seq_len_upper_bound      = 3;
    state.next_seq_len_upper_bound          = 5;
    state.next_seq_len_gpu                  = torch::full({1}, 4, cuda_i32);  // Partial acceptance, below the bound.
    state.next_position_ids_gpu             = torch::tensor({3, 3, 3}, cuda_i32);
    state.engram_token_window_gpu           = torch::tensor({3, 2, 1, 0}, cuda_i32).reshape({1, 4});
    state.next_kv_cache_block_id_gpu        = torch::ones({1, 1, 2}, cuda_i32);
    state.next_kv_cache_kernel_block_id_gpu = torch::ones({1, 1, 2}, cuda_i32);
    const auto epoch                        = stream->setMtpAsyncDeviceState(state);
    stream->incPendingAsyncBookkeeping();
    auto pending_guard =
        std::shared_ptr<void>(nullptr, [stream](void*) { stream->decPendingAsyncBookkeepingAndMaybeRelease(); });
    ASSERT_GT(stream->streamCacheResource().singleBatchNeedBlocks(5, 0), 0);
    ASSERT_FALSE(stream->needsAsyncBookkeepingJoinForKvReservation());
    ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
    EXPECT_TRUE(stream->hasPendingAsyncBookkeeping());
    const auto grown = stream->getMtpAsyncDeviceState();
    EXPECT_EQ(grown.epoch, epoch);
    EXPECT_EQ(grown.next_seq_len_upper_bound, 5);
    EXPECT_EQ(grown.next_seq_len_gpu.data_ptr(), state.next_seq_len_gpu.data_ptr());
    EXPECT_EQ(grown.next_position_ids_gpu.data_ptr(), state.next_position_ids_gpu.data_ptr());
    EXPECT_EQ(grown.engram_token_window_gpu.data_ptr(), state.engram_token_window_gpu.data_ptr());
    EXPECT_EQ(grown.next_kv_cache_block_id_gpu.size(2), 3);
    EXPECT_EQ(grown.next_kv_cache_kernel_block_id_gpu.size(2), 3);
    EXPECT_EQ(grown.cache_snapshot_host_buffers.size(), 2);
    EXPECT_EQ(grown.next_kv_cache_kernel_block_id_gpu.data_ptr<int32_t>(),
              grown.next_kv_cache_block_id_gpu.data_ptr<int32_t>() + grown.next_kv_cache_block_id_gpu.numel());
    EXPECT_EQ(grown.cache_snapshot_host_buffers[1].data_ptr<int32_t>(),
              grown.cache_snapshot_host_buffers[0].data_ptr<int32_t>() + grown.cache_snapshot_host_buffers[0].numel());
    EXPECT_TRUE(grown.cache_snapshot_host_buffers.front().is_pinned());
    EXPECT_TRUE(torch::equal(grown.next_kv_cache_block_id_gpu.cpu(), grown.cache_snapshot_host_buffers[0]));
    EXPECT_TRUE(torch::equal(grown.next_kv_cache_kernel_block_id_gpu.cpu(), grown.cache_snapshot_host_buffers[1]));
    EXPECT_EQ(state.next_kv_cache_block_id_gpu.size(2), 2);
    EXPECT_TRUE(torch::equal(state.next_kv_cache_block_id_gpu.cpu(), torch::ones({1, 1, 2}, torch::kInt32)));

    // A subsequent published acceptance invalidates replacement by a stale
    // epoch. Its shorter actual prefix must survive the next upper-bound reset.
    auto next_state                         = grown;
    next_state.previous_seq_len_upper_bound = 4;
    next_state.next_seq_len_upper_bound     = 6;
    const auto next_epoch                   = stream->setMtpAsyncDeviceState(next_state);
    EXPECT_FALSE(stream->replaceMtpCacheSnapshot(epoch, {}, {}, {}));
    EXPECT_EQ(stream->getMtpAsyncDeviceState().epoch, next_epoch);
    EXPECT_EQ(stream->getMtpAsyncDeviceState().next_seq_len_upper_bound, 6);
    EXPECT_TRUE(stream->hasMtpCacheSnapshot());
}

TEST_F(GenerateStreamStateTest, testMtpPackedSnapshotSupportsUnequalKernelWidths) {
    for (int factor : {1, 2, 4}) {
        auto spec                       = test::makeResolvedMhaSpec(DataType::TYPE_FP16, 1, 1, 4);
        spec->kernel_seq_size_per_block = 4 / factor;
        auto config                     = test::makeSingleGroupCacheConfig(spec, CacheGroupType::FULL, 1, 16);
        auto stream                     = createStream({1, 2, 3}, false, RoleType::PDFUSION, &config);
        stream->setReserveStep(0);
        stream->reportEvent(StreamEvents::CanRun);
        ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
        stream->setIsContextStream(false);

        const auto                          cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        GenerateStream::MtpAsyncDeviceState state;
        state.next_seq_len_upper_bound          = 5;
        state.next_kv_cache_block_id_gpu        = torch::ones({1, 1, 1}, cuda_i32);
        state.next_kv_cache_kernel_block_id_gpu = torch::ones({1, 1, factor}, cuda_i32);
        stream->setMtpAsyncDeviceState(state);
        state = stream->getMtpAsyncDeviceState();
        ASSERT_TRUE(stream->reserveMtpCacheFromUpperBound(state).ok());
        auto grown = stream->getMtpAsyncDeviceState();
        EXPECT_EQ(grown.next_kv_cache_block_id_gpu.size(2), 2);
        EXPECT_EQ(grown.next_kv_cache_kernel_block_id_gpu.size(2), 2 * factor);
        EXPECT_TRUE(torch::equal(grown.next_kv_cache_block_id_gpu.cpu(), grown.cache_snapshot_host_buffers[0]));
        EXPECT_TRUE(torch::equal(grown.next_kv_cache_kernel_block_id_gpu.cpu(), grown.cache_snapshot_host_buffers[1]));
        EXPECT_EQ(grown.next_kv_cache_kernel_block_id_gpu.data_ptr<int32_t>(),
                  grown.next_kv_cache_block_id_gpu.data_ptr<int32_t>() + grown.next_kv_cache_block_id_gpu.numel());
    }
}

TEST_F(GenerateStreamStateTest, testMtpBatchedSnapshotUploadPreservesWidthsAndEpochs) {
#if USING_CUDA
    const torch::Stream copy_stream = c10::cuda::getStreamFromPool(false);
#endif
    for (int factor : {1, 2, 4}) {
        std::optional<torch::Stream> upload_stream;
#if USING_CUDA
        if (factor != 1)
            upload_stream = copy_stream;
#endif
        auto spec                       = test::makeResolvedMhaSpec(DataType::TYPE_FP16, 1, 1, 4);
        spec->kernel_seq_size_per_block = 4 / factor;
        auto config                     = test::makeSingleGroupCacheConfig(spec, CacheGroupType::FULL, 1, 128);
        std::list<std::shared_ptr<GenerateStream>> streams;
        std::vector<uint64_t>                      epochs;
        const auto options = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        for (int row = 0; row < 7; ++row) {
            auto stream = createStream({1, 2, 3}, false, RoleType::PDFUSION, &config);
            stream->setReserveStep(0);
            stream->reportEvent(StreamEvents::CanRun);
            ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
            stream->setIsContextStream(false);
            GenerateStream::MtpAsyncDeviceState state;
            state.next_seq_len_upper_bound          = 5 + row * 4;
            state.next_kv_cache_block_id_gpu        = torch::ones({1, 1, 1}, options);
            state.next_kv_cache_kernel_block_id_gpu = torch::ones({1, 1, factor}, options);
            state.batch_cache_snapshot_upload       = true;
            epochs.push_back(stream->setMtpAsyncDeviceState(state));
            ASSERT_TRUE(stream->reserveMtpCacheFromUpperBound(stream->getMtpAsyncDeviceState()).ok());
            const auto pending = stream->getMtpAsyncDeviceState();
            EXPECT_TRUE(pending.cache_snapshot_upload_pending);
            EXPECT_EQ(pending.next_kv_cache_block_id_gpu.size(2), 1);
            EXPECT_EQ(pending.cache_snapshot_host_buffers[0].size(2), 2 + row);
            streams.push_back(stream);
        }
        GenerateStream::flushMtpCacheSnapshotUploads(streams, upload_stream);
        size_t      row            = 0;
        const void* shared_storage = nullptr;
        for (const auto& stream : streams) {
            const auto state = stream->getMtpAsyncDeviceState();
            EXPECT_EQ(state.epoch, epochs[row]);
            EXPECT_FALSE(state.cache_snapshot_upload_pending);
            EXPECT_EQ(state.next_kv_cache_block_id_gpu.size(2), 2 + row);
            EXPECT_EQ(state.next_kv_cache_kernel_block_id_gpu.size(2), (2 + row) * factor);
            EXPECT_TRUE(torch::equal(state.next_kv_cache_block_id_gpu.cpu(), state.cache_snapshot_host_buffers[0]));
            EXPECT_TRUE(
                torch::equal(state.next_kv_cache_kernel_block_id_gpu.cpu(), state.cache_snapshot_host_buffers[1]));
            const void* storage = state.next_kv_cache_block_id_gpu.storage().data_ptr().get();
            if (shared_storage) {
                EXPECT_EQ(shared_storage, storage);
            }
            shared_storage = storage;
            ++row;
        }
        GenerateStream::flushMtpCacheSnapshotUploads(streams, upload_stream);  // No new allocation/upload.
        EXPECT_EQ(streams.front()->getMtpAsyncDeviceState().next_kv_cache_block_id_gpu.storage().data_ptr().get(),
                  shared_storage);
    }
}

TEST_F(GenerateStreamStateTest, testMtpUpperBoundSwaGrowthPrunesOnlyBeyondRetainedTail) {
    auto config                          = test::makeSimpleMhaCacheConfig(1, 16, 32, DataType::TYPE_INT8);
    auto groups                          = config.topology().groups();
    groups[0].policy                     = defaultCacheGroupPolicy(CacheGroupType::SWA);
    groups[0].policy.sliding_window_size = 4;
    groups[0].policy.active_tail_blocks  = 2;
    config.setTopology(std::move(groups), config.topology().layers());
    auto stream = createStream(std::vector<int>(31, 1), false, RoleType::PDFUSION, &config);
    stream->setReserveStep(1);
    stream->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
    stream->setIsContextStream(false);
    const auto cuda_i32       = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto tag            = config.groupTags().front();
    bool       observed_prune = false;
    int        host_length    = 31;
    for (int round = 0; round < 48; ++round) {
        GenerateStream::MtpAsyncDeviceState state = stream->getMtpAsyncDeviceState();
        state.allow_async_cache_reservation       = true;
        state.max_mtp_advance                     = 6;
        state.previous_seq_len_upper_bound        = host_length;
        state.next_seq_len_upper_bound            = host_length + 6;
        if (!state.next_kv_cache_block_id_gpu.defined()) {
            state.next_kv_cache_block_id_gpu        = torch::ones({1, 1, 1}, cuda_i32);
            state.next_kv_cache_kernel_block_id_gpu = torch::ones({1, 1, 1}, cuda_i32);
        }
        stream->setMtpAsyncDeviceState(state);
        stream->incPendingAsyncBookkeeping();
        auto pending_guard =
            std::shared_ptr<void>(nullptr, [stream](void*) { stream->decPendingAsyncBookkeepingAndMaybeRelease(); });
        ASSERT_TRUE(stream->canReserveMtpCacheWithoutBookkeepingJoin(state));
        ASSERT_FALSE(stream->needsAsyncBookkeepingJoinForKvReservation());
        ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
        ASSERT_TRUE(stream->hasPendingAsyncBookkeeping());
        const auto& blocks = stream->streamCacheResource().kvCache().blocks(0, tag);
        int         live   = 0;
        for (size_t slot = 0; slot < blocks.size(); ++slot) {
            if (!isNullBlockIdx(blocks[slot])) {
                ++live;
            } else {
                observed_prune = true;
                EXPECT_LT(slot + 3, blocks.size());  // Two active pages plus reserve.
            }
        }
        EXPECT_LE(live, 3);
        // Alternate partial/full acceptance; the next bound starts at the
        // committed prefix, never at the previous round's conservative bound.
        host_length += round % 2 == 0 ? 1 : 6;
        stream->setSeqLength(host_length);
    }
    EXPECT_TRUE(observed_prune);

    auto unsafe_state            = stream->getMtpAsyncDeviceState();
    unsafe_state.max_mtp_advance = 64;
    EXPECT_FALSE(stream->canReserveMtpCacheWithoutBookkeepingJoin(unsafe_state));
    unsafe_state                               = stream->getMtpAsyncDeviceState();
    unsafe_state.allow_async_cache_reservation = false;
    EXPECT_FALSE(stream->canReserveMtpCacheWithoutBookkeepingJoin(unsafe_state));
}

TEST_F(GenerateStreamStateTest, testMtpUpperBoundSwaGrowthUsesSynchronizedRetainedDecodeBound) {
    struct Case {
        int block_size;
        int sliding_window;
        int gamma;
        int verify_width;
        int expected_retained;
    };
    const std::vector<Case> cases = {
        {256, 128, 3, 0, 3},  // DSpARK reserve=9, advance=4 => R_alloc=3 > R_async=2
        {16, 16, 6, 0, 5},    // DSpARK reserve=18, advance=7 => R_async=5 > R_alloc=4
        {8, 8, 5, 8, 8},      // n-gram reserve=24, advance=9 => R_async=8, using gamma+1 would keep only 7
    };

    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    for (const auto& c : cases) {
        SCOPED_TRACE(::testing::Message() << "block_size=" << c.block_size << " gamma=" << c.gamma);
        SpeculativeExecutionConfig sp_config;
        sp_config.type              = SP_TYPE_DSPARK;
        sp_config.gen_num_per_cycle = c.gamma;
        if (c.verify_width > 0) {
            sp_config.sp_dspark_ngram_mode              = "tail_extend";
            sp_config.sp_dspark_verify_max_draft_tokens = c.verify_width;
            sp_config.sp_dspark_confidence_mode         = "bounded";
            sp_config.sp_dspark_verify_mode             = "packed";
            sp_config.sp_dspark_verify_budget           = 3.4;
        }
        const int reserve_step = static_cast<int>(sp_config.speculativeReserveStep());
        const int max_advance  = (c.verify_width > 0 ? c.verify_width : c.gamma) + 1;

        auto config                          = test::makeSimpleMhaCacheConfig(1, 32, c.block_size, DataType::TYPE_INT8);
        auto groups                          = config.topology().groups();
        groups[0].policy                     = defaultCacheGroupPolicy(CacheGroupType::SWA);
        groups[0].policy.sliding_window_size = c.sliding_window;
        groups[0].policy.active_tail_blocks  = 2;
        config.setTopology(std::move(groups), config.topology().layers());

        // Start on a misaligned prompt length (2*B + 1) on an async-capable DECODE worker.
        const int prompt_length = c.block_size * 2 + 1;
        int       host_length   = prompt_length;
        auto      stream = createStream(
            std::vector<int>(host_length, 1), false, RoleType::DECODE, &config, sp_config, true);
        EXPECT_EQ(cache_manager_->swaMaxMtpAdvance(), max_advance);
        stream->setReserveStep(reserve_step);
        stream->reportEvent(StreamEvents::CanRun);
        ASSERT_EQ(stream->moveToNext(), StreamState::WAITING);
        stream->setIsContextStream(false);
        ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);

        const auto tag = config.groupTags().front();
        const auto& initial_blocks = stream->streamCacheResource().kvCache().blocks(0, tag);
        std::vector<bool> prev_live(initial_blocks.size(), false);
        for (size_t slot = 0; slot < initial_blocks.size(); ++slot) {
            prev_live[slot] = !isNullBlockIdx(initial_blocks[slot]);
        }
        bool      observed_prune = false;
        const int steps          = (c.block_size * 6) / max_advance + 3;
        for (int round = 0; round < steps; ++round) {
            GenerateStream::MtpAsyncDeviceState state = stream->getMtpAsyncDeviceState();
            state.allow_async_cache_reservation       = true;
            state.max_mtp_advance                     = max_advance;
            state.previous_seq_len_upper_bound        = host_length;
            state.next_seq_len_upper_bound            = host_length + max_advance;
            if (!state.next_kv_cache_block_id_gpu.defined()) {
                state.next_kv_cache_block_id_gpu        = torch::ones({1, 1, 1}, cuda_i32);
                state.next_kv_cache_kernel_block_id_gpu = torch::ones({1, 1, 1}, cuda_i32);
            }
            stream->setMtpAsyncDeviceState(state);
            stream->incPendingAsyncBookkeeping();
            auto pending_guard =
                std::shared_ptr<void>(nullptr, [stream](void*) { stream->decPendingAsyncBookkeepingAndMaybeRelease(); });
            ASSERT_TRUE(stream->canReserveMtpCacheWithoutBookkeepingJoin(state));
            ASSERT_FALSE(stream->needsAsyncBookkeepingJoinForKvReservation());
            ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);

            const auto& blocks = stream->streamCacheResource().kvCache().blocks(0, tag);
            prev_live.resize(blocks.size(), false);
            int live = 0;
            for (size_t slot = 0; slot < blocks.size(); ++slot) {
                const bool is_live = !isNullBlockIdx(blocks[slot]);
                if (is_live) {
                    ++live;
                } else if (prev_live[slot]) {
                    observed_prune = true;
                    EXPECT_LT(slot + static_cast<size_t>(c.expected_retained), blocks.size());
                }
                prev_live[slot] = is_live;
            }
            // The allocator reserves from the next upper bound. Its two in-flight advances include this round.
            const int64_t oldest_consumer_len = std::max<int64_t>(
                prompt_length, static_cast<int64_t>(state.next_seq_len_upper_bound) - 2LL * max_advance - 2);
            const int64_t earliest_token = std::max<int64_t>(0, oldest_consumer_len - c.sliding_window);
            const size_t  first_required_slot = static_cast<size_t>(earliest_token / c.block_size);
            for (size_t slot = first_required_slot; slot < blocks.size(); ++slot) {
                EXPECT_FALSE(isNullBlockIdx(blocks[slot])) << "required history slot pruned at round=" << round;
            }
            EXPECT_LE(live, c.expected_retained);
            host_length += (round % 2 == 0) ? 1 : max_advance;
            stream->setSeqLength(host_length);
        }
        EXPECT_TRUE(observed_prune);

        auto unsafe_state            = stream->getMtpAsyncDeviceState();
        unsafe_state.max_mtp_advance = c.expected_retained * c.block_size;
        EXPECT_FALSE(stream->canReserveMtpCacheWithoutBookkeepingJoin(unsafe_state));
    }

    // Async join bypass must reject under-provisioned prefill tails and unbounded (window==0) SWA groups.
    for (const auto& reject_case : std::vector<std::pair<int, int>>{{64, 128}, {256, 0}}) {
        SpeculativeExecutionConfig sp_config;
        sp_config.type              = SP_TYPE_DSPARK;
        sp_config.gen_num_per_cycle = 3;
        auto config                 = test::makeSimpleMhaCacheConfig(1, 32, reject_case.first, DataType::TYPE_INT8);
        auto groups                 = config.topology().groups();
        groups[0].policy            = defaultCacheGroupPolicy(CacheGroupType::SWA);
        groups[0].policy.sliding_window_size = reject_case.second;
        groups[0].policy.active_tail_blocks  = 2;
        config.setTopology(std::move(groups), config.topology().layers());

        auto stream = createStream(
            std::vector<int>(reject_case.first * 3 + 1, 1), false, RoleType::DECODE, &config, sp_config, true);
        stream->setReserveStep(sp_config.speculativeReserveStep());
        stream->reportEvent(StreamEvents::CanRun);
        ASSERT_EQ(stream->moveToNext(), StreamState::WAITING);
        stream->setIsContextStream(false);
        ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);

        GenerateStream::MtpAsyncDeviceState state;
        state.allow_async_cache_reservation     = true;
        state.max_mtp_advance                   = 4;
        state.previous_seq_len_upper_bound      = reject_case.first * 3 + 1;
        state.next_seq_len_upper_bound          = state.previous_seq_len_upper_bound + 4;
        state.next_kv_cache_block_id_gpu        = torch::ones({1, 1, 1}, cuda_i32);
        state.next_kv_cache_kernel_block_id_gpu = torch::ones({1, 1, 1}, cuda_i32);
        EXPECT_FALSE(stream->canReserveMtpCacheWithoutBookkeepingJoin(state));
    }

    // Synchronous speculative execution (DECODE without stream_async/device_input/v41 gate, and PDFUSION)
    // must not be charged the async upper-bound horizon.
    for (const auto sync_role : {RoleType::DECODE, RoleType::PDFUSION}) {
        SCOPED_TRACE(::testing::Message() << "sync_role=" << static_cast<int>(sync_role));
        SpeculativeExecutionConfig sp_config;
        sp_config.type              = SP_TYPE_DSPARK;
        sp_config.gen_num_per_cycle = 3;
        auto config                 = test::makeSimpleMhaCacheConfig(1, 32, 256, DataType::TYPE_INT8);
        auto groups                 = config.topology().groups();
        groups[0].policy            = defaultCacheGroupPolicy(CacheGroupType::SWA);
        groups[0].policy.sliding_window_size = 128;
        groups[0].policy.active_tail_blocks  = 2;
        config.setTopology(std::move(groups), config.topology().layers());

        auto stream = createStream(std::vector<int>(501, 1), false, sync_role, &config, sp_config, false);
        EXPECT_EQ(cache_manager_->swaMaxMtpAdvance(), 0);
        stream->setReserveStep(sp_config.speculativeReserveStep());
        stream->reportEvent(StreamEvents::CanRun);
        if (sync_role == RoleType::DECODE) {
            ASSERT_EQ(stream->moveToNext(), StreamState::WAITING);
            stream->setIsContextStream(false);
            ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
        } else {
            ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
            stream->setIsContextStream(false);
        }
        // 501 + remaining=2 + reserve=9 = 512 fits in the existing 2 blocks without async horizon.
        EXPECT_EQ(stream->estimatePeakNeedBlocks(2), 0);
    }

    // DSV4.1 multi-group SWA topology combining swa_kv (active_tail=2, validate=true) and single-tail
    // scratch state hca_state (active_tail=1, validate=false): both retain >= 2 async pages while
    // active_tail=1 with validate=true is still rejected.
    for (const bool validate_scratch_tail : {false, true}) {
        SpeculativeExecutionConfig sp_config;
        sp_config.type              = SP_TYPE_DSPARK;
        sp_config.gen_num_per_cycle = 3;
        auto topology               = test::makeTestCacheTopology(/*group_num=*/2,
                                                    /*layer_num=*/2,
                                                    {{0}, {1}},
                                                    /*kernel_blocks_per_kv_block=*/256,
                                                    {CacheGroupType::SWA, CacheGroupType::SWA});
        auto groups                 = topology->groups();
        groups[0].policy.enable_prefix_reuse  = false;
        groups[0].policy.sliding_window_size  = 128;
        groups[0].policy.active_tail_blocks   = 2;
        groups[0].policy.validate_tail_blocks = true;
        groups[0].block_num                   = 16;
        groups[1].policy.enable_prefix_reuse  = false;
        groups[1].policy.sliding_window_size  = 128;
        groups[1].policy.active_tail_blocks   = 1;
        groups[1].policy.validate_tail_blocks = validate_scratch_tail;
        groups[1].block_num                   = 16;

        CacheConfig config;
        config.dtype              = DataType::TYPE_INT8;
        config.layer_num          = 2;
        config.seq_size_per_block = 256;
        config.setTopology(std::move(groups), topology->layers());

        auto stream = createStream(std::vector<int>(513, 1), false, RoleType::DECODE, &config, sp_config, true);
        const int   reserve_step = static_cast<int>(sp_config.speculativeReserveStep());
        const auto& topo_groups  = cache_manager_->cacheConfig().topology().groups();
        EXPECT_EQ(cache_manager_->swaRetainedDecodeBlocks(topo_groups[0], reserve_step), 3);
        EXPECT_EQ(cache_manager_->swaRetainedDecodeBlocks(topo_groups[1], reserve_step), 2);

        stream->setReserveStep(reserve_step);
        stream->reportEvent(StreamEvents::CanRun);
        ASSERT_EQ(stream->moveToNext(), StreamState::WAITING);
        stream->setIsContextStream(false);
        ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);

        GenerateStream::MtpAsyncDeviceState state;
        state.allow_async_cache_reservation     = true;
        state.max_mtp_advance                   = 4;
        state.previous_seq_len_upper_bound      = 513;
        state.next_seq_len_upper_bound          = 517;
        state.next_kv_cache_block_id_gpu        = torch::ones({1, 1, 1}, cuda_i32);
        state.next_kv_cache_kernel_block_id_gpu = torch::ones({1, 1, 1}, cuda_i32);
        EXPECT_EQ(stream->canReserveMtpCacheWithoutBookkeepingJoin(state), !validate_scratch_tail);
    }

    // DSV4.1 opaque caches disable reuse for initial decode-side allocation (disable_decode_first_malloc_device_reuse),
    // so effective prefill_tail stays active_tail_blocks=2 even when reuse_cache_tail_blocks=1 and stream reuse=true.
    for (const bool disable_decode_first_reuse : {true, false}) {
        SpeculativeExecutionConfig sp_config;
        sp_config.type              = SP_TYPE_DSPARK;
        sp_config.gen_num_per_cycle = 3;
        auto config                 = test::makeSimpleMhaCacheConfig(1, 32, 256, DataType::TYPE_INT8);
        auto groups                 = config.topology().groups();
        groups[0].policy            = defaultCacheGroupPolicy(CacheGroupType::SWA);
        groups[0].policy.sliding_window_size        = 128;
        groups[0].policy.active_tail_blocks         = 2;
        groups[0].policy.enable_prefix_reuse        = true;
        config.reuse_cache_tail_blocks              = 1;
        config.disable_decode_first_malloc_device_reuse = disable_decode_first_reuse;
        config.setTopology(std::move(groups), config.topology().layers());

        auto stream = createStream(std::vector<int>(513, 1), true, RoleType::DECODE, &config, sp_config, true);
        stream->setReserveStep(sp_config.speculativeReserveStep());
        stream->reportEvent(StreamEvents::CanRun);
        ASSERT_EQ(stream->moveToNext(), StreamState::WAITING);
        stream->setIsContextStream(false);
        ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);

        GenerateStream::MtpAsyncDeviceState state;
        state.allow_async_cache_reservation     = true;
        state.max_mtp_advance                   = 4;
        state.previous_seq_len_upper_bound      = 513;
        state.next_seq_len_upper_bound          = 517;
        state.next_kv_cache_block_id_gpu        = torch::ones({1, 1, 1}, cuda_i32);
        state.next_kv_cache_kernel_block_id_gpu = torch::ones({1, 1, 1}, cuda_i32);
        EXPECT_EQ(stream->canReserveMtpCacheWithoutBookkeepingJoin(state), disable_decode_first_reuse);
        if (!disable_decode_first_reuse) {
            // Once committed decode moves the attention window past prefill_tail_start (slot 2 of 3),
            // async MTP reservation becomes safe without blocking on bookkeeping joins.
            stream->complete_token_ids_->setSeqLength(640);
            EXPECT_FALSE(stream->canReserveMtpCacheWithoutBookkeepingJoin(state));
            stream->complete_token_ids_->setSeqLength(641);
            EXPECT_TRUE(stream->canReserveMtpCacheWithoutBookkeepingJoin(state));
        }
    }
}

TEST_F(GenerateStreamStateTest, testMallocRetryMetricsIndependentOfTerminalOutcome) {
    const struct {
        ErrorCode error;
        int       retries;
    } cases[] = {{ErrorCode::NONE_ERROR, 3},
                 {ErrorCode::MALLOC_FAILED, 3},
                 {ErrorCode::DECODE_MALLOC_FAILED, 3},
                 {ErrorCode::CANCELLED, 1},
                 {ErrorCode::GENERATE_TIMEOUT, 3},
                 {ErrorCode::MALLOC_FAILED, 0},
                 {ErrorCode::DECODE_MALLOC_FAILED, 0}};
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::Message() << "error=" << static_cast<int>(test.error) << " retries=" << test.retries);
        kmonitor::MetricsTags tags;
        auto                  reporter = std::make_shared<kmonitor::MetricsReporter>("", "", tags);
        auto                  stream   = createStream({1, 2, 3}, /*reuse_cache=*/false, RoleType::PREFILL);
        stream->setMetricsReporter(reporter);
        auto  allocator  = installRetryableInitMalloc();
        auto* operations = reporter->getMetricsGroup<RtpLLMCacheOperationMetrics>();
        stream->reportEvent(StreamEvents::CanRun);
        for (int i = 0; i < test.retries; ++i) {
            EXPECT_EQ(stream->moveToNext(), StreamState::WAITING);
        }
        // Retry decisions are visible while waiting, even if cancelled before the next attempt.
        expectQps(operations->malloc_retry_qps_metric, tags, test.retries);
        if (test.error == ErrorCode::NONE_ERROR) {
            ON_CALL(*allocator, initMallocForCommonLen(testing::_))
                .WillByDefault(testing::Return(MallocResult{true, 0}));
            ON_CALL(*allocator, incrMalloc(testing::_)).WillByDefault(testing::Return(MallocResult{true, 0}));
            EXPECT_EQ(stream->moveToNext(), StreamState::RUNNING);
            stream->reportEvent(StreamEvents::GenerateDone);
        } else {
            stream->reportError(test.error, "terminal error");
        }
        EXPECT_EQ(stream->moveToNext(), StreamState::FINISHED);
        stream->reportMetricOnce();
        stream->reportMetricOnce();
        stream.reset();
        expectQps(reporter->getMetricsGroup<RtpLLMStreamMetrics>()->kv_cache_malloc_failed_qps_metric,
                  tags,
                  test.error == ErrorCode::MALLOC_FAILED || test.error == ErrorCode::DECODE_MALLOC_FAILED);
        expectQps(operations->malloc_retry_qps_metric, tags, 0);
    }
}

TEST_F(GenerateStreamStateTest, testDirectStateManipulation) {
    auto stream = createStream();
    // WAITING -> LOADING_CACHE via direct manipulation
    stream->generate_status_->status = StreamState::LOADING_CACHE;
    ASSERT_TRUE(stream->getStatus() == StreamState::LOADING_CACHE);
    ASSERT_FALSE(stream->getStatus() == StreamState::WAITING);
    ASSERT_FALSE(stream->getStatus() == StreamState::RUNNING);
    ASSERT_FALSE(stream->isFinished());
    ASSERT_EQ(stream->generate_status_->status, StreamState::LOADING_CACHE);
}

TEST_F(GenerateStreamStateTest, testLoadingCacheToWaitingTransition) {
    auto stream = createStream();
    // Set to LOADING_CACHE
    stream->generate_status_->status = StreamState::LOADING_CACHE;
    ASSERT_TRUE(stream->getStatus() == StreamState::LOADING_CACHE);
    // Transition back to WAITING
    stream->generate_status_->status = StreamState::WAITING;
    ASSERT_TRUE(stream->getStatus() == StreamState::WAITING);
    ASSERT_FALSE(stream->getStatus() == StreamState::LOADING_CACHE);
}

// ============================================================================
// 2. WAITING -> LOADING_CACHE -> WAITING -> RUNNING -> FINISHED paths
// ============================================================================

TEST_F(GenerateStreamStateTest, testWaitingToLoadingCacheToWaitingPath) {
    auto stream = createStream();
    // WAITING -> LOADING_CACHE
    stream->generate_status_->status = StreamState::LOADING_CACHE;
    ASSERT_TRUE(stream->getStatus() == StreamState::LOADING_CACHE);
    // LOADING_CACHE -> WAITING (load done, back to waiting for scheduling)
    stream->generate_status_->status = StreamState::WAITING;
    ASSERT_TRUE(stream->getStatus() == StreamState::WAITING);
    // WAITING -> RUNNING (normal scheduling)
    stream->generate_status_->status = StreamState::RUNNING;
    ASSERT_TRUE(stream->getStatus() == StreamState::RUNNING);
}

TEST_F(GenerateStreamStateTest, testLoadingCacheToFinishedViaError) {
    auto stream = createStream();
    // WAITING -> LOADING_CACHE
    stream->generate_status_->status = StreamState::LOADING_CACHE;
    ASSERT_TRUE(stream->getStatus() == StreamState::LOADING_CACHE);
    // Report error and set FINISHED during LOADING_CACHE
    stream->reportError(ErrorCode::CANCELLED, "cancel stream");
    stream->generate_status_->status = StreamState::FINISHED;
    ASSERT_TRUE(stream->isFinished());
    ASSERT_EQ(stream->generate_status_->error_info.code(), ErrorCode::CANCELLED);
}

TEST_F(GenerateStreamStateTest, testLoadingCacheToFinishedViaTimeout) {
    auto stream                      = createStream();
    stream->generate_status_->status = StreamState::LOADING_CACHE;
    // Error during LOADING_CACHE transitions to FINISHED
    stream->reportError(ErrorCode::GENERATE_TIMEOUT, "timeout during loading");
    stream->generate_status_->status = StreamState::FINISHED;
    ASSERT_TRUE(stream->isFinished());
    ASSERT_TRUE(stream->hasError());
    ASSERT_EQ(stream->generate_status_->error_info.code(), ErrorCode::GENERATE_TIMEOUT);
}

// ============================================================================
// 3. RUNNING -> FINISHED transitions
// ============================================================================

TEST_F(GenerateStreamStateTest, testRunningToFinishedNormal) {
    auto stream                      = createStream();
    stream->generate_status_->status = StreamState::RUNNING;
    stream->generate_status_->status = StreamState::FINISHED;
    stream->fillSubGenerateStatus(StreamState::FINISHED);
    ASSERT_TRUE(stream->isFinished());
    ASSERT_FALSE(stream->getStatus() == StreamState::RUNNING);
}

TEST_F(GenerateStreamStateTest, testRunningToFinishedViaError) {
    auto stream                      = createStream();
    stream->generate_status_->status = StreamState::RUNNING;
    stream->reportError(ErrorCode::MALLOC_FAILED, "OOM");
    stream->generate_status_->status = StreamState::FINISHED;
    ASSERT_TRUE(stream->isFinished());
    ASSERT_TRUE(stream->hasError());
}

// ============================================================================
// 4. reportEvent(Error) / hasError / statusInfo
// ============================================================================

TEST_F(GenerateStreamStateTest, testReportErrorDoesNotChangeState) {
    auto stream = createStream();
    ASSERT_TRUE(stream->getStatus() == StreamState::WAITING);
    // reportEvent(Error) only stores error, does NOT directly change state
    stream->reportError(ErrorCode::CANCELLED, "cancel from RPC");
    ASSERT_TRUE(stream->hasError());
    ASSERT_TRUE(stream->getStatus() == StreamState::WAITING);  // state unchanged
    ASSERT_EQ(stream->generate_status_->status, StreamState::WAITING);
}

TEST_F(GenerateStreamStateTest, testReportErrorFirstWins) {
    auto stream = createStream();
    stream->reportError(ErrorCode::CANCELLED, "first error");
    stream->reportError(ErrorCode::GENERATE_TIMEOUT, "second error");
    auto err = stream->statusInfo();
    // First error should win
    ASSERT_EQ(err.code(), ErrorCode::CANCELLED);
}

TEST_F(GenerateStreamStateTest, testReportErrorAndSetFinished_Waiting) {
    auto stream = createStream();
    ASSERT_TRUE(stream->getStatus() == StreamState::WAITING);
    stream->reportError(ErrorCode::MALLOC_FAILED, "OOM");
    stream->generate_status_->status = StreamState::FINISHED;
    ASSERT_TRUE(stream->isFinished());
    ASSERT_TRUE(stream->hasError());
    ASSERT_EQ(stream->generate_status_->status, StreamState::FINISHED);
}

TEST_F(GenerateStreamStateTest, testReportErrorAndReleaseResource) {
    auto stream                      = createStream();
    stream->generate_status_->status = StreamState::RUNNING;
    auto& resource                   = stream->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    ASSERT_GT(resource.curBlocksNum(), 0);

    stream->reportError(ErrorCode::MALLOC_FAILED, "OOM");
    stream->generate_status_->status = StreamState::FINISHED;
    stream->releaseResource();
    ASSERT_TRUE(stream->isFinished());
    ASSERT_TRUE(stream->hasError());
}

// ============================================================================
// 5. reportEvent(Error) + state set replaces cancelIfNotRunning
// ============================================================================

TEST_F(GenerateStreamStateTest, testReportErrorAndSetFinished_LoadingCache) {
    auto stream                      = createStream();
    stream->generate_status_->status = StreamState::LOADING_CACHE;
    stream->reportError(ErrorCode::CANCELLED, "cancel stream");
    stream->generate_status_->status = StreamState::FINISHED;
    ASSERT_TRUE(stream->isFinished());
    ASSERT_EQ(stream->generate_status_->error_info.code(), ErrorCode::CANCELLED);
}

TEST_F(GenerateStreamStateTest, testReportError_Running_StateUnchanged) {
    auto stream                      = createStream();
    stream->generate_status_->status = StreamState::RUNNING;
    stream->reportError(ErrorCode::CANCELLED, "cancel stream");
    // reportEvent(Error) should NOT change state
    ASSERT_TRUE(stream->getStatus() == StreamState::RUNNING);
    ASSERT_TRUE(stream->hasError());
}

TEST_F(GenerateStreamStateTest, testReportErrorAndSetFinished) {
    auto stream                      = createStream();
    stream->generate_status_->status = StreamState::RUNNING;
    stream->reportError(ErrorCode::CANCELLED, "cancel stream");
    stream->generate_status_->status = StreamState::FINISHED;
    ASSERT_TRUE(stream->isFinished());
    ASSERT_EQ(stream->generate_status_->error_info.code(), ErrorCode::CANCELLED);
}

// ============================================================================
// 6. Use reportEvent(Error) to cancel (external error reporting)
// ============================================================================

TEST_F(GenerateStreamStateTest, testCancelUsesReportError) {
    auto stream                      = createStream();
    stream->generate_status_->status = StreamState::RUNNING;
    stream->reportError(ErrorCode::CANCELLED, "cancel stream");
    ASSERT_TRUE(stream->hasError());
    ASSERT_TRUE(stream->getStatus() == StreamState::RUNNING);
    auto err = stream->statusInfo();
    ASSERT_EQ(err.code(), ErrorCode::CANCELLED);
}

// ============================================================================
// 7. Complete state machine cycle: WAITING -> LOADING_CACHE -> WAITING -> RUNNING -> FINISHED
// ============================================================================

TEST_F(GenerateStreamStateTest, testFullStateMachineCycle) {
    auto stream = createStream();
    // Initial: WAITING
    ASSERT_EQ(stream->generate_status_->status, StreamState::WAITING);

    // WAITING -> LOADING_CACHE
    stream->generate_status_->status = StreamState::LOADING_CACHE;
    ASSERT_EQ(stream->generate_status_->status, StreamState::LOADING_CACHE);

    // LOADING_CACHE -> WAITING (load done)
    stream->generate_status_->status = StreamState::WAITING;
    ASSERT_EQ(stream->generate_status_->status, StreamState::WAITING);

    // WAITING -> RUNNING
    stream->generate_status_->status = StreamState::RUNNING;
    ASSERT_EQ(stream->generate_status_->status, StreamState::RUNNING);

    // RUNNING -> FINISHED
    stream->generate_status_->status = StreamState::FINISHED;
    stream->fillSubGenerateStatus(StreamState::FINISHED);
    ASSERT_EQ(stream->generate_status_->status, StreamState::FINISHED);
}

// ============================================================================
// 8. StreamStateToString
// ============================================================================

TEST_F(GenerateStreamStateTest, testStreamStateToString) {
    ASSERT_EQ(StreamStateToString(StreamState::WAITING), "WAITING");
    ASSERT_EQ(StreamStateToString(StreamState::LOADING_CACHE), "LOADING_CACHE");
    ASSERT_EQ(StreamStateToString(StreamState::RUNNING), "RUNNING");
    ASSERT_EQ(StreamStateToString(StreamState::FINISHED), "FINISHED");
}

// ============================================================================
// 9. LoadInitiated event: Verify Decode mode cache load fix
// ============================================================================

TEST_F(GenerateStreamStateTest, testLoadInitiatedPreventsDuplicateInitKVBlock) {
    auto stream = createStream();
    ASSERT_EQ(stream->getStatus(), StreamState::WAITING);

    // Simulate DecodeRpcServer: call initKVBlock directly and set LoadInitiated
    auto& resource = stream->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    stream->reportEvent(StreamEvents::LoadInitiated);

    // FIFOScheduler calls moveToNext, should skip initKVBlock and asyncLoadCache
    auto new_state = stream->moveToNext();
    // Should stay in WAITING because CanRun is not set yet
    ASSERT_EQ(new_state, StreamState::WAITING);

    // Now simulate FIFOScheduler setting CanRun
    stream->reportEvent(StreamEvents::CanRun);
    new_state = stream->moveToNext();
    ASSERT_EQ(new_state, StreamState::RUNNING);
}

TEST_F(GenerateStreamStateTest, testLoadInitiatedSkipsAsyncLoadCache) {
    auto stream = createStream();
    ASSERT_EQ(stream->getStatus(), StreamState::WAITING);

    // Simulate DecodeRpcServer: only initKVBlock, no asyncLoadCache
    auto& resource = stream->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    stream->reportEvent(StreamEvents::LoadInitiated);

    // No allocator-owned load is in flight.
    ASSERT_FALSE(resource.allocator_load_context_);

    // moveToNext should not trigger asyncLoadCache because LoadInitiated is set
    stream->reportEvent(StreamEvents::CanRun);
    auto new_state = stream->moveToNext();
    ASSERT_EQ(new_state, StreamState::RUNNING);

    // Still no allocator load context.
    ASSERT_FALSE(resource.allocator_load_context_);
}

TEST_F(GenerateStreamStateTest, DeferredMediaWaitsForFinalKvReuseAndDoesNotStartComputeEarly) {
    auto  stream   = createStream({1, 2, 3, 4}, false, RoleType::PREFILL);
    auto& resource = stream->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    stream->reportEvent(StreamEvents::LoadInitiated);
    stream->setReuseLength(3);
    stream->generate_status_->status = StreamState::LOADING_CACHE;
    std::vector<int> seen;
    bool             ready                         = false;
    stream->generateInput()->prepare_prefill_media = [&](GenerateInput&, int reuse) -> ErrorResult<bool> {
        seen.push_back(reuse);
        return bool(ready);
    };
    // Cache completion may shrink reuse after the original match.
    stream->setReuseLength(1);
    ASSERT_EQ(stream->moveToNext(), StreamState::WAITING);
    EXPECT_TRUE(seen.empty());
    stream->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(stream->moveToNext(), StreamState::LOADING_CACHE);
    ASSERT_EQ(seen, std::vector<int>{1});
    ASSERT_EQ(stream->moveToNext(), StreamState::LOADING_CACHE);
    ready = true;
    ASSERT_EQ(stream->moveToNext(), StreamState::WAITING);
    stream->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
    EXPECT_EQ(seen, (std::vector<int>{1, 1, 1}));
}

TEST_F(GenerateStreamStateTest, testPrefillFallbackDecodeGrowsBlocksAfterContext) {
    auto stream = createStream({1, 2}, /*reuse_cache=*/false, RoleType::PREFILL);

    stream->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
    ASSERT_TRUE(stream->isContextStream());
    ASSERT_EQ(stream->curBlocksNum(), 1u);

    // PD fallback can continue decoding in the PREFILL role. The next decode
    // token crosses the two-token test block boundary and needs another column.
    stream->setIsContextStream(false);
    stream->setSeqLength(3);

    ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
    EXPECT_EQ(stream->curBlocksNum(), 2u);
}

TEST_F(GenerateStreamStateTest, testIncrementalAsyncAllocationTerminatesBeforeModelAndReleasesOnce) {
    using ::testing::_;
    using ::testing::Return;

    auto stream = createStream({1, 2}, /*reuse_cache=*/false, RoleType::PREFILL);
    stream->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
    ASSERT_EQ(stream->curBlocksNum(), 1u);

    const auto real_allocator = cache_manager_->coordinator_manager_;
    ASSERT_EQ(real_allocator->groupBlockPools().size(), 1u);
    const auto device_pool = real_allocator->groupBlockPools().front();
    ASSERT_NE(device_pool, nullptr);
    const auto& request_blocks = stream->streamCacheResource().kvCache().blocks(/*batch_id=*/0, "default");
    ASSERT_EQ(request_blocks.size(), 1u);
    const BlockIdxType request_block = request_blocks.front();
    ASSERT_EQ(device_pool->refCount(request_block), 1u);
    const size_t free_after_request_alloc = device_pool->freeBlocksNum();

    auto   async_context  = std::make_shared<MockAsyncContext>();
    auto   mock_allocator = std::make_shared<MockCoordinatorCacheManager>(init_config());
    size_t free_count     = 0;
    EXPECT_CALL(*mock_allocator, incrMalloc(_))
        .WillOnce(Return(MallocResult{/*success=*/true,
                                      /*reuse_len=*/0,
                                      /*match_cost_time_us=*/0,
                                      async_context}));
    EXPECT_CALL(*mock_allocator, free(_)).WillOnce([&](const FreeInfo& free_info) {
        ++free_count;
        real_allocator->free(free_info);
    });
    cache_manager_->coordinator_manager_ = mock_allocator;

    stream->setIsContextStream(false);
    stream->setSeqLength(3);
    tracked_abort_context = async_context.get();
    tracked_abort_count   = 0;

    // A model executor may only consume RUNNING streams. The state-machine
    // caller must make the unexpected incremental async result terminal first.
    size_t     model_entry_count     = 0;
    const auto run_model_if_eligible = [&]() {
        if (stream->getStatus() == StreamState::RUNNING) {
            ++model_entry_count;
        }
    };

    EXPECT_EQ(stream->moveToNext(), StreamState::FINISHED);
    run_model_if_eligible();
    EXPECT_TRUE(stream->isFinished());
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::MALLOC_FAILED);
    EXPECT_NE(stream->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(model_entry_count, 0u);
    EXPECT_EQ(tracked_abort_count, 1u);
    EXPECT_EQ(free_count, 1u);
    EXPECT_EQ(stream->curBlocksNum(), 0u);
    EXPECT_FALSE(device_pool->isAllocated(request_block));
    EXPECT_EQ(device_pool->freeBlocksNum(), free_after_request_alloc + 1);
    EXPECT_TRUE(stream->streamCacheResource().isResourceReleased());

    // Re-entering the terminal state and an explicit stream release are both
    // idempotent: neither the observer nor request blocks are released twice.
    EXPECT_EQ(stream->moveToNext(), StreamState::FINISHED);
    stream->releaseResource();
    EXPECT_EQ(tracked_abort_count, 1u);
    EXPECT_EQ(free_count, 1u);
    EXPECT_FALSE(device_pool->isAllocated(request_block));
    EXPECT_EQ(device_pool->freeBlocksNum(), free_after_request_alloc + 1);

    tracked_abort_context = nullptr;
    tracked_abort_count   = 0;
}

TEST_F(GenerateStreamStateTest, testNormalPathTriggersAsyncLoadCache) {
    // Create stream with reuse_cache enabled to trigger asyncLoadCache
    auto stream = createStream({1, 2, 3, 4, 5, 6}, /*reuse_cache=*/true);
    ASSERT_EQ(stream->getStatus(), StreamState::WAITING);

    // Normal path: moveToNext should trigger initKVBlock + asyncLoadCache
    auto new_state = stream->moveToNext();

    // Should transition to LOADING_CACHE if asyncLoadCache was initiated
    // or stay in WAITING if no connectors are available
    ASSERT_TRUE(new_state == StreamState::LOADING_CACHE || new_state == StreamState::WAITING);
}

TEST_F(GenerateStreamStateTest, AsyncRequestLifecycleEndsOnlyAtCommittedTerminal) {
    auto session = AsyncProfileSession::start(32);
    auto stream  = createStream();
    stream->reportError(ErrorCode::CANCELLED, "trace cancellation");
    EXPECT_NE(stream->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(stream->moveToNext(), StreamState::FINISHED);
    stream->moveToNext();
    stream.reset();
    const auto events = session->finish();
    size_t     roots = 0, cancelled = 0, released = 0;
    for (const auto& e : events) {
        if (e.record.path != "request")
            continue;
        roots += e.record.stage == "request_lifetime";
        cancelled += e.record.stage == "cancelled";
        released += e.record.stage == "released_without_terminal";
        EXPECT_FALSE(e.end_clipped);
    }
    EXPECT_EQ(roots, 1u);
    EXPECT_EQ(cancelled, 1u);
    EXPECT_EQ(released, 0u);
}

TEST_F(GenerateStreamStateTest, NestedExecutionClaimPreservesStepDuringConcurrentCancel) {
    auto  stream   = createStream({1, 2, 3, 4}, false, RoleType::DECODE);
    auto& resource = stream->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    ASSERT_EQ(stream->curBlocksNum(), 2u);
    stream->generate_status_->status = StreamState::RUNNING;

    ASSERT_TRUE(stream->beginExecutionStep(/*decode_publication_unit=*/0));
    stream->reportError(ErrorCode::CANCELLED, "cancel during scheduling");

    // Inner executor claim must succeed while the outer step claim is held,
    // without arming decode publication on the cancelled stream.
    ASSERT_TRUE(stream->beginExecutionStep(/*decode_publication_unit=*/4));
    EXPECT_EQ(resource.kvCache().decode_publication_unit, 0u);

    stream->moveToNext();
    EXPECT_TRUE(stream->isFinished());
    EXPECT_FALSE(resource.isResourceReleased());

    stream->endExecutionStep();
    EXPECT_FALSE(resource.isResourceReleased());

    stream->endExecutionStep();
    EXPECT_TRUE(resource.isResourceReleased());
}

TEST_F(GenerateStreamStateTest, CopyCannotBypassUnknownGpuWriterReleaseGuard) {
    auto orig = createStream({1, 2, 3, 4}, false, RoleType::DECODE);
    orig->generate_status_->status = StreamState::RUNNING;
    auto& resource = orig->streamCacheResource();
    ASSERT_TRUE(resource.initKVBlock().ok());
    const auto pool   = cache_manager_->coordinator_manager_->groupBlockPools().front();
    const auto blocks = resource.kvCache().blocks(0, "default");
    ASSERT_FALSE(blocks.empty());

    // Simulate a copy created before an unproven GPU writer fails native custody
    // (e.g. non-owner/missing manager). Clearing or releasing via the copy must
    // not drop the shared resources while the original retains the unknown writer.
    auto saved_manager = resource.resource_context_.cache_manager;
    auto copy = std::make_shared<NormalGenerateStream>(dynamic_cast<const NormalGenerateStream&>(*orig));
    std::shared_ptr<NormalGenerateStream> post_unknown_copy;
    auto cleanup       = std::shared_ptr<void>(nullptr, [&](void*) {
        resource.resource_context_.cache_manager = saved_manager;
        orig->async_bookkeeping_->unknown_gpu_use = false;
        orig->async_bookkeeping_->unknown_gpu_kv_frozen = false;
        orig->unknown_gpu_self_hold_.owner.reset();
        if (copy) {
            copy->unknown_gpu_self_hold_.owner.reset();
        }
        if (post_unknown_copy) {
            post_unknown_copy->unknown_gpu_self_hold_.owner.reset();
        }
        orig->releaseResource();
    });

    resource.resource_context_.cache_manager.reset();
    orig->retainUnknownGpuUse(orig);
    EXPECT_FALSE(orig->async_bookkeeping_->unknown_gpu_kv_frozen);
    ASSERT_TRUE(copy->async_bookkeeping_->unknown_gpu_use);
    EXPECT_EQ(orig->unknown_gpu_self_hold_.owner.get(), orig.get());
    EXPECT_EQ(copy->unknown_gpu_self_hold_.owner, nullptr);

    // Copying a stream after retainUnknownGpuUse must not copy orig's self-hold.
    post_unknown_copy = std::make_shared<NormalGenerateStream>(dynamic_cast<const NormalGenerateStream&>(*orig));
    EXPECT_EQ(post_unknown_copy->unknown_gpu_self_hold_.owner, nullptr);
    post_unknown_copy.reset();

    // A second copy also retaining an unknown GPU writer must keep both owners independently
    // without allocating or dropping orig under async_bookkeeping_->mu.
    copy->retainUnknownGpuUse(copy);
    ASSERT_TRUE(orig->async_bookkeeping_->unknown_gpu_use);
    EXPECT_EQ(orig->unknown_gpu_self_hold_.owner.get(), orig.get());
    EXPECT_EQ(copy->unknown_gpu_self_hold_.owner.get(), copy.get());

    copy->releaseResource();
    std::weak_ptr<GenerateStream> copy_weak = copy;
    copy.reset();
    EXPECT_FALSE(copy_weak.expired());
    if (auto held = copy_weak.lock()) {
        held->unknown_gpu_self_hold_.owner.reset();
    }
    EXPECT_TRUE(copy_weak.expired());
    EXPECT_FALSE(resource.isResourceReleased());
    for (auto block : blocks) {
        EXPECT_TRUE(pool->isAllocated(block));
    }

    cleanup.reset();
    EXPECT_TRUE(resource.isResourceReleased());
    for (auto block : blocks) {
        EXPECT_FALSE(pool->isAllocated(block));
    }
}
}  // namespace rtp_llm
