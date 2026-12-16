/**
 * MIT License
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */
#include "asu/cc/asu_store.cc"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "detail/types_helper.h"
#include "metrics_api.h"
#include "trans/device.h"

namespace {

struct CacheKeyHasher {
    std::size_t operator()(const kv::CacheKey& key) const
    {
        if (const auto* bytes = key.TryGetBinaryKey()) {
            return std::hash<std::string_view>{}(
                std::string_view(reinterpret_cast<const char*>(bytes->data()), bytes->size()));
        }
        return std::hash<std::string_view>{}(*key.TryGetStringKey());
    }
};

kv::MRHandle MakeTestMrHandle(std::uintptr_t value)
{
    return reinterpret_cast<kv::MRHandle>(value);
}

struct FakeKvClientState {
    std::vector<UC::AsuStore::Config> initConfigs;
    std::vector<kv::KvClientConfig> effectiveConfigs;
    std::vector<kv::KVBuffer> lastLoadEntries;
    std::vector<kv::KVBuffer> lastStoreEntries;
    std::vector<kv::MemoryRegion> registeredRegions;
    std::size_t registrationCalls{0};
    std::size_t shutdownCalls{0};
    std::function<kv::Status()> lastStoreWait;
    bool lastLoadHasPrerequisite{false};
    bool failRegistration{false};
    bool failInit{false};
    bool omitRegisteredHandle{false};
    bool throwRegistration{false};
    std::vector<std::string> queryNamespaces;
    std::vector<std::string> loadNamespaces;
    std::vector<std::string> storeNamespaces;
    kv::Status queryStatus{kv::Status::OK()};
    kv::Status submitStatus{kv::Status::OK()};
    kv::Status waitStatus{kv::Status::OK()};
    kv::Status taskStatus{kv::Status::OK()};
    std::optional<kv::QueryResult> queryResult;
    std::chrono::milliseconds queryDelay{0};
};

class FakeKvClient final : public kv::KvClient {
public:
    explicit FakeKvClient(std::shared_ptr<FakeKvClientState> state) : state_(std::move(state)) {}

    kv::Status Init(const kv::KvClientConfig& config) override
    {
        state_->effectiveConfigs.emplace_back(config);
        if (state_->failInit) { return NotInitialized(); }
        initialized_ = true;
        return kv::Status::OK();
    }

    kv::Status Shutdown() override
    {
        ++state_->shutdownCalls;
        initialized_ = false;
        return kv::Status::OK();
    }

    kv::Status QueryAsync(const std::vector<kv::CacheKey>& keys, kv::TaskId& taskId,
                          const kv::IoOptions& options = {}) override
    {
        if (!initialized_) { return NotInitialized(); }
        state_->queryNamespaces.emplace_back(options.kvns);
        if (!state_->queryStatus.ok()) { return state_->queryStatus; }
        if (state_->queryDelay.count() != 0) { std::this_thread::sleep_for(state_->queryDelay); }

        kv::TaskResult taskResult;
        taskResult.status = kv::Status::OK();
        taskResult.entryStatus.assign(keys.size(), kv::Status::OK());
        kv::QueryResult result;
        result.exists.clear();
        result.exists.reserve(keys.size());
        for (const auto& key : keys) { result.exists.emplace_back(storedKeys_.count(key) != 0); }
        result.prefixHitKeys = 0;
        for (auto exists : result.exists) {
            if (exists == 0) { break; }
            ++result.prefixHitKeys;
        }
        taskResult.queryResult = state_->queryResult ? *state_->queryResult : std::move(result);
        taskId = nextTaskId_++;
        taskResults_.emplace(taskId, std::move(taskResult));
        return kv::Status::OK();
    }

    kv::Status LoadAsync(const std::vector<kv::KVBuffer>& entries, kv::TaskId& taskId,
                         const kv::IoOptions& options = {}) override
    {
        state_->loadNamespaces.emplace_back(options.kvns);
        state_->lastLoadHasPrerequisite = static_cast<bool>(options.prerequisite);
        state_->lastLoadEntries = entries;
        return Submit(entries, taskId);
    }

    kv::Status StoreAsync(const std::vector<kv::KVBuffer>& entries, kv::TaskId& taskId,
                          const kv::IoOptions& options = {}) override
    {
        state_->storeNamespaces.emplace_back(options.kvns);
        state_->lastStoreWait = options.prerequisite;
        state_->lastStoreEntries = entries;
        for (const auto& entry : entries) { storedKeys_.emplace(entry.key); }
        return Submit(entries, taskId);
    }

    kv::Status DeleteAsync(const std::vector<kv::CacheKey>& keys, kv::TaskId& taskId,
                           const kv::IoOptions& = {}) override
    {
        for (const auto& key : keys) { storedKeys_.erase(key); }
        return Submit(keys.size(), taskId);
    }

    bool Check(kv::TaskId taskId) override
    {
        if (!initialized_) { return true; }
        auto iter = taskResults_.find(taskId);
        return iter == taskResults_.end() ||
               iter->second.status.code != kv::StatusCode::IN_PROGRESS;
    }

    kv::Status Wait(kv::TaskId taskId, std::uint64_t timeoutMs, kv::TaskResult& result) override
    {
        (void)timeoutMs;
        if (!initialized_) { return NotInitialized(); }
        if (!state_->waitStatus.ok()) { return state_->waitStatus; }

        auto iter = taskResults_.find(taskId);
        if (iter == taskResults_.end()) {
            return kv::Status::Error(kv::StatusCode::TASK_NOT_FOUND, "fake task not found");
        }

        result = iter->second;
        result.status = state_->taskStatus;
        taskResults_.erase(iter);
        return kv::Status::OK();
    }

    kv::Status RegisterRegions(const std::vector<kv::MemoryRegion>& regions,
                               std::vector<kv::RegisteredMemory>& registeredRegions) override
    {
        if (!initialized_) { return NotInitialized(); }
        ++state_->registrationCalls;
        if (state_->throwRegistration) { throw std::runtime_error("registration exception"); }
        if (state_->failRegistration) {
            return kv::Status::Error(kv::StatusCode::NOT_INITIALIZED,
                                     "injected registration failure");
        }
        registeredRegions.clear();
        registeredRegions.reserve(regions.size());
        state_->registeredRegions.insert(state_->registeredRegions.end(), regions.begin(),
                                         regions.end());
        for (std::size_t index = 0; index < regions.size(); ++index) {
            registeredRegions.emplace_back(
                kv::RegisteredMemory{regions[index], MakeTestMrHandle(nextMrHandle_++)});
        }
        if (state_->omitRegisteredHandle) { registeredRegions.clear(); }
        return kv::Status::OK();
    }

    kv::Status UnregisterRegions(const std::vector<kv::MRHandle>& handles) override
    {
        (void)handles;
        return kv::Status::OK();
    }

private:
    kv::Status Submit(const std::vector<kv::KVBuffer>& entries, kv::TaskId& taskId)
    {
        return Submit(entries.size(), taskId);
    }

    kv::Status Submit(std::size_t entryCount, kv::TaskId& taskId)
    {
        if (!initialized_) { return NotInitialized(); }
        if (!state_->submitStatus.ok()) { return state_->submitStatus; }

        taskId = nextTaskId_++;
        kv::TaskResult result;
        result.status = kv::Status::OK();
        result.entryStatus.assign(entryCount, kv::Status::OK());
        taskResults_.emplace(taskId, std::move(result));
        return kv::Status::OK();
    }

    static kv::Status NotInitialized()
    {
        return kv::Status::Error(kv::StatusCode::NOT_INITIALIZED,
                                 "fake ASU client is not initialized");
    }

    std::shared_ptr<FakeKvClientState> state_;
    bool initialized_{false};
    kv::TaskId nextTaskId_{1};
    std::uintptr_t nextMrHandle_{1};
    std::unordered_set<kv::CacheKey, CacheKeyHasher> storedKeys_;
    std::unordered_map<kv::TaskId, kv::TaskResult> taskResults_;
};

std::shared_ptr<FakeKvClientState> UseFakeClient(UC::AsuStore::AsuStore& store)
{
    auto state = std::make_shared<FakeKvClientState>();
    store.SetClientFactory([state](const UC::AsuStore::Config& config) {
        state->initConfigs.emplace_back(config);
        return std::make_unique<FakeKvClient>(state);
    });
    return state;
}

UC::Detail::Dictionary MakeBaseConfig()
{
    UC::Detail::Dictionary config;
    config.Set("asu_client_id", std::string{"asu-store-test"});
    config.Set("asu_name_prefix", std::string{"asu-store-test"});
    config.Set("asu_ports", std::vector<ssize_t>{12345});
    config.SetNumber("device_id", 0);
    config.SetNumber("tensor_size", std::size_t{64});
    config.SetNumber("shard_size", std::size_t{64});
    config.SetNumber("block_size", std::size_t{64});
    config.SetNumber("asu_wait_timeout_ms", std::uint64_t{1000});
    config.SetNumber("asu_query_timeout_ms", std::uint64_t{500});
    config.SetNumber("asu_client_max_inflight_tasks", std::uint64_t{16});
    config.SetNumber("asu_transport_max_inflight_tasks", std::uint64_t{16});
    config.Set("asu_trans_provider_backend", std::string{"fake"});
    config.Set("kv_ns_ids", std::vector<ssize_t>{100});
    return config;
}

UC::Detail::TaskDesc MakeTask(const UC::Detail::BlockId& block, void* addr)
{
    UC::Detail::TaskDesc task;
    task.brief = "asu-store-test";
    task.push_back(UC::Detail::Shard{block, 0, {addr}});
    return task;
}

void RegisterPersistentRanges(UC::Detail::Dictionary& config,
                              const std::vector<std::pair<void*, std::size_t>>& ranges)
{
    ASSERT_FALSE(ranges.empty());
    std::vector<ssize_t> addrs;
    std::vector<ssize_t> sizes;
    for (const auto& [addr, size] : ranges) {
        addrs.push_back(static_cast<ssize_t>(reinterpret_cast<std::uintptr_t>(addr)));
        sizes.push_back(static_cast<ssize_t>(size));
    }
    config.SetNumber("device_id", 0);
    config.Set("gpu_kv_buffer_addrs", addrs);
    config.Set("gpu_kv_buffer_sizes", sizes);
}

void ExpectLookupMiss(UC::StoreV1& store, const UC::Detail::BlockId& block)
{
    auto lookup = store.Lookup(&block, 1);
    ASSERT_TRUE(lookup.HasValue()) << lookup.Error().ToString();
    const std::vector<std::uint8_t> expected{0};
    ASSERT_EQ(lookup.Value(), expected);

    auto prefix = store.LookupOnPrefix(&block, 1);
    ASSERT_TRUE(prefix.HasValue()) << prefix.Error().ToString();
    ASSERT_EQ(prefix.Value(), -1);
}

void ExpectLoadDumpSmoke(UC::StoreV1& store, const UC::Detail::BlockId& block, void* buffer)
{
    auto dump = store.Dump(MakeTask(block, buffer));
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
    ASSERT_TRUE(store.Wait(dump.Value()).Success());

    auto load = store.Load(MakeTask(block, buffer));
    ASSERT_TRUE(load.HasValue()) << load.Error().ToString();
    ASSERT_TRUE(store.Wait(load.Value()).Success());
}

class AsuStoreMetricsTest : public testing::Test {
protected:
    void SetUp() override
    {
        UC::Metrics::SetUp();
        for (const auto* name :
             {"asu_lookup_requests_total", "asu_lookup_errors_total",
              "asu_lookup_query_blocks_total", "asu_lookup_hit_blocks_total",
              "asu_lookup_prefix_query_blocks_total", "asu_lookup_prefix_hit_blocks_total",
              "asu_lookup_timeout_fallback_total", "asu_load_requests_total",
              "asu_load_submit_errors_total", "asu_load_submitted_bytes_total",
              "asu_dump_requests_total", "asu_dump_submit_errors_total",
              "asu_dump_submitted_bytes_total", "asu_wait_requests_total", "asu_wait_errors_total",
              "asu_wait_timeouts_total"}) {
            UC::Metrics::CreateStats(name, "counter");
        }
        for (const auto* name : {"asu_lookup_duration_ms", "asu_load_submit_duration_ms",
                                 "asu_dump_submit_duration_ms", "asu_wait_duration_ms"}) {
            UC::Metrics::CreateStats(name, "histogram", {1, 10, 100, 1000, 10000});
        }
        state = UseFakeClient(store);
        config = MakeBaseConfig();
        config.Set("asu_ids", std::vector<ssize_t>{1001});
        RegisterPersistentRanges(config, {
                                             {buffer.data(), buffer.size()}
        });
        ASSERT_TRUE(store.Setup(config).Success());
        UC::Metrics::GetAllStatsAndClear();
    }

    void Read()
    {
        auto stats = UC::Metrics::GetAllStatsAndClear();
        counters = std::move(std::get<0>(stats));
        histograms = std::move(std::get<2>(stats));
    }

    double Count(const std::string& name) const
    {
        const auto it = counters.find(name);
        return it == counters.end() ? 0 : it->second;
    }

    std::uint64_t Samples(const std::string& name) const
    {
        const auto& buckets = histograms.at(name).bucketCounts;
        return std::accumulate(buckets.begin(), buckets.end(), std::uint64_t{0});
    }

    std::array<std::byte, kv::kAlignmentBytes> buffer{};
    UC::AsuStore::AsuStore store;
    std::shared_ptr<FakeKvClientState> state;
    UC::Detail::Dictionary config;
    std::array<UC::Detail::BlockId, 3> blocks{
        UC::Test::Detail::TypesHelper::MakeBlockId("a1b2c3d4e5f6789012345678901234ab"),
        UC::Test::Detail::TypesHelper::MakeBlockId("a1b2c3d4e5f6789012345678901234ac"),
        UC::Test::Detail::TypesHelper::MakeBlockId("a1b2c3d4e5f6789012345678901234ad")};
    std::unordered_map<std::string, double> counters;
    UC::Metrics::HistogramStatsMap histograms;
};

}  // namespace

TEST_F(AsuStoreMetricsTest, LookupCountsReturnedHitsAndPrefixSeparately)
{
    kv::QueryResult query;
    query.exists = {1, 0, 1};
    query.prefixHitKeys = 1;
    state->queryResult = query;
    state->queryDelay = std::chrono::milliseconds(6);
    auto lookup = store.Lookup(blocks.data(), blocks.size());
    ASSERT_TRUE(lookup.HasValue());
    EXPECT_EQ(lookup.Value(), query.exists);
    auto prefix = store.LookupOnPrefix(blocks.data(), blocks.size());
    ASSERT_TRUE(prefix.HasValue());
    EXPECT_EQ(prefix.Value(), 0);
    auto reverse = store.LookupOnReverse(blocks.data(), blocks.size());
    ASSERT_TRUE(reverse.HasValue());
    EXPECT_EQ(reverse.Value(), 2);
    Read();
    EXPECT_EQ(Count("asu_lookup_requests_total"), 3);
    EXPECT_EQ(Count("asu_lookup_errors_total"), 0);
    EXPECT_EQ(Count("asu_lookup_query_blocks_total"), 3);
    EXPECT_EQ(Count("asu_lookup_hit_blocks_total"), 2);
    EXPECT_EQ(Count("asu_lookup_prefix_query_blocks_total"), 3);
    EXPECT_EQ(Count("asu_lookup_prefix_hit_blocks_total"), 1);
    EXPECT_EQ(Count("asu_wait_requests_total"), 0);
    EXPECT_EQ(Samples("asu_lookup_duration_ms"), 3U);
    EXPECT_GE(histograms.at("asu_lookup_duration_ms").sum, 15.0);
}

TEST_F(AsuStoreMetricsTest, EmptyLookupsCountCallsWithoutInventingBlocks)
{
    ASSERT_TRUE(store.Lookup(nullptr, 0).HasValue());
    ASSERT_TRUE(store.LookupOnPrefix(nullptr, 0).HasValue());
    ASSERT_TRUE(store.LookupOnReverse(nullptr, 0).HasValue());
    Read();
    EXPECT_EQ(Count("asu_lookup_requests_total"), 3);
    EXPECT_EQ(Count("asu_lookup_query_blocks_total"), 0);
    EXPECT_EQ(Count("asu_lookup_prefix_query_blocks_total"), 0);
    EXPECT_EQ(Count("asu_lookup_errors_total"), 0);
    EXPECT_EQ(Samples("asu_lookup_duration_ms"), 3U);
}

TEST_F(AsuStoreMetricsTest, QuerySubmissionAndWaitTimeoutsCountReturnedMisses)
{
    for (bool timeoutAtSubmission : {true, false}) {
        state->queryStatus = timeoutAtSubmission
                                 ? kv::Status::Error(kv::StatusCode::TIMEOUT, "query timeout")
                                 : kv::Status::OK();
        state->waitStatus = timeoutAtSubmission
                                ? kv::Status::OK()
                                : kv::Status::Error(kv::StatusCode::TIMEOUT, "wait timeout");
        auto lookup = store.Lookup(blocks.data(), blocks.size());
        ASSERT_TRUE(lookup.HasValue());
        EXPECT_EQ(lookup.Value(), (std::vector<std::uint8_t>{0, 0, 0}));
        auto prefix = store.LookupOnPrefix(blocks.data(), blocks.size());
        ASSERT_TRUE(prefix.HasValue());
        EXPECT_EQ(prefix.Value(), -1);
        auto reverse = store.LookupOnReverse(blocks.data(), blocks.size());
        ASSERT_TRUE(reverse.HasValue());
        EXPECT_EQ(reverse.Value(), -1);
    }
    Read();
    EXPECT_EQ(Count("asu_lookup_requests_total"), 6);
    EXPECT_EQ(Count("asu_lookup_timeout_fallback_total"), 6);
    EXPECT_EQ(Count("asu_lookup_errors_total"), 0);
    EXPECT_EQ(Count("asu_lookup_query_blocks_total"), 6);
    EXPECT_EQ(Count("asu_lookup_prefix_query_blocks_total"), 6);
    EXPECT_EQ(Count("asu_lookup_hit_blocks_total"), 0);
    EXPECT_EQ(Count("asu_lookup_prefix_hit_blocks_total"), 0);
    EXPECT_EQ(Count("asu_wait_timeouts_total"), 0);
    EXPECT_EQ(Samples("asu_lookup_duration_ms"), 6U);
}

TEST_F(AsuStoreMetricsTest, QueryErrorsAndMalformedResultsDoNotCountNormalMisses)
{
    state->queryStatus = kv::Status::Error(kv::StatusCode::NOT_INITIALIZED, "query failed");
    EXPECT_FALSE(store.Lookup(blocks.data(), blocks.size()).HasValue());
    EXPECT_FALSE(store.LookupOnPrefix(blocks.data(), blocks.size()).HasValue());
    EXPECT_FALSE(store.LookupOnReverse(blocks.data(), blocks.size()).HasValue());
    state->queryStatus = kv::Status::OK();
    kv::QueryResult malformed;
    malformed.exists = {1};
    malformed.prefixHitKeys = 4;
    state->queryResult = malformed;
    EXPECT_FALSE(store.Lookup(blocks.data(), blocks.size()).HasValue());
    EXPECT_FALSE(store.LookupOnPrefix(blocks.data(), blocks.size()).HasValue());
    EXPECT_FALSE(store.LookupOnReverse(blocks.data(), blocks.size()).HasValue());
    Read();
    EXPECT_EQ(Count("asu_lookup_requests_total"), 6);
    EXPECT_EQ(Count("asu_lookup_errors_total"), 6);
    EXPECT_EQ(Count("asu_lookup_timeout_fallback_total"), 0);
    EXPECT_EQ(Count("asu_lookup_query_blocks_total"), 0);
    EXPECT_EQ(Count("asu_lookup_prefix_query_blocks_total"), 0);
    EXPECT_EQ(Count("asu_lookup_hit_blocks_total"), 0);
    EXPECT_EQ(Count("asu_lookup_prefix_hit_blocks_total"), 0);
    EXPECT_EQ(Samples("asu_lookup_duration_ms"), 6U);
}

TEST_F(AsuStoreMetricsTest, SubmissionsCountAllErrorsButOnlyAcceptedBytes)
{
    auto task = MakeTask(blocks[0], buffer.data());
    task.push_back(UC::Detail::Shard{blocks[1], 0, {buffer.data()}});
    ASSERT_TRUE(store.Load(task).HasValue());
    ASSERT_TRUE(store.Dump(task).HasValue());
    EXPECT_FALSE(store.Load(MakeTask(blocks[0], nullptr)).HasValue());
    EXPECT_FALSE(store.Dump(MakeTask(blocks[0], nullptr)).HasValue());
    state->submitStatus = kv::Status::Error(kv::StatusCode::RESOURCE_BUSY, "queue full");
    EXPECT_FALSE(store.Load(task).HasValue());
    EXPECT_FALSE(store.Dump(task).HasValue());
    Read();
    for (const auto* operation : {"load", "dump"}) {
        const auto prefix = std::string("asu_") + operation;
        EXPECT_EQ(Count(prefix + "_requests_total"), 3);
        EXPECT_EQ(Count(prefix + "_submit_errors_total"), 2);
        EXPECT_EQ(Count(prefix + "_submitted_bytes_total"), 2 * kv::kAlignmentBytes);
        EXPECT_EQ(Samples(prefix + "_submit_duration_ms"), 3U);
    }
    EXPECT_EQ(Count("asu_wait_requests_total"), 0);
}

TEST_F(AsuStoreMetricsTest, WaitCountsCallsTimeoutsAndTaskResultErrors)
{
    auto load = store.Load(MakeTask(blocks[0], buffer.data()));
    ASSERT_TRUE(load.HasValue());
    state->waitStatus = kv::Status::Error(kv::StatusCode::TIMEOUT, "wait timeout");
    EXPECT_EQ(store.Wait(load.Value()), UC::Status::Timeout());
    state->waitStatus = kv::Status::OK();
    EXPECT_TRUE(store.Wait(load.Value()).Success());
    EXPECT_EQ(store.Wait(load.Value()), UC::Status::NotFound());
    auto dump = store.Dump(MakeTask(blocks[0], buffer.data()));
    ASSERT_TRUE(dump.HasValue());
    state->taskStatus = kv::Status::Error(kv::StatusCode::PARTIAL_FAILED, "partial failure");
    EXPECT_TRUE(store.Wait(dump.Value()).Failure());
    Read();
    EXPECT_EQ(Count("asu_wait_requests_total"), 4);
    EXPECT_EQ(Count("asu_wait_errors_total"), 3);
    EXPECT_EQ(Count("asu_wait_timeouts_total"), 1);
    EXPECT_EQ(Samples("asu_wait_duration_ms"), 4U);
    EXPECT_EQ(Count("asu_load_submit_errors_total"), 0);
    EXPECT_EQ(Count("asu_dump_submit_errors_total"), 0);
    EXPECT_EQ(Count("asu_load_submitted_bytes_total"), kv::kAlignmentBytes);
    EXPECT_EQ(Count("asu_dump_submitted_bytes_total"), kv::kAlignmentBytes);
}

TEST_F(AsuStoreMetricsTest, DisabledStoreDoesNotEmitNativeSamplesWithActiveCollector)
{
    UC::AsuStore::AsuStore disabled;
    auto disabledState = UseFakeClient(disabled);
    config.Set("enable_metrics", false);
    ASSERT_TRUE(disabled.Setup(config).Success());
    disabledState->queryStatus = kv::Status::Error(kv::StatusCode::TIMEOUT, "query timeout");
    ASSERT_TRUE(disabled.Lookup(blocks.data(), blocks.size()).HasValue());
    ASSERT_TRUE(disabled.LookupOnPrefix(blocks.data(), blocks.size()).HasValue());
    ASSERT_TRUE(disabled.LookupOnReverse(blocks.data(), blocks.size()).HasValue());
    auto load = disabled.Load(MakeTask(blocks[0], buffer.data()));
    ASSERT_TRUE(load.HasValue());
    ASSERT_TRUE(disabled.Wait(load.Value()).Success());
    EXPECT_FALSE(disabled.Dump(MakeTask(blocks[0], nullptr)).HasValue());
    Read();
    for (const auto& [name, value] : counters) { EXPECT_NE(name.find("asu_"), 0U) << name; }
    for (const auto& [name, value] : histograms) { EXPECT_NE(name.find("asu_"), 0U) << name; }
    // A different enabled instance still publishes through the same collector.
    ASSERT_TRUE(store.Lookup(blocks.data(), blocks.size()).HasValue());
    Read();
    EXPECT_EQ(Count("asu_lookup_requests_total"), 1);
}

TEST(UCAsuStoreTest, DumpWrapsPrerequisiteEventInWaitCallback)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    std::array<std::byte, kv::kAlignmentBytes> buffer{};
    RegisterPersistentRanges(config, {
                                         {buffer.data(), buffer.size()}
    });
    ASSERT_TRUE(store.Setup(config).Success());
    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("a2b2c3d4e5f6789012345678901234ab");
    auto task = MakeTask(block, buffer.data());
    task.prerequisiteHandle = 123;
    auto dump = store.Dump(std::move(task));
    ASSERT_TRUE(dump.HasValue());
    EXPECT_TRUE(store.Wait(dump.Value()).Success());
    EXPECT_TRUE(static_cast<bool>(state->lastStoreWait));
}

TEST(UCAsuStoreTest, TransportModeRejectsMultipleAsus)
{
    UC::AsuStore::AsuStore store;
    auto config = MakeBaseConfig();
    config.Set("asu_mode", std::string{"transport"});
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1", "127.0.0.2"});
    config.Set("asu_ports", std::vector<ssize_t>{12345, 12346});
    config.Set("asu_ids", std::vector<ssize_t>{1001, 1002});

    auto status = store.Setup(config);
    ASSERT_TRUE(status.Failure());
}

TEST(UCAsuStoreTest, ParsesKvNamespaces)
{
    {
        UC::AsuStore::AsuStore store;
        auto state = UseFakeClient(store);
        auto config = MakeBaseConfig();
        config.Set("asu_ids", std::vector<ssize_t>{1001});
        ASSERT_TRUE(store.Setup(config).Success());
        ASSERT_FALSE(state->initConfigs.empty());
        EXPECT_EQ(state->initConfigs.back().kvNsIds, std::vector<std::uint32_t>{100U});
        auto transportConfig = UC::AsuStore::BuildTransportConfig(state->initConfigs.back(), 0);
        EXPECT_EQ(transportConfig.attrs.at("kv_ns_id"), "100");
    }

    const std::vector<std::pair<std::string, std::uint32_t>> cases{
        {"fa",                    100U},
        {"wa",                    101U},
        {"wa_with_trailing_text", 101U}
    };
    for (const auto& [suffix, expected] : cases) {
        UC::AsuStore::AsuStore store;
        auto state = UseFakeClient(store);
        auto config = MakeBaseConfig();
        config.Set("asu_ids", std::vector<ssize_t>{1001});
        config.Set("unique_id", std::string{"engine_fawa_"} + suffix);
        config.Set("kv_ns_ids", std::vector<ssize_t>{100, 101});
        ASSERT_TRUE(store.Setup(config).Success());
        ASSERT_FALSE(state->initConfigs.empty());
        EXPECT_EQ(state->initConfigs.back().kvNsIds, (std::vector<std::uint32_t>{100U, 101U}));
        auto transportConfig = UC::AsuStore::BuildTransportConfig(state->initConfigs.back(), 0);
        EXPECT_EQ(transportConfig.attrs.at("kv_ns_id"), std::to_string(expected));
        ASSERT_EQ(state->effectiveConfigs.size(), 1U);
        EXPECT_EQ(state->effectiveConfigs.front().transportConfigs.front().attrs.at("kv_ns_id"),
                  std::to_string(expected));
        const auto block =
            UC::Test::Detail::TypesHelper::MakeBlockId("a2b2c3d4e5f6789012345678901234ab");
        EXPECT_TRUE(store.Lookup(&block, 1).HasValue());
        EXPECT_EQ(state->queryNamespaces, std::vector<std::string>{""});
    }
}

TEST(UCAsuStoreTest, PropagatesWaitTimeout)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("asu_wait_timeout_ms", std::uint64_t{321});

    ASSERT_TRUE(store.Setup(config).Success());
    ASSERT_FALSE(state->initConfigs.empty());
    EXPECT_EQ(state->initConfigs.back().waitTimeoutMs, 321);

    auto asuClientConfig = UC::AsuStore::BuildKvClientConfig(state->initConfigs.back());
    EXPECT_EQ(asuClientConfig.defaultWaitTimeoutMs, 321);
    EXPECT_EQ(asuClientConfig.timeoutMs, 321);

    auto transportConfig = UC::AsuStore::BuildTransportConfig(state->initConfigs.back(), 0);
    EXPECT_EQ(transportConfig.timeoutMs, 321);
}

TEST(UCAsuStoreTest, RejectsZeroWaitTimeout)
{
    UC::AsuStore::AsuStore store;
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("asu_wait_timeout_ms", std::uint64_t{0});

    EXPECT_TRUE(store.Setup(config).Failure());
}

TEST(UCAsuStoreTest, ParsesQueryTimeout)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("asu_query_timeout_ms", std::uint64_t{321});

    ASSERT_TRUE(store.Setup(config).Success());
    ASSERT_FALSE(state->initConfigs.empty());
    EXPECT_EQ(state->initConfigs.back().queryTimeoutMs, 321);
}

TEST(UCAsuStoreTest, RejectsZeroQueryTimeout)
{
    UC::AsuStore::AsuStore store;
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("asu_query_timeout_ms", std::uint64_t{0});

    EXPECT_TRUE(store.Setup(config).Failure());
}

TEST(UCAsuStoreTest, PropagatesMaxErrorCountToTransport)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("asu_max_error_count", std::uint64_t{7});

    ASSERT_TRUE(store.Setup(config).Success());
    ASSERT_FALSE(state->initConfigs.empty());
    EXPECT_EQ(state->initConfigs.back().maxErrorCount, std::uint64_t{7});

    auto transportConfig = UC::AsuStore::BuildTransportConfig(state->initConfigs.back(), 0);
    EXPECT_EQ(transportConfig.maxErrorCount, std::uint32_t{7});
}

TEST(UCAsuStoreTest, PropagatesSeparateMaxInflightTasks)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("asu_client_max_inflight_tasks", std::uint64_t{17});
    config.Set("asu_use_batch_io_for_single_key", false);
    config.SetNumber("asu_transport_max_inflight_tasks", std::uint64_t{23});
    config.SetNumber("asu_completion_poll_spin_limit", std::uint64_t{19});

    ASSERT_TRUE(store.Setup(config).Success());
    ASSERT_FALSE(state->initConfigs.empty());

    const auto asuConfig = UC::AsuStore::BuildKvClientConfig(state->initConfigs.back());
    EXPECT_EQ(asuConfig.maxInflightTasks, std::uint32_t{17});
    EXPECT_FALSE(asuConfig.useBatchIoForSingleKey);
    ASSERT_EQ(asuConfig.transportConfigs.size(), std::size_t{1});
    EXPECT_EQ(asuConfig.transportConfigs.front().maxInflightTasks, std::uint32_t{23});
    EXPECT_EQ(asuConfig.transportConfigs.front().completionPollSpinLimit, std::size_t{19});
}

TEST(UCAsuStoreTest, FakeProviderPreservesConfiguredSc)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("asu_trans_provider_backend", std::string{"fake"});
    config.Set("asu_sc", false);

    ASSERT_TRUE(store.Setup(config).Success());
    ASSERT_FALSE(state->initConfigs.empty());

    const auto transportConfig = UC::AsuStore::BuildTransportConfig(state->initConfigs.back(), 0);
    EXPECT_EQ(transportConfig.attrs.at("sc"), "false");
}

TEST(UCAsuStoreTest, PropagatesFakeBackendWorkerThreads)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("asu_trans_provider_backend", std::string{"fake"});
    config.SetNumber("asu_fake_backend_worker_threads", std::uint64_t{8});

    ASSERT_TRUE(store.Setup(config).Success());
    ASSERT_FALSE(state->initConfigs.empty());

    const auto transportConfig = UC::AsuStore::BuildTransportConfig(state->initConfigs.back(), 0);
    EXPECT_EQ(transportConfig.attrs.at("fake_backend.worker_threads"), "8");
    EXPECT_EQ(transportConfig.attrs.at("fake_backend.complete_immediately"), "false");
}

TEST(UCAsuStoreTest, ConvertsFakeBackendLatencyToMicroseconds)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("asu_trans_provider_backend", std::string{"fake"});
    config.SetNumber("asu_fake_backend_latency_ms", std::uint64_t{2});

    ASSERT_TRUE(store.Setup(config).Success());
    ASSERT_FALSE(state->initConfigs.empty());

    const auto transportConfig = UC::AsuStore::BuildTransportConfig(state->initConfigs.back(), 0);
    EXPECT_EQ(transportConfig.attrs.at("fake_backend.latency_us"), "2000");
}

TEST(UCAsuStoreTest, PropagatesFakeBackendCompleteImmediately)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("asu_trans_provider_backend", std::string{"fake"});
    config.Set("asu_fake_backend_complete_immediately", true);

    ASSERT_TRUE(store.Setup(config).Success());
    ASSERT_FALSE(state->initConfigs.empty());

    const auto transportConfig = UC::AsuStore::BuildTransportConfig(state->initConfigs.back(), 0);
    EXPECT_EQ(transportConfig.attrs.at("fake_backend.complete_immediately"), "true");
}

TEST(UCAsuStoreTest, RejectsMissingKvNamespaces)
{
    UC::AsuStore::AsuStore store;
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("kv_ns_ids", std::vector<ssize_t>{});

    EXPECT_TRUE(store.Setup(config).Failure());
}

TEST(UCAsuStoreTest, RejectsUnexpectedKvNamespaceCount)
{
    UC::AsuStore::AsuStore store;
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("kv_ns_ids", std::vector<ssize_t>{100, 101});

    EXPECT_TRUE(store.Setup(config).Failure());
}

TEST(UCAsuStoreTest, RejectsInvalidAsuIds)
{
    for (const auto& asuIds : std::vector<std::vector<ssize_t>>{
             {-1},
             {1001, 1001}
    }) {
        UC::AsuStore::AsuStore store;
        auto config = MakeBaseConfig();
        config.Set("asu_ids", asuIds);

        EXPECT_TRUE(store.Setup(config).Failure());
    }
}

TEST(UCAsuStoreTest, RejectsInvalidAsuPorts)
{
    for (auto port : {ssize_t{-1}, ssize_t{0}, ssize_t{65536}}) {
        UC::AsuStore::AsuStore store;
        auto config = MakeBaseConfig();
        config.Set("asu_ids", std::vector<ssize_t>{1001});
        config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
        config.Set("asu_ports", std::vector<ssize_t>{port});

        EXPECT_TRUE(store.Setup(config).Failure());
    }
}

TEST(UCAsuStoreTest, RejectsMismatchedAsuPorts)
{
    UC::AsuStore::AsuStore store;
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001, 1002});
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1", "127.0.0.2"});
    config.Set("asu_ports", std::vector<ssize_t>{12345});

    EXPECT_TRUE(store.Setup(config).Failure());
}

TEST(UCAsuStoreTest, ParsesSharedProviderMode)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001, 1002});
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1", "127.0.0.2"});
    config.Set("asu_ports", std::vector<ssize_t>{12345, 12346});
    config.SetNumber("asu_shared_provider", 1);

    ASSERT_TRUE(store.Setup(config).Success());
    ASSERT_FALSE(state->initConfigs.empty());
    EXPECT_EQ(state->initConfigs.back().sharedProviderMode, 1);
    const auto asuConfig = UC::AsuStore::BuildKvClientConfig(state->initConfigs.back());
    EXPECT_EQ(asuConfig.sharedProviderMode, kv::SharedProviderMode::SHARED);
    ASSERT_EQ(asuConfig.transportConfigs.size(), std::size_t{2});
    EXPECT_EQ(asuConfig.transportConfigs[0].nodeId, kv::NodeId{1001});
    EXPECT_EQ(asuConfig.transportConfigs[0].endpoints[0].ip, "127.0.0.1");
    EXPECT_EQ(asuConfig.transportConfigs[0].endpoints[0].port, std::uint16_t{12345});
    EXPECT_EQ(asuConfig.transportConfigs[1].nodeId, kv::NodeId{1002});
    EXPECT_EQ(asuConfig.transportConfigs[1].endpoints[0].ip, "127.0.0.2");
    EXPECT_EQ(asuConfig.transportConfigs[1].endpoints[0].port, std::uint16_t{12346});
}

TEST(UCAsuStoreTest, RejectsInvalidSharedProviderMode)
{
    UC::AsuStore::AsuStore store;
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("asu_shared_provider", 2);

    EXPECT_TRUE(store.Setup(config).Failure());
}

TEST(UCAsuStoreTest, RejectsAsuIntegerOverflow)
{
    {
        UC::AsuStore::AsuStore store;
        auto config = MakeBaseConfig();
        config.Set("asu_ids", std::vector<ssize_t>{1001});
        config.SetNumber("asu_max_error_count", std::uint64_t{0});

        EXPECT_TRUE(store.Setup(config).Failure());
    }
    {
        UC::AsuStore::AsuStore store;
        auto config = MakeBaseConfig();
        config.Set("asu_ids", std::vector<ssize_t>{1001});
        config.SetNumber("asu_max_error_count",
                         std::uint64_t{std::numeric_limits<std::uint32_t>::max()} + 1);

        EXPECT_TRUE(store.Setup(config).Failure());
    }
    {
        UC::AsuStore::AsuStore store;
        auto config = MakeBaseConfig();
        config.Set("asu_ids", std::vector<ssize_t>{1001});
        config.SetNumber("asu_client_max_inflight_tasks",
                         std::uint64_t{std::numeric_limits<std::uint32_t>::max()} + 1);

        EXPECT_TRUE(store.Setup(config).Failure());
    }
    {
        UC::AsuStore::AsuStore store;
        auto config = MakeBaseConfig();
        config.Set("asu_ids", std::vector<ssize_t>{1001});
        config.SetNumber("asu_transport_max_inflight_tasks",
                         std::uint64_t{std::numeric_limits<std::uint32_t>::max()} + 1);

        EXPECT_TRUE(store.Setup(config).Failure());
    }
    {
        UC::AsuStore::AsuStore store;
        auto config = MakeBaseConfig();
        config.Set("asu_ids", std::vector<ssize_t>{1001});
        config.SetNumber("block_size",
                         std::uint64_t{std::numeric_limits<std::uint32_t>::max()} + 1);

        EXPECT_TRUE(store.Setup(config).Failure());
    }
}

TEST(UCAsuStoreTest, SchedulerTransportsUseDeviceZero)
{
    const std::vector<std::string> backends{"aicpu", "aiv", "fake"};
    for (const auto& backend : backends) {
        UC::AsuStore::AsuStore store;
        auto state = UseFakeClient(store);
        auto config = MakeBaseConfig();
        config.Set("asu_ids", std::vector<ssize_t>{1001});
        config.Set("asu_trans_provider_backend", backend);
        config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
        config.Set("asu_aicpu_hcomm_protocol", std::string{"ubg"});
        config.Set("asu_aicpu_local_addrs", std::vector<std::string>{"127.0.0.2"});
        config.SetNumber("device_id", -1);

        ASSERT_TRUE(store.Setup(config).Success());
        ASSERT_FALSE(state->initConfigs.empty());
        EXPECT_EQ(state->initConfigs.back().deviceId, -1);
        const auto transportConfig =
            UC::AsuStore::BuildTransportConfig(state->initConfigs.back(), 0);
        EXPECT_EQ(transportConfig.deviceId, 0);
    }
}

TEST(UCAsuStoreTest, PropagatesKvNamespaceToEveryTransport)
{
    UC::AsuStore::Config config;
    config.asuIds = {1001, 1002};
    config.kvNsIds = {100};
    config.deviceId = 3;
    config.localIp = "192.168.0.3";
    config.transProviderType = kv::TransProviderType::FAKE;

    for (std::size_t index = 0; index < config.asuIds.size(); ++index) {
        auto transportConfig = UC::AsuStore::BuildTransportConfig(config, index);
        EXPECT_EQ(transportConfig.deviceId, 3);
        EXPECT_EQ(transportConfig.attrs.at("localIp"), "192.168.0.3");
        auto iter = transportConfig.attrs.find("kv_ns_id");
        ASSERT_NE(iter, transportConfig.attrs.end());
        EXPECT_EQ(iter->second, "100");
    }
}

TEST(UCAsuStoreTest, SchedulerUsesNegativeDeviceId)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("device_id", -1);

    ASSERT_TRUE(store.Setup(config).Success());
    ASSERT_FALSE(state->initConfigs.empty());
    EXPECT_EQ(state->initConfigs.back().deviceId, -1);
}

TEST(UCAsuStoreTest, WorkerUsesLocalRankDeviceId)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("device_id", 2);

    ASSERT_TRUE(store.Setup(config).Success());
    ASSERT_FALSE(state->initConfigs.empty());
    EXPECT_EQ(state->initConfigs.back().deviceId, 2);
    EXPECT_EQ(state->registrationCalls, std::size_t{0});
}

TEST(UCAsuStoreTest, TransportModeSmoke)
{
    UC::AsuStore::AsuStore store;
    UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_mode", std::string{"transport"});
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    std::array<std::byte, kv::kAlignmentBytes> buffer{};
    RegisterPersistentRanges(config, {
                                         {buffer.data(), buffer.size()}
    });
    ASSERT_TRUE(store.Setup(config).Success());

    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("a1b2c3d4e5f6789012345678901234ab");
    ExpectLookupMiss(store, block);
    ExpectLoadDumpSmoke(store, block, buffer.data());
}

TEST(UCAsuStoreTest, ClientModeSmoke)
{
    UC::AsuStore::AsuStore store;
    UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1", "127.0.0.2"});
    config.Set("asu_ports", std::vector<ssize_t>{12345, 12346});
    config.Set("asu_ids", std::vector<ssize_t>{1001, 1002});
    std::array<std::byte, kv::kAlignmentBytes> buffer{};
    RegisterPersistentRanges(config, {
                                         {buffer.data(), buffer.size()}
    });
    ASSERT_TRUE(store.Setup(config).Success());

    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("b1b2c3d4e5f6789012345678901234ab");
    ExpectLookupMiss(store, block);
    ExpectLoadDumpSmoke(store, block, buffer.data());
}

TEST(UCAsuStoreTest, AllowsQueryOnlyConfigWithoutTensorSizes)
{
    UC::AsuStore::AsuStore store;
    UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.SetNumber("tensor_size", std::size_t{0});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("device_id", -1);

    auto status = store.Setup(config);
    ASSERT_TRUE(status.Success()) << status.ToString();

    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("c1b2c3d4e5f6789012345678901234ab");
    ExpectLookupMiss(store, block);
}

TEST(UCAsuStoreTest, SchedulerSkipsTransferLayoutValidation)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("device_id", -1);
    config.Set("tensor_layout", std::string{"gqa"});
    config.SetNumber("tensor_size", std::size_t{0});
    config.Set("tensor_size_list", std::vector<ssize_t>{16});

    auto status = store.Setup(config);
    ASSERT_TRUE(status.Success()) << status.ToString();
    ASSERT_FALSE(state->initConfigs.empty());
    EXPECT_EQ(state->initConfigs.back().deviceId, -1);
    ASSERT_EQ(state->initConfigs.back().tensorSizes.size(), std::size_t{1});
    EXPECT_EQ(state->initConfigs.back().tensorSizes[0], std::size_t{16});
}

TEST(UCAsuStoreTest, WorkerRequiresTensorSizes)
{
    UC::AsuStore::AsuStore store;
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("device_id", 0);
    config.SetNumber("tensor_size", std::size_t{0});

    auto status = store.Setup(config);
    ASSERT_TRUE(status.Failure());
}
TEST(UCAsuStoreTest, UsesPersistentRegionHandleBeforeSubmitAndKeepsItAfterWait)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    std::array<std::byte, kv::kAlignmentBytes> buffer{};
    RegisterPersistentRanges(config, {
                                         {buffer.data(), buffer.size()}
    });
    ASSERT_TRUE(store.Setup(config).Success());
    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("a2b2c3d4e5f6789012345678901234ab");
    auto dump = store.Dump(MakeTask(block, buffer.data()));
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();

    ASSERT_EQ(state->lastStoreEntries.size(), std::size_t{1});
    ASSERT_EQ(state->registeredRegions.size(), std::size_t{1});
    EXPECT_NE(state->lastStoreEntries[0].buffer.handle, kv::kInvalidMRHandle);
    ASSERT_TRUE(store.Wait(dump.Value()).Success());
}

TEST(UCAsuStoreTest, PersistentRegionHandleIsSharedByEntriesAndNotReleasedPerTask)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("tensor_size", std::size_t{0});
    config.Set("tensor_size_list", std::vector<ssize_t>{64, 64});
    config.SetNumber("shard_size", std::size_t{128});
    config.SetNumber("block_size", std::size_t{128});
    std::array<std::byte, kv::kAlignmentBytes * 2> buffer{};
    RegisterPersistentRanges(config, {
                                         {buffer.data(), buffer.size()}
    });
    ASSERT_TRUE(store.Setup(config).Success());
    ASSERT_EQ(state->registeredRegions.size(), std::size_t{1});

    UC::Detail::TaskDesc task;
    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("c2b2c3d4e5f6789012345678901234ab");
    task.push_back(UC::Detail::Shard{
        block, 0, {buffer.data(), buffer.data() + kv::kAlignmentBytes}
    });

    auto dump = store.Dump(std::move(task));
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
    ASSERT_EQ(state->registeredRegions.size(), std::size_t{1});
    ASSERT_EQ(state->lastStoreEntries.size(), std::size_t{2});
    const auto sharedHandle = state->lastStoreEntries[0].buffer.handle;
    EXPECT_NE(sharedHandle, kv::kInvalidMRHandle);
    EXPECT_EQ(state->lastStoreEntries[1].buffer.handle, sharedHandle);

    ASSERT_TRUE(store.Wait(dump.Value()).Success());
}

TEST(UCAsuStoreTest, ResolvesEachEntryToItsContainingPersistentRegion)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("tensor_size", std::size_t{0});
    config.Set("tensor_size_list", std::vector<ssize_t>{64, 64});
    config.SetNumber("shard_size", std::size_t{128});
    config.SetNumber("block_size", std::size_t{128});
    std::array<std::byte, kv::kAlignmentBytes> firstBuffer{};
    std::array<std::byte, kv::kAlignmentBytes> secondBuffer{};
    RegisterPersistentRanges(config, {
                                         {firstBuffer.data(),  firstBuffer.size() },
                                         {secondBuffer.data(), secondBuffer.size()}
    });
    ASSERT_TRUE(store.Setup(config).Success());

    UC::Detail::TaskDesc task;
    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("d2b2c3d4e5f6789012345678901234ab");
    task.push_back(UC::Detail::Shard{
        block, 0, {firstBuffer.data(), secondBuffer.data()}
    });

    auto dump = store.Dump(std::move(task));
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
    ASSERT_EQ(state->registeredRegions.size(), std::size_t{2});
    ASSERT_EQ(state->lastStoreEntries.size(), std::size_t{2});
    EXPECT_NE(state->lastStoreEntries[0].buffer.handle, state->lastStoreEntries[1].buffer.handle);
}

TEST(UCAsuStoreTest, SkipsHybridNullColumnsWithoutChangingOffsets)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    constexpr auto alignment = kv::kAlignmentBytes;
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("tensor_layout", std::string{"hma"});
    config.SetNumber("tensor_size", std::size_t{0});
    config.Set("tensor_size_list", std::vector<ssize_t>{alignment, 2 * alignment, 3 * alignment});
    config.SetNumber("shard_size", 6 * alignment);
    config.SetNumber("block_size", 12 * alignment);
    std::array<std::byte, 3 * alignment> buffer{};
    RegisterPersistentRanges(config, {
                                         {buffer.data(), buffer.size()}
    });
    ASSERT_TRUE(store.Setup(config).Success());
    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("e1b2c3d4e5f6789012345678901234ab");

    // Exercise leading, middle and trailing holes, including GLM's [main, 0].
    for (const auto& columns : std::vector<std::vector<void*>>{
             {buffer.data(), nullptr,       buffer.data()},
             {nullptr,       buffer.data(), nullptr      },
             {buffer.data(), nullptr,       nullptr      }
    }) {
        UC::Detail::TaskDesc task;
        task.push_back(UC::Detail::Shard{block, 1, columns});
        auto dump = store.Dump(task);
        ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
        ASSERT_TRUE(store.Wait(dump.Value()).Success());
        auto load = store.Load(task);
        ASSERT_TRUE(load.HasValue()) << load.Error().ToString();
        ASSERT_TRUE(store.Wait(load.Value()).Success());
        for (const auto* entries : {&state->lastStoreEntries, &state->lastLoadEntries}) {
            std::size_t entryIndex = 0;
            std::size_t offset = 6 * alignment;
            for (std::size_t column = 0; column < columns.size(); ++column) {
                const auto size = (column + 1) * alignment;
                if (columns[column] != nullptr) {
                    ASSERT_LT(entryIndex, entries->size());
                    const auto& entry = (*entries)[entryIndex++];
                    EXPECT_EQ(entry.buffer.region.addr,
                              reinterpret_cast<std::uint64_t>(buffer.data()));
                    EXPECT_EQ(entry.buffer.region.size, size);
                    EXPECT_EQ(entry.offset, offset);
                    EXPECT_NE(entry.buffer.handle, kv::kInvalidMRHandle);
                }
                offset += size;
            }
            EXPECT_EQ(entries->size(), entryIndex);
        }
    }

    UC::Detail::TaskDesc emptyColumns;
    emptyColumns.push_back(UC::Detail::Shard{
        block, 1, {nullptr, nullptr, nullptr}
    });
    EXPECT_FALSE(store.Dump(emptyColumns).HasValue());
    EXPECT_FALSE(store.Load(emptyColumns).HasValue());

    std::array<std::byte, alignment> unregistered{};
    UC::Detail::TaskDesc invalid;
    invalid.push_back(UC::Detail::Shard{
        block, 1, {unregistered.data(), nullptr, nullptr}
    });
    EXPECT_FALSE(store.Dump(invalid).HasValue());
    EXPECT_FALSE(store.Load(invalid).HasValue());
}

TEST(UCAsuStoreTest, LookupOnPrefixReturnsLastContiguousHit)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1", "127.0.0.2"});
    config.Set("asu_ports", std::vector<ssize_t>{12345, 12346});
    config.Set("asu_ids", std::vector<ssize_t>{1001, 1002});
    std::array<std::byte, kv::kAlignmentBytes> buffer{};
    RegisterPersistentRanges(config, {
                                         {buffer.data(), buffer.size()}
    });
    ASSERT_TRUE(store.Setup(config).Success());
    std::vector<UC::Detail::BlockId> blocks{
        UC::Test::Detail::TypesHelper::MakeBlockId("e1b2c3d4e5f6789012345678901234ab"),
        UC::Test::Detail::TypesHelper::MakeBlockId("f1b2c3d4e5f6789012345678901234ab"),
    };
    auto dump = store.Dump(MakeTask(blocks[0], buffer.data()));
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
    ASSERT_TRUE(store.Wait(dump.Value()).Success());

    auto prefix = store.LookupOnPrefix(blocks.data(), blocks.size());
    ASSERT_TRUE(prefix.HasValue()) << prefix.Error().ToString();
    ASSERT_EQ(prefix.Value(), 0);
}

TEST(UCAsuStoreTest, LookupOnReverseReturnsRightmostHit)
{
    UC::AsuStore::AsuStore store;
    UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    std::array<std::byte, kv::kAlignmentBytes> buffer{};
    RegisterPersistentRanges(config, {
                                         {buffer.data(), buffer.size()}
    });
    ASSERT_TRUE(store.Setup(config).Success());
    std::vector<UC::Detail::BlockId> blocks{
        UC::Test::Detail::TypesHelper::MakeBlockId("e1b2c3d4e5f6789012345678901234ab"),
        UC::Test::Detail::TypesHelper::MakeBlockId("f1b2c3d4e5f6789012345678901234ab"),
        UC::Test::Detail::TypesHelper::MakeBlockId("a1b2c3d4e5f6789012345678901234ab"),
    };
    auto dump = store.Dump(MakeTask(blocks[1], buffer.data()));
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
    ASSERT_TRUE(store.Wait(dump.Value()).Success());

    auto reverse = store.LookupOnReverse(blocks.data(), blocks.size());
    ASSERT_TRUE(reverse.HasValue()) << reverse.Error().ToString();
    ASSERT_EQ(reverse.Value(), 1);
}

TEST(UCAsuStoreTest, ClientModeConfigPathSmoke)
{
    constexpr const char* kConfigPath = "asu_store_client_config_path_test.conf";
    {
        std::ofstream configFile{kConfigPath};
        ASSERT_TRUE(configFile.is_open());
        configFile << "clientId=asu-store-test\n";
        configFile << "transport.asuIds=1001,1002\n";
        configFile << "wait_timeout_ms=1000\n";
    }

    UC::AsuStore::AsuStore store;
    UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_trans_provider_backend", std::string{"aicpu"});
    config.Set("asu_config_path", std::string{kConfigPath});
    std::array<std::byte, kv::kAlignmentBytes> buffer{};
    RegisterPersistentRanges(config, {
                                         {buffer.data(), buffer.size()}
    });
    auto setupStatus = store.Setup(config);
    std::remove(kConfigPath);
    ASSERT_TRUE(setupStatus.Success()) << setupStatus.ToString();

    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("c1b2c3d4e5f6789012345678901234ab");
    ExpectLookupMiss(store, block);
    ExpectLoadDumpSmoke(store, block, buffer.data());
}

TEST(UCAsuStoreTest, TransportModeConfigPathSmoke)
{
    constexpr const char* kConfigPath = "asu_store_transport_config_path_test.conf";
    {
        std::ofstream configFile{kConfigPath};
        ASSERT_TRUE(configFile.is_open());
        configFile << "nodeId=1001\n";
        configFile << "nodeName=asu-store-test\n";
        configFile << "endpoint=127.0.0.1:12345:tcp\n";
        configFile << "maxInflightTasks=16\n";
    }

    UC::AsuStore::AsuStore store;
    UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_trans_provider_backend", std::string{"aicpu"});
    config.Set("asu_mode", std::string{"transport"});
    config.Set("asu_config_path", std::string{kConfigPath});
    std::array<std::byte, kv::kAlignmentBytes> buffer{};
    RegisterPersistentRanges(config, {
                                         {buffer.data(), buffer.size()}
    });
    auto setupStatus = store.Setup(config);
    std::remove(kConfigPath);
    ASSERT_TRUE(setupStatus.Success()) << setupStatus.ToString();

    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("d1b2c3d4e5f6789012345678901234ab");
    ExpectLookupMiss(store, block);
    ExpectLoadDumpSmoke(store, block, buffer.data());
}

TEST(UCAsuStoreTest, RejectsOddMultiTensorLayout)
{
    UC::AsuStore::AsuStore store;
    auto config = MakeBaseConfig();
    config.Set("asu_mode", std::string{"transport"});
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("tensor_layout", std::string{"gqa"});
    config.SetNumber("tensor_size", std::size_t{0});
    config.Set("tensor_size_list", std::vector<ssize_t>{16, 16, 16});
    config.SetNumber("shard_size", std::size_t{48});
    config.SetNumber("block_size", std::size_t{48});

    auto status = store.Setup(config);
    ASSERT_TRUE(status.Failure());
}

TEST(UCAsuStoreTest, UsesNonLayerwiseMlaTensorOffsets)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_mode", std::string{"transport"});
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("tensor_layout", std::string{"mla"});
    config.SetNumber("tensor_size", std::size_t{0});
    config.Set("tensor_size_list", std::vector<ssize_t>{100, 120, 140});
    config.SetNumber("shard_size", std::size_t{360});
    config.SetNumber("block_size", std::size_t{360});

    std::array<std::byte, kv::kAlignmentBytes> first{};
    std::array<std::byte, kv::kAlignmentBytes> second{};
    std::array<std::byte, kv::kAlignmentBytes> third{};
    RegisterPersistentRanges(config, {
                                         {first.data(),  first.size() },
                                         {second.data(), second.size()},
                                         {third.data(),  third.size() }
    });
    auto status = store.Setup(config);
    ASSERT_TRUE(status.Success()) << status.ToString();
    ASSERT_FALSE(state->initConfigs.empty());
    ASSERT_EQ(state->initConfigs.back().tensorSizes.size(), std::size_t{3});
    EXPECT_EQ(state->initConfigs.back().tensorSizes[0], std::size_t{512});
    EXPECT_EQ(state->initConfigs.back().tensorSizes[1], std::size_t{512});
    EXPECT_EQ(state->initConfigs.back().tensorSizes[2], std::size_t{512});

    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("d1b2c3d4e5f6789012345678901234ab");
    UC::Detail::TaskDesc task;
    task.brief = "asu-store-test";
    task.push_back(UC::Detail::Shard{
        block, 0, {first.data(), second.data(), third.data()}
    });

    auto dump = store.Dump(task);
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
    ASSERT_EQ(state->lastStoreEntries.size(), 3);
    EXPECT_EQ(state->lastStoreEntries[0].buffer.region.size, std::size_t{512});
    EXPECT_EQ(state->lastStoreEntries[0].offset, std::uint32_t{0});
    EXPECT_EQ(state->lastStoreEntries[1].buffer.region.size, std::size_t{512});
    EXPECT_EQ(state->lastStoreEntries[1].offset, std::uint32_t{512});
    EXPECT_EQ(state->lastStoreEntries[2].buffer.region.size, std::size_t{512});
    EXPECT_EQ(state->lastStoreEntries[2].offset, std::uint32_t{1024});
}

TEST(UCAsuStoreTest, UsesHmaTensorOffsetsInConnectorOrder)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_mode", std::string{"transport"});
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("tensor_layout", std::string{"hma"});
    config.SetNumber("tensor_size", std::size_t{0});
    config.Set("tensor_size_list", std::vector<ssize_t>{100, 200, 300});
    config.SetNumber("shard_size", std::size_t{600});
    config.SetNumber("block_size", std::size_t{600});

    std::array<std::array<std::byte, 512>, 3> buffers{};
    RegisterPersistentRanges(config, {
                                         {buffers[0].data(), buffers[0].size()},
                                         {buffers[1].data(), buffers[1].size()},
                                         {buffers[2].data(), buffers[2].size()}
    });
    auto status = store.Setup(config);
    ASSERT_TRUE(status.Success()) << status.ToString();

    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("f1b2c3d4e5f6789012345678901234ab");
    UC::Detail::TaskDesc task;
    task.brief = "asu-store-test";
    task.push_back(UC::Detail::Shard{
        block, 0, {buffers[0].data(), buffers[1].data(), buffers[2].data()}
    });

    auto dump = store.Dump(task);
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
    ASSERT_EQ(state->lastStoreEntries.size(), 3);
    const std::array<std::uint32_t, 3> expectedOffsets{0, 512, 1024};
    for (std::size_t index = 0; index < expectedOffsets.size(); ++index) {
        EXPECT_EQ(state->lastStoreEntries[index].buffer.region.addr,
                  reinterpret_cast<std::uint64_t>(buffers[index].data()));
        EXPECT_EQ(state->lastStoreEntries[index].buffer.region.size, std::size_t{512});
        EXPECT_EQ(state->lastStoreEntries[index].offset, expectedOffsets[index]);
    }
}

TEST(UCAsuStoreTest, UsesLayerwiseMlaTensorOffsets)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_mode", std::string{"transport"});
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("tensor_layout", std::string{"mla"});
    config.SetNumber("tensor_size", std::size_t{0});
    config.Set("tensor_size_list", std::vector<ssize_t>{128});
    config.SetNumber("shard_size", std::size_t{128});
    config.SetNumber("block_size", std::size_t{384});

    std::array<std::byte, kv::kAlignmentBytes> buffer{};
    RegisterPersistentRanges(config, {
                                         {buffer.data(), buffer.size()}
    });
    auto status = store.Setup(config);
    ASSERT_TRUE(status.Success()) << status.ToString();

    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("e1b2c3d4e5f6789012345678901234ab");
    UC::Detail::TaskDesc task;
    task.brief = "asu-store-test";
    task.push_back(UC::Detail::Shard{block, 2, {buffer.data()}});

    auto dump = store.Dump(task);
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
    ASSERT_EQ(state->lastStoreEntries.size(), 1);
    EXPECT_EQ(state->lastStoreEntries[0].buffer.region.addr,
              reinterpret_cast<std::uint64_t>(buffer.data()));
    EXPECT_EQ(state->lastStoreEntries[0].buffer.region.size, std::size_t{512});
    EXPECT_EQ(state->lastStoreEntries[0].offset, std::uint32_t{1024});
}

TEST(UCAsuStoreTest, UsesMultiSegmentLayerwiseMlaTensorOffsets)
{
    constexpr std::size_t shardIndex = 2;
    constexpr std::size_t alignment = kv::kAlignmentBytes;
    constexpr std::size_t alignedShardSize = alignment * 2;

    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_mode", std::string{"transport"});
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("tensor_layout", std::string{"mla"});
    config.SetNumber("tensor_size", std::size_t{0});
    config.Set("tensor_size_list", std::vector<ssize_t>{128, 64});
    config.SetNumber("shard_size", std::size_t{192});
    config.SetNumber("block_size", std::size_t{576});

    std::array<std::byte, alignment> mainCache{};
    std::array<std::byte, alignment> ropeCache{};
    const std::array<void*, 2> buffers{mainCache.data(), ropeCache.data()};
    RegisterPersistentRanges(
        config, {
                    {mainCache.data(), mainCache.size()},
                    {ropeCache.data(), ropeCache.size()}
    });
    auto status = store.Setup(config);
    ASSERT_TRUE(status.Success()) << status.ToString();

    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("e1b2c3d4e5f6789012345678901234ab");
    UC::Detail::TaskDesc task;
    task.brief = "asu-store-test";
    task.push_back(UC::Detail::Shard{
        block, shardIndex, {buffers[0], buffers[1]}
    });

    auto dump = store.Dump(task);
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
    ASSERT_EQ(state->lastStoreEntries.size(), buffers.size());

    const std::array<std::uint32_t, 2> expectedOffsets{
        shardIndex * alignedShardSize,
        shardIndex * alignedShardSize + alignment,
    };
    for (std::size_t index = 0; index < buffers.size(); ++index) {
        EXPECT_EQ(state->lastStoreEntries[index].buffer.region.addr,
                  reinterpret_cast<std::uint64_t>(buffers[index]));
        EXPECT_EQ(state->lastStoreEntries[index].buffer.region.size, alignment);
        EXPECT_EQ(state->lastStoreEntries[index].offset, expectedOffsets[index]);
    }
}

TEST(UCAsuStoreTest, SglangL1UsesAlignedLayerMajorOffsetsAndHashesBlockIdDirectly)
{
    constexpr std::size_t indexerSize = 8448;
    constexpr std::size_t indexerStride = 8704;
    constexpr std::size_t kvSize = 73728;
    constexpr std::uint32_t layerStride = indexerStride + kvSize;

    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1});
    config.Set("tensor_layout", std::string{"sglang_l1"});
    config.SetNumber("tensor_size", std::size_t{0});
    config.Set("tensor_size_list", std::vector<ssize_t>{indexerSize, kvSize});
    config.SetNumber("shard_size", indexerSize + kvSize);
    config.SetNumber("block_size", 2 * (indexerSize + kvSize));

    std::array<std::array<std::byte, indexerSize>, 2> indexer{};
    std::array<std::array<std::byte, kvSize>, 2> kvBuffers{};
    RegisterPersistentRanges(
        config, {
                    {indexer.data(),   sizeof(indexer)  },
                    {kvBuffers.data(), sizeof(kvBuffers)}
    });
    const auto status = store.Setup(config);
    ASSERT_TRUE(status.Success()) << status.ToString();

    const auto block =
        UC::Test::Detail::TypesHelper::MakeBlockId("a1b2c3d4e5f6789012345678901234ab");
    UC::Detail::TaskDesc task;
    for (std::size_t layer = 0; layer < 2; ++layer) {
        task.push_back(UC::Detail::Shard{
            block, layer, {indexer[layer].data(), kvBuffers[layer].data()}
        });
    }
    auto dump = store.Dump(task);
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
    const auto& written = state->lastStoreEntries;
    ASSERT_EQ(written.size(), 4);
    const auto& key = written.front().key;
    const auto blockHash = static_cast<std::uint64_t>(UC::Detail::BlockIdHasher{}(block));
    kv::BinaryKey expectedKey{};
    std::memcpy(expectedKey.data(), &blockHash, expectedKey.size());
    EXPECT_EQ(key, kv::CacheKey::FromBytes(expectedKey));
    const std::array<std::uint32_t, 4> expectedOffsets{
        0,
        indexerStride,
        layerStride,
        layerStride + indexerStride,
    };
    const std::array<std::size_t, 4> expectedSizes{indexerSize, kvSize, indexerSize, kvSize};
    for (std::size_t i = 0; i < written.size(); ++i) {
        EXPECT_EQ(written[i].key, key);
        EXPECT_EQ(written[i].offset, expectedOffsets[i]);
        EXPECT_EQ(written[i].offset % kv::kAlignmentBytes, 0U);
        EXPECT_EQ(written[i].buffer.region.size, expectedSizes[i]);
    }
    EXPECT_EQ(written[0].buffer.region.addr, reinterpret_cast<std::uintptr_t>(indexer[0].data()));
    EXPECT_EQ(written[1].buffer.region.addr, reinterpret_cast<std::uintptr_t>(kvBuffers[0].data()));

    auto hit = store.LookupOnPrefix(&block, 1);
    ASSERT_TRUE(hit.HasValue()) << hit.Error().ToString();
    EXPECT_EQ(hit.Value(), 0);

    auto load = store.Load(UC::Detail::TaskDesc{task.back()});
    ASSERT_TRUE(load.HasValue()) << load.Error().ToString();
    ASSERT_EQ(state->lastLoadEntries.size(), 2);
    EXPECT_EQ(state->lastLoadEntries[0].key, key);
    EXPECT_EQ(state->lastLoadEntries[0].offset, expectedOffsets[2]);
    EXPECT_EQ(state->lastLoadEntries[0].buffer.region.size, indexerSize);
    EXPECT_EQ(state->lastLoadEntries[1].key, key);
    EXPECT_EQ(state->lastLoadEntries[1].offset, expectedOffsets[3]);
    EXPECT_EQ(state->lastLoadEntries[1].buffer.region.size, kvSize);
}

TEST(UCAsuStoreTest, AlignsTensorSizeAndDerivesShardBlockSize)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_mode", std::string{"transport"});
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("tensor_size", std::size_t{100});
    config.SetNumber("shard_size", std::size_t{100});
    config.SetNumber("block_size", std::size_t{300});

    std::array<std::byte, kv::kAlignmentBytes> buffer{};
    RegisterPersistentRanges(config, {
                                         {buffer.data(), buffer.size()}
    });
    auto status = store.Setup(config);
    ASSERT_TRUE(status.Success()) << status.ToString();
    ASSERT_FALSE(state->initConfigs.empty());
    ASSERT_EQ(state->initConfigs.back().tensorSizes.size(), std::size_t{1});
    EXPECT_EQ(state->initConfigs.back().tensorSizes[0],
              static_cast<std::size_t>(kv::kAlignmentBytes));
    EXPECT_EQ(state->initConfigs.back().shardSize, static_cast<std::size_t>(kv::kAlignmentBytes));
    EXPECT_EQ(state->initConfigs.back().blockSize,
              static_cast<std::size_t>(kv::kAlignmentBytes) * 3);

    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("abb2c3d4e5f6789012345678901234ab");
    UC::Detail::TaskDesc task;
    task.brief = "asu-store-test";
    task.push_back(UC::Detail::Shard{block, 2, {buffer.data()}});

    auto dump = store.Dump(task);
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
    ASSERT_FALSE(state->lastStoreEntries.empty());
    EXPECT_EQ(state->lastStoreEntries[0].buffer.region.size,
              static_cast<std::size_t>(kv::kAlignmentBytes));
    EXPECT_EQ(state->lastStoreEntries[0].offset, kv::kAlignmentBytes * 2);
}

TEST(UCAsuStoreTest, AllowsMultipleShardsPerBlock)
{
    UC::AsuStore::AsuStore store;
    UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_mode", std::string{"transport"});
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("block_size", std::size_t{128});

    auto status = store.Setup(config);
    ASSERT_TRUE(status.Success()) << status.ToString();
}

TEST(UCAsuStoreTest, UsesLayerwiseGqaKeyValueOffsets)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_mode", std::string{"transport"});
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("tensor_layout", std::string{"gqa"});
    config.SetNumber("tensor_size", std::size_t{0});
    config.Set("tensor_size_list", std::vector<ssize_t>{100, 200});
    config.SetNumber("shard_size", std::size_t{300});
    config.SetNumber("block_size", std::size_t{900});

    std::array<std::byte, kv::kAlignmentBytes> key{};
    std::array<std::byte, kv::kAlignmentBytes> value{};
    RegisterPersistentRanges(config, {
                                         {key.data(),   key.size()  },
                                         {value.data(), value.size()}
    });
    auto status = store.Setup(config);
    ASSERT_TRUE(status.Success()) << status.ToString();
    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("b1b2c3d4e5f6789012345678901234ab");
    UC::Detail::TaskDesc task;
    task.brief = "asu-store-test";
    task.push_back(UC::Detail::Shard{
        block, 2, {key.data(), value.data()}
    });

    auto dump = store.Dump(task);
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
    ASSERT_EQ(state->lastStoreEntries.size(), 2);
    EXPECT_EQ(state->lastStoreEntries[0].buffer.region.addr,
              reinterpret_cast<std::uint64_t>(key.data()));
    EXPECT_EQ(state->lastStoreEntries[0].buffer.region.size, std::size_t{512});
    EXPECT_EQ(state->lastStoreEntries[0].offset, std::uint32_t{1024});
    EXPECT_EQ(state->lastStoreEntries[1].buffer.region.addr,
              reinterpret_cast<std::uint64_t>(value.data()));
    EXPECT_EQ(state->lastStoreEntries[1].buffer.region.size, std::size_t{512});
    EXPECT_EQ(state->lastStoreEntries[1].offset, std::uint32_t{2560});
}

TEST(UCAsuStoreTest, UsesNonLayerwiseGqaKeyValueOffsets)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_mode", std::string{"transport"});
    config.Set("asu_ips", std::vector<std::string>{"127.0.0.1"});
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("tensor_layout", std::string{"gqa"});
    config.SetNumber("tensor_size", std::size_t{0});
    config.Set("tensor_size_list", std::vector<ssize_t>{100, 200, 100, 200, 100, 200});
    config.SetNumber("shard_size", std::size_t{900});
    config.SetNumber("block_size", std::size_t{900});

    std::array<std::array<std::byte, kv::kAlignmentBytes>, 6> buffers{};
    std::vector<std::pair<void*, std::size_t>> ranges;
    for (auto& buffer : buffers) { ranges.emplace_back(buffer.data(), buffer.size()); }
    RegisterPersistentRanges(config, ranges);
    auto status = store.Setup(config);
    ASSERT_TRUE(status.Success()) << status.ToString();
    auto block = UC::Test::Detail::TypesHelper::MakeBlockId("c1b2c3d4e5f6789012345678901234ab");
    UC::Detail::TaskDesc task;
    task.brief = "asu-store-test";
    task.push_back(UC::Detail::Shard{
        block,
        0,
        {buffers[0].data(), buffers[1].data(), buffers[2].data(), buffers[3].data(),
          buffers[4].data(), buffers[5].data()}
    });

    auto dump = store.Dump(task);
    ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
    ASSERT_EQ(state->lastStoreEntries.size(), 6);
    const std::array<std::uint32_t, 6> expectedOffsets{0, 1536, 512, 2048, 1024, 2560};
    for (std::size_t index = 0; index < expectedOffsets.size(); ++index) {
        EXPECT_EQ(state->lastStoreEntries[index].buffer.region.addr,
                  reinterpret_cast<std::uint64_t>(buffers[index].data()));
        EXPECT_EQ(state->lastStoreEntries[index].buffer.region.size, std::size_t{512});
        EXPECT_EQ(state->lastStoreEntries[index].offset, expectedOffsets[index]);
    }
}

TEST(UCAsuStoreTest, RegistersKvCacheRegions)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("device_id", 0);
    config.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1000});
    config.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{1024});
    ASSERT_TRUE(store.Setup(config).Success());
    EXPECT_EQ(state->registrationCalls, std::size_t{1});
    ASSERT_EQ(state->registeredRegions.size(), std::size_t{1});
    EXPECT_EQ(state->registeredRegions[0].addr, std::uint64_t{0x1000});
    EXPECT_EQ(state->registeredRegions[0].size, std::uint64_t{1024});
}

TEST(UCAsuStoreTest, SchedulerSkipsKvCacheRegistration)
{
    UC::AsuStore::AsuStore store;
    auto state = UseFakeClient(store);
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.SetNumber("device_id", -1);
    config.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1000});
    config.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{1024});
    ASSERT_TRUE(store.Setup(config).Success());
    EXPECT_EQ(state->registrationCalls, std::size_t{0});
}

TEST(UCAsuStoreTest, RejectsInvalidKvCacheConfigBeforeClientInit)
{
    const std::vector<std::pair<std::vector<ssize_t>, std::vector<ssize_t>>> invalid{
        {{0x1000}, {}    },
        {{},       {1024}},
        {{0},      {1024}},
        {{0x1000}, {0}   },
        {{-1},     {1024}},
        {{0x1000}, {-1}  }
    };
    for (const auto& [addrs, sizes] : invalid) {
        UC::AsuStore::AsuStore store;
        auto state = UseFakeClient(store);
        auto config = MakeBaseConfig();
        config.Set("asu_ids", std::vector<ssize_t>{1001});
        config.SetNumber("device_id", 0);
        config.Set("gpu_kv_buffer_addrs", addrs);
        config.Set("gpu_kv_buffer_sizes", sizes);
        EXPECT_TRUE(store.Setup(config).Failure());
        EXPECT_TRUE(state->initConfigs.empty());
        EXPECT_EQ(state->registrationCalls, std::size_t{0});
    }
}

namespace {

UC::Detail::Dictionary MakeFawaConfig(const std::string& side)
{
    auto config = MakeBaseConfig();
    config.Set("enable_metrics", false);
    config.Set("unique_id", "engine_fawa_wa_name_fawa_" + side);
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    config.Set("kv_ns_ids", std::vector<ssize_t>{0, static_cast<ssize_t>(UINT32_MAX)});
    return config;
}

UC::Detail::Dictionary MakeSharedConfig(const std::string& side)
{
    auto config = MakeFawaConfig(side);
    config.Set("asu_shared_client", true);
    config.Set("asu_shared_members", std::vector<std::string>{"fa", "wa"});
    return config;
}

const std::vector<std::string> sharedMemberNames{"writer", "Verifier", "reader"};

UC::Detail::Dictionary MakeSharedMembersConfig(const std::string& member)
{
    auto config = MakeSharedConfig(member);
    config.Set("unique_id", "engine_group_" + member);
    config.Set("asu_shared_members", sharedMemberNames);
    config.Set("kv_ns_ids", std::vector<ssize_t>{0, static_cast<ssize_t>(UINT32_MAX), 37});
    return config;
}

UC::Detail::TaskDesc MakeSharedTask(std::uintptr_t addr)
{
    const auto block =
        UC::Test::Detail::TypesHelper::MakeBlockId("a2b2c3d4e5f6789012345678901234ab");
    return MakeTask(block, reinterpret_cast<void*>(addr));
}

TEST(UCAsuSharedClientTest, SharesOneLifetimeAndKeepsRangesAndNamespacesLocal)
{
    auto fa = std::make_unique<UC::AsuStore::AsuStore>();
    const auto faState = UseFakeClient(*fa);
    auto faConfig = MakeSharedConfig("fa");
    faConfig.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1000, 0x1000, 0x1200});
    faConfig.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{2048, 2048, 512});
    ASSERT_TRUE(fa->Setup(faConfig).Success());
    ASSERT_EQ(faState->effectiveConfigs.size(), 1U);
    EXPECT_EQ(faState->effectiveConfigs.front().transportConfigs.front().attrs.at("kv_ns_id"), "0");
    auto standalone = fa->Dump(MakeSharedTask(0x1000));
    ASSERT_TRUE(standalone.HasValue()) << standalone.Error().ToString();
    EXPECT_FALSE(faState->lastStoreWait);
    EXPECT_EQ(faState->registeredRegions.size(), 3U);
    EXPECT_TRUE(fa->Wait(standalone.Value()).Success());

    auto wa = std::make_unique<UC::AsuStore::AsuStore>();
    const auto waState = UseFakeClient(*wa);
    auto waConfig = MakeSharedConfig("wa");
    waConfig.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1200, 0x3000, 0x4000});
    waConfig.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{512, 1024, 1024});
    waConfig.Set("tensor_layout", std::string{"hma"});
    waConfig.SetNumber("asu_query_timeout_ms", 150);
    const auto setup = wa->Setup(waConfig);
    ASSERT_TRUE(setup.Success()) << setup.ToString();
    EXPECT_TRUE(waState->effectiveConfigs.empty());
    EXPECT_EQ(faState->registrationCalls, 2U);
    const std::array<std::pair<std::uintptr_t, std::size_t>, 6> expectedRanges{
        {{0x1000, 2048},
         {0x1000, 2048},
         {0x1200, 512},
         {0x1200, 512},
         {0x3000, 1024},
         {0x4000, 1024}}
    };
    ASSERT_EQ(faState->registeredRegions.size(), expectedRanges.size());
    for (std::size_t i = 0; i < expectedRanges.size(); ++i) {
        EXPECT_EQ(faState->registeredRegions[i].addr, expectedRanges[i].first);
        EXPECT_EQ(faState->registeredRegions[i].size, expectedRanges[i].second);
    }

    auto contained = wa->Load(MakeSharedTask(0x1200));
    ASSERT_TRUE(contained.HasValue()) << contained.Error().ToString();
    EXPECT_NE(faState->lastLoadEntries.front().buffer.handle, kv::kInvalidMRHandle);
    EXPECT_TRUE(wa->Wait(contained.Value()).Success());
    EXPECT_FALSE(wa->Load(MakeSharedTask(0x1000)).HasValue());
    EXPECT_FALSE(wa->Load(MakeSharedTask(0x1201)).HasValue());
    EXPECT_FALSE(fa->Load(MakeSharedTask(0x3000)).HasValue());
    EXPECT_FALSE(wa->Load(MakeSharedTask(0x4000 + 1024)).HasValue());

    for (const auto& [store, addr] : {
             std::pair{fa.get(), std::uintptr_t{0x1000}},
             std::pair{wa.get(), std::uintptr_t{0x1200}}
    }) {
        auto prerequisite = MakeSharedTask(addr);
        prerequisite.prerequisiteHandle = 1;
        auto dump = store->Dump(prerequisite);
        ASSERT_TRUE(dump.HasValue()) << dump.Error().ToString();
        EXPECT_TRUE(faState->lastStoreWait);
        EXPECT_TRUE(store->Wait(dump.Value()).Success());
        auto load = store->Load(prerequisite);
        ASSERT_TRUE(load.HasValue()) << load.Error().ToString();
        EXPECT_FALSE(faState->lastLoadHasPrerequisite);
        EXPECT_TRUE(store->Wait(load.Value()).Success());
    }
    EXPECT_EQ(faState->loadNamespaces, (std::vector<std::string>{"4294967295", "0", "4294967295"}));
    EXPECT_EQ(faState->storeNamespaces, (std::vector<std::string>{"0", "0", "4294967295"}));

    const auto block = MakeSharedTask(0x3000).front().owner;
    EXPECT_TRUE(fa->Lookup(&block, 1).HasValue());
    fa.reset();
    EXPECT_EQ(faState->shutdownCalls, 0U);
    EXPECT_TRUE(wa->Lookup(&block, 1).HasValue());
    EXPECT_EQ(faState->queryNamespaces, (std::vector<std::string>{"0", "4294967295"}));
    auto task = wa->Dump(MakeSharedTask(0x3000));
    ASSERT_TRUE(task.HasValue()) << task.Error().ToString();
    EXPECT_FALSE(faState->lastStoreWait);
    EXPECT_TRUE(wa->Check(task.Value()).Value());
    EXPECT_TRUE(wa->Wait(task.Value()).Success());
    wa.reset();
    EXPECT_EQ(faState->shutdownCalls, 1U);
    EXPECT_EQ(waState->shutdownCalls, 0U);
}

TEST(UCAsuSharedClientTest, RejectsBadOptionsAndMissingOrExpiredFa)
{
    UC::AsuStore::AsuStore store;
    const auto state = UseFakeClient(store);
    auto config = MakeSharedConfig("fa");
    for (const auto* id : {"_fa", "engine_fawa_fa_extra", "engine_fawa_wa.", "engine"}) {
        config.Set("unique_id", std::string(id));
        EXPECT_TRUE(store.Setup(config).Failure()) << id;
    }
    config = MakeSharedConfig("fa");
    config.Set("asu_shared_client", std::string{"false"});
    EXPECT_THROW(store.Setup(config), std::bad_any_cast);
    config.SetNumber("asu_shared_client", 1);
    EXPECT_THROW(store.Setup(config), std::bad_any_cast);
    config = MakeSharedConfig("fa");
    config.Set("asu_mode", std::string{"transport"});
    config.Set("asu_ids", std::vector<ssize_t>{1001, 1002});
    EXPECT_TRUE(store.Setup(config).Failure());
    config = MakeSharedConfig("fa");
    config.Set("asu_config_path", std::string{"config"});
    const auto badBackend = store.Setup(config);
    EXPECT_NE(badBackend.ToString().find("fake does not support asu_config_path"),
              std::string::npos);
    for (const auto& nsids : std::vector<std::vector<ssize_t>>{
             {},
             {0},
             {0, 1, 2},
             {1, 1},
             {0, static_cast<ssize_t>(static_cast<std::uint64_t>(UINT32_MAX) + 1)}
    }) {
        config = MakeSharedConfig("fa");
        config.Set("kv_ns_ids", nsids);
        EXPECT_TRUE(store.Setup(config).Failure());
    }
    EXPECT_TRUE(store.Setup(MakeSharedConfig("wa")).Failure());
    {
        UC::AsuStore::AsuStore fa;
        UseFakeClient(fa);
        ASSERT_TRUE(fa.Setup(MakeSharedConfig("fa")).Success());
    }
    EXPECT_TRUE(store.Setup(MakeSharedConfig("wa")).Failure());
    EXPECT_TRUE(state->initConfigs.empty());
}

TEST(UCAsuSharedClientTest, IndependentSetupClearsNamespaceAfterFailedSharedSetup)
{
    UC::AsuStore::AsuStore store;
    const auto state = UseFakeClient(store);
    auto config = MakeSharedConfig("wa");
    const auto failedSetup = store.Setup(config);
    ASSERT_NE(failedSetup.ToString().find("first member"), std::string::npos);

    config.Set("asu_shared_client", false);
    ASSERT_TRUE(store.Setup(config).Success());
    const auto block = MakeSharedTask(0x1000).front().owner;
    ASSERT_TRUE(store.Lookup(&block, 1).HasValue());
    EXPECT_EQ(state->queryNamespaces, std::vector<std::string>{""});
}

TEST(UCAsuSharedClientTest, ReplacesSameGroupAndRejectsDuplicateWaAndOtherThreads)
{
    UC::AsuStore::AsuStore first, firstWa, latest, wa, secondWa;
    const auto firstState = UseFakeClient(first);
    const auto latestState = UseFakeClient(latest);
    const auto waState = UseFakeClient(wa);
    ASSERT_TRUE(first.Setup(MakeSharedConfig("fa")).Success());
    ASSERT_TRUE(firstWa.Setup(MakeSharedConfig("wa")).Success());
    ASSERT_TRUE(latest.Setup(MakeSharedConfig("fa")).Success());
    bool unrelatedThreadFailed = false;
    std::thread other([&] {
        UC::AsuStore::AsuStore wrongThread;
        UseFakeClient(wrongThread);
        unrelatedThreadFailed = wrongThread.Setup(MakeSharedConfig("wa")).Failure();
    });
    other.join();
    EXPECT_TRUE(unrelatedThreadFailed);

    auto config = MakeSharedConfig("wa");
    config.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x3000});
    config.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{512});
    ASSERT_TRUE(wa.Setup(config).Success());
    EXPECT_EQ(firstState->registrationCalls, 0U);
    EXPECT_EQ(latestState->registrationCalls, 1U);
    EXPECT_TRUE(waState->initConfigs.empty());
    EXPECT_NE(secondWa.Setup(MakeSharedConfig("wa")).ToString().find("first member"),
              std::string::npos);
    EXPECT_FALSE(latest.Dump(MakeSharedTask(0x3000)).HasValue());
}

TEST(UCAsuSharedClientTest, EverySetupConsumesCandidateAndInvalidWaLeavesFaUsable)
{
    using Change = std::function<void(UC::Detail::Dictionary&)>;
    for (const auto& change : std::vector<Change>{
             [](auto& config) { config.Set("kv_ns_ids", std::vector<ssize_t>{1, 1}); },
             [](auto& config) { config.Set("kv_ns_ids", std::vector<ssize_t>{1}); },
             [](auto& config) { config.Set("kv_ns_ids", std::vector<ssize_t>{0, 11}); },
             [](auto& config) {
                 config.Set("asu_shared_members", std::vector<std::string>{"other", "wa"});
             },
             [](auto& config) { config.SetNumber("asu_wait_timeout_ms", 0); },
             [](auto& config) { config.Set("asu_ids", std::vector<ssize_t>{-1}); }}) {
        UC::AsuStore::AsuStore fa, wrongWa, laterWa;
        const auto state = UseFakeClient(fa);
        const auto wrongState = UseFakeClient(wrongWa);
        ASSERT_TRUE(fa.Setup(MakeSharedConfig("fa")).Success());
        auto config = MakeSharedConfig("wa");
        change(config);
        EXPECT_TRUE(wrongWa.Setup(config).Failure());
        EXPECT_TRUE(wrongState->initConfigs.empty());
        EXPECT_TRUE(laterWa.Setup(MakeSharedConfig("wa")).Failure());
        const auto block = MakeSharedTask(0x1000).front().owner;
        EXPECT_TRUE(fa.Lookup(&block, 1).HasValue());
        EXPECT_EQ(state->shutdownCalls, 0U);
    }

    UC::AsuStore::AsuStore fa, legacy, wa;
    UseFakeClient(fa);
    const auto legacyState = UseFakeClient(legacy);
    ASSERT_TRUE(fa.Setup(MakeSharedConfig("fa")).Success());
    auto config = MakeSharedConfig("wa");
    config.Set("asu_shared_client", false);
    config.Set("asu_shared_members", std::string{"not a list"});
    ASSERT_TRUE(legacy.Setup(config).Success());
    EXPECT_EQ(legacyState->initConfigs.size(), 1U);
    EXPECT_TRUE(wa.Setup(MakeSharedConfig("wa")).Failure());
}

TEST(UCAsuSharedClientTest, ReusesFaWithDifferentValidClientSettingsAndConvertedNamespaces)
{
    if (sizeof(ssize_t) <= sizeof(std::uint32_t)) { GTEST_SKIP() << "Requires 64-bit inputs"; }
    const auto overflow = static_cast<ssize_t>(static_cast<std::uint64_t>(UINT32_MAX) + 1);
    for (const auto& [raw, converted] :
         std::vector<std::pair<std::vector<ssize_t>, std::vector<std::uint32_t>>>{
             {{-1, 6},       {UINT32_MAX, 6}},
             {{1, overflow}, {1, 0}         }
    }) {
        UC::AsuStore::AsuStore fa, wa;
        const auto state = UseFakeClient(fa);
        const auto waState = UseFakeClient(wa);
        auto faConfig = MakeSharedConfig("fa");
        faConfig.Set("kv_ns_ids", raw);
        faConfig.Set("asu_mode", std::string{"transport"});
        ASSERT_TRUE(fa.Setup(faConfig).Success());

        auto waConfig = MakeSharedConfig("wa");
        waConfig.Set("kv_ns_ids", std::vector<ssize_t>{static_cast<ssize_t>(converted[0]),
                                                       static_cast<ssize_t>(converted[1])});
        waConfig.Set("asu_client_id", std::string{"different-client"});
        waConfig.SetNumber("asu_wait_timeout_ms", 1500);
        waConfig.Set("asu_ids", std::vector<ssize_t>{1002, 1003});
        ASSERT_TRUE(wa.Setup(waConfig).Success());
        EXPECT_TRUE(waState->initConfigs.empty());
        ASSERT_EQ(state->effectiveConfigs.size(), 1U);
        const auto& settings = state->effectiveConfigs.front();
        EXPECT_EQ(settings.clientId, "asu-store-test");
        EXPECT_EQ(settings.defaultWaitTimeoutMs, 1000U);
        ASSERT_EQ(settings.transportConfigs.size(), 1U);
        EXPECT_EQ(settings.transportConfigs.front().nodeId, 1001U);
        EXPECT_EQ(settings.transportConfigs.front().attrs.at("kv_ns_id"),
                  std::to_string(converted[0]));
        const auto block = MakeSharedTask(0x1000).front().owner;
        ExpectLookupMiss(fa, block);
        ExpectLookupMiss(wa, block);
        EXPECT_EQ(
            state->queryNamespaces,
            (std::vector<std::string>{std::to_string(converted[0]), std::to_string(converted[0]),
                                      std::to_string(converted[1]), std::to_string(converted[1])}));
        EXPECT_FALSE(fa.Dump(MakeSharedTask(0x1000)).HasValue());
        EXPECT_FALSE(wa.Dump(MakeSharedTask(0x1000)).HasValue());
    }
}

TEST(UCAsuSharedClientTest, WorkerWithoutRangesUsesNormalSubmitValidation)
{
    UC::AsuStore::AsuStore fa, wa;
    const auto state = UseFakeClient(fa);
    auto faConfig = MakeSharedConfig("fa");
    faConfig.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1000});
    faConfig.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{512});
    ASSERT_TRUE(fa.Setup(faConfig).Success());
    ASSERT_TRUE(wa.Setup(MakeSharedConfig("wa")).Success());
    ASSERT_EQ(state->registrationCalls, 1U);

    const auto outside = wa.Load(MakeSharedTask(0x1000));
    ASSERT_FALSE(outside.HasValue());
    EXPECT_NE(outside.Error().ToString().find("outside registered persistent regions"),
              std::string::npos);
    const auto allNull = wa.Dump(MakeSharedTask(0));
    ASSERT_FALSE(allNull.HasValue());
    EXPECT_NE(allNull.Error().ToString().find("has no non-null buffers"), std::string::npos);
    EXPECT_TRUE(state->loadNamespaces.empty());
    EXPECT_TRUE(state->storeNamespaces.empty());

    auto empty = wa.Load({});
    ASSERT_TRUE(empty.HasValue()) << empty.Error().ToString();
    EXPECT_EQ(state->loadNamespaces, std::vector<std::string>{"4294967295"});
    EXPECT_TRUE(state->lastLoadEntries.empty());
    EXPECT_TRUE(wa.Wait(empty.Value()).Success());
}

TEST(UCAsuSharedClientTest, ParseExceptionConsumesCandidate)
{
    for (const auto* option : {"kv_ns_ids", "asu_shared_client"}) {
        UC::AsuStore::AsuStore fa, invalid, retry;
        const auto state = UseFakeClient(fa);
        const auto invalidState = UseFakeClient(invalid);
        ASSERT_TRUE(fa.Setup(MakeSharedConfig("fa")).Success());
        auto config = MakeSharedConfig("wa");
        config.Set(option, std::string{"bad"});
        EXPECT_THROW(invalid.Setup(config), std::bad_any_cast);
        EXPECT_TRUE(invalidState->initConfigs.empty());
        EXPECT_TRUE(retry.Setup(MakeSharedConfig("wa")).Failure());
        const auto block = MakeSharedTask(0x1000).front().owner;
        EXPECT_TRUE(fa.Lookup(&block, 1).HasValue());
        EXPECT_EQ(state->shutdownCalls, 0U);
    }
}

struct TemporaryAsuDirectory {
    const std::filesystem::path path{
        std::filesystem::temp_directory_path() /
        ("asu-shared-client-" + std::to_string(getpid()) + "-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))};

    TemporaryAsuDirectory()
    {
        if (!std::filesystem::create_directory(path)) {
            throw std::runtime_error("ASU test directory already exists: " + path.string());
        }
    }

    TemporaryAsuDirectory(const TemporaryAsuDirectory&) = delete;
    TemporaryAsuDirectory& operator=(const TemporaryAsuDirectory&) = delete;

    ~TemporaryAsuDirectory()
    {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

TEST(UCAsuSharedClientTest, LoadsClientFileOnceAndPreservesTransportNamespaces)
{
    TemporaryAsuDirectory directory;
    const auto path = directory.path / "client.conf";
    {
        std::ofstream file{path};
        ASSERT_TRUE(file.is_open());
        file << "client.client_id=file-client\n"
                "wait_timeout_ms=257\n"
                "client.namespace_value_sizes=37:512\n"
                "transport.asuIds=501,502\n"
                "transport.kv_ns_id=999\n"
                "transport.max_inflight_tasks=23\n"
                "asuInfo.501=127.0.0.1:19001:tcp\n"
                "asuInfo.502=127.0.0.2:19002:tcp\n";
    }
    auto faConfig = MakeSharedConfig("fa");
    faConfig.Set("asu_trans_provider_backend", std::string{"aicpu"});
    faConfig.Set("asu_config_path", path.string());
    auto waConfig = faConfig;
    waConfig.Set("unique_id", std::string{"engine_fawa_wa_name_fawa_wa"});

    UC::AsuStore::AsuStore fa, wa, legacy;
    const auto state = UseFakeClient(fa);
    const auto waState = UseFakeClient(wa);
    const auto legacyState = UseFakeClient(legacy);
    auto legacyConfig = waConfig;
    legacyConfig.Set("asu_shared_client", false);
    ASSERT_TRUE(legacy.Setup(legacyConfig).Success());
    ASSERT_EQ(legacyState->effectiveConfigs.size(), 1U);
    const auto& independent = legacyState->effectiveConfigs.front();
    ASSERT_EQ(independent.transportConfigs.size(), 2U);
    for (const auto& transport : independent.transportConfigs) {
        EXPECT_EQ(transport.attrs.at("kv_ns_id"), "999");
    }

    ASSERT_TRUE(fa.Setup(faConfig).Success());
    ASSERT_TRUE(std::filesystem::remove(path));
    ASSERT_TRUE(wa.Setup(waConfig).Success());
    EXPECT_TRUE(waState->initConfigs.empty());
    ASSERT_EQ(state->effectiveConfigs.size(), 1U);
    const auto& settings = state->effectiveConfigs.front();
    EXPECT_EQ(settings.clientId, "file-client");
    EXPECT_EQ(settings.defaultWaitTimeoutMs, 257U);
    EXPECT_EQ(settings.namespaceValueSizes.at("37"), 512U);
    ASSERT_EQ(settings.transportConfigs.size(), 2U);
    for (std::size_t i = 0; i < settings.transportConfigs.size(); ++i) {
        const auto& transport = settings.transportConfigs[i];
        EXPECT_EQ(transport.nodeId, 501U + i);
        EXPECT_EQ(transport.maxInflightTasks, 23U);
        EXPECT_EQ(transport.attrs.at("kv_ns_id"), "999");
        ASSERT_EQ(transport.endpoints.size(), 1U);
        EXPECT_EQ(transport.endpoints.front().port, 19001U + i);
    }
    const auto block = MakeSharedTask(0x1000).front().owner;
    EXPECT_TRUE(fa.Lookup(&block, 1).HasValue());
    EXPECT_TRUE(wa.Lookup(&block, 1).HasValue());
    EXPECT_EQ(state->queryNamespaces, (std::vector<std::string>{"0", "4294967295"}));
}

TEST(UCAsuSharedClientTest, RejectsMissingOrInvalidClientFileAndRequiresTwoNamespaces)
{
    TemporaryAsuDirectory directory;
    const auto path = directory.path / "bad.conf";
    for (const bool exists : {false, true}) {
        if (exists) {
            std::ofstream file{path};
            ASSERT_TRUE(file.is_open());
            file << "client.namespace_value_sizes=bad\n";
        }
        UC::AsuStore::AsuStore fa, invalid, retry;
        UseFakeClient(fa);
        const auto state = UseFakeClient(invalid);
        auto config = MakeSharedConfig("fa");
        config.Set("asu_trans_provider_backend", std::string{"aicpu"});
        config.Set("asu_config_path", path.string());
        auto badConfig = config;
        badConfig.Set("unique_id", std::string{"engine_fawa_fa_extra"});
        EXPECT_NE(invalid.Setup(badConfig).ToString().find("unique_id member must be listed"),
                  std::string::npos);
        badConfig.Set("unique_id", std::string{"engine_fawa_wa_name_fawa_fa"});
        badConfig.Set("kv_ns_ids", std::vector<ssize_t>{0});
        EXPECT_NE(invalid.Setup(badConfig).ToString().find("kv_ns_ids must contain one distinct"),
                  std::string::npos);
        ASSERT_TRUE(fa.Setup(MakeSharedConfig("fa")).Success());
        const auto status = invalid.Setup(config);
        if (exists) {
            EXPECT_NE(status.ToString().find("invalid namespace size: bad"), std::string::npos);
        } else {
            EXPECT_EQ(status, UC::Status::NotFound());
        }
        EXPECT_TRUE(retry.Setup(MakeSharedConfig("wa")).Failure());
        EXPECT_TRUE(state->effectiveConfigs.empty());
        EXPECT_EQ(state->shutdownCalls, 0U);
    }
}

TEST(UCAsuSharedClientTest, FailedInitAndFirstRegistrationLeaveNoCandidate)
{
    for (const bool failInit : {false, true}) {
        for (const bool shared : {false, true}) {
            UC::AsuStore::AsuStore fa, failing, wa;
            UseFakeClient(fa);
            const auto state = UseFakeClient(failing);
            ASSERT_TRUE(fa.Setup(MakeSharedConfig("fa")).Success());
            state->failInit = failInit;
            state->failRegistration = !failInit;
            auto config = MakeSharedConfig("fa");
            config.Set("asu_shared_client", shared);
            config.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1000});
            config.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{512});
            EXPECT_TRUE(failing.Setup(config).Failure());
            EXPECT_EQ(state->effectiveConfigs.size(), 1U);
            EXPECT_EQ(state->registrationCalls, failInit ? 0U : 1U);
            EXPECT_EQ(state->shutdownCalls, failInit ? 0U : 1U);
            EXPECT_TRUE(wa.Setup(MakeSharedConfig("wa")).Failure());
        }
    }
}

TEST(UCAsuSharedClientTest, FailedWaRegistrationReleasesItsReferenceAndKeepsSubmittedTasks)
{
    using Fault = bool FakeKvClientState::*;
    for (const auto& [fault, message] : std::vector<std::pair<Fault, const char*>>{
             {&FakeKvClientState::failRegistration,     "injected registration failure"       },
             {&FakeKvClientState::omitRegisteredHandle, "ASU registered region count mismatch"},
             {&FakeKvClientState::throwRegistration,    "registration exception"              }
    }) {
        SCOPED_TRACE(message);
        auto fa = std::make_unique<UC::AsuStore::AsuStore>();
        const auto state = UseFakeClient(*fa);
        auto faConfig = MakeSharedConfig("fa");
        faConfig.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1000});
        faConfig.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{512});
        ASSERT_TRUE(fa->Setup(faConfig).Success());
        auto submitted = fa->Dump(MakeSharedTask(0x1000));
        ASSERT_TRUE(submitted.HasValue()) << submitted.Error().ToString();
        state.get()->*fault = true;

        auto waConfig = MakeSharedConfig("wa");
        waConfig.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x3000});
        waConfig.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{512});
        std::shared_ptr<FakeKvClientState> waState;
        const auto setupWa = [&](const char* expectedMessage) {
            auto wa = std::make_unique<UC::AsuStore::AsuStore>();
            waState = UseFakeClient(*wa);
            const auto result = wa->Setup(waConfig);
            EXPECT_TRUE(result.Failure());
            EXPECT_NE(result.ToString().find(expectedMessage), std::string::npos);
            return wa;
        };
        std::unique_ptr<UC::AsuStore::AsuStore> failedWa;
        if (state->throwRegistration) {
            try {
                setupWa(message);
                ADD_FAILURE() << "WA Setup did not throw";
            } catch (const std::runtime_error& error) {
                EXPECT_STREQ(error.what(), message);
            }
        } else {
            failedWa = setupWa(message);
        }
        EXPECT_EQ(state->registrationCalls, 2U);
        EXPECT_TRUE(waState->initConfigs.empty());
        UC::AsuStore::AsuStore retry;
        EXPECT_NE(retry.Setup(waConfig).ToString().find("first member"), std::string::npos);
        EXPECT_EQ(state->shutdownCalls, 0U);
        EXPECT_TRUE(fa->Check(submitted.Value()).Value());
        EXPECT_TRUE(fa->Wait(submitted.Value()).Success());
        fa.reset();
        EXPECT_EQ(state->shutdownCalls, 1U);
    }
}

TEST(UCAsuSharedClientTest, FaRegistrationExceptionClearsPreviousCandidate)
{
    UC::AsuStore::AsuStore fa, retry;
    const auto state = UseFakeClient(fa);
    ASSERT_TRUE(fa.Setup(MakeSharedConfig("fa")).Success());

    std::shared_ptr<FakeKvClientState> failingState;
    const auto failingSetup = [&] {
        UC::AsuStore::AsuStore failing;
        failingState = UseFakeClient(failing);
        failingState->throwRegistration = true;
        auto config = MakeSharedConfig("fa");
        config.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1000});
        config.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{512});
        failing.Setup(config);
    };
    EXPECT_THROW(failingSetup(), std::runtime_error);
    ASSERT_TRUE(failingState);
    EXPECT_EQ(failingState->registrationCalls, 1U);
    EXPECT_EQ(failingState->shutdownCalls, 1U);
    EXPECT_NE(retry.Setup(MakeSharedConfig("wa")).ToString().find("first member"),
              std::string::npos);
    const auto block = MakeSharedTask(0x1000).front().owner;
    EXPECT_TRUE(fa.Lookup(&block, 1).HasValue());
    EXPECT_EQ(state->shutdownCalls, 0U);
}

TEST(UCAsuSharedClientTest, ValidatesAllRangesBeforeRegisteringAnyNewRange)
{
    for (const auto& [addr, size] : std::vector<std::pair<ssize_t, ssize_t>>{
             {0,      512},
             {-1,     512},
             {0x3000, -1 },
             {0x3000, 0  }
    }) {
        UC::AsuStore::AsuStore fa, wa, retry;
        const auto state = UseFakeClient(fa);
        auto faConfig = MakeSharedConfig("fa");
        faConfig.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1000});
        faConfig.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{1024});
        ASSERT_TRUE(fa.Setup(faConfig).Success());
        auto waConfig = MakeSharedConfig("wa");
        waConfig.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x5000, addr});
        waConfig.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{512, size});
        const auto status = wa.Setup(waConfig);
        EXPECT_NE(status.ToString().find("invalid GPU KV cache range at index(1)"),
                  std::string::npos);
        EXPECT_EQ(state->registrationCalls, 1U);
        EXPECT_TRUE(retry.Setup(MakeSharedConfig("wa")).Failure());
    }
}

TEST(UCAsuSharedClientTest, SchedulerValidatesRangesWithoutRegisteringMemory)
{
    auto faConfig = MakeSharedConfig("fa");
    faConfig.SetNumber("device_id", -1);
    faConfig.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1000, 0x1100});
    faConfig.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{512, 512});
    auto waConfig = faConfig;
    waConfig.Set("unique_id", std::string{"engine_fawa_wa_name_fawa_wa"});
    for (const auto& [addr, size] : std::vector<std::pair<ssize_t, ssize_t>>{
             {0,      0  },
             {-1,     512},
             {0x1000, -1 }
    }) {
        for (const bool invalidFa : {false, true}) {
            UC::AsuStore::AsuStore fa, invalid, retry;
            const auto faState = UseFakeClient(fa);
            const auto invalidState = UseFakeClient(invalid);
            const auto retryState = UseFakeClient(retry);
            ASSERT_TRUE(fa.Setup(faConfig).Success());

            auto badConfig = invalidFa ? faConfig : waConfig;
            badConfig.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{addr});
            badConfig.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{size});
            const auto status = invalid.Setup(badConfig);
            EXPECT_TRUE(status.Failure());
            EXPECT_NE(status.ToString().find("invalid GPU KV cache range"), std::string::npos);
            EXPECT_TRUE(retry.Setup(waConfig).Failure());
            EXPECT_TRUE(retryState->initConfigs.empty());
            EXPECT_EQ(faState->registrationCalls, 0U);
            EXPECT_EQ(invalidState->registrationCalls, 0U);
        }
    }
}

TEST(UCAsuSharedClientTest, RegistersEachOverlappingRangeAsItsOwnBatch)
{
    for (const auto& [addr, size] : std::vector<std::pair<ssize_t, ssize_t>>{
             {0x1000, 4096},
             {0x1400, 1024},
             {0x1800, 4096},
             {0x1000, 8192}
    }) {
        UC::AsuStore::AsuStore fa, wa;
        const auto state = UseFakeClient(fa);
        const auto waState = UseFakeClient(wa);
        auto faConfig = MakeSharedConfig("fa");
        faConfig.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1000});
        faConfig.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{4096});
        ASSERT_TRUE(fa.Setup(faConfig).Success());
        ASSERT_EQ(state->registrationCalls, 1U);
        ASSERT_EQ(state->registeredRegions.size(), 1U);
        auto waConfig = MakeSharedConfig("wa");
        waConfig.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{addr});
        waConfig.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{size});
        ASSERT_TRUE(wa.Setup(waConfig).Success());
        EXPECT_TRUE(waState->initConfigs.empty());
        EXPECT_EQ(state->registrationCalls, 2U);
        ASSERT_EQ(state->registeredRegions.size(), 2U);
        EXPECT_EQ(state->registeredRegions[0].addr, 0x1000U);
        EXPECT_EQ(state->registeredRegions[0].size, 4096U);
        EXPECT_EQ(state->registeredRegions[1].addr, static_cast<std::uint64_t>(addr));
        EXPECT_EQ(state->registeredRegions[1].size, static_cast<std::uint64_t>(size));
    }
}

TEST(UCAsuSharedClientTest, WaUsesPrecedingClientWithLocalDeviceAndNamespace)
{
    UC::AsuStore::AsuStore fa, rejected, retry, newFa, wa;
    const auto state = UseFakeClient(fa);
    const auto rejectedState = UseFakeClient(rejected);
    const auto newState = UseFakeClient(newFa);
    const auto waState = UseFakeClient(wa);
    auto config = MakeSharedConfig("fa");
    config.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1000});
    config.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{512});
    ASSERT_TRUE(fa.Setup(config).Success());
    const auto faConfig = config;
    config.Set("unique_id", std::string{"other_fawa_wa"});
    config.SetNumber("device_id", 1);
    EXPECT_NE(rejected.Setup(config).ToString().find("first member"), std::string::npos);
    EXPECT_TRUE(rejectedState->initConfigs.empty());
    EXPECT_NE(retry.Setup(MakeSharedConfig("wa")).ToString().find("first member"),
              std::string::npos);
    const auto block = MakeSharedTask(0x1000).front().owner;
    ASSERT_TRUE(fa.Lookup(&block, 1).HasValue());
    EXPECT_EQ(state->registrationCalls, 1U);

    ASSERT_TRUE(newFa.Setup(faConfig).Success());
    config.Set("unique_id", std::string{"engine_fawa_wa_name_fawa_wa"});
    ASSERT_TRUE(wa.Setup(config).Success());
    EXPECT_TRUE(waState->initConfigs.empty());
    ASSERT_EQ(newState->registeredRegions.size(), 2U);
    EXPECT_EQ(newState->registeredRegions[0].deviceId, 0);
    EXPECT_EQ(newState->registeredRegions[1].deviceId, 1);
    ASSERT_TRUE(newFa.Lookup(&block, 1).HasValue());
    ASSERT_TRUE(wa.Lookup(&block, 1).HasValue());
    EXPECT_EQ(newState->queryNamespaces, (std::vector<std::string>{"0", "4294967295"}));
}

TEST(UCAsuSharedClientTest, ThreeMembersRegisterAndCloseWithLastHolder)
{
    const std::array<std::uintptr_t, 3> addresses{0x1000, 0x2000, 0x3000};
    const std::array<std::string, 3> namespaces{"0", "4294967295", "37"};
    using Store = UC::AsuStore::AsuStore;
    for (const auto& order : std::array<std::array<std::size_t, 3>, 3>{
             {{0, 1, 2}, {2, 0, 1}, {1, 2, 0}}
    }) {
        std::array<std::unique_ptr<Store>, 3> stores;
        std::shared_ptr<FakeKvClientState> state;
        for (std::size_t i = 0; i < stores.size(); ++i) {
            stores[i] = std::make_unique<Store>();
            const auto memberState = UseFakeClient(*stores[i]);
            auto config = MakeSharedMembersConfig(sharedMemberNames[i]);
            RegisterPersistentRanges(config, {
                                                 {reinterpret_cast<void*>(addresses[i]), 512}
            });
            const auto setup = stores[i]->Setup(config);
            ASSERT_TRUE(setup.Success()) << setup.ToString();
            if (i == 0) {
                state = memberState;
            } else {
                EXPECT_TRUE(memberState->initConfigs.empty());
                EXPECT_EQ(memberState->registrationCalls, 0U);
            }
            ASSERT_EQ(state->registrationCalls, i + 1);
            ASSERT_EQ(state->registeredRegions.size(), i + 1);
            EXPECT_EQ(state->registeredRegions[i].addr, addresses[i]);
            EXPECT_EQ(state->registeredRegions[i].size, 512U);
        }
        EXPECT_EQ(state->initConfigs.size(), 1U);
        EXPECT_EQ(state->effectiveConfigs.size(), 1U);

        const auto block = MakeSharedTask(addresses.front()).front().owner;
        std::vector<std::string> expectedNamespaces;
        for (const auto member : order) {
            EXPECT_EQ(state->shutdownCalls, 0U);
            const auto otherAddress = addresses[(member + 1) % addresses.size()];
            EXPECT_FALSE(stores[member]->Load(MakeSharedTask(otherAddress)).HasValue());
            ASSERT_NO_FATAL_FAILURE(ExpectLoadDumpSmoke(
                *stores[member], block, reinterpret_cast<void*>(addresses[member])));
            ASSERT_TRUE(stores[member]->Lookup(&block, 1).HasValue());
            stores[member].reset();
            expectedNamespaces.push_back(namespaces[member]);
        }
        EXPECT_EQ(state->loadNamespaces, expectedNamespaces);
        EXPECT_EQ(state->storeNamespaces, expectedNamespaces);
        EXPECT_EQ(state->queryNamespaces, expectedNamespaces);
        EXPECT_EQ(state->shutdownCalls, 1U);
    }
}

TEST(UCAsuSharedClientTest, ThreeMembersRoundTripSameKeyWithDistinctNamespaces)
{
    constexpr auto bytes = kv::kAlignmentBytes;
    std::array<std::uint8_t, bytes> host{};
    struct DeviceRuntime {
        UC::Trans::Device device;
        bool owned{false};

        ~DeviceRuntime()
        {
            if (!owned) { return; }
            EXPECT_TRUE(device.Reset(0).Success());
            EXPECT_TRUE(device.Finalize().Success());
        }
    } runtime;
    const auto init = runtime.device.Init();
    runtime.owned = init.Success();
    ASSERT_TRUE(runtime.owned || init == UC::Status::DuplicateKey()) << init.ToString();
    ASSERT_TRUE(runtime.device.Setup(0).Success());
    auto stream = runtime.device.MakeStream();
    auto allocator = runtime.device.MakeBuffer();
    ASSERT_TRUE(stream);
    ASSERT_TRUE(allocator);
    const auto deviceMemory = allocator->MakeDeviceBuffer(bytes * 3);
    ASSERT_TRUE(deviceMemory);
    auto* const memory = static_cast<std::uint8_t*>(deviceMemory.get());

    TemporaryAsuDirectory directory;
    using Store = UC::AsuStore::AsuStore;
    std::array<std::unique_ptr<Store>, 3> stores;
    for (std::size_t i = 0; i < stores.size(); ++i) {
        auto config = MakeSharedMembersConfig(sharedMemberNames[i]);
        config.Set("asu_fake_backend_path", directory.path.string());
        RegisterPersistentRanges(config, {
                                             {memory + i * bytes, bytes}
        });
        stores[i] = std::make_unique<Store>();
        const auto setup = stores[i]->Setup(config);
        if (i == 0 && setup == UC::Status::Unsupported()) {
            GTEST_SKIP() << "FAKE transport is not built";
        }
        ASSERT_TRUE(setup.Success()) << setup.ToString();
    }

    const auto block = MakeSharedTask(reinterpret_cast<std::uintptr_t>(memory)).front().owner;
    const auto transfer = [&](std::size_t member, bool write) {
        auto& store = *stores[member];
        auto desc = MakeTask(block, memory + member * bytes);
        auto task = write ? store.Dump(std::move(desc)) : store.Load(std::move(desc));
        ASSERT_TRUE(task.HasValue()) << task.Error().ToString();
        ASSERT_TRUE(store.Wait(task.Value()).Success());
    };
    const auto expectLookupHit = [&](std::size_t member) {
        auto lookup = stores[member]->Lookup(&block, 1);
        ASSERT_TRUE(lookup.HasValue()) << lookup.Error().ToString();
        EXPECT_EQ(lookup.Value(), std::vector<std::uint8_t>{1});
    };

    const std::array<std::uint8_t, 3> payloads{17, 51, 34};
    for (std::size_t i = 0; i < payloads.size(); ++i) {
        ASSERT_NO_FATAL_FAILURE(ExpectLookupMiss(*stores[i], block));
        host.fill(payloads[i]);
        ASSERT_TRUE(stream->HostToDevice(host.data(), memory + i * bytes, bytes).Success());
        ASSERT_NO_FATAL_FAILURE(transfer(i, true));
        ASSERT_NO_FATAL_FAILURE(expectLookupHit(i));
    }
    const auto verifyRead = [&](std::size_t i) {
        host.fill(0);
        auto* const address = memory + i * bytes;
        ASSERT_TRUE(stream->HostToDevice(host.data(), address, bytes).Success());
        ASSERT_NO_FATAL_FAILURE(transfer(i, false));
        ASSERT_TRUE(stream->DeviceToHost(address, host.data(), bytes).Success());
        std::array<std::uint8_t, bytes> expected;
        expected.fill(payloads[i]);
        EXPECT_EQ(host, expected);
    };
    for (std::size_t i = 0; i < payloads.size(); ++i) { ASSERT_NO_FATAL_FAILURE(verifyRead(i)); }
    stores[0].reset();
    stores[1].reset();
    ASSERT_NO_FATAL_FAILURE(expectLookupHit(2));
    ASSERT_NO_FATAL_FAILURE(verifyRead(2));
}

TEST(UCAsuSharedClientTest, NamedMembersJoinOutOfOrderOnTheSameThread)
{
    UC::AsuStore::AsuStore first, reader, verifier, missingFirst;
    const auto state = UseFakeClient(first);
    const auto readerState = UseFakeClient(reader);
    const auto verifierState = UseFakeClient(verifier);
    const auto readerConfig = MakeSharedMembersConfig("reader");
    EXPECT_TRUE(missingFirst.Setup(readerConfig).Failure());
    ASSERT_TRUE(first.Setup(MakeSharedMembersConfig("writer")).Success());

    bool otherThreadFailed = false;
    std::thread other([&] {
        UC::AsuStore::AsuStore store;
        UseFakeClient(store);
        otherThreadFailed = store.Setup(readerConfig).Failure();
    });
    other.join();
    EXPECT_TRUE(otherThreadFailed);

    ASSERT_TRUE(reader.Setup(readerConfig).Success());
    auto verifierConfig = MakeSharedMembersConfig("Verifier");
    verifierConfig.Set("kv_ns_ids", std::vector<ssize_t>{0, -1, 37});
    ASSERT_TRUE(verifier.Setup(verifierConfig).Success());
    EXPECT_TRUE(readerState->initConfigs.empty());
    EXPECT_TRUE(verifierState->initConfigs.empty());
    const auto block = MakeSharedTask(0x1000).front().owner;
    ASSERT_TRUE(reader.Lookup(&block, 1).HasValue());
    ASSERT_TRUE(verifier.Lookup(&block, 1).HasValue());
    EXPECT_EQ(state->queryNamespaces, (std::vector<std::string>{"37", "4294967295"}));
}

TEST(UCAsuSharedClientTest, RejectsInvalidNamedMemberOptions)
{
    UC::AsuStore::AsuStore store;
    const auto state = UseFakeClient(store);
    for (const auto& members : std::vector<std::vector<std::string>>{
             {"fa", "",         "third"},
             {"fa", "bad_name", "third"},
             {"fa", "fa",       "third"}
    }) {
        auto config = MakeSharedConfig("fa");
        config.Set("kv_ns_ids", std::vector<ssize_t>{0, 1, 2});
        config.Set("asu_shared_members", members);
        EXPECT_TRUE(store.Setup(config).Failure()) << testing::PrintToString(members);
    }
    for (const auto& namespaces : std::vector<std::vector<ssize_t>>{
             {0, 1},
             {0, 1, 2, 3},
             {static_cast<ssize_t>(UINT32_MAX), -1, 37}
    }) {
        auto config = MakeSharedMembersConfig("writer");
        config.Set("kv_ns_ids", namespaces);
        EXPECT_TRUE(store.Setup(config).Failure()) << testing::PrintToString(namespaces);
    }
    for (const auto* id : {"writer", "_writer", "engine_", "engine_Writer"}) {
        auto config = MakeSharedMembersConfig("writer");
        config.Set("unique_id", std::string{id});
        EXPECT_TRUE(store.Setup(config).Failure()) << id;
    }
    auto config = MakeSharedConfig("fa");
    config.Set("asu_shared_members", std::vector<std::string>{});
    EXPECT_TRUE(store.Setup(config).Failure());
    config.Set("asu_shared_members", std::string{"not a list"});
    EXPECT_TRUE(store.Setup(config).Failure());
    EXPECT_TRUE(state->initConfigs.empty());
}

TEST(UCAsuSharedClientTest, FailedNamedJoinConsumesTheCandidate)
{
    using Change = std::function<void(UC::Detail::Dictionary&)>;
    for (const auto& change : std::vector<Change>{
             [](auto& config) {
                 config.Set("asu_shared_members",
                            std::vector<std::string>{"writer", "reader", "Verifier"});
             },
             [](auto& config) { config.Set("kv_ns_ids", std::vector<ssize_t>{0, 51, 37}); },
             [](auto& config) { config.Set("unique_id", std::string{"other_group_reader"}); }}) {
        UC::AsuStore::AsuStore first, invalid, retry;
        const auto state = UseFakeClient(first);
        const auto invalidState = UseFakeClient(invalid);
        ASSERT_TRUE(first.Setup(MakeSharedMembersConfig("writer")).Success());
        const auto readerConfig = MakeSharedMembersConfig("reader");
        auto config = readerConfig;
        change(config);
        EXPECT_TRUE(invalid.Setup(config).Failure());
        EXPECT_TRUE(invalidState->initConfigs.empty());
        EXPECT_TRUE(retry.Setup(readerConfig).Failure());
        const auto block = MakeSharedTask(0x1000).front().owner;
        EXPECT_TRUE(first.Lookup(&block, 1).HasValue());
        EXPECT_EQ(state->shutdownCalls, 0U);
    }
}

TEST(UCAsuSharedClientTest, RejectsRepeatedNamedMemberWithIdenticalMapping)
{
    UC::AsuStore::AsuStore first, reader, duplicate, remaining;
    UseFakeClient(first);
    const auto duplicateState = UseFakeClient(duplicate);
    ASSERT_TRUE(first.Setup(MakeSharedMembersConfig("writer")).Success());
    const auto config = MakeSharedMembersConfig("reader");
    ASSERT_TRUE(reader.Setup(config).Success());
    EXPECT_TRUE(duplicate.Setup(config).Failure());
    EXPECT_TRUE(duplicateState->initConfigs.empty());
    EXPECT_TRUE(remaining.Setup(MakeSharedMembersConfig("Verifier")).Failure());
}

TEST(UCAsuSharedClientTest, FawaRequiresMembersOnlyWhenSharing)
{
    for (const auto* member : {"fa", "wa"}) {
        UC::AsuStore::AsuStore fa, store, retry;
        UseFakeClient(fa);
        const auto state = UseFakeClient(store);
        ASSERT_TRUE(fa.Setup(MakeSharedConfig("fa")).Success());
        auto config = MakeFawaConfig(member);
        config.Set("asu_shared_client", true);
        const auto status = store.Setup(config);
        ASSERT_TRUE(status.Failure()) << member;
        EXPECT_NE(status.ToString().find("asu_shared_members"), std::string::npos);
        EXPECT_TRUE(state->initConfigs.empty());
        EXPECT_NE(retry.Setup(MakeSharedConfig("wa")).ToString().find("first member"),
                  std::string::npos);

        config.Set("asu_shared_client", false);
        ASSERT_TRUE(store.Setup(config).Success());
        EXPECT_EQ(state->initConfigs.size(), 1U);
    }
}

TEST(UCAsuSharedClientTest, AcceptsASingleNamedMember)
{
    auto config = MakeSharedMembersConfig("writer");
    config.Set("asu_shared_members", std::vector<std::string>{"writer"});
    config.Set("kv_ns_ids", std::vector<ssize_t>{19});
    auto store = std::make_unique<UC::AsuStore::AsuStore>();
    const auto state = UseFakeClient(*store);
    ASSERT_TRUE(store->Setup(config).Success());
    ASSERT_EQ(state->effectiveConfigs.size(), 1U);
    EXPECT_EQ(state->effectiveConfigs.front().transportConfigs.front().attrs.at("kv_ns_id"), "19");
    const auto block = MakeSharedTask(0x1000).front().owner;
    ASSERT_TRUE(store->Lookup(&block, 1).HasValue());
    EXPECT_EQ(state->queryNamespaces, std::vector<std::string>{"19"});
    store.reset();
    EXPECT_EQ(state->shutdownCalls, 1U);
}

// Re-exec each lifecycle scenario to isolate process-wide backend ownership.
// This also permits shuffled/repeated runs.
class UCAsuMetricsDeathTest : public testing::Test {
protected:
    void SetUp() override { GTEST_FLAG_SET(death_test_style, "threadsafe"); }
};

void RunMetricsChild(const std::function<void()>& scenario)
{
    EXPECT_FALSE(kv::metrics::IsEnabled());
    UC::Metrics::SetUp();
    scenario();
    _exit(testing::Test::HasFailure() ? 1 : 0);
}

UC::Detail::Dictionary MakeMetricsConfig()
{
    auto config = MakeBaseConfig();
    config.Set("asu_ids", std::vector<ssize_t>{1001});
    return config;
}

void ExpectMetricsRoute(double value)
{
    UC::Metrics::CreateStats("asu_lifecycle_counter", "counter");
    kv::metrics::CachedMetric metric{"asu_lifecycle_counter"};
    kv::metrics::UpdateStats(metric, value);
    const auto counters = std::get<0>(UC::Metrics::GetAllStatsAndClear());
    ASSERT_EQ(counters.count(metric.Name()), 1U);
    EXPECT_DOUBLE_EQ(counters.at(metric.Name()), value);
}

class RecordingMetricsBackend final : public kv::metrics::KvMetricsBackend {
public:
    void UpdateStats(kv::metrics::CachedMetric&, double value) noexcept override { total += value; }
    void UpdateStats(const kv::metrics::MetricUpdate*, std::size_t) noexcept override {}
    double total{0.0};
};

}  // namespace

TEST_F(UCAsuMetricsDeathTest, DisabledStoreDoesNotInstallBackend)
{
    ASSERT_EXIT(RunMetricsChild([] {
                    UC::AsuStore::AsuStore store;
                    UseFakeClient(store);
                    auto config = MakeMetricsConfig();
                    config.Set("enable_metrics", false);
                    ASSERT_TRUE(store.Setup(config).Success());
                    EXPECT_FALSE(kv::metrics::IsEnabled());
                    UC::Metrics::CreateStats("disabled_counter", "counter");
                    kv::metrics::CachedMetric metric{"disabled_counter"};
                    kv::metrics::UpdateStats(metric, 1.0);
                    EXPECT_EQ(std::get<0>(UC::Metrics::GetAllStatsAndClear()).count(metric.Name()),
                              0U);
                }),
                testing::ExitedWithCode(0), "");
}

TEST_F(UCAsuMetricsDeathTest, DefaultEnablementSurvivesMultipleStoresAndRecreation)
{
    ASSERT_EXIT(RunMetricsChild([] {
                    auto config = MakeMetricsConfig();
                    {
                        UC::AsuStore::AsuStore first;
                        UseFakeClient(first);
                        ASSERT_TRUE(first.Setup(config).Success());
                        ASSERT_TRUE(kv::metrics::IsEnabled());
                        {
                            UC::AsuStore::AsuStore second;
                            UseFakeClient(second);
                            ASSERT_TRUE(second.Setup(config).Success());
                        }
                        ExpectMetricsRoute(2.0);
                    }
                    EXPECT_TRUE(kv::metrics::IsEnabled());
                    UC::AsuStore::AsuStore recreated;
                    UseFakeClient(recreated);
                    ASSERT_TRUE(recreated.Setup(config).Success());
                    ExpectMetricsRoute(3.0);
                }),
                testing::ExitedWithCode(0), "");
}

TEST_F(UCAsuMetricsDeathTest, ExplicitEnablementInstallsBeforeClientCreation)
{
    ASSERT_EXIT(RunMetricsChild([] {
                    UC::AsuStore::AsuStore store;
                    auto state = std::make_shared<FakeKvClientState>();
                    store.SetClientFactory([state](const UC::AsuStore::Config&) {
                        EXPECT_TRUE(kv::metrics::IsEnabled());
                        return std::make_unique<FakeKvClient>(state);
                    });
                    auto config = MakeMetricsConfig();
                    config.Set("enable_metrics", true);
                    ASSERT_TRUE(store.Setup(config).Success());
                    kv::metrics::EnsureUcmKvMetricsInstalled();
                    ExpectMetricsRoute(4.0);
                }),
                testing::ExitedWithCode(0), "");
}

TEST_F(UCAsuMetricsDeathTest, DisabledStorePreservesExistingBackend)
{
    ASSERT_EXIT(RunMetricsChild([] {
                    auto backend = std::make_shared<RecordingMetricsBackend>();
                    ASSERT_TRUE(kv::metrics::InstallBackend(backend));
                    {
                        UC::AsuStore::AsuStore store;
                        UseFakeClient(store);
                        auto config = MakeMetricsConfig();
                        config.Set("enable_metrics", false);
                        ASSERT_TRUE(store.Setup(config).Success());
                    }
                    kv::metrics::CachedMetric metric{"existing_backend"};
                    kv::metrics::UpdateStats(metric, 7.0);
                    EXPECT_DOUBLE_EQ(backend->total, 7.0);
                }),
                testing::ExitedWithCode(0), "");
}

TEST_F(UCAsuMetricsDeathTest, FailedClientSetupRetainsBackendForLaterStore)
{
    ASSERT_EXIT(RunMetricsChild([] {
                    for (const bool failInit : {true, false}) {
                        UC::AsuStore::AsuStore store;
                        auto state = UseFakeClient(store);
                        state->failInit = failInit;
                        state->failRegistration = !failInit;
                        auto config = MakeMetricsConfig();
                        config.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1000});
                        config.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{1024});
                        ASSERT_TRUE(store.Setup(config).Failure());
                        EXPECT_TRUE(kv::metrics::IsEnabled());
                    }
                    UC::AsuStore::AsuStore later;
                    UseFakeClient(later);
                    ASSERT_TRUE(later.Setup(MakeMetricsConfig()).Success());
                    ExpectMetricsRoute(5.0);
                }),
                testing::ExitedWithCode(0), "");
}

TEST_F(UCAsuMetricsDeathTest, BackendConflictDoesNotBlockStoreAndLaterSetupRetries)
{
    ASSERT_EXIT(RunMetricsChild([] {
                    auto backend = std::make_shared<RecordingMetricsBackend>();
                    ASSERT_TRUE(kv::metrics::InstallBackend(backend));
                    {
                        UC::AsuStore::AsuStore store;
                        const auto state = UseFakeClient(store);
                        ASSERT_TRUE(store.Setup(MakeMetricsConfig()).Success());
                        ASSERT_EQ(state->initConfigs.size(), 1U);
                        const auto block = UC::Test::Detail::TypesHelper::MakeBlockId(
                            "a2b2c3d4e5f6789012345678901234ab");
                        ExpectLookupMiss(store, block);
                    }
                    kv::metrics::EnsureUcmKvMetricsInstalled();
                    kv::metrics::CachedMetric metric{"existing_backend"};
                    kv::metrics::UpdateStats(metric, 9.0);
                    EXPECT_DOUBLE_EQ(backend->total, 9.0);
                    // The conflicting backend has stopped all its writers.
                    kv::metrics::Shutdown();
                    UC::AsuStore::AsuStore recovered;
                    UseFakeClient(recovered);
                    ASSERT_TRUE(recovered.Setup(MakeMetricsConfig()).Success());
                    kv::metrics::EnsureUcmKvMetricsInstalled();
                    ExpectMetricsRoute(6.0);
                }),
                testing::ExitedWithCode(0), "");
}

TEST_F(UCAsuMetricsDeathTest, StoreRecreationRestoresMetricsAfterQuiescentShutdown)
{
    ASSERT_EXIT(RunMetricsChild([] {
                    {
                        UC::AsuStore::AsuStore first;
                        UseFakeClient(first);
                        ASSERT_TRUE(first.Setup(MakeMetricsConfig()).Success());
                    }
                    UC::Metrics::CreateStats("reused_binding", "counter");
                    kv::metrics::CachedMetric metric{"reused_binding"};
                    kv::metrics::UpdateStats(metric, 2.0);
                    kv::metrics::Shutdown();
                    EXPECT_FALSE(kv::metrics::IsEnabled());
                    UC::AsuStore::AsuStore recreated;
                    UseFakeClient(recreated);
                    ASSERT_TRUE(recreated.Setup(MakeMetricsConfig()).Success());
                    kv::metrics::EnsureUcmKvMetricsInstalled();
                    kv::metrics::UpdateStats(metric, 3.0);
                    EXPECT_DOUBLE_EQ(
                        std::get<0>(UC::Metrics::GetAllStatsAndClear()).at("reused_binding"), 5.0);
                }),
                testing::ExitedWithCode(0), "");
}

TEST(UCAsuStoreTest, RegistrationFailureShutsDownClient)
{
    for (const bool missingHandle : {false, true}) {
        auto state = std::make_shared<FakeKvClientState>();
        {
            UC::AsuStore::AsuStore store;
            state = UseFakeClient(store);
            state->failRegistration = !missingHandle;
            state->omitRegisteredHandle = missingHandle;
            auto config = MakeBaseConfig();
            config.Set("asu_ids", std::vector<ssize_t>{1001});
            config.SetNumber("device_id", 0);
            config.Set("gpu_kv_buffer_addrs", std::vector<ssize_t>{0x1000});
            config.Set("gpu_kv_buffer_sizes", std::vector<ssize_t>{1024});
            EXPECT_TRUE(store.Setup(config).Failure());
            EXPECT_EQ(state->registrationCalls, std::size_t{1});
            EXPECT_EQ(state->shutdownCalls, std::size_t{1});
        }
        EXPECT_EQ(state->shutdownCalls, std::size_t{1});
    }
}
