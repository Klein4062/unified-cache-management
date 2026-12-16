// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "key_resolver.h"
#include <gtest/gtest.h>

namespace kv::test {

TEST(KeyResolverTest, BinaryKeysUseTheRequestNamespaceAndPreserveBytes)
{
    const BinaryKey bytes{std::byte{7}, std::byte{0}, std::byte{42}};
    const auto key = CacheKey::FromBytes(bytes);
    struct Example {
        const char* kvns;
        std::uint32_t gnsid;
    };
    const Example examples[]{
        {"",           6U         },
        {"tenant",     463994117U },
        {"0",          1491261040U},
        {"00015",      779235399U },
        {"15",         1306762741U},
        {"4294967296", 4270891240U}
    };

    for (const auto engine :
         {InferenceEngine::GENERIC, InferenceEngine::VLLM_ASCEND, InferenceEngine::SGLANG}) {
        SCOPED_TRACE(static_cast<int>(engine));
        const auto resolver = CreateDefaultKeyResolver({engine}, 6);
        for (const auto& [kvns, gnsid] : examples) {
            SCOPED_TRACE(kvns);
            ResolvedCacheKey actual;
            const auto status = resolver->Resolve(key, kvns, actual);
            ASSERT_TRUE(status.ok()) << status.message;
            EXPECT_EQ(actual.keyBytes, bytes);
            EXPECT_EQ(actual.gnsid, gnsid);
        }
    }
}

}  // namespace kv::test
