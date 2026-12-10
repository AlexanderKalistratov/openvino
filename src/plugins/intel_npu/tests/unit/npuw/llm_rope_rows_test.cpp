// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "llm_rope_rows.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>

#include "openvino/op/parameter.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "util_xarch.hpp"

namespace {
namespace rope = ov::npuw::rope;

rope::BlockDesc make_desc(float base = 10000.0f, size_t n_freq = 64, bool duplicate = true) {
    rope::BlockDesc desc{"npuw_rope_cos_0", "npuw_rope_sin_0", "position_ids", {}, {}, duplicate};
    for (size_t k = 0; k < n_freq; ++k) {
        desc.inv_freq.push_back(1.0f / std::pow(base, static_cast<float>(k) / n_freq));
    }
    return desc;
}

// Independent copy of the old table arithmetic, with explicit positions.
void old_rows(const std::vector<float>& inv_freq,
              bool duplicate,
              const std::vector<int64_t>& positions,
              ov::float16* cos,
              ov::float16* sin) {
    const size_t width = inv_freq.size() * (duplicate ? 2 : 1);
    for (size_t k = 0; k < inv_freq.size(); ++k) {
        for (size_t row = 0; row < positions.size(); ++row) {
            const float x = inv_freq[k] * static_cast<float>(positions[row]);
            cos[row * width + k] = ov::float16(std::cos(x));
            sin[row * width + k] = ov::float16(std::sin(x));
            if (duplicate) {
                cos[row * width + k + inv_freq.size()] = cos[row * width + k];
                sin[row * width + k + inv_freq.size()] = sin[row * width + k];
            }
        }
    }
}

void expect_rows(const rope::BlockDesc& desc,
                 const std::vector<int64_t>& positions,
                 bool is_long,
                 const ov::float16* cos,
                 const ov::float16* sin) {
    const auto size = positions.size() * desc.row_width();
    std::vector<ov::float16> expected_cos(size), expected_sin(size);
    const auto& freq = is_long && !desc.inv_freq_long.empty() ? desc.inv_freq_long : desc.inv_freq;
    old_rows(freq, desc.duplicate, positions, expected_cos.data(), expected_sin.data());
    for (size_t i = 0; i < size; ++i) {
        ASSERT_NEAR(static_cast<float>(cos[i]), static_cast<float>(expected_cos[i]), 1e-3f) << i;
        ASSERT_NEAR(static_cast<float>(sin[i]), static_cast<float>(expected_sin[i]), 1e-3f) << i;
        auto ordered = [](ov::float16 value) {
            const auto bits = value.to_bits();
            return bits & 0x8000 ? 0x8000 - (bits & 0x7fff) : 0x8000 + bits;
        };
        ASSERT_LE(std::abs(ordered(cos[i]) - ordered(expected_cos[i])), 1) << "cos ULP at " << i;
        ASSERT_LE(std::abs(ordered(sin[i]) - ordered(expected_sin[i])), 1) << "sin ULP at " << i;
    }
}

TEST(RopeRows, KernelAndDescriptorMatchOldTableForPrefillChunks) {
    std::vector<std::vector<int64_t>> chunks{{0, 2047, 2048, 4096, 32768, 131071, -3}};
    for (int64_t start : {0, 2040, 4096 - 8, 32768 - 8, 1048576 - 15, -1048576}) {
        std::vector<int64_t> positions(16);
        std::iota(positions.begin(), positions.end(), start);
        chunks.push_back(positions);
    }
    for (float base : {10000.0f, 1000000.0f}) {
        for (size_t n_freq : {64u, 20u, 7u, 1u}) {
            for (bool duplicate : {true, false}) {
                const auto desc = make_desc(base, n_freq, duplicate);
                for (const auto& positions : chunks) {
                    SCOPED_TRACE(::testing::Message()
                                 << base << "/" << n_freq << "/" << duplicate << "/" << positions.front());
                    std::vector<ov::float16> cos(positions.size() * desc.row_width()), sin(cos.size());
                    ov::npuw::util::XARCH::rope_cos_sin_f16_rows(positions.data(),
                                                                 positions.size(),
                                                                 desc.inv_freq.data(),
                                                                 n_freq,
                                                                 duplicate,
                                                                 reinterpret_cast<uint16_t*>(cos.data()),
                                                                 reinterpret_cast<uint16_t*>(sin.data()));
                    expect_rows(desc, positions, false, cos.data(), sin.data());
                    desc.compute_rows(positions.data(), positions.size(), false, cos.data(), sin.data());
                    expect_rows(desc, positions, false, cos.data(), sin.data());
                }
            }
        }
    }
}

struct FakeRequest {
    rope::PortsMap ports;
    std::unordered_map<std::string, ov::Tensor> tensors;

    FakeRequest(const rope::BlockDesc& desc, size_t rows, ov::element::Type pos_type = ov::element::i64) {
        add(desc.position_ids_input, pos_type, {1, rows});
        add(desc.cos_input, ov::element::f16, {1, rows, desc.row_width()});
        add(desc.sin_input, ov::element::f16, {1, rows, desc.row_width()});
    }

    void add(const std::string& name, ov::element::Type type, const ov::Shape& shape) {
        auto param = std::make_shared<ov::op::v0::Parameter>(type, shape);
        param->output(0).set_names({name});
        ports.emplace(name, param->output(0));
        tensors.emplace(name, ov::Tensor(type, shape));
    }

    rope::TensorGetter getter() {
        return [&](const auto& port) {
            return ov::get_tensor_impl(tensors.at(port.get_any_name()));
        };
    }

    void positions(const std::vector<int64_t>& positions) {
        auto& tensor = tensors.at("position_ids");
        ASSERT_EQ(tensor.get_size(), positions.size());
        if (tensor.get_element_type() == ov::element::i64) {
            std::copy(positions.begin(), positions.end(), tensor.data<int64_t>());
        } else {
            std::copy(positions.begin(), positions.end(), tensor.data<int32_t>());
        }
    }

    void expect(const rope::BlockDesc& desc, const std::vector<int64_t>& pos, bool is_long = false) {
        expect_rows(desc,
                    pos,
                    is_long,
                    tensors.at(desc.cos_input).data<ov::float16>(),
                    tensors.at(desc.sin_input).data<ov::float16>());
    }
};

TEST(RopeRows, GenerateMatchesOldRowsAtLargePositions) {
    rope::HostRope host{{make_desc()}, false};
    rope::Feeder feeder(host);
    FakeRequest request(host.blocks[0], 1);
    for (int64_t p : {0, 2047, 2048, 4096, 32768, -3}) {
        request.positions({p});
        feeder.fill_generate(request.getter(), request.ports, false);
        request.expect(host.blocks[0], {p});
    }
}

TEST(RopeRows, GenerateRefillsOnlyAtBlockBoundariesAndUsesLastPosition) {
    rope::HostRope host{{make_desc()}, false};
    rope::Feeder feeder(host);
    FakeRequest request(host.blocks[0], 1);
    size_t expected_refills = 0;
    for (int64_t p : {14, 15, 16, 17, 31, 32}) {
        expected_refills += p == 14 || p == 16 || p == 32;
        request.positions({p});
        feeder.fill_generate(request.getter(), request.ports, false);
        EXPECT_EQ(feeder.refill_count(), expected_refills) << p;
        request.expect(host.blocks[0], {p});
    }
    FakeRequest padded(host.blocks[0], 2);
    padded.positions({0, 40});
    feeder.fill_generate(padded.getter(), padded.ports, false);
    EXPECT_EQ(feeder.refill_count(), 3u);
    padded.expect(host.blocks[0], {0, 40});
}

TEST(RopeRows, PrefillReadsFinalOwnPositionsInBothIntegerTypes) {
    rope::HostRope host{{make_desc()}, false};
    for (auto type : {ov::element::i32, ov::element::i64}) {
        rope::Feeder feeder(host);
        FakeRequest request(host.blocks[0], 4, type);
        for (const auto& positions :
             {std::vector<int64_t>{-3, 0, 2048, 32768}, std::vector<int64_t>{4096, 4097, 4098, 4099}}) {
            request.positions(positions);
            feeder.fill_prefill(request.getter(), request.ports, false);
            request.expect(host.blocks[0], positions);
        }
    }
}

TEST(RopeRows, LongModeSwitchInvalidatesTheGenerateBlock) {
    auto desc = make_desc();
    desc.inv_freq_long = make_desc(1000000.0f).inv_freq;
    rope::HostRope host{{desc}, true};
    rope::Feeder feeder(host);
    FakeRequest request(desc, 1);
    for (const auto& [p, is_long] : {std::pair<int64_t, bool>{15, false}, {16, true}, {16, false}, {16, true}}) {
        request.positions({p});
        feeder.fill_generate(request.getter(), request.ports, is_long);
        request.expect(desc, {p}, is_long);
        EXPECT_EQ(feeder.long_mode(ov::get_tensor_impl(request.tensors.at("position_ids")), 16), p >= 16);
    }
    EXPECT_EQ(feeder.refill_count(), 4u);
}

TEST(RopeRows, HostMetadataMustAgreeAcrossVariants) {
    rope::HostRope host;
    const auto desc = make_desc();
    host.absorb({});
    host.absorb({desc});
    EXPECT_NO_THROW(host.absorb({desc}));
    auto other = desc;
    other.inv_freq[0] = 0.5f;
    EXPECT_THROW(host.absorb({other}), ov::Exception);
    EXPECT_THROW(host.absorb({desc, desc}), ov::Exception);
}

TEST(RopeRows, OnlyIdenticalLongFactorsAreDropped) {
    auto desc = make_desc();
    desc.inv_freq_long = make_desc(1000000.0f).inv_freq;
    rope::HostRope distinct{{desc}, false};
    distinct.resolve_long();
    EXPECT_TRUE(distinct.has_long);
    EXPECT_EQ(distinct.blocks[0].inv_freq_long, desc.inv_freq_long);
    desc.inv_freq_long = desc.inv_freq;
    rope::HostRope identical{{desc}, false};
    identical.resolve_long();
    EXPECT_FALSE(identical.has_long);
    EXPECT_TRUE(identical.blocks[0].inv_freq_long.empty());
}

TEST(RopeRows, MissingDescriptorsOrInputsFailLoudly) {
    auto desc = make_desc();
    rope::HostRope empty, host{{desc}, false};
    rope::Feeder empty_feeder(empty), feeder(host);
    FakeRequest request(desc, 1);
    EXPECT_THROW(empty_feeder.validate_ports(request.ports), ov::Exception);
    EXPECT_NO_THROW(feeder.validate_ports(request.ports));
    request.ports.erase(desc.position_ids_input);
    EXPECT_THROW(feeder.fill_generate(request.getter(), request.ports, false), ov::Exception);
    request.ports.erase(desc.sin_input);
    EXPECT_THROW(feeder.fill_prefill(request.getter(), request.ports, false), ov::Exception);
}

TEST(RopeRows, ShapeMismatchFailsLoudly) {
    auto desc = make_desc();
    rope::HostRope host{{desc}, false};
    rope::Feeder feeder(host);
    FakeRequest request(desc, 2);
    request.tensors.at(desc.cos_input).set_shape({1, 1, desc.row_width()});
    EXPECT_THROW(feeder.fill_prefill(request.getter(), request.ports, false), ov::Exception);
}

TEST(RopeRows, GenerateAcceptsFullSignedPositionRange) {
    rope::HostRope host{{make_desc()}, false};
    rope::Feeder feeder(host);
    FakeRequest request(host.blocks[0], 1);
    for (int64_t p : {std::numeric_limits<int64_t>::min(),
                      std::numeric_limits<int64_t>::max(),
                      int64_t{1} << 40,
                      -(int64_t{1} << 40)}) {
        request.positions({p});
        EXPECT_NO_THROW(feeder.fill_generate(request.getter(), request.ports, false));
        request.expect(host.blocks[0], {p});
    }
}

TEST(RopeRows, LargeAnglesUseAccurateReductionInVectorAndScalarLanes) {
    auto desc = make_desc(10000.0f, 20);
    desc.inv_freq[0] = 10000000000.0f;
    desc.inv_freq.back() = std::numeric_limits<float>::max() / 4;
    const std::vector<int64_t> positions{1, -3};
    std::vector<ov::float16> cos(positions.size() * desc.row_width()), sin(cos.size());
    desc.compute_rows(positions.data(), positions.size(), false, cos.data(), sin.data());
    expect_rows(desc, positions, false, cos.data(), sin.data());
}

template <typename F>
double median_us(F&& body) {
    std::vector<double> times;
    for (size_t rep = 0; rep < 25; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        body();
        const auto stop = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(stop - start).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

TEST(DISABLED_RopeRowsBench, KernelOldBuildAndLookup) {
    for (size_t n_freq : {64u, 128u}) {
        auto desc = make_desc(10000.0f, n_freq);
        const size_t width = desc.row_width();
        std::vector<int64_t> table_positions(32768);
        std::iota(table_positions.begin(), table_positions.end(), 0);
        std::vector<ov::float16> table_cos(table_positions.size() * width), table_sin(table_cos.size());
        old_rows(desc.inv_freq, true, table_positions, table_cos.data(), table_sin.data());
        std::vector<ov::float16> cos(table_cos.size()), sin(cos.size());
        for (size_t rows : {1024u, 16u}) {
            std::vector<int64_t> positions(rows);
            std::iota(positions.begin(), positions.end(), 2040);
            const auto kernel = median_us([&] {
                desc.compute_rows(positions.data(), rows, false, cos.data(), sin.data());
            });
            const auto old = median_us([&] {
                old_rows(desc.inv_freq, true, positions, cos.data(), sin.data());
            });
            std::cout << "ROPE_BENCH D=" << width << " rows=" << rows << " kernel_us=" << kernel
                      << " old_scalar_us=" << old << "\n";
        }
        for (size_t rows : {1024u, 1u}) {
            const auto lookup = median_us([&] {
                std::memcpy(cos.data(), table_cos.data() + 2040 * width, rows * width * sizeof(ov::float16));
                std::memcpy(sin.data(), table_sin.data() + 2040 * width, rows * width * sizeof(ov::float16));
            });
            std::cout << "ROPE_BENCH D=" << width << " rows=" << rows << " lookup_us=" << lookup << "\n";
        }
        for (size_t rows : {4096u, 32768u}) {
            std::vector<int64_t> positions(rows);
            std::iota(positions.begin(), positions.end(), 0);
            const auto build = median_us([&] {
                ov::Tensor built_cos(ov::element::f16, {1, rows, width});
                ov::Tensor built_sin(ov::element::f16, {1, rows, width});
                std::fill_n(built_cos.data<ov::float16>(), built_cos.get_size(), ov::float16(0.0f));
                std::fill_n(built_sin.data<ov::float16>(), built_sin.get_size(), ov::float16(0.0f));
                old_rows(desc.inv_freq, true, positions, built_cos.data<ov::float16>(), built_sin.data<ov::float16>());
            });
            std::cout << "ROPE_BENCH D=" << width << " rows=" << rows << " old_table_build_us=" << build << "\n";
        }
        EXPECT_EQ(cos[0], table_cos[2040 * width]);
    }
}
}  // namespace
