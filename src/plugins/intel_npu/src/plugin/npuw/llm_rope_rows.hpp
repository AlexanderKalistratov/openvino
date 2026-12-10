// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "openvino/core/type/float16.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/itensor.hpp"

namespace ov::npuw::orc {
class Stream;
}

namespace ov::npuw::rope {

struct BlockDesc {
    std::string cos_input, sin_input, position_ids_input;
    std::vector<float> inv_freq;
    std::vector<float> inv_freq_long;
    bool duplicate = false;

    size_t row_width() const;
    void validate() const;
    bool operator==(const BlockDesc& other) const;
    void compute_rows(const int64_t* positions, size_t n, bool is_long, ov::float16* cos, ov::float16* sin) const;
    void serialize(orc::Stream& stream);
};

struct HostRope {
    std::vector<BlockDesc> blocks;
    bool has_long = false;

    void absorb(const std::vector<BlockDesc>& other);
    // Drops long factors that are equal to the short ones.
    void resolve_long();
    const BlockDesc& long_block() const;
    void serialize(orc::Stream& stream);
};

using PortsMap = std::unordered_map<std::string, ov::Output<const ov::Node>>;
using TensorGetter = std::function<ov::SoPtr<ov::ITensor>(const ov::Output<const ov::Node>&)>;

class Feeder {
public:
    explicit Feeder(const HostRope& host) : m_host(host) {}

    void fill_prefill(const TensorGetter& get, const PortsMap& ports, bool is_long);
    void fill_generate(const TensorGetter& get, const PortsMap& ports, bool is_long);
    void fill_prefill(const std::shared_ptr<ov::IAsyncInferRequest>& request, const PortsMap& ports, bool is_long);
    void fill_generate(const std::shared_ptr<ov::IAsyncInferRequest>& request, const PortsMap& ports, bool is_long);
    bool long_mode(const ov::SoPtr<ov::ITensor>& positions, uint64_t context_limit) const;
    // Throws when a RoPE input of a stage has no host descriptor. The port maps do not change
    // after the request is created, so call it once per stage there, not for each infer.
    void validate_ports(const PortsMap& ports) const;
    size_t refill_count() const {
        return m_refills;
    }

private:
    struct CachedBlock {
        bool valid = false;
        int64_t base = 0;
        bool is_long = false;
        std::vector<ov::float16> cos, sin;
    };
    void fill(const TensorGetter& get, const PortsMap& ports, bool is_long, bool generate);
    const HostRope& m_host;
    std::vector<CachedBlock> m_cache;
    size_t m_refills = 0;
};

}  // namespace ov::npuw::rope
