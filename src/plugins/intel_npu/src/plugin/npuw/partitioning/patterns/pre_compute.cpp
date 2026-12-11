// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pre_compute.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>

#include "../../logging.hpp"
#include "../../orc.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"
#include "transformations/common_optimizations/fuse_rotary_positional_embeddings.hpp"

namespace opp = ov::pass::pattern;
namespace pre_compute = ov::npuw::patterns::pre_compute;

namespace {
// TODO: copied from common tests
// Writes `rows` rows of a rotate_half-style sin/cos LUT, row i holding the
// coefficients for absolute position i.
// When duplicate=true (LLama2-style rotate_half), the row is inv_freq_size*2 wide and
// its second half mirrors the first (torch.cat([freqs, freqs], dim=-1)). When
// duplicate=false (GPT-style) the row is inv_freq_size wide with no mirroring.
//
// Coefficients are computed in f32 and stored as f16 - the precision the graph-side
// RoPE cache has always used.
static void writeCosSinRows(const std::vector<float>& inverse_freq_fp32,
                            bool duplicate,
                            size_t rows,
                            ov::float16* pcos,
                            ov::float16* psin) {
    const size_t inv_freq_size = inverse_freq_fp32.size();
    const size_t row_width = duplicate ? inv_freq_size * 2 : inv_freq_size;
    std::fill_n(pcos, rows * row_width, ov::float16{0.0f});
    std::fill_n(psin, rows * row_width, ov::float16{0.0f});

    // rotate_half style cos/sin table:
    //   y1 = cos(m*xita_i) * x1 - sin(m*xita_i) * x2
    //   y2 = cos(m*xita_i) * x2 + sin(m*xita_i) * x1
    //
    for (size_t k = 0; k < inv_freq_size; k++) {
        auto xita_i = inverse_freq_fp32[k];
        ov::float16* row_sin = psin;
        ov::float16* row_cos = pcos;
        for (size_t m = 0; m < rows; m++, row_sin += row_width, row_cos += row_width) {
            row_cos[k] = ov::float16{std::cos(xita_i * static_cast<float>(m))};
            row_sin[k] = ov::float16{std::sin(xita_i * static_cast<float>(m))};
            if (duplicate) {
                row_cos[k + inv_freq_size] = row_cos[k];
                row_sin[k + inv_freq_size] = row_sin[k];
            }
        }
    }
}

// Builds a [1, max_position_embeddings, rotary_ndims] cos/sin LUT pair as graph
// Constants. Used by every RoPE flavour except LongRoPE, which gets host-fed model
// inputs instead.
static ov::OutputVector makeCosSinCache(const size_t max_position_embeddings,
                                        const std::shared_ptr<ov::Node> inverse_frequencies,
                                        bool duplicate = true) {
    const auto inverse_freq_fp32 = ov::as_type_ptr<ov::op::v0::Constant>(inverse_frequencies)->cast_vector<float>();
    const size_t rotary_ndims = duplicate ? inverse_freq_fp32.size() * 2 : inverse_freq_fp32.size();

    const ov::Shape table_shape{1, max_position_embeddings, rotary_ndims};
    ov::Tensor lut_cos(ov::element::f16, table_shape);
    ov::Tensor lut_sin(ov::element::f16, table_shape);
    writeCosSinRows(inverse_freq_fp32,
                    duplicate,
                    max_position_embeddings,
                    lut_cos.data<ov::float16>(),
                    lut_sin.data<ov::float16>());

    auto Cos = std::make_shared<ov::op::v0::Constant>(lut_cos);
    auto Sin = std::make_shared<ov::op::v0::Constant>(lut_sin);

    return {Cos, Sin};
}

static ov::NodeVector calculate_freq(const std::shared_ptr<ov::Node> short_factor_node,
                                     const std::shared_ptr<ov::Node> long_factor_node,
                                     const std::shared_ptr<ov::Node> multiply_node,
                                     const std::shared_ptr<ov::Node> power_node) {
    const auto short_factor = ov::as_type_ptr<ov::op::v0::Constant>(short_factor_node)->cast_vector<float>();
    const auto long_factor = ov::as_type_ptr<ov::op::v0::Constant>(long_factor_node)->cast_vector<float>();
    const auto multiply_const = ov::as_type_ptr<ov::op::v0::Constant>(multiply_node)->cast_vector<float>();
    const auto power_const = ov::as_type_ptr<ov::op::v0::Constant>(power_node)->cast_vector<float>();
    auto factor_size = short_factor.size();

    OPENVINO_ASSERT(short_factor.size() == multiply_const.size() && long_factor.size() == multiply_const.size(),
                    "Invalid constants for LongRopePatternPhi_v5, expected same size for short_factor, long_factor "
                    "and multiply_const");
    OPENVINO_ASSERT(power_const.size() == 1,
                    "Invalid constants for LongRopePatternPhi_v5, expected single value for power_const");

    std::vector<float> freq(factor_size, 0.0f);
    std::vector<float> freq_long(factor_size, 0.0f);
    for (size_t i = 0; i < factor_size; i++) {
        freq[i] = std::pow(short_factor[i] * multiply_const[i], power_const[0]);
        freq_long[i] = std::pow(long_factor[i] * multiply_const[i], power_const[0]);
    }

    auto inv_freq = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape({factor_size}), freq);
    auto inv_freq_long = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape({factor_size}), freq_long);

    return {inv_freq, inv_freq_long};
}

bool is_valid_longrope_matmul(const std::shared_ptr<ov::Node>& input) {
    auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(input);
    if (!matmul || matmul->get_input_size() != 2) {
        return false;
    }
    if (ov::is_type<ov::op::v3::Broadcast>(matmul->input_value(0).get_node())) {
        return true;
    }
    // Without Broadcast, only untransposed [1, N, 1] frequencies are supported.
    const auto& shape = matmul->get_input_partial_shape(0);
    return !matmul->get_transpose_a() && shape.is_static() && shape.rank() == 3 && shape[0] == 1 && shape[2] == 1;
}

bool is_valid_longrope_frequency_concat(const std::shared_ptr<ov::Node>& input) {
    auto concat = ov::as_type_ptr<ov::op::v0::Concat>(input);
    if (!concat || concat->get_input_size() == 0) {
        return false;
    }
    auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(concat->input_value(0).get_node_shared_ptr());
    if (!transpose || transpose->get_input_size() != 2) {
        return false;
    }
    auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(transpose->input_value(0).get_node_shared_ptr());
    if (!matmul || matmul->get_input_size() != 2) {
        return false;
    }
    if (ov::is_type<ov::op::v3::Broadcast>(matmul->input_value(0).get_node())) {
        return true;
    }
    if (concat->get_input_size() != 2 || concat->input_value(0) != concat->input_value(1)) {
        return false;
    }
    const auto rank = concat->get_output_partial_shape(0).rank();
    if (rank.is_dynamic()) {
        return false;
    }
    auto axis = concat->get_axis();
    if (axis < 0) {
        axis += rank.get_length();
    }
    return axis == rank.get_length() - 1;
}

// The cache gathers with the position_ids Parameter directly, so a Reshape on it must keep its shape.
bool is_identity_reshape(const std::shared_ptr<ov::Node>& node) {
    const auto& input_shape = node->get_input_partial_shape(0);
    return input_shape.is_static() && input_shape == node->get_output_partial_shape(0);
}

void replaceSinCosByCache(int max_prompt_len, const ov::OutputVector& cache, const pre_compute::RopePatternDesc* rpe) {
    auto inv_freq_size = ov::shape_size(rpe->matched_inv_freq->get_shape());

    LOG_VERB("Making sin-cos cache of size: " << max_prompt_len << "x" << inv_freq_size);

    // Step 1: Define axis (gather along axis 1)
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});

    // Step 2: Apply Gather for cos and sin
    auto gather_cos = std::make_shared<ov::op::v8::Gather>(cache[0], rpe->matched_position_ids, axis);
    auto gather_sin = std::make_shared<ov::op::v8::Gather>(cache[1], rpe->matched_position_ids, axis);
    LOG_VERB("Created gather op facilitate LUT search: " << gather_cos->get_name() << ", " << gather_cos->get_shape());

    // Step 2: convert fp16->fp32
    auto cos_fp32 = std::make_shared<ov::op::v0::Convert>(gather_cos, ov::element::f32);
    auto sin_fp32 = std::make_shared<ov::op::v0::Convert>(gather_sin, ov::element::f32);

    // Create the squeeze operation required after gather
    auto squeeze_cos = std::make_shared<ov::op::v0::Squeeze>(cos_fp32, axis);
    auto squeeze_sin = std::make_shared<ov::op::v0::Squeeze>(sin_fp32, axis);

    LOG_VERB("Created squeeze_cos op to reduce axis=1: " << squeeze_cos->get_name() << ", "
                                                         << squeeze_cos->get_shape());
    LOG_VERB("Created squeeze_sin op to reduce axis=1: " << squeeze_sin->get_name() << ", "
                                                         << squeeze_sin->get_shape());

    LOG_VERB("Rope cos detected at: " << rpe->matched_cos->get_name() << ", replacing by cache node: "
                                      << gather_cos->get_name() << ", " << gather_cos->get_shape());
    LOG_VERB("Rope sin detected at: " << rpe->matched_sin->get_name() << ", replacing by cache node: "
                                      << gather_sin->get_name() << ", " << gather_sin->get_shape());

    // replacing sin with gather op
    ov::replace_node(rpe->matched_cos, squeeze_cos);
    ov::replace_node(rpe->matched_sin, squeeze_sin);

    // disconnecting gather from rest or subgraph started from concat_1 - only present when the
    // Broadcast node (and its ShapeOf->Gather->Concat shape-compute chain) actually matched.
    if (rpe->matched_concat) {
        auto gather_input_to_concat = rpe->matched_concat->input(0);
        gather_input_to_concat.get_source_output().remove_target_input(gather_input_to_concat);
    }
}

}  // namespace

bool ov::npuw::patterns::pre_compute::RopePatternLLama2::is_valid_match(
    const std::shared_ptr<ov::Node>& sin_input) const {
    // When the Broadcast was bypassed (optional `broadcast` matched directly on inv_freq),
    // matched_inv_freq is used as-is with no reshaping, so any extra non-singleton dim (e.g. a
    // real batch dim) would be silently flattened into the frequency axis by makeCosSinCache,
    // corrupting the LUT's shape. Only a singleton-batch direct constant is supported there.
    if (!matched_concat) {
        const auto& inv_freq_shape = matched_inv_freq->get_shape();
        const auto non_unit_dims = std::count_if(inv_freq_shape.begin(), inv_freq_shape.end(), [](size_t dim) {
            return dim != 1;
        });
        if (non_unit_dims > 1) {
            return false;
        }
    }

    // concat_2 matches any Concat following Transpose (2nd input unconstrained), but only
    // torch.cat([freqs, freqs], dim=-1) - both inputs being the exact same tensor - actually
    // duplicates the frequencies. Anything else (e.g. padding with zeros for partial-rotary
    // models) must not be treated as duplication, or the cached LUT's second half would be wrong.
    if (duplicate_freqs && sin_input->input_value(0) != sin_input->input_value(1)) {
        return false;
    }

    return true;
}

ov::npuw::patterns::pre_compute::RopePatternLLama2::RopePatternLLama2() : matcher("sin-cos-matcher") {
    auto shape_of = opp::wrap_type<ov::op::v3::ShapeOf>({opp::any_input()});
    auto gather = opp::wrap_type<ov::op::v8::Gather>({shape_of, opp::any_input(), opp::any_input()});
    auto concat_1 = opp::wrap_type<ov::op::v0::Concat>({gather, opp::any_input(), opp::any_input()});
    // here we can seen inverse frequencies as a parameter or constant depending on partitioner passes
    auto inv_freq = opp::wrap_type<ov::op::v0::Constant>();
    auto inv_freq_convert = opp::optional<ov::op::v0::Convert>({inv_freq->output(0)});
    // Normally inv_freq is dynamically broadcast to the position_ids-derived shape via a
    // ShapeOf->Gather->Concat->Broadcast chain. Some models (e.g. Qwen3) export this already
    // folded into a plain (already-broadcast-shaped) Constant/Convert with no live Broadcast op -
    // make the Broadcast optional so the matcher still finds the pattern in that case (falls
    // back to matching inv_freq_convert's output directly, see Optional's "match by 1st input").
    auto broadcast = opp::optional<ov::op::v3::Broadcast>({inv_freq_convert, concat_1});
    auto position_ids = opp::wrap_type<ov::op::v0::Parameter>();
    auto position_reshape =
        opp::optional<ov::op::v1::Reshape>({position_ids, opp::wrap_type<ov::op::v0::Constant>()},
                                           opp::op::Predicate(is_identity_reshape, "is_identity_reshape"));
    auto unsqueeze = opp::wrap_type<ov::op::v0::Unsqueeze>({position_reshape, opp::wrap_type<ov::op::v0::Constant>()});
    auto convert = opp::wrap_type<ov::op::v0::Convert>({unsqueeze});
    auto matmul = opp::wrap_type<ov::op::v0::MatMul>({broadcast, convert});
    auto transpose = opp::wrap_type<ov::op::v1::Transpose>({matmul, opp::any_input()});
    // Optional Concat between Transpose and Sin/Cos: present in LLama2-style RoPE
    // (torch.cat([freqs, freqs], dim=-1)), absent in GPT-style RoPE (inv_freq shape [1, n, 1]).
    auto concat_2 = opp::optional<ov::op::v0::Concat>({transpose->output(0), opp::any_input()});
    auto output_sin = opp::wrap_type<ov::op::v0::Sin>({concat_2});
    auto output_cos = opp::wrap_type<ov::op::v0::Cos>({concat_2});

    bind_match = [OV_CAPTURE_CPY_AND_THIS](const auto& map_sin, const auto& map_cos) {
        this->matched_position_ids = map_sin.at(position_ids).get_node_shared_ptr();
        // concat_1 only participates in the match when the Broadcast node is actually present -
        // when it was folded away (see comment above `broadcast`), concat_1 is left unmatched.
        if (const auto it = map_sin.find(concat_1); it != map_sin.end()) {
            this->matched_concat = it->second.get_node_shared_ptr();
        }
        this->matched_inv_freq = map_sin.at(inv_freq).get_node_shared_ptr();
        this->matched_cos = map_cos.at(output_cos).get_node_shared_ptr();
        this->matched_sin = map_sin.at(output_sin).get_node_shared_ptr();

        // Determine if freq duplication was applied by inspecting the actual graph:
        // sin's direct input is Concat (LLama2-style) or Transpose (GPT-style, no dup).
        auto sin_input = this->matched_sin->input_value(0).get_node_shared_ptr();
        this->duplicate_freqs = ov::is_type<ov::op::v0::Concat>(sin_input);

        // The optional nodes above (`broadcast`, `concat_2`) make the pattern match graph shapes
        // it can't actually handle correctly; reject those rather than silently miscomputing the
        // LUT. is_valid_match() below holds both checks together to keep the vetoes in one place.
        if (!is_valid_match(sin_input)) {
            this->accept_match = false;
            return;
        }

        LOG_VERB("Rope found : sin=" << matched_sin->get_name() << ", cos=" << matched_cos->get_name()
                                     << " (duplicate_freqs=" << duplicate_freqs << ")");
    };

    matcher.register_patterns({output_sin, output_cos}, make_matcher_callback(output_sin, output_cos));
}

namespace {
// mRoPE frequencies: Transpose(MatMul(inv_freq, positions), {0, 1, 3, 2}) -> [P, B, S, F].
struct MRopeFreqs {
    std::shared_ptr<ov::Node> transpose;
    std::shared_ptr<ov::Node> inv_freq;
    ov::Output<ov::Node> positions;  // [P, B, S] integer position components
    size_t P = 0, B = 0, S = 0, F = 0;
};

std::optional<MRopeFreqs> match_mrope_freqs(const std::shared_ptr<ov::Node>& node) {
    if (!ov::is_type<ov::op::v1::Transpose>(node)) {
        return std::nullopt;
    }
    auto inv_freq = opp::wrap_type<ov::op::v0::Constant>();
    auto inv_freq_convert = opp::optional<ov::op::v0::Convert>({inv_freq->output(0)});
    auto broadcast = opp::optional<ov::op::v1::Broadcast, ov::op::v3::Broadcast>({inv_freq_convert, opp::any_input()});
    auto position_ids = opp::wrap_type<ov::op::v0::Parameter>();
    // Qwen3.5 takes [3, B, S] from a [4, B, S] position input.
    auto position_slice = opp::optional<ov::op::v8::Slice>({position_ids,
                                                            opp::wrap_type<ov::op::v0::Constant>(),
                                                            opp::wrap_type<ov::op::v0::Constant>(),
                                                            opp::wrap_type<ov::op::v0::Constant>(),
                                                            opp::wrap_type<ov::op::v0::Constant>()});
    auto unsqueeze = opp::wrap_type<ov::op::v0::Unsqueeze>({position_slice, opp::wrap_type<ov::op::v0::Constant>()});
    auto convert = opp::wrap_type<ov::op::v0::Convert>({unsqueeze});
    auto matmul = opp::wrap_type<ov::op::v0::MatMul>({broadcast, convert});
    auto order = opp::wrap_type<ov::op::v0::Constant>();
    auto transpose = opp::wrap_type<ov::op::v1::Transpose>({matmul, order});

    opp::Matcher m(transpose, "mrope-freqs");
    if (!m.match(node->output(0))) {
        return std::nullopt;
    }
    const auto& map = m.get_pattern_value_map();
    const auto order_values =
        ov::as_type_ptr<ov::op::v0::Constant>(map.at(order).get_node_shared_ptr())->cast_vector<int64_t>();
    if (order_values != std::vector<int64_t>{0, 1, 3, 2}) {
        return std::nullopt;
    }
    auto matmul_node = ov::as_type_ptr<ov::op::v0::MatMul>(map.at(matmul).get_node_shared_ptr());
    if (matmul_node->get_transpose_a() || matmul_node->get_transpose_b()) {
        return std::nullopt;
    }

    MRopeFreqs freqs;
    freqs.transpose = node;
    freqs.inv_freq = map.at(inv_freq).get_node_shared_ptr();
    auto unsqueeze_node = map.at(unsqueeze).get_node_shared_ptr();
    freqs.positions = unsqueeze_node->input_value(0);

    // The table is valid only if T[a, b, s, j] == inv_freq[j] * positions[a, b, s]. This holds
    // for inv_freq [1, 1, F, 1] (only replicated by the Broadcast) times positions
    // [P, B, 1, S]: the MatMul contracts a dimension of size 1.
    const auto& inv_freq_shape = freqs.inv_freq->get_shape();
    if (inv_freq_shape.size() != 4 || inv_freq_shape[0] != 1 || inv_freq_shape[1] != 1 || inv_freq_shape[3] != 1 ||
        inv_freq_shape[2] == 0) {
        return std::nullopt;
    }
    freqs.F = inv_freq_shape[2];
    if (const auto it = map.find(broadcast); it != map.end()) {
        if (auto bcast = ov::as_type_ptr<ov::op::util::BroadcastBase>(it->second.get_node_shared_ptr())) {
            const auto mode = bcast->get_broadcast_spec().m_type;
            if (mode != ov::op::BroadcastType::NUMPY && mode != ov::op::BroadcastType::BIDIRECTIONAL) {
                return std::nullopt;
            }
        }
    }

    const auto& pos_shape = freqs.positions.get_partial_shape();
    const auto& out_shape = node->get_output_partial_shape(0);
    const auto pos_type = freqs.positions.get_element_type();
    if (!pos_shape.is_static() || !out_shape.is_static() || pos_shape.size() != 3 ||
        node->get_output_element_type(0) != ov::element::f32 ||
        (pos_type != ov::element::i32 && pos_type != ov::element::i64)) {
        return std::nullopt;
    }
    freqs.P = pos_shape[0].get_length();
    freqs.B = pos_shape[1].get_length();
    freqs.S = pos_shape[2].get_length();
    if (freqs.P == 0 || freqs.B == 0 || freqs.S == 0) {
        return std::nullopt;
    }
    const auto& unsqueeze_shape = unsqueeze_node->get_output_partial_shape(0);
    const auto& lhs_shape = matmul_node->get_input_partial_shape(0);
    if (unsqueeze_shape != ov::PartialShape{ov::Shape{freqs.P, freqs.B, 1, freqs.S}} || !lhs_shape.is_static() ||
        lhs_shape.size() != 4 || lhs_shape[2] != static_cast<int64_t>(freqs.F) || lhs_shape[3] != 1 ||
        out_shape.to_shape() != ov::Shape{freqs.P, freqs.B, freqs.S, freqs.F}) {
        return std::nullopt;
    }
    return freqs;
}

// Ops that only move or copy values from their data inputs; their other inputs (indices,
// axes, shapes) only control which elements are copied. Returns the data input ports, or
// nothing for any other op. A probe can read which element such an op copies, but not
// the result of arithmetic.
std::optional<std::vector<size_t>> data_movement_inputs(const ov::Node* node) {
    if (const auto scatter = ov::as_type<const ov::op::v15::ScatterNDUpdate>(node)) {
        if (scatter->get_reduction() != ov::op::v15::ScatterNDUpdate::Reduction::NONE) {
            return std::nullopt;
        }
        return std::vector<size_t>{0, 2};
    }
    if (ov::is_type_any_of<ov::op::v3::ScatterNDUpdate, ov::op::v3::ScatterUpdate>(node)) {
        return std::vector<size_t>{0, 2};
    }
    if (ov::is_type<ov::op::v0::Concat>(node)) {
        std::vector<size_t> all(node->get_input_size());
        std::iota(all.begin(), all.end(), size_t{0});
        return all;
    }
    if (ov::is_type_any_of<ov::op::v1::Gather,
                           ov::op::v7::Gather,
                           ov::op::v8::Gather,
                           ov::op::v8::Slice,
                           ov::op::v1::StridedSlice,
                           ov::op::v1::Reshape,
                           ov::op::v0::Squeeze,
                           ov::op::v15::Squeeze,
                           ov::op::v0::Unsqueeze,
                           ov::op::v1::Transpose,
                           ov::op::v1::Broadcast,
                           ov::op::v3::Broadcast,
                           ov::op::v1::Split,
                           ov::op::v1::VariadicSplit,
                           ov::op::v0::Tile>(node)) {
        return std::vector<size_t>{0};
    }
    return std::nullopt;
}

// The subgraph between the frequencies T and the duplicated value X, copied into a model
// with one Parameter in place of T.
struct MRopeSelection {
    MRopeFreqs freqs;
    std::shared_ptr<ov::Model> probe_model;  // nullptr when X is T itself
};

// Copies the subgraph X <- T. Each value is either control (computed from Constants and
// static shapes only) or data (copied from T). Data must flow only through the data inputs
// of data-movement ops, and these inputs must take only data. So each element of X is a
// copy of one element of T, at a position that does not depend on the values of T.
std::optional<MRopeSelection> extract_mrope_selection(const ov::Output<ov::Node>& x) {
    constexpr size_t max_nodes = 512;

    struct Copied {
        ov::Output<ov::Node> value;
        bool data;
    };
    std::optional<MRopeFreqs> freqs;
    std::shared_ptr<ov::op::v0::Parameter> probe_input;
    std::unordered_map<ov::Node*, std::pair<std::shared_ptr<ov::Node>, bool>> clones;
    size_t visited = 0;

    std::function<std::optional<Copied>(const ov::Output<ov::Node>&)> copy;
    copy = [&](const ov::Output<ov::Node>& value) -> std::optional<Copied> {
        auto node = value.get_node_shared_ptr();
        if (freqs && node == freqs->transpose) {
            return Copied{probe_input->output(0), true};
        }
        if (auto it = clones.find(node.get()); it != clones.end()) {
            return Copied{it->second.first->output(value.get_index()), it->second.second};
        }
        if (++visited > max_nodes) {
            return std::nullopt;
        }
        std::shared_ptr<ov::Node> clone;
        bool data = false;
        if (ov::is_type<ov::op::v0::Constant>(node)) {
            clone = node->clone_with_new_inputs({});
        } else if (ov::is_type_any_of<ov::op::v0::ShapeOf, ov::op::v3::ShapeOf>(node) &&
                   node->get_input_partial_shape(0).is_static()) {
            // A static shape is control, also if it is the shape of T or of a copy of T.
            const auto shape = node->get_input_shape(0);
            clone = ov::op::v0::Constant::create(node->get_output_element_type(0),
                                                 ov::Shape{shape.size()},
                                                 std::vector<int64_t>(shape.begin(), shape.end()));
        } else if (auto match = match_mrope_freqs(node)) {
            if (freqs) {
                return std::nullopt;  // a second frequency source
            }
            freqs = std::move(match);
            probe_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, node->get_output_shape(0));
            return Copied{probe_input->output(0), true};
        } else {
            if (node->get_input_size() == 0 || ov::op::util::is_parameter(node)) {
                return std::nullopt;  // the selection must depend on T and Constants only
            }
            // The probe evaluates the selection once. A value that can change between
            // inferences (random, state, subgraph) must not become a fixed mask.
            if (ov::is_type_any_of<ov::op::v8::RandomUniform, ov::op::util::ReadValueBase>(node) ||
                ov::op::util::is_sink(node) || ov::is_type<ov::op::util::MultiSubGraphOp>(node)) {
                return std::nullopt;
            }
            ov::OutputVector inputs;
            std::vector<bool> input_is_data;
            for (const auto& input : node->input_values()) {
                auto copied = copy(input);
                if (!copied) {
                    return std::nullopt;
                }
                inputs.push_back(copied->value);
                input_is_data.push_back(copied->data);
            }
            data = std::any_of(input_is_data.begin(), input_is_data.end(), [](bool d) {
                return d;
            });
            if (data) {
                const auto data_ports = data_movement_inputs(node.get());
                if (!data_ports) {
                    return std::nullopt;
                }
                for (size_t port = 0; port < input_is_data.size(); port++) {
                    const bool is_data_port =
                        std::find(data_ports->begin(), data_ports->end(), port) != data_ports->end();
                    if (input_is_data[port] != is_data_port) {
                        return std::nullopt;  // constant values in the data, or control from T values
                    }
                }
            }
            clone = node->clone_with_new_inputs(inputs);
        }
        clones[node.get()] = {clone, data};
        return Copied{clone->output(value.get_index()), data};
    };

    // X itself may be T: the components are selected after Sin/Cos (Qwen2.5-VL).
    if (auto match = match_mrope_freqs(x.get_node_shared_ptr())) {
        return MRopeSelection{std::move(*match), nullptr};
    }
    auto probe_output = copy(x);
    if (!probe_output || !probe_output->data || !freqs) {
        return std::nullopt;
    }
    auto result = std::make_shared<ov::op::v0::Result>(probe_output->value);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{probe_input});
    return MRopeSelection{std::move(*freqs), model};
}

// Runs the selection model on `probe` and returns its [B, S, F] output, or nothing on failure.
std::optional<ov::Tensor> run_probe(const std::shared_ptr<ov::Model>& model, const ov::Tensor& probe) {
    const auto& result = model->get_results().front();
    if (result->get_output_partial_shape(0).is_dynamic() || result->get_output_element_type(0) != ov::element::f32) {
        return std::nullopt;
    }
    ov::TensorVector outputs{ov::Tensor(ov::element::f32, result->get_output_shape(0))};
    try {
        if (!model->evaluate(outputs, ov::TensorVector{probe})) {
            return std::nullopt;
        }
    } catch (const std::exception& e) {
        LOG_DEBUG("mRoPE selection probe failed: " << e.what());
        return std::nullopt;
    }
    return outputs.front();
}

// Finds, for each column j of X [B, S, F], the component a with X[b, s, j] == T[a, b, s, j]
// for all b and s. The first probe encodes (a, j), the second one (b, s); both are
// exact in f32. Returns nothing if X is not such a column-wise selection of T.
std::optional<std::vector<size_t>> probe_mrope_components(const MRopeSelection& sel) {
    const auto& f = sel.freqs;
    const size_t rows = f.B * f.S;
    constexpr size_t max_exact = size_t{1} << 24;  // integers stay exact in f32 below this
    if (f.P * f.F + 1 >= max_exact || rows + 1 >= max_exact) {
        return std::nullopt;
    }
    const ov::Shape t_shape{f.P, f.B, f.S, f.F};
    ov::Tensor probe_col(ov::element::f32, t_shape);
    ov::Tensor probe_row(ov::element::f32, t_shape);
    auto* pc = probe_col.data<float>();
    auto* pr = probe_row.data<float>();
    for (size_t a = 0; a < f.P; a++) {
        for (size_t r = 0; r < rows; r++) {
            for (size_t j = 0; j < f.F; j++) {
                const size_t i = (a * rows + r) * f.F + j;
                // +1 keeps a zero fill (e.g. a broadcast Constant) from passing as element 0.
                pc[i] = static_cast<float>(a * f.F + j + 1);
                pr[i] = static_cast<float>(r + 1);
            }
        }
    }
    const auto out_col = run_probe(sel.probe_model, probe_col);
    const auto out_row = run_probe(sel.probe_model, probe_row);
    if (!out_col || !out_row || out_col->get_shape() != ov::Shape{f.B, f.S, f.F}) {
        return std::nullopt;
    }

    const auto* oc = out_col->data<const float>();
    const auto* orow = out_row->data<const float>();
    std::vector<size_t> components(f.F);
    for (size_t j = 0; j < f.F; j++) {
        // Check the range before the conversion to an integer.
        if (!(oc[j] >= 1.0f && oc[j] <= static_cast<float>(f.P * f.F))) {
            return std::nullopt;
        }
        const auto code = static_cast<size_t>(oc[j]);
        if (oc[j] != static_cast<float>(code) || (code - 1) % f.F != j) {
            return std::nullopt;
        }
        components[j] = (code - 1) / f.F;
    }
    for (size_t r = 0; r < rows; r++) {
        for (size_t j = 0; j < f.F; j++) {
            const size_t i = r * f.F + j;
            if (oc[i] != oc[j] || orow[i] != static_cast<float>(r + 1)) {
                return std::nullopt;
            }
        }
    }
    return components;
}
}  // namespace

ov::npuw::patterns::pre_compute::RopePatternMRope::RopePatternMRope() : matcher("mrope-sin-cos-matcher") {
    auto concat_dup = opp::wrap_type<ov::op::v0::Concat>({opp::any_input(), opp::any_input()});
    auto output_sin = opp::wrap_type<ov::op::v0::Sin>({concat_dup});
    auto output_cos = opp::wrap_type<ov::op::v0::Cos>({concat_dup});

    bind_match = [OV_CAPTURE_CPY_AND_THIS](const auto& map_sin, const auto& map_cos) {
        this->accept_match = false;
        auto concat = ov::as_type_ptr<ov::op::v0::Concat>(map_sin.at(concat_dup).get_node_shared_ptr());
        // Only torch.cat([x, x], dim=-1) duplicates the frequencies.
        const auto rank = concat->get_output_partial_shape(0).rank();
        if (concat->input_value(0) != concat->input_value(1) || rank.is_dynamic()) {
            return;
        }
        auto axis = concat->get_axis();
        if (axis < 0) {
            axis += rank.get_length();
        }
        if (axis != rank.get_length() - 1) {
            return;
        }

        auto selection = extract_mrope_selection(concat->input_value(0));
        if (!selection) {
            return;
        }
        std::vector<size_t> components;
        if (selection->probe_model) {
            auto probed = probe_mrope_components(*selection);
            if (!probed) {
                LOG_DEBUG("mRoPE candidate at " << concat->get_friendly_name()
                                                << " is not a column-wise selection, skipped");
                return;
            }
            components = std::move(*probed);
        }

        const auto& f = selection->freqs;
        const ov::Shape expected_shape =
            components.empty() ? ov::Shape{f.P, f.B, f.S, 2 * f.F} : ov::Shape{f.B, f.S, 2 * f.F};
        const auto& sin_shape = concat->get_output_partial_shape(0);
        if (!sin_shape.is_static() || sin_shape.to_shape() != expected_shape ||
            !concat->get_output_element_type(0).is_real()) {
            return;
        }
        this->matched_inv_freq = selection->freqs.inv_freq;
        this->matched_position_ids = selection->freqs.positions.get_node_shared_ptr();
        this->matched_sin = map_sin.at(output_sin).get_node_shared_ptr();
        this->matched_cos = map_cos.at(output_cos).get_node_shared_ptr();
        this->matched_concat = nullptr;
        this->duplicate_freqs = true;
        this->matched_num_components = selection->freqs.P;
        this->matched_column_components.clear();
        // The duplicated half uses the same components as the first half.
        for (size_t c = 0; c < 2 * components.size(); c++) {
            this->matched_column_components.push_back(components[c % components.size()]);
        }
        this->accept_match = true;

        LOG_VERB("Rope found : sin=" << matched_sin->get_name() << ", cos=" << matched_cos->get_name()
                                     << " (mRoPE, components=" << matched_num_components
                                     << ", selected=" << !matched_column_components.empty() << ")");
    };

    auto callback = make_matcher_callback(output_sin, output_cos);
    matcher.register_patterns({output_sin, output_cos}, [output_sin, output_cos, callback](const auto& matches) {
        if (matches.count(output_sin) && matches.count(output_cos)) {
            callback(matches);
        }
    });
}

namespace {
// Replaces the mRoPE Sin/Cos [.., 2F] by rows of a [1, M, 2F] f16 cos/sin table, one row per
// position component: [P, B, S, 2F]. Without a selection, these rows are the Sin/Cos output.
// With a selection, column c takes the row of its component: an exact 0/1 mask Multiply and
// a ReduceSum over P give [B, S, 2F].
void replaceMRopeSinCosByCache(uint32_t max_prompt_len, const pre_compute::RopePatternMRope* rpe) {
    const auto cache = makeCosSinCache(max_prompt_len, rpe->matched_inv_freq, true);
    const auto positions = rpe->matched_position_ids->output(0);
    const size_t P = rpe->matched_num_components;
    const auto& columns = rpe->matched_column_components;

    // The mask removes an unselected row only if its values are finite (0 * NaN = NaN).
    // A table row is not finite only when position * inv_freq overflows f32.
    if (!columns.empty()) {
        for (const auto& table : cache) {
            const auto values =
                ov::as_type_ptr<ov::op::v0::Constant>(table.get_node_shared_ptr())->cast_vector<float>();
            if (!std::all_of(values.begin(), values.end(), [](float v) {
                    return std::isfinite(v);
                })) {
                LOG_WARN("mRoPE cache for " << rpe->matched_sin->get_friendly_name()
                                            << " has non-finite values, Sin/Cos are kept");
                return;
            }
        }
    }

    std::shared_ptr<ov::op::v0::Constant> mask;
    if (!columns.empty()) {
        std::vector<ov::float16> mask_values(P * columns.size(), ov::float16{0.0f});
        for (size_t c = 0; c < columns.size(); c++) {
            mask_values[columns[c] * columns.size() + c] = ov::float16{1.0f};
        }
        mask =
            std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{P, 1, 1, columns.size()}, mask_values);
    }

    auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    auto squeeze_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto reduce_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto make_replacement = [&](const ov::Output<ov::Node>& table, const std::shared_ptr<ov::Node>& trig) {
        auto gather = std::make_shared<ov::op::v8::Gather>(table, positions, gather_axis);  // [1, P, B, S, 2F]
        std::shared_ptr<ov::Node> rows = std::make_shared<ov::op::v0::Squeeze>(gather, squeeze_axis);
        ov::NodeVector new_nodes{table.get_node_shared_ptr(), gather_axis, squeeze_axis, gather, rows};
        if (mask) {
            auto masked = std::make_shared<ov::op::v1::Multiply>(rows, mask);
            rows = std::make_shared<ov::op::v1::ReduceSum>(masked, reduce_axis, false);
            new_nodes.insert(new_nodes.end(), {mask, reduce_axis, masked, rows});
        }
        auto replacement = std::make_shared<ov::op::v0::Convert>(rows, trig->get_output_element_type(0));
        new_nodes.push_back(replacement);
        ov::copy_runtime_info(trig, new_nodes);
        replacement->set_friendly_name(trig->get_friendly_name());
        OPENVINO_ASSERT(replacement->get_output_partial_shape(0) == trig->get_output_partial_shape(0),
                        "mRoPE cache output ",
                        replacement->get_output_partial_shape(0),
                        " does not match ",
                        trig->get_friendly_name(),
                        " output ",
                        trig->get_output_partial_shape(0));
        LOG_VERB("Rope " << trig->get_name() << " replaced by mRoPE cache node " << gather->get_name());
        ov::replace_node(trig, replacement);
    };

    LOG_VERB("Making sin-cos cache of size: " << max_prompt_len << "x"
                                              << ov::shape_size(rpe->matched_inv_freq->get_shape()) << " (mRoPE)");
    make_replacement(cache[0], rpe->matched_cos);
    make_replacement(cache[1], rpe->matched_sin);
}
}  // namespace

ov::npuw::patterns::pre_compute::LongRopePatternPhi::LongRopePatternPhi() : matcher("sin-cos-matcher") {
    auto MakeConstant = []() {
        return opp::wrap_type<ov::op::v0::Constant>();
    };

    auto make_select_pattern = [&](const std::shared_ptr<ov::Node>& position_ids,
                                   const std::shared_ptr<ov::Node>& inv_freq_short,
                                   const std::shared_ptr<ov::Node>& inv_freq_long) {
        auto red_max = opp::wrap_type<ov::op::v1::ReduceMax>({position_ids, MakeConstant()});
        auto cond_offset = MakeConstant();
        auto add = opp::wrap_type<ov::op::v1::Add>({red_max, cond_offset});
        auto context_limit = MakeConstant();
        // max(position_ids) + 1 <= original_max_position_embeddings
        auto leq = opp::wrap_type<ov::op::v1::LessEqual>({add, context_limit});

        auto inv_freq_short_conv = opp::optional<ov::op::v0::Convert>({inv_freq_short->output(0)});
        auto inv_freq_long_conv = opp::optional<ov::op::v0::Convert>({inv_freq_long->output(0)});

        // max(position_ids) + 1 <= original_max_position_embeddings ? short_factor : long_factor;
        auto select = opp::wrap_type<ov::op::v1::Select>({leq, inv_freq_short_conv, inv_freq_long_conv});
        auto unsqueeze = opp::optional<ov::op::v0::Unsqueeze>({select, MakeConstant()});
        auto unsqueeze_1 = opp::optional<ov::op::v0::Unsqueeze>({unsqueeze, MakeConstant()});

        return std::make_tuple(unsqueeze_1, leq, red_max, context_limit, cond_offset);
    };

    auto position_ids = opp::wrap_type<ov::op::v0::Parameter>();

    auto inv_freq_short = MakeConstant();
    auto inv_freq_long = MakeConstant();

    auto select_cond_max_pos_id = make_select_pattern(position_ids, inv_freq_short, inv_freq_long);
    auto select = std::get<0>(select_cond_max_pos_id);
    auto cond = std::get<1>(select_cond_max_pos_id);
    auto max_pos_id = std::get<2>(select_cond_max_pos_id);
    auto context_limit = std::get<3>(select_cond_max_pos_id);
    auto cond_offset = std::get<4>(select_cond_max_pos_id);

    auto shape_of = opp::wrap_type<ov::op::v3::ShapeOf>({opp::any_input()});
    auto gather = opp::wrap_type<ov::op::v8::Gather>({shape_of, opp::any_input(), opp::any_input()});
    auto concat_1 = opp::wrap_type<ov::op::v0::Concat>({gather, opp::any_input(), opp::any_input()});
    // here we can seen inverse frequencies as a parameter or constant depending on partitioner passes
    auto broadcast = opp::optional<ov::op::v3::Broadcast>({select, concat_1});
    auto unsqueeze = opp::wrap_type<ov::op::v0::Unsqueeze>({position_ids, MakeConstant()});
    auto convert = opp::wrap_type<ov::op::v0::Convert>({unsqueeze});
    auto matmul =
        opp::wrap_type<ov::op::v0::MatMul>({broadcast, convert},
                                           opp::op::Predicate(is_valid_longrope_matmul, "is_valid_longrope_matmul"));
    auto transpose = opp::wrap_type<ov::op::v1::Transpose>(
        {matmul, opp::wrap_type<ov::op::v0::Constant>(opp::value_matches("0, 2, 1"))});
    auto concat_2 = opp::wrap_type<ov::op::v0::Concat>(
        {transpose, opp::any_input()},
        opp::op::Predicate(is_valid_longrope_frequency_concat, "is_valid_longrope_frequency_concat"));
    auto output_sin = opp::wrap_type<ov::op::v0::Sin>({concat_2});
    auto output_cos = opp::wrap_type<ov::op::v0::Cos>({concat_2});

    bind_match = [OV_CAPTURE_CPY_AND_THIS](const auto& map_sin, const auto& map_cos) {
        this->matched_position_ids = map_sin.at(position_ids).get_node_shared_ptr();
        this->matched_concat = nullptr;
        if (const auto it = map_sin.find(concat_1); it != map_sin.end()) {
            this->matched_concat = it->second.get_node_shared_ptr();
        }
        this->matched_inv_freq = map_sin.at(inv_freq_short).get_node_shared_ptr();
        this->matched_inv_freq_long = map_sin.at(inv_freq_long).get_node_shared_ptr();
        this->matched_context_limit = map_sin.at(context_limit).get_node_shared_ptr();
        this->matched_cond_offset = map_sin.at(cond_offset).get_node_shared_ptr();
        this->matched_cond = map_sin.at(cond).get_node_shared_ptr();
        this->max_pos_id = map_sin.at(max_pos_id).get_node_shared_ptr();

        this->matched_cos = map_cos.at(output_cos).get_node_shared_ptr();
        this->matched_sin = map_sin.at(output_sin).get_node_shared_ptr();

        LOG_VERB("Rope found : sin=" << matched_sin->get_name() << ", cos=" << matched_cos->get_name());
    };

    matcher.register_patterns({output_sin, output_cos}, make_matcher_callback(output_sin, output_cos));
}

ov::npuw::patterns::pre_compute::LongRopePatternPhi_v5::LongRopePatternPhi_v5() : matcher("sin-cos-matcher") {
    auto MakeConstant = []() {
        return opp::wrap_type<ov::op::v0::Constant>();
    };

    auto make_select_pattern = [&](const std::shared_ptr<ov::Node>& position_ids,
                                   const std::shared_ptr<ov::Node>& short_factor,
                                   const std::shared_ptr<ov::Node>& long_factor,
                                   const std::shared_ptr<ov::Node>& multiply_const,
                                   const std::shared_ptr<ov::Node>& power_const) {
        auto red_max = opp::wrap_type<ov::op::v1::ReduceMax>({position_ids, MakeConstant()});
        auto cond_offset = MakeConstant();
        auto add = opp::wrap_type<ov::op::v1::Add>({red_max, cond_offset});
        auto context_limit = MakeConstant();
        // max(position_ids) + 1 > original_max_position_embeddings
        auto greater = opp::wrap_type<ov::op::v1::Greater>({add, context_limit});

        auto short_factor_conv = opp::optional<ov::op::v0::Convert>({short_factor->output(0)});
        auto long_factor_conv = opp::optional<ov::op::v0::Convert>({long_factor->output(0)});

        // max(position_ids) + 1 > original_max_position_embeddings ? long_factor : short_factor;
        auto select = opp::wrap_type<ov::op::v1::Select>({greater, long_factor_conv, short_factor_conv});
        auto multiply = opp::wrap_type<ov::op::v1::Multiply>({select, multiply_const});
        auto power = opp::wrap_type<ov::op::v1::Power>({multiply, power_const});
        auto unsqueeze = opp::optional<ov::op::v0::Unsqueeze>({power, MakeConstant()});
        auto unsqueeze_1 = opp::optional<ov::op::v0::Unsqueeze>({unsqueeze, MakeConstant()});

        return std::make_tuple(unsqueeze_1, greater, red_max, context_limit, cond_offset);
    };

    auto position_ids = opp::wrap_type<ov::op::v0::Parameter>();

    auto short_factor = MakeConstant();
    auto long_factor = MakeConstant();

    auto multiply_const = MakeConstant();
    auto power_const = MakeConstant();

    auto select_cond_max_pos_id =
        make_select_pattern(position_ids, short_factor, long_factor, multiply_const, power_const);
    auto select = std::get<0>(select_cond_max_pos_id);
    auto cond = std::get<1>(select_cond_max_pos_id);
    auto max_pos_id = std::get<2>(select_cond_max_pos_id);
    auto context_limit = std::get<3>(select_cond_max_pos_id);
    auto cond_offset = std::get<4>(select_cond_max_pos_id);

    auto shape_of = opp::wrap_type<ov::op::v3::ShapeOf>({opp::any_input()});
    auto gather = opp::wrap_type<ov::op::v8::Gather>({shape_of, opp::any_input(), opp::any_input()});
    auto concat_1 = opp::wrap_type<ov::op::v0::Concat>({gather, opp::any_input(), opp::any_input()});
    // here we can seen inverse frequencies as a parameter or constant depending on partitioner passes
    auto broadcast = opp::optional<ov::op::v3::Broadcast>({select, concat_1});
    auto unsqueeze = opp::wrap_type<ov::op::v0::Unsqueeze>({position_ids, MakeConstant()});
    auto convert = opp::wrap_type<ov::op::v0::Convert>({unsqueeze});
    auto matmul =
        opp::wrap_type<ov::op::v0::MatMul>({broadcast, convert},
                                           opp::op::Predicate(is_valid_longrope_matmul, "is_valid_longrope_matmul"));
    auto transpose = opp::wrap_type<ov::op::v1::Transpose>(
        {matmul, opp::wrap_type<ov::op::v0::Constant>(opp::value_matches("0, 2, 1"))});
    auto concat_2 = opp::wrap_type<ov::op::v0::Concat>(
        {transpose, opp::any_input()},
        opp::op::Predicate(is_valid_longrope_frequency_concat, "is_valid_longrope_frequency_concat"));
    auto output_sin = opp::wrap_type<ov::op::v0::Sin>({concat_2});
    auto output_cos = opp::wrap_type<ov::op::v0::Cos>({concat_2});

    bind_match = [OV_CAPTURE_CPY_AND_THIS](const auto& map_sin, const auto& map_cos) {
        this->matched_position_ids = map_sin.at(position_ids).get_node_shared_ptr();
        this->matched_concat = nullptr;
        if (const auto it = map_sin.find(concat_1); it != map_sin.end()) {
            this->matched_concat = it->second.get_node_shared_ptr();
        }
        this->matched_short_factor = map_sin.at(short_factor).get_node_shared_ptr();
        this->matched_long_factor = map_sin.at(long_factor).get_node_shared_ptr();
        this->matched_context_limit = map_sin.at(context_limit).get_node_shared_ptr();
        this->matched_cond_offset = map_sin.at(cond_offset).get_node_shared_ptr();
        this->matched_multiply_const = map_sin.at(multiply_const).get_node_shared_ptr();
        this->matched_power_const = map_sin.at(power_const).get_node_shared_ptr();
        this->matched_cond = map_sin.at(cond).get_node_shared_ptr();
        this->max_pos_id = map_sin.at(max_pos_id).get_node_shared_ptr();

        this->matched_cos = map_cos.at(output_cos).get_node_shared_ptr();
        this->matched_sin = map_sin.at(output_sin).get_node_shared_ptr();

        LOG_VERB("Rope found : sin=" << matched_sin->get_name() << ", cos=" << matched_cos->get_name());
    };

    matcher.register_patterns({output_sin, output_cos}, make_matcher_callback(output_sin, output_cos));
}

namespace {
// Reads the original_max_position_embeddings constant captured by a LongRoPE pattern.
uint64_t read_context_limit(const std::shared_ptr<ov::Node>& limit_node) {
    auto limit_const = ov::as_type_ptr<ov::op::v0::Constant>(limit_node);
    OPENVINO_ASSERT(limit_const, "Invalid LongRoPE match, expected constant context limit");

    const auto limit_values = limit_const->cast_vector<int64_t>();
    OPENVINO_ASSERT(limit_values.size() == 1, "Invalid LongRoPE context limit, expected a single scalar value");
    OPENVINO_ASSERT(limit_values.front() >= 0, "Invalid LongRoPE context limit, expected a non-negative value");
    return static_cast<uint64_t>(limit_values.front());
}

// The mode switch is re-evaluated on the host as max(position_ids) >= context_limit,
// which only reproduces the graph's `max(position_ids) + offset` comparison for an
// offset of exactly 1. The matchers accept any constant there, so refuse to rewrite a
// model whose offset differs rather than silently binding the wrong coefficients.
void check_cond_offset(const std::shared_ptr<ov::Node>& offset_node) {
    auto offset_const = ov::as_type_ptr<ov::op::v0::Constant>(offset_node);
    OPENVINO_ASSERT(offset_const, "Invalid LongRoPE match, expected a constant position-id offset");

    const auto offset_values = offset_const->cast_vector<int64_t>();
    OPENVINO_ASSERT(offset_values.size() == 1 && offset_values.front() == 1,
                    "Unsupported LongRoPE model: the short/long factor switch is only supported in its "
                    "max(position_ids) + 1 vs original_max_position_embeddings form");
}

template <typename PatternT>
std::optional<uint64_t> extract_context_limit(const std::shared_ptr<ov::Model>& model) {
    auto long_rope = std::make_shared<PatternT>();
    std::optional<uint64_t> context_limit;
    long_rope->transform_cb = [&]() {
        check_cond_offset(long_rope->matched_cond_offset);
        const auto matched_limit = read_context_limit(long_rope->matched_context_limit);
        if (context_limit.has_value()) {
            OPENVINO_ASSERT(context_limit.value() == matched_limit,
                            "Inconsistent LongRoPE context limits detected in the model");
        } else {
            context_limit = matched_limit;
        }
    };
    long_rope->run_on_model(model);
    return context_limit;
}
}  // namespace

std::optional<uint64_t> ov::npuw::patterns::pre_compute::extract_longrope_context_limit(
    const std::shared_ptr<ov::Model>& model) {
    if (auto limit = extract_context_limit<LongRopePatternPhi_v5>(model)) {
        return limit;
    }
    return extract_context_limit<LongRopePatternPhi>(model);
}

ov::npuw::patterns::pre_compute::RopeCacheMatcher::RopeCacheMatcher(const uint32_t max_prompt_len,
                                                                    const std::shared_ptr<ov::Model>& model,
                                                                    LongRopeCosSin* out_tables) {
    auto rpe = std::make_shared<RopePatternLLama2>();

    rpe->transform_cb = [&]() {
        auto cache = makeCosSinCache(max_prompt_len, rpe->matched_inv_freq, rpe->duplicate_freqs);
        replaceSinCosByCache(max_prompt_len, cache, rpe.get());
    };
    rpe->run_on_model(model);

    // LongRoPE cos/sin LUTs are model inputs, not Constants: the host picks the
    // short/long factor mode and binds the matching rows, so no in-graph Select - and
    // hence no npuw_longrope_input scalar - is created for either LongRoPE pattern.
    std::shared_ptr<ov::op::v0::Parameter> lr_cos_param;
    std::shared_ptr<ov::op::v0::Parameter> lr_sin_param;

    // Replaces the matched Sin/Cos with a Gather from two freshly created f16 model
    // inputs, and reports their layout plus both inverse-frequency sets to out_tables.
    auto make_lut_inputs = [&](const pre_compute::RopePatternDesc* rpe_desc,
                               const std::vector<float>& inv_freq_short,
                               const std::vector<float>& inv_freq_long) {
        const size_t rotary_ndims = inv_freq_short.size() * 2;
        OPENVINO_ASSERT(inv_freq_short.size() == inv_freq_long.size(),
                        "Invalid LongRoPE match, expected same size for the short and long factors");

        const ov::Shape lut_shape{1, max_prompt_len, rotary_ndims};
        lr_cos_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, lut_shape);
        lr_sin_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, lut_shape);
        lr_cos_param->set_friendly_name(longrope_cos_input);
        lr_sin_param->set_friendly_name(longrope_sin_input);

        replaceSinCosByCache(max_prompt_len, {lr_cos_param, lr_sin_param}, rpe_desc);

        if (out_tables) {
            out_tables->max_len = max_prompt_len;
            out_tables->rotary_ndims = rotary_ndims;
            out_tables->inv_freq_short = inv_freq_short;
            out_tables->inv_freq_long = inv_freq_long;
        }
    };

    auto long_rpe = std::make_shared<LongRopePatternPhi>();

    long_rpe->transform_cb = [&]() {
        if (lr_cos_param) {
            return;  // one cos/sin cache per model
        }
        check_cond_offset(long_rpe->matched_cond_offset);
        // Unlike v5, here the matched constants already are the inverse frequencies.
        make_lut_inputs(long_rpe.get(),
                        ov::as_type_ptr<ov::op::v0::Constant>(long_rpe->matched_inv_freq)->cast_vector<float>(),
                        ov::as_type_ptr<ov::op::v0::Constant>(long_rpe->matched_inv_freq_long)->cast_vector<float>());
    };
    long_rpe->run_on_model(model);

    auto long_rpe_v5 = std::make_shared<LongRopePatternPhi_v5>();

    long_rpe_v5->transform_cb = [&]() {
        if (lr_cos_param) {
            return;  // one cos/sin cache per model
        }
        check_cond_offset(long_rpe_v5->matched_cond_offset);
        auto inv_freq = calculate_freq(long_rpe_v5->matched_short_factor,
                                       long_rpe_v5->matched_long_factor,
                                       long_rpe_v5->matched_multiply_const,
                                       long_rpe_v5->matched_power_const);

        // WA: to get correct sin-cos cache size
        long_rpe_v5->matched_inv_freq = inv_freq[0];
        make_lut_inputs(long_rpe_v5.get(),
                        ov::as_type_ptr<ov::op::v0::Constant>(inv_freq[0])->cast_vector<float>(),
                        ov::as_type_ptr<ov::op::v0::Constant>(inv_freq[1])->cast_vector<float>());
    };
    long_rpe_v5->run_on_model(model);

    // mRoPE runs last: the patterns above own every Sin/Cos that they match.
    auto mrope = std::make_shared<RopePatternMRope>();
    mrope->transform_cb = [&]() {
        replaceMRopeSinCosByCache(max_prompt_len, mrope.get());
    };
    mrope->run_on_model(model);

    if (lr_cos_param) {
        model->add_parameters({lr_cos_param, lr_sin_param});
        for (auto&& input : model->inputs()) {
            if (input.get_node() == lr_cos_param.get()) {
                input.set_names({lr_cos_param->get_friendly_name()});
            } else if (input.get_node() == lr_sin_param.get()) {
                input.set_names({lr_sin_param->get_friendly_name()});
            }
        }
    }
    model->validate_nodes_and_infer_types();
}

ov::npuw::patterns::pre_compute::RopeInverseFreq::RopeInverseFreq(
    ov::npuw::patterns::pre_compute::RopeInverseFreq::Results need_freq_consts,
    const std::shared_ptr<ov::Model>& model) {
    auto rpe = std::make_shared<ov::npuw::patterns::pre_compute::RopePatternLLama2>();

    rpe->transform_cb = [&]() {
        if (auto inverse_freq_constant = ov::as_type_ptr<ov::op::v0::Constant>(rpe->matched_inv_freq)) {
            LOG_VERB("Inverse Frequences Constant found: " << inverse_freq_constant->get_name());
            need_freq_consts.get().push_back(inverse_freq_constant);
            return true;
        }
        return false;  // root hasnt changed
    };
    rpe->run_on_model(model);
}

bool ov::npuw::patterns::pre_compute::RopeCache::run_on_model(const std::shared_ptr<ov::Model>& model) {
    ov::npuw::patterns::pre_compute::RopeCacheMatcher ropeCache(m_max_prompt_len, model, &m_host_tables);
    return true;
}

bool ov::npuw::patterns::pre_compute::LongRopeCosSin::rotary_ndims_matches_factor_size(size_t rotary_ndims,
                                                                                       size_t factor_size) {
    return factor_size <= std::numeric_limits<size_t>::max() / 2 && rotary_ndims == factor_size * 2;
}

void ov::npuw::patterns::pre_compute::LongRopeCosSin::rebuild_tables() {
    cos = {};
    sin = {};
    if (max_len == 0 || rotary_ndims == 0 || inv_freq_short.empty()) {
        return;
    }
    // max_len/rotary_ndims/inv_freq_short/inv_freq_long are deserialized independently from
    // a potentially untrusted blob: rotary_ndims sizes the allocation below, while
    // writeCosSinRows' row width comes from the inv_freq vectors - a mismatch here would
    // overflow the tensors it writes into (writeCosSinRows always duplicates, i.e. row
    // width == 2 * inv_freq.size()).
    OPENVINO_ASSERT(rotary_ndims_matches_factor_size(rotary_ndims, inv_freq_short.size()),
                    "Malformed LongRoPE metadata: rotary_ndims (",
                    rotary_ndims,
                    ") does not match 2 * inv_freq_short.size() (",
                    inv_freq_short.size(),
                    ")");
    OPENVINO_ASSERT(!has_long || rotary_ndims_matches_factor_size(rotary_ndims, inv_freq_long.size()),
                    "Malformed LongRoPE metadata: rotary_ndims (",
                    rotary_ndims,
                    ") does not match 2 * inv_freq_long.size() (",
                    inv_freq_long.size(),
                    ")");

    const size_t modes = has_long ? 2u : 1u;
    OPENVINO_ASSERT(max_len <= std::numeric_limits<size_t>::max() / modes &&
                        modes * max_len <= std::numeric_limits<size_t>::max() / rotary_ndims,
                    "Malformed LongRoPE metadata: table size overflow");
    const ov::Shape shape{1, modes * max_len, rotary_ndims};
    cos = ov::Tensor(ov::element::f16, shape);
    sin = ov::Tensor(ov::element::f16, shape);

    writeCosSinRows(inv_freq_short, true, max_len, cos.data<ov::float16>(), sin.data<ov::float16>());
    if (has_long) {
        writeCosSinRows(inv_freq_long,
                        true,
                        max_len,
                        cos.data<ov::float16>() + max_len * rotary_ndims,
                        sin.data<ov::float16>() + max_len * rotary_ndims);
    }
}

namespace {
ov::Tensor longrope_rows(ov::Tensor& table,
                         size_t max_len,
                         size_t rotary_ndims,
                         bool has_long,
                         size_t lut_len,
                         bool is_long) {
    OPENVINO_ASSERT(table && lut_len <= max_len, "LongRoPE LUT does not cover the requested rows");
    const size_t row_offset = (is_long && has_long) ? max_len : 0u;
    auto* rows = table.data<ov::float16>() + row_offset * rotary_ndims;
    return ov::Tensor(ov::element::f16, ov::Shape{1, lut_len, rotary_ndims}, rows);
}
}  // namespace

ov::Tensor ov::npuw::patterns::pre_compute::LongRopeCosSin::cos_rows(size_t lut_len, bool is_long) {
    return longrope_rows(cos, max_len, rotary_ndims, has_long, lut_len, is_long);
}

ov::Tensor ov::npuw::patterns::pre_compute::LongRopeCosSin::sin_rows(size_t lut_len, bool is_long) {
    return longrope_rows(sin, max_len, rotary_ndims, has_long, lut_len, is_long);
}

void ov::npuw::patterns::pre_compute::LongRopeCosSin::serialize(ov::npuw::orc::Stream& stream) {
    stream & max_len & rotary_ndims & has_long & inv_freq_short & inv_freq_long;
    if (stream.input()) {
        // Deserialization imports already-compiled child models, so RopeCache never runs
        // again - rebuild the tables here, otherwise the imported graph's npuw_lr_cos/sin
        // inputs would have nothing to bind to.
        rebuild_tables();
    }
}
