#include <algorithm>
#include <cassert>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "klay/properties.h"

namespace klay {

namespace {

using Word       = std::uint64_t;
using Support    = std::vector<Word>;
using SupportMap = std::unordered_map<const Node*, Support>;

void support_union(Support& dst, const Support& src) {
    assert(dst.size() == src.size());
    for (std::size_t i = 0; i < dst.size(); ++i)
        dst[i] |= src[i];
}

bool support_intersect(const Support& a, const Support& b) {
    assert(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i] & b[i]) return true;
    return false;
}

template <typename WordAt>
std::string format_bits(const std::vector<std::size_t>& vars,
                        std::size_t nw,
                        WordAt word_at) {
    std::ostringstream oss;
    oss << "{";
    bool first = true;
    for (std::size_t w = 0; w < nw; ++w) {
        Word word = word_at(w);
        for (std::size_t b = 0; word != 0; ++b, word >>= 1) {
            if (word & Word(1)) {
                if (!first) oss << ", ";
                oss << vars[w * 64 + b];
                first = false;
            }
        }
    }
    oss << "}";
    return oss.str();
}

std::string format_support(const Support& s,
                           const std::vector<std::size_t>& vars) {
    return format_bits(vars, s.size(), [&](std::size_t w) { return s[w]; });
}

std::string format_sym_diff(const Support& a,
                            const Support& b,
                            const std::vector<std::size_t>& vars) {
    assert(a.size() == b.size());
    return format_bits(vars, a.size(),
                       [&](std::size_t w) { return a[w] ^ b[w]; });
}

SDNNFResult check_properties(const Circuit& circuit,
                             std::size_t max_violations,
                             bool check_decomp,
                             bool check_smooth) {
    SDNNFResult result;
    if (circuit.nb_layers() == 0) return result;

    std::vector<std::size_t> vars;
    for (const auto* node : circuit.layers[0])
        if (node->type == NodeType::Leaf)
            vars.push_back(static_cast<std::size_t>(Lit(node->ix).var()));

    std::sort(vars.begin(), vars.end());
    vars.erase(std::unique(vars.begin(), vars.end()), vars.end());

    result.n_vars_found = vars.size();
    if (result.n_vars_found == 0) return result;

    std::unordered_map<std::size_t, std::size_t> var_to_bit;
    var_to_bit.reserve(vars.size());
    for (std::size_t i = 0; i < vars.size(); ++i)
        var_to_bit.emplace(vars[i], i);

    const std::size_t nw = (vars.size() + 63) / 64;
    SupportMap prev;

    for (const auto& layer : circuit.layers) {
        SupportMap curr;
        curr.reserve(layer.size());

        for (const auto* node : layer) {
            Support s(nw, 0);

            if (node->type == NodeType::Leaf) {
                std::size_t bit = var_to_bit.at(
                    static_cast<std::size_t>(Lit(node->ix).var()));
                s[bit / 64] |= (Word(1) << (bit & 63));
            } else if (node->type == NodeType::And) {
                ++result.n_and;
                bool reported = false;
                for (std::size_t k = 0; k < node->children.size(); ++k) {
                    const Support& cs = prev.at(node->children[k]);
                    if (check_decomp && !reported && support_intersect(s, cs)) {
                        result.is_decomposable = false;
                        reported = true;
                        if (result.violations.size() < max_violations) {
                            std::ostringstream detail;
                            detail << "child " << k
                                   << " (support=" << format_support(cs, vars)
                                   << ") overlaps running support="
                                   << format_support(s, vars);
                            result.violations.push_back(
                                {"decomposability", node->ix, node->layer,
                                 node->hash, detail.str()});
                        }
                    }
                    support_union(s, cs);
                }
            } else if (node->type == NodeType::Or) {
                ++result.n_or;
                if (!node->children.empty()) {
                    const Support& ref = prev.at(node->children.front());
                    s = ref;
                    bool reported = false;
                    for (std::size_t k = 1; k < node->children.size(); ++k) {
                        const Support& cs = prev.at(node->children[k]);
                        if (ref != cs) {
                            if (check_smooth && !reported) {
                                result.is_smooth = false;
                                reported = true;
                                if (result.violations.size() < max_violations) {
                                    std::ostringstream detail;
                                    detail << "child 0 scope="
                                           << format_support(ref, vars)
                                           << ", child " << k << " scope="
                                           << format_support(cs, vars)
                                           << ", symmetric difference="
                                           << format_sym_diff(ref, cs, vars);
                                    result.violations.push_back(
                                        {"smoothness", node->ix, node->layer,
                                         node->hash, detail.str()});
                                }
                            }
                            support_union(s, cs);
                        }
                    }
                }
            }

            curr.emplace(node, std::move(s));
        }

        prev = std::move(curr);
    }

    return result;
}

}  // namespace

std::string sdnnf_summary(const SDNNFResult& r) {
    auto tick = [](bool b) -> const char* { return b ? "v" : "x"; };
    std::string s;
    s += "\n";
    s += "  NNF            "; s += tick(r.is_nnf); s += "   (klay guarantee)\n";
    s += "  Decomposable   "; s += tick(r.is_decomposable); s += "\n";
    s += "  Smooth         "; s += tick(r.is_smooth);       s += "\n";
    s += "  ----------------------------------------\n";
    s += "  DNNF           "; s += tick(r.is_dnnf());       s += "\n";
    s += "  s-DNNF         "; s += tick(r.is_sdnnf());      s += "\n";
    s += "  ----------------------------------------\n";
    s += "  AND nodes: ";     s += std::to_string(r.n_and); s += "\n";
    s += "  OR  nodes: ";     s += std::to_string(r.n_or);  s += "\n";
    s += "  ----------------------------------------\n";
    if (!r.violations.empty()) {
        s += "  Violations (" + std::to_string(r.violations.size()) + "):\n";
        for (const auto& v : r.violations)
            s += "    * [" + v.property + "] node_ix=" +
                 std::to_string(v.ix) + ": " + v.detail + "\n";
    }
    return s;
}

// An AND node is decomposable if no variable appears in more than one child.
// (https://arxiv.org/pdf/cs/0003044)
SDNNFResult
check_decomposability(const Circuit& circuit, std::size_t max_violations) {
    return check_properties(circuit, max_violations, true, false);
}

// An OR node is smooth if every child mentions exactly the same set of variables.
// (https://arxiv.org/pdf/cs/0003044)
SDNNFResult
check_smooth(const Circuit& circuit, std::size_t max_violations) {
    return check_properties(circuit, max_violations, false, true);
}

SDNNFResult
check_sdnnf(const Circuit& circuit, std::size_t max_violations) {
    return check_properties(circuit, max_violations, true, true);
}

}  // namespace klay
