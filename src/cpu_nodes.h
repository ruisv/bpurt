// The CPU nodes of a graph that run on the kernels of cpu_kernels.h: how analyze() takes them
// into a plan, and what a Graph needs to run them.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cpu_kernels.h"

namespace bpurt {
namespace detail {

class HbmFile;
struct Plan;

// A tensor operand: where it lies, in a slot of the plan or (slot -1) among the model's
// constants, `off` bytes in, `span` bytes long.
struct KernelOperand {
  int32_t slot = -1;
  uint64_t off = 0, span = 0;
};

// One CPU node, ready for makeCpuKernel().
struct KernelNode {
  uint32_t node = 0;                     // index in HbmFile::nodes
  std::string op;                        // "quant::quantize", ...
  std::vector<KernelOperand> where;      // per tensor of `operands`: outputs, then inputs
  CpuOperands operands;
};

// Take CPU node `ni` of the graph into `p` when a kernel here runs it: it joins the plan's last
// step when that is a region of such nodes, else opens one. Returns false with the reason in
// `why` when the operator is one these kernels know but this node is not (a layout, a type,
// an attribute), and false with `why` empty when the operator is not one of them.
bool planKernelNode(const HbmFile& f, Plan& p, uint32_t ni, std::string* why);

// Operators whose kernels here move or convert the stored values themselves, so that a
// quantised operand (whose scale the file records) is handled the way the vendor's kernel
// handles it: the scale of the conversion is an attribute, or the values are only moved.
bool kernelTakesStoredValues(const std::string& op);

}  // namespace detail
}  // namespace bpurt
