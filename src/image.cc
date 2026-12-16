// Image inputs with run-time strides — see image.h.
#include "image.h"

#include "internal.h"

namespace bpurt {
namespace detail {

namespace {

std::string str(int64_t v) { return std::to_string(v); }

}  // namespace

std::string planImageInput(const HbmFile& f, Plan& p, uint32_t input, uint32_t var, TensorInfo* t) {
  const Variable& v = f.variables[var];
  const Memspace& m = f.memspaces[v.memspace];
  const Type& ty = f.types[v.type];
  const std::string name = "image input " + v.name;
  const bool y = v.semantic == kSemImageY;
  if (m.kind != (y ? kMsInputPyramidY : kMsInputPyramidUV))
    return name + " is not in an image (pyramid " + (y ? "Y" : "UV") + ") memory space";
  const int32_t slot = p.slotOf[v.memspace];
  if (slot < 0) return name + " lies in a memory space the graph does not bind";
  // The stride rules were worked out on nash-m and nash-e files whose image spaces ask for
  // 32-byte alignment (S100P) and nash-p files that ask for 64 (S600); the vendor runtime
  // holds the strides to that alignment. Any other pairing was never run.
  const bool nashP = f.marchName == "nash-p";
  const uint64_t seen = nashP ? 64 : f.marchName == "nash-m" || f.marchName == "nash-e" ? 32 : 0;
  if (m.alignment != seen)
    return name + ": a " + f.marchName + " file whose memory space asks for " + str((int64_t)m.alignment) +
           "-byte alignment; only 32 (nash-m, nash-e) and 64 (nash-p) have been seen";
  if (v.offset != 0) return name + " does not start at the beginning of its memory space";
  // The strides belong to the binding, so the plane must have its memory space to itself.
  for (const auto& im : p.images)
    if (im.slot == slot) return name + " shares its memory space with another input";
  for (uint32_t ni : f.graphs[p.graph].nodes)
    for (const auto& nv : f.nodes[ni].vars)
      if (nv.var != var && f.variables[nv.var].memspace == v.memspace)
        return name + " shares its memory space with " + f.variables[nv.var].name;
  if (ty.tag != kTagTensor) return name + " is not a tensor";

  // The layout every NV12 graph seen has: [1, rows, columns, channels] of u8, columns and
  // channels packed, rows and batch strided by the caller. Anything else was never run.
  const auto& d = ty.dims;
  const auto& s = ty.strides;
  const size_t elem = scalarSize(f.elemTag(ty));
  if (f.elemTag(ty) != kTagU8 || d.size() != 4 || s.size() != 4)
    return name + " is not a rank-4 u8 tensor, the only image layout this module knows";
  for (int k = 0; k < 4; ++k)
    if (d[k] <= 0) return name + " has a dimension that is not fixed";
  if (d[0] != 1) return name + " has a batch of " + str(d[0]) + "; only single images were seen";
  if (s[0] != kDynamic || s[1] != kDynamic || s[3] != (int64_t)elem || s[2] != d[3] * (int64_t)elem)
    return name + " has a stride layout this module has not seen (row and batch given at run time, columns and channels packed)";

  ImageInput im;
  im.input = input;
  im.var = var;
  im.slot = slot;
  im.dims = d;
  im.fixed = s;
  im.fixed[0] = im.fixed[1] = -1;
  im.align = (int64_t)m.alignment;
  im.tightest = s;
  im.tightest[1] = (int64_t)alignUp((uint64_t)(d[2] * s[2]), (uint64_t)im.align);
  im.tightest[0] = d[1] * im.tightest[1];
  const uint64_t bytes = (uint64_t)(im.tightest[0] * d[0]);
  // The file's size is the smallest the plane can take; the tightest strides never need less.
  if (m.size > bytes) return name + ": its memory space (" + str((int64_t)m.size) + " bytes) is larger than the plane";
  p.slots[slot].size = bytes;

  t->strides = im.fixed;
  t->byte_size = bytes;
  t->buffer_size = bytes;
  p.images.push_back(std::move(im));
  return "";
}

std::string checkStrideDemand(const HbmFile& f, const Plan& p, const RegDemand& r) {
  if (r.var >= f.variables.size()) return "a stride register names no variable";
  const ImageInput* im = nullptr;
  for (const auto& x : p.images)
    if (x.var == r.var) im = &x;
  const std::string tensor = f.variables[r.var].name;
  if (!im) return "a stride register reads " + tensor + ", which is not an image input of the graph";
  // The index counts from the last dimension: -3 is the row of [batch, rows, columns, channels].
  const int64_t dim = (int64_t)im->dims.size() + r.strideIndex;
  if (r.strideIndex >= 0 || dim < 0) return "a stride register of " + tensor + " has index " + str(r.strideIndex);
  if (dim != 1) return "a stride register reads stride " + str(r.strideIndex) + " of " + tensor + "; only the row stride's encoding is known";
  return "";
}

StrideRegUse strideTarget(const Plan& p, const RegDemand& r) {
  StrideRegUse u;
  for (uint32_t k = 0; k < p.images.size(); ++k)
    if (p.images[k].var == r.var) {
      u.image = k;
      u.dim = (uint32_t)((int64_t)p.images[k].dims.size() + r.strideIndex);
    }
  return u;
}

uint64_t imageBytes(const ImageInput& im, const std::vector<int64_t>& s, const std::string& what) {
  const size_t n = im.dims.size();
  if (s.size() != n) throw Error(what + ": " + str((int64_t)s.size()) + " strides given for " + str((int64_t)n) + " dimensions");
  for (size_t k = n; k-- > 0;) {
    if (im.fixed[k] >= 0) {
      if (s[k] != im.fixed[k])
        throw Error(what + ": stride " + str((int64_t)k) + " is fixed at " + str(im.fixed[k]) + " by the model, not " + str(s[k]));
      continue;
    }
    if (s[k] <= 0 || s[k] % im.align)
      throw Error(what + ": stride " + str((int64_t)k) + " (" + str(s[k]) + ") must be a positive multiple of " + str(im.align) + " bytes");
    if (k == 1 && s[k] > kMaxRowStride)
      throw Error(what + ": row stride " + str(s[k]) + " is above " + str(kMaxRowStride) + ", the largest run on the board");
    // Each step must clear everything inside it: a row its pixels, the batch every row.
    const int64_t inner = im.dims[k + 1] * s[k + 1];
    if (s[k] < inner)
      throw Error(what + ": stride " + str((int64_t)k) + " (" + str(s[k]) + ") is less than the " + str(inner) + " bytes of " +
                  str(im.dims[k + 1]) + (k == 0 ? " rows" : " pixels") + " it steps over");
  }
  return (uint64_t)s[0] * (uint64_t)im.dims[0];
}

}  // namespace detail
}  // namespace bpurt
