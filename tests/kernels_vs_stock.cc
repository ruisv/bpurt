// bpurt's CPU kernels (src/cpu_kernels.h) against the vendor runtime's own, on the board.
//
//   build/bpurt_kernels_vs_stock [--time]
//
// Calls both on the same tensors: the vendor's kernel the way its runtime picks it (the
// vectorised one where there is one, else the reference one), ours through makeCpuKernel().
// The cases are the layouts the models hand these operators — padded rows, a padded constant,
// 32-byte index tuples, channels with a scale each — plus inputs built to tell roundings apart:
// exact ties and their neighbours, saturation, overflow, inf and NaN, and values whose float
// sums depend on the order they are added in. Every output must equal the vendor's bit for bit,
// padding untouched alike. Cases ours must refuse are checked to be refused; for indices out
// of range ours must throw (the vendor's kernel reads or writes outside the tensor there).
//
// Prints one line per case and exits non-zero on any difference. --time adds the time of each
// (min of 3; not under any lock, so indicative).
#include <hobot/dnn/hb_dnn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "cpu/worker_pool.h"
#include "hbtl/internal/Dispatch/SliverC.h"
#include "hbtl/internal/Dispatch/Ucp.h"
#include "cpu_kernels.h"
#include "ude/public/Library.h"
#include "ude/public/Types.h"

using bpurt::DType;
using namespace bpurt::detail;
using ude::Type;

namespace {

int failures = 0;
bool timing = false;
std::mt19937 rng(11);
Threads threads;

Type udeType(DType t) {
  switch (t) {
    case DType::S8: return Type::si8;
    case DType::S16: return Type::si16;
    case DType::S32: return Type::si32;
    case DType::S64: return Type::si64;
    case DType::Bool: return Type::bool8;
    case DType::F32: return Type::f32;
    case DType::F16: return Type::f16;
    default: return Type::f64;
  }
}

// A tensor with explicit byte strides over its own buffer. `pad[d]`: extra elements after
// dimension d's extent (the BPU pads rows).
struct Tensor {
  DType dt = DType::F32;
  std::vector<int64_t> shape, stride;
  std::vector<uint8_t> buf;
  Tensor(DType t, std::vector<int64_t> s, std::vector<int64_t> pad = {}) : dt(t), shape(std::move(s)) {
    stride.assign(shape.size(), 0);
    int64_t e = int64_t(bpurt::dtypeSize(t));
    for (size_t d = shape.size(); d-- > 0;) {
      stride[d] = e;
      e *= shape[d] + (d < pad.size() ? pad[d] : 0);
    }
    buf.assign(size_t(std::max<int64_t>(e, 1)), 0xA5);
  }
  ude::TensorRef ref() {
    ude::TensorRef r;
    r.init(buf.data(), udeType(dt), shape.data(), stride.data(), int64_t(shape.size()), buf.size());
    return r;
  }
  TensorDesc desc(bool constant = false) const {
    TensorDesc t;
    t.dtype = dt;
    t.rank = int(shape.size());
    for (int d = 0; d < t.rank; ++d) {
      t.dims[d] = shape[d];
      t.strides[d] = stride[d];
    }
    t.constant = constant;
    return t;
  }
  int64_t count() const {
    int64_t n = 1;
    for (int64_t v : shape) n *= v;
    return n;
  }
  int64_t offset(int64_t i) const {
    int64_t o = 0;
    for (size_t d = shape.size(); d-- > 0;) {
      o += (i % shape[d]) * stride[d];
      i /= shape[d];
    }
    return o;
  }
  template <typename T> T& at(int64_t i) { return *reinterpret_cast<T*>(buf.data() + offset(i)); }
};

ude::Variable doubles(std::vector<double>& v) {
  ude::VectorRef r;
  r.init(v.data(), v.size() * sizeof(double), Type::f64);
  return ude::Variable(r, Type::F64Vec);
}
ude::Variable int64s(std::vector<int64_t>& v) {
  ude::VectorRef r;
  r.init(v.data(), v.size() * sizeof(int64_t), Type::si64);
  return ude::Variable(r, Type::Int64Vec);
}

// Attributes for our kernels, the way the file stores them.
Attr aF64s(const std::vector<double>& v) {
  Attr a;
  a.kind = Attr::kArray;
  a.dtype = DType::F64;
  a.bytes.resize(v.size() * 8);
  std::memcpy(a.bytes.data(), v.data(), a.bytes.size());
  return a;
}
Attr aI64s(const std::vector<int64_t>& v) {
  Attr a;
  a.kind = Attr::kArray;
  a.dtype = DType::S64;
  a.bytes.resize(v.size() * 8);
  std::memcpy(a.bytes.data(), v.data(), a.bytes.size());
  return a;
}
Attr aBool(bool v) {
  Attr a;
  a.dtype = DType::Bool;
  a.bytes = {uint8_t(v)};
  return a;
}
Attr aI64(int64_t v) {
  Attr a;
  a.dtype = DType::S64;
  a.bytes.resize(8);
  std::memcpy(a.bytes.data(), &v, 8);
  return a;
}
Attr aF64(double v) {
  Attr a;
  a.dtype = DType::F64;
  a.bytes.resize(8);
  std::memcpy(a.bytes.data(), &v, 8);
  return a;
}
Attr aF32(float v) {
  Attr a;
  a.dtype = DType::F32;
  a.bytes.resize(4);
  std::memcpy(a.bytes.data(), &v, 4);
  return a;
}
Attr aStr(const char* s) {
  Attr a;
  a.kind = Attr::kString;
  a.bytes.assign(s, s + std::strlen(s));
  return a;
}

const ude::Kernel* find(const ude::UdeLibrary* lib, const char* name, ude::DispatchKey key) {
  if (lib == nullptr) return nullptr;
  for (const auto& k : *lib->getKernels())
    if (k->name && std::strcmp(k->name, name) == 0 && k->key == key) return k.get();
  return nullptr;
}
// The runtime's pick: its vectorised (UCP) kernel where it has one, else the reference.
const ude::Kernel* stock(const char* name) {
  if (const ude::Kernel* k = find(hbtl::getUcpHandle(), name, ude::DispatchKey::UCP)) return k;
  return find(hbtl::getSliverCHandle(), name, ude::DispatchKey::REFERENCE);
}

double msOf(const std::function<void()>& f) {
  double best = 1e30;
  for (int i = 0; i < 3; ++i) {
    const auto t = std::chrono::steady_clock::now();
    f();
    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
  }
  return best;
}

struct Case {
  const char* what;
  const char* op;
  Tensor* out;
  std::vector<Tensor*> ins;              // ours and theirs see the same inputs
  std::vector<bool> constant;            // per input
  std::vector<Attr> attrs;               // ours
  std::function<std::vector<ude::Variable>(Tensor&)> stockArgs;
  int inPlace = -1;                      // input that is the output's own buffer (ScatterND)
};

bool meets(const Tensor& a, const Tensor& b) {
  const uint8_t *x0 = a.buf.data(), *x1 = x0 + a.buf.size(), *y0 = b.buf.data(), *y1 = y0 + b.buf.size();
  return x0 < y1 && y0 < x1;
}

std::unique_ptr<CpuKernel> ours(const Case& c, Tensor& out, std::string* why) {
  CpuOperands o;
  std::vector<const Tensor*> all{&out};
  o.tensors.push_back(out.desc());
  for (size_t i = 0; i < c.ins.size(); ++i) {
    const Tensor* t = (int)i == c.inPlace ? &out : c.ins[i];
    all.push_back(t);
    o.tensors.push_back(t->desc(i < c.constant.size() && c.constant[i]));
  }
  const size_t n = all.size();
  o.overlap.assign(n, std::vector<bool>(n, false));
  o.same.assign(n, std::vector<bool>(n, false));
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      o.overlap[i][j] = meets(*all[i], *all[j]);
      o.same[i][j] = all[i] == all[j] || (all[i]->buf.data() == all[j]->buf.data() && all[i]->stride == all[j]->stride);
    }
  o.attrs = c.attrs;
  return makeCpuKernel(c.op, o, why);
}

void runOurs(CpuKernel& k, const Case& c, Tensor& out) {
  std::vector<uint8_t*> p{out.buf.data()};
  std::vector<const uint8_t*> consts{nullptr};
  for (size_t i = 0; i < c.ins.size(); ++i) {
    Tensor* t = (int)i == c.inPlace ? &out : c.ins[i];
    p.push_back(t->buf.data());
    consts.push_back(i < c.constant.size() && c.constant[i] ? t->buf.data() : nullptr);
  }
  k.prepare(consts);
  k.run(p, threads);
}

std::string callStock(const ude::Kernel* k, const Case& c, Tensor& o) {
  std::vector<ude::Variable> v = c.stockArgs(o);
  std::vector<ude::Variable*> stack;
  for (auto& x : v) stack.push_back(&x);
  const ude::Status s = k->invoke(stack);
  return s.failed() ? std::string(s.getMsg()) : std::string();
}

void compare(const Case& c) {
  const ude::Kernel* theirs = stock(c.op);
  if (!theirs) {
    std::printf("FAIL %-52s no stock kernel\n", c.what);
    ++failures;
    return;
  }
  Tensor a = *c.out, b = *c.out;
  std::string why;
  auto mine = ours(c, b, &why);
  if (!mine) {
    std::printf("FAIL %-52s ours refuses: %s\n", c.what, why.c_str());
    ++failures;
    return;
  }
  const std::string ea = callStock(theirs, c, a);
  if (!ea.empty()) {
    std::printf("FAIL %-52s stock failed: %s\n", c.what, ea.c_str());
    ++failures;
    return;
  }
  try {
    runOurs(*mine, c, b);
  } catch (const std::exception& e) {
    std::printf("FAIL %-52s ours threw: %s\n", c.what, e.what());
    ++failures;
    return;
  }
  const size_t eb = bpurt::dtypeSize(c.out->dt);
  int64_t differ = 0, first = -1;
  std::vector<uint8_t> logical(a.buf.size(), 0);
  for (int64_t i = 0; i < c.out->count(); ++i) {
    const int64_t o = c.out->offset(i);
    std::fill_n(logical.begin() + o, eb, 1);
    if (std::memcmp(a.buf.data() + o, b.buf.data() + o, eb) != 0) {
      if (first < 0) first = i;
      ++differ;
    }
  }
  int64_t padDiffer = 0;
  for (size_t i = 0; i < a.buf.size(); ++i)
    if (!logical[i] && a.buf[i] != b.buf[i]) ++padDiffer;
  std::string t;
  if (timing) {
    char s[96];
    std::snprintf(s, sizeof s, "  stock %8.2f ms  ours %7.2f ms", msOf([&] { callStock(theirs, c, a); }),
                  msOf([&] { runOurs(*mine, c, b); }));
    t = s;
  }
  if (differ || padDiffer) {
    ++failures;
    std::printf("FAIL %-52s %lld of %lld elements differ (first %lld), %lld padding bytes\n", c.what, (long long)differ,
                (long long)c.out->count(), (long long)first, (long long)padDiffer);
  } else {
    std::printf("ok   %-52s %lld elements identical (stock key %d)%s\n", c.what, (long long)c.out->count(), (int)theirs->key,
                t.c_str());
  }
}

// Ours must refuse this case (a layout or attribute nobody compared).
void refused(const Case& c) {
  Tensor b = *c.out;
  std::string why;
  auto mine = ours(c, b, &why);
  const bool pass = !mine;
  std::printf("%s %-52s %s\n", pass ? "ok  " : "FAIL", c.what, pass ? ("refused: " + why).c_str() : "ours took it");
  failures += !pass;
}

// Ours must throw at run time (an index out of range).
void throws(const Case& c) {
  Tensor b = *c.out;
  std::string why;
  auto mine = ours(c, b, &why);
  bool threw = false;
  std::string msg;
  if (mine) {
    try {
      runOurs(*mine, c, b);
    } catch (const bpurt::Error& e) {
      threw = true;
      msg = e.what();
    }
  }
  std::printf("%s %-52s %s\n", threw ? "ok  " : "FAIL", c.what, threw ? ("throws: " + msg).c_str() : mine ? "ran" : why.c_str());
  failures += !threw;
}

// ---------------------------------------------------------------- quantize / dequantize

// f32 values that probe a quantizer of `scale`: ties of x * float(1/scale), their neighbours,
// saturation, specials, and plain noise.
void fillForQuantize(Tensor& x, double scale) {
  const float mul = float(1.0 / scale);
  std::normal_distribution<float> noise(0.0f, 12000.0f / mul);
  for (int64_t i = 0; i < x.count(); ++i) {
    float v;
    switch (i % 8) {
      case 0: case 1: v = (float(int64_t(rng() % 70000) - 35000) + 0.5f) / mul; break;
      case 2: v = std::nextafter((float(int64_t(rng() % 70000) - 35000) + 0.5f) / mul, INFINITY); break;
      case 3: v = std::nextafter((float(int64_t(rng() % 70000) - 35000) + 0.5f) / mul, -INFINITY); break;
      default: v = noise(rng);
    }
    if (i % 9973 == 0) v = INFINITY;
    if (i % 9973 == 1) v = -INFINITY;
    if (i % 9973 == 2) v = NAN;
    if (i % 9973 == 3) v = -0.0f;
    x.at<float>(i) = v;
  }
}

void quantizeCase(const char* what, std::vector<int64_t> shape, std::vector<int64_t> outPad, double scale, int64_t zero = 0,
                  bool narrow = false, bool hasAxis = false) {
  Tensor in(DType::F32, shape), out(DType::S16, shape, outPad);
  fillForQuantize(in, scale);
  std::vector<double> sc{scale};
  std::vector<int64_t> zp{zero};
  Case c{what, "quant::quantize", &out, {&in}, {}, {aF64s(sc), aI64s(zp), aBool(hasAxis), aI64(0), aBool(narrow)},
         [&](Tensor& o) {
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(in.ref()), doubles(sc), int64s(zp),
                                             ude::Variable(hasAxis), ude::Variable(int64_t(0)), ude::Variable(narrow)};
         }};
  if (zero || narrow || hasAxis) refused(c);
  else compare(c);
}

void dequantizeCase(const char* what, DType t, std::vector<int64_t> shape, std::vector<int64_t> inPad, std::vector<double> sc,
                    int64_t axis = -1, int64_t zero = 0) {
  Tensor in(t, shape, inPad), out(DType::F32, shape);
  std::uniform_int_distribution<int32_t> big(INT32_MIN, INT32_MAX), small(-100000, 100000);
  for (int64_t i = 0; i < in.count(); ++i) {
    if (t == DType::S16) in.at<int16_t>(i) = int16_t(i * 7919 + (i >> 16));
    else in.at<int32_t>(i) = (i & 1) ? big(rng) : small(rng);
  }
  std::vector<int64_t> zp(sc.size(), 0);
  zp[0] = zero;
  const bool hasAxis = axis >= 0;
  Case c{what, "quant::dequantize", &out, {&in}, {}, {aF64s(sc), aI64s(zp), aBool(hasAxis), aI64(hasAxis ? axis : 0)},
         [&](Tensor& o) {
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(in.ref()), doubles(sc), int64s(zp),
                                             ude::Variable(hasAxis), ude::Variable(int64_t(hasAxis ? axis : 0))};
         }};
  if (zero) refused(c);
  else compare(c);
}

std::vector<double> scales(size_t n) {
  std::uniform_real_distribution<double> u(1e-5, 2e-3);
  std::vector<double> v(n);
  for (auto& s : v) s = u(rng);
  return v;
}

// ---------------------------------------------------------------- Cast

void castCase(const char* what, DType from, DType to, std::vector<int64_t> shape, bool saturate) {
  Tensor in(from, shape), out(to, shape);
  std::uniform_int_distribution<int64_t> any(INT64_MIN, INT64_MAX);
  const float special[] = {0.5f, 1.5f, 2.5f, -0.5f, -2.5f, 1e10f, -1e10f, 2147483520.f, 2147483648.f, NAN, INFINITY, -INFINITY, -0.f};
  for (int64_t i = 0; i < in.count(); ++i) {
    switch (from) {
      case DType::F32: {
        float v = std::ldexp(float(int32_t(rng())) / 2147483648.f, int(rng() % 40) - 4);
        if (i % 17 == 0) v = special[(i / 17) % 13];
        in.at<float>(i) = v;
        break;
      }
      case DType::S8: in.at<int8_t>(i) = int8_t(rng()); break;
      case DType::S32: in.at<int32_t>(i) = int32_t(rng()); break;
      default: {
        int64_t v = any(rng) >> (rng() % 64);
        in.at<int64_t>(i) = v;
      }
    }
  }
  Case c{what, "native::Cast", &out, {&in}, {}, {aBool(saturate)}, [&](Tensor& o) {
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(in.ref()), ude::Variable(saturate)};
         }};
  compare(c);
}

// ---------------------------------------------------------------- ReduceSum

void reduceSumCase(const char* what, std::vector<int64_t> shape, std::vector<int64_t> pad, int64_t axis, bool keep, int maxBits,
                   bool refuse = false) {
  Tensor in(DType::S64, shape, pad);
  std::vector<int64_t> os = shape;
  const int64_t a = axis < 0 ? (int64_t)shape.size() + axis : axis;
  if (keep) os[a] = 1;
  else os.erase(os.begin() + a);
  Tensor out(DType::S64, os);
  std::uniform_int_distribution<int64_t> any(INT64_MIN, INT64_MAX);
  for (int64_t i = 0; i < in.count(); ++i) {
    const uint64_t r = uint64_t(rng()) << 32 | rng();
    in.at<int64_t>(i) = maxBits >= 64 ? any(rng) >> (rng() % 64) : int64_t(r % (1ULL << maxBits)) - (1LL << (maxBits - 1));
  }
  std::vector<int64_t> axes{axis};
  Case c{what, "native::ReduceSum", &out, {&in}, {}, {aI64s(axes), aBool(keep)}, [&](Tensor& o) {
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(in.ref()), int64s(axes), ude::Variable(keep)};
         }};
  if (refuse) refused(c);
  else compare(c);
}

// ---------------------------------------------------------------- Softmax

void softmaxCase(const char* what, std::vector<int64_t> shape, std::vector<int64_t> inPad, float sigma, bool specials = false) {
  Tensor in(DType::F32, shape, inPad), out(DType::F32, shape);
  std::normal_distribution<float> v(0.0f, sigma);
  for (int64_t i = 0; i < in.count(); ++i) in.at<float>(i) = v(rng);
  if (specials)   // rows with -inf, a huge spread (exponentials that underflow), ties at the max
    for (int64_t i = 0; i < in.count(); ++i) {
      if (i % 13 == 0) in.at<float>(i) = -INFINITY;
      if (i % 29 == 0) in.at<float>(i) = -100.f - float(i % 7);
      if (i % 31 == 0) in.at<float>(i) = 30.f;
    }
  const int64_t axis = int64_t(shape.size()) - 1;
  Case c{what, "native::Softmax", &out, {&in}, {}, {aI64(axis)}, [&](Tensor& o) {
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(in.ref()), ude::Variable(axis)};
         }};
  compare(c);
}

// ---------------------------------------------------------------- Resize

void resizeCase(const char* what, std::vector<int64_t> in_, std::vector<int64_t> out_, std::vector<double> off,
                std::vector<double> step, bool padBorder = true, std::vector<int64_t> inPad = {}, std::vector<int64_t> outPad = {}) {
  Tensor in(DType::F32, in_, inPad), out(DType::F32, out_, outPad);
  std::normal_distribution<float> v(0.0f, 1.0f);
  for (int64_t i = 0; i < in.count(); ++i) in.at<float>(i) = v(rng);
  std::vector<double> ratio{0.0, 0.0};
  std::vector<int64_t> sizes{out_[1], out_[2]};
  Case c{what, "native::Resize2dBilinearNHWC", &out, {&in}, {},
         {aF64s(off), aF64s(step), aBool(padBorder), aF64(0.0), aF64s(ratio), aI64s(sizes)}, [&](Tensor& o) {
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(in.ref()), doubles(off), doubles(step),
                                             ude::Variable(padBorder), ude::Variable(0.0), doubles(ratio), int64s(sizes)};
         }};
  if (!padBorder) refused(c);
  else compare(c);
}

// ---------------------------------------------------------------- Greater

void greaterCase(const char* what, std::vector<int64_t> sa, std::vector<int64_t> sb, std::vector<int64_t> so, bool bConst) {
  Tensor a(DType::S32, sa), b(DType::S32, sb), out(DType::Bool, so);
  for (int64_t i = 0; i < a.count(); ++i) a.at<int32_t>(i) = int32_t(rng() % 40) - 4;
  for (int64_t i = 0; i < b.count(); ++i) b.at<int32_t>(i) = int32_t(i % 33);
  Case c{what, "native::Greater", &out, {&a, &b}, {false, bConst}, {}, [&](Tensor& o) {
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(a.ref()), ude::Variable(b.ref())};
         }};
  compare(c);
}

// ---------------------------------------------------------------- ScatterND

// PointPillars VFE: out[i, j, col] = updates[i, j, 0], everything else from data.
void scatterColumnCase(const char* what, int64_t col, bool paddedData, bool inPlace, bool constIdx) {
  const int64_t P = 11546, N = 32;
  Tensor data(DType::F32, {P, N, 3}, paddedData ? std::vector<int64_t>{0, 0, 1} : std::vector<int64_t>{});
  Tensor idx(DType::S64, {P, N, 1, 3}, {0, 0, 0, 1});   // tuples 32 bytes apart
  Tensor upd(DType::F32, {P, N, 1}), out(DType::F32, {P, N, 3});
  std::normal_distribution<float> v(0.0f, 3.0f);
  for (int64_t i = 0; i < data.count(); ++i) data.at<float>(i) = v(rng);
  for (int64_t i = 0; i < upd.count(); ++i) upd.at<float>(i) = v(rng);
  for (int64_t t = 0; t < P * N; ++t) {
    idx.at<int64_t>(t * 3) = t / N;
    idx.at<int64_t>(t * 3 + 1) = t % N;
    idx.at<int64_t>(t * 3 + 2) = col;
  }
  if (inPlace) out = data;
  Case c{what, "native::ScatterND", &out, {&data, &idx, &upd}, {!inPlace && paddedData, constIdx, false}, {aStr("none")},
         [&](Tensor& o) {
           const char* none = "none";
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(inPlace ? o.ref() : data.ref()),
                                             ude::Variable(idx.ref()), ude::Variable(upd.ref()),
                                             ude::Variable(ude::StringRef{none, 4})};
         },
         inPlace ? 0 : -1};
  compare(c);
}

// Random tuples into a small tensor: repeated targets (the last update wins), negative indices.
void scatterRandomCase(const char* what, int negative, const char* reduction, bool constIdx) {
  Tensor data(DType::F32, {7, 5, 3});
  const int64_t n = 60;
  Tensor idx(DType::S64, {n, 3}), upd(DType::F32, {n}), out(DType::F32, {7, 5, 3});
  for (int64_t i = 0; i < data.count(); ++i) data.at<float>(i) = float(i);
  for (int64_t i = 0; i < upd.count(); ++i) upd.at<float>(i) = 100.0f + float(i);
  for (int64_t t = 0; t < n; ++t) {
    idx.at<int64_t>(t * 3) = int64_t(rng() % 7);
    idx.at<int64_t>(t * 3 + 1) = int64_t(rng() % 5);
    idx.at<int64_t>(t * 3 + 2) = int64_t(rng() % 3);
  }
  if (negative == 1) idx.at<int64_t>(5 * 3 + 1) = -2;   // in [-5, 0): counts from the end
  if (negative == 2) idx.at<int64_t>(5 * 3 + 1) = 5;    // out of range
  Case c{what, "native::ScatterND", &out, {&data, &idx, &upd}, {false, constIdx, false}, {aStr(reduction)}, [&](Tensor& o) {
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(data.ref()), ude::Variable(idx.ref()),
                                             ude::Variable(upd.ref()), ude::Variable(ude::StringRef{reduction, std::strlen(reduction)})};
         }};
  if (std::strcmp(reduction, "none") != 0) refused(c);
  else if (negative == 2) throws(c);
  else compare(c);
}

// ---------------------------------------------------------------- GatherND

// The old LLM packages: rows of an s8 table [V, H] picked by s32 token ids [N, 1].
void gatherCase(const char* what, int64_t V, int64_t H, int64_t N, DType idxType, int bad = 0) {
  Tensor table(DType::S8, {V, H}), idx(idxType, {N, 1}), out(DType::S8, {N, H});
  for (int64_t i = 0; i < table.count(); ++i) table.at<int8_t>(i) = int8_t(rng());
  for (int64_t i = 0; i < N; ++i) {
    const int64_t v = int64_t(rng() % uint64_t(V));
    if (idxType == DType::S32) idx.at<int32_t>(i) = int32_t(v);
    else idx.at<int64_t>(i) = v;
  }
  if (bad) {
    if (idxType == DType::S32) idx.at<int32_t>(N / 2) = bad < 0 ? -1 : int32_t(V);
    else idx.at<int64_t>(N / 2) = bad < 0 ? -1 : V;
  }
  Case c{what, "native::GatherND", &out, {&table, &idx}, {true, false}, {aI64(0)}, [&](Tensor& o) {
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(table.ref()), ude::Variable(idx.ref()),
                                             ude::Variable(int64_t(0))};
         }};
  if (bad) throws(c);
  else compare(c);
}

// A 3-d table and 2-element tuples: what is left of the table (rows) is copied per tuple.
void gatherTuplesCase(const char* what) {
  Tensor table(DType::F32, {6, 5, 7}, {0, 1, 0}), idx(DType::S64, {3, 4, 2}), out(DType::F32, {3, 4, 7});
  for (int64_t i = 0; i < table.count(); ++i) table.at<float>(i) = float(i);
  for (int64_t i = 0; i < 12; ++i) {
    idx.at<int64_t>(i * 2) = int64_t(rng() % 6);
    idx.at<int64_t>(i * 2 + 1) = int64_t(rng() % 5);
  }
  Case c{what, "native::GatherND", &out, {&table, &idx}, {false, false}, {aI64(0)}, [&](Tensor& o) {
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(table.ref()), ude::Variable(idx.ref()),
                                             ude::Variable(int64_t(0))};
         }};
  compare(c);
}

// ---------------------------------------------------------------- View

// A view whose output lies elsewhere: the vendor's kernel leaves the output alone (checked
// here), so ours must refuse rather than copy.
void viewCase(const char* what) {
  Tensor in(DType::S16, {2, 3, 5}), out(DType::S16, {5, 6});
  for (int64_t i = 0; i < in.count(); ++i) in.at<int16_t>(i) = int16_t(i * 31 + 7);
  Case c{what, "native::View", &out, {&in}, {}, {}, [&](Tensor& o) {
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(in.ref())};
         }};
  Tensor a = out;
  const std::string e = callStock(stock(c.op), c, a);
  const bool untouched = e.empty() && a.buf == out.buf;
  std::printf("%s %-52s the vendor's kernel %s\n", untouched ? "ok  " : "FAIL", what,
              untouched ? "writes nothing" : "wrote to its output: revisit the refusal");
  failures += !untouched;
  refused(c);
}

// The views of one result of a node with several (Sort's values or indices) list all the
// results as inputs: native::View(Tensor, Tensor) and longer. bpurt takes such a view as
// nothing to do when its output lies on one of its inputs (model.cc); the vendor's kernels
// for two to four inputs must write nothing, to their output or their inputs.
void viewManyCase() {
  for (size_t ins = 2; ins <= 4; ++ins) {
    const ude::Kernel* k = nullptr;
    for (const auto& q : *hbtl::getSliverCHandle()->getKernels())
      if (q->name && std::strcmp(q->name, "native::View") == 0 && q->ins == ins) k = q.get();
    char what[64];
    std::snprintf(what, sizeof what, "view of %zu inputs [2,5,37] -> [2,37,5]", ins);
    if (!k) {
      std::printf("FAIL %-52s no stock kernel\n", what);
      ++failures;
      continue;
    }
    std::vector<Tensor> in;
    for (size_t i = 0; i < ins; ++i) {
      in.emplace_back(i % 2 ? DType::F32 : DType::S8, std::vector<int64_t>{2, 5, 37});
      for (int64_t e = 0; e < in.back().count(); ++e) in.back().at<int8_t>(e) = int8_t(e * 7 + int64_t(i));
    }
    Tensor out(DType::S8, {2, 37, 5});
    const Tensor out0 = out;
    const std::vector<Tensor> in0 = in;
    std::vector<ude::Variable> v{ude::Variable(out.ref())};
    for (auto& t : in) v.emplace_back(t.ref());
    std::vector<ude::Variable*> stack;
    for (auto& q : v) stack.push_back(&q);
    const ude::Status s = k->invoke(stack);
    bool untouched = !s.failed() && out.buf == out0.buf;
    for (size_t i = 0; i < ins; ++i) untouched = untouched && in[i].buf == in0[i].buf;
    std::printf("%s %-52s the vendor's kernel %s\n", untouched ? "ok  " : "FAIL", what,
                untouched ? "writes nothing" : "wrote to its operands: revisit model.cc");
    failures += !untouched;
  }
}

}  // namespace

// ---------------------------------------------------------------- LayerNorm / Linear / block quantisation / MatMul

typedef __fp16 f16;

// Normal values with every seventh one large, so sums depend on their order.
void fillNormal(Tensor& t, float sigma) {
  std::normal_distribution<float> nd(0.3f, sigma);
  for (int64_t i = 0; i < t.count(); ++i) {
    const float v = nd(rng) * (rng() % 7 == 0 ? 50.f : 1.f);
    if (t.dt == DType::F16) t.at<f16>(i) = (f16)v;
    else t.at<float>(i) = v;
  }
}

void layerNormCase(const char* what, DType t, std::vector<int64_t> shape, std::vector<int64_t> pad, std::vector<int64_t> axes,
                   bool affine, float eps, bool refuse = false) {
  Tensor in(t, shape, pad), out(t, shape, pad);
  fillNormal(in, 2.f);
  std::vector<int64_t> ws(shape.size(), 1);
  for (int64_t a : axes) ws[a] = shape[a];
  Tensor w(t, ws), b(t, ws);
  fillNormal(w, 1.f);
  fillNormal(b, 1.f);
  std::vector<Tensor*> ins{&in};
  if (affine) ins = {&in, &w, &b};
  Case c{what, affine ? "native::LayerNorm" : "native::LayerNormNoAffine", &out, ins, {false, true, true}, {aI64s(axes), aF32(eps)},
         [&](Tensor& o) {
           if (affine)
             return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(in.ref()), ude::Variable(w.ref()),
                                               ude::Variable(b.ref()), int64s(axes), ude::Variable(eps)};
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(in.ref()), int64s(axes), ude::Variable(eps)};
         }};
  if (refuse) refused(c);
  else compare(c);
}

void linearCase(const char* what, DType t, std::vector<int64_t> lead, int64_t k, int64_t n) {
  std::vector<int64_t> xs = lead, os = lead;
  xs.push_back(k);
  os.push_back(n);
  Tensor in(t, xs), out(t, os), w(t, {n, k}), b(t, {n});
  fillNormal(in, 1.f);
  fillNormal(w, 0.05f);
  fillNormal(b, 1.f);
  Case c{what, "native::Linear", &out, {&in, &w, &b}, {false, true, true}, {}, [&](Tensor& o) {
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(in.ref()), ude::Variable(w.ref()),
                                             ude::Variable(b.ref())};
         }};
  compare(c);
}

void blockQuantizedMatmulCase(const char* what, int64_t m, int64_t k, int64_t n) {
  Tensor out(DType::F32, {m, n}), l(DType::S8, {m, k}), r(DType::S8, {n, k}), sl(DType::F32, {m, 1}), sr(DType::F32, {n, 1});
  for (int64_t i = 0; i < l.count(); ++i) l.at<int8_t>(i) = int8_t(int(rng() % 255) - 127);
  for (int64_t i = 0; i < r.count(); ++i) r.at<int8_t>(i) = int8_t(int(rng() % 255) - 127);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (int64_t i = 0; i < m; ++i) sl.at<float>(i) = std::fabs(nd(rng)) * 0.01f + 1e-4f;
  for (int64_t i = 0; i < n; ++i) sr.at<float>(i) = std::fabs(nd(rng)) * 0.01f + 1e-4f;
  Case c{what, "native::BlockQuantizedTransRhsMatmul", &out, {&l, &r, &sl, &sr}, {false, true, false, true}, {}, [&](Tensor& o) {
           return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(l.ref()), ude::Variable(r.ref()),
                                             ude::Variable(sl.ref()), ude::Variable(sr.ref())};
         }};
  compare(c);
}

// Two outputs, so not through compare(): both must be identical.
void blockQuantizeCase(const char* what, int64_t m, int64_t k, int64_t block) {
  Tensor x(DType::F32, {m, k});
  fillNormal(x, 1.f);
  // exact ties (scale 2^-3: x = (n + 0.5) / 8, max 127 / 8), an all-zero row, tiny rows, a negative maximum
  for (int64_t j = 0; j < k; ++j) {
    x.at<float>(0 * k + j) = (j == 0 ? 127.f : float(int(rng() % 200) - 100) + 0.5f) / 8.f;
    if (m > 1) x.at<float>(1 * k + j) = 0.f;
    if (m > 2) x.at<float>(2 * k + j) = j == 5 ? 1e-37f : 0.f;
    if (m > 3) x.at<float>(3 * k + j) = j == 3 ? -5.f : 1e-3f * float(j % 7);
  }
  const int64_t nb = k / block;
  Tensor qa(DType::S8, {m, k}), sa(DType::F32, {m, nb});
  Tensor qb = qa, sb = sa;
  std::vector<ude::Variable> v{ude::Variable(qa.ref()), ude::Variable(sa.ref()), ude::Variable(x.ref()), ude::Variable(block)};
  std::vector<ude::Variable*> stack;
  for (auto& q : v) stack.push_back(&q);
  const ude::Kernel* theirs = stock("quant::BlockQuantize");
  if (!theirs) {
    std::printf("FAIL %-52s no stock kernel\n", what);
    ++failures;
    return;
  }
  const ude::Status st = theirs->invoke(stack);
  if (st.failed()) {   // a layout the vendor's kernel does not take: ours must not take it either
    std::string why;
    CpuOperands r;
    r.outputs = 2;
    r.tensors = {qb.desc(), sb.desc(), x.desc()};
    r.overlap.assign(3, std::vector<bool>(3, false));
    r.same.assign(3, std::vector<bool>(3, false));
    r.attrs = {aI64(block)};
    const bool refusedToo = !makeCpuKernel("quant::BlockQuantize", r, &why);
    std::printf("%s %-52s stock refuses (%s); ours %s\n", refusedToo ? "ok  " : "FAIL", what, std::string(st.getMsg()).c_str(),
                refusedToo ? ("refuses: " + why).c_str() : "takes it");
    failures += !refusedToo;
    return;
  }
  CpuOperands o;
  o.outputs = 2;
  o.tensors = {qb.desc(), sb.desc(), x.desc()};
  o.overlap.assign(3, std::vector<bool>(3, false));
  o.same.assign(3, std::vector<bool>(3, false));
  for (int i = 0; i < 3; ++i) o.overlap[i][i] = o.same[i][i] = true;
  o.attrs = {aI64(block)};
  std::string why;
  auto mine = makeCpuKernel("quant::BlockQuantize", o, &why);
  if (!mine) {
    std::printf("FAIL %-52s ours refuses: %s\n", what, why.c_str());
    ++failures;
    return;
  }
  mine->prepare({nullptr, nullptr, nullptr});
  mine->run({qb.buf.data(), sb.buf.data(), x.buf.data()}, threads);
  int64_t dq = 0, ds = 0;
  for (int64_t i = 0; i < qa.count(); ++i) dq += qa.at<int8_t>(i) != qb.at<int8_t>(i);
  for (int64_t i = 0; i < sa.count(); ++i) ds += std::memcmp(&sa.at<float>(i), &sb.at<float>(i), 4) != 0;
  std::string t;
  if (timing) {
    char s[96];
    std::snprintf(s, sizeof s, "  stock %8.2f ms  ours %7.2f ms", msOf([&] { (void)theirs->invoke(stack); }),
                  msOf([&] { mine->run({qb.buf.data(), sb.buf.data(), x.buf.data()}, threads); }));
    t = s;
  }
  if (dq || ds) {
    ++failures;
    std::printf("FAIL %-52s %lld values and %lld scales differ\n", what, (long long)dq, (long long)ds);
  } else {
    std::printf("ok   %-52s %lld values, %lld scales identical%s\n", what, (long long)qa.count(), (long long)sa.count(), t.c_str());
  }
}

// The stock-exact f32 MatMul (graph.cc runs it for MatMulKernel::Stock) against the vendor's.
void matmulStockCase(const char* what, int64_t m, int64_t k, int64_t n, int64_t padB) {
  Tensor a(DType::F32, {m, k}), b(DType::F32, {k, n}, {0, padB}), want(DType::F32, {m, n}), got(DType::F32, {m, n});
  fillNormal(a, 1.f);
  fillNormal(b, 0.05f);
  std::vector<ude::Variable> v{ude::Variable(want.ref()), ude::Variable(a.ref()), ude::Variable(b.ref())};
  std::vector<ude::Variable*> stack;
  for (auto& q : v) stack.push_back(&q);
  const ude::Kernel* theirs = stock("native::MatMul");
  if (!theirs || theirs->invoke(stack).failed()) {
    std::printf("FAIL %-52s stock failed\n", what);
    ++failures;
    return;
  }
  auto ours = [&] {
    matmulStockF32(&a.at<float>(0), (size_t)a.stride[0], &b.at<float>(0), (size_t)b.stride[0], &got.at<float>(0),
                   (size_t)got.stride[0], (size_t)m, (size_t)k, (size_t)n);
  };
  ours();
  int64_t d = 0;
  for (int64_t i = 0; i < want.count(); ++i) d += std::memcmp(&want.at<float>(i), &got.at<float>(i), 4) != 0;
  std::string t;
  if (timing) {
    char s[96];
    std::snprintf(s, sizeof s, "  stock %8.2f ms  ours %7.2f ms", msOf([&] { (void)theirs->invoke(stack); }), msOf(ours));
    t = s;
  }
  if (d) {
    ++failures;
    std::printf("FAIL %-52s %lld of %lld elements differ\n", what, (long long)d, (long long)want.count());
  } else {
    std::printf("ok   %-52s %lld elements identical%s\n", what, (long long)want.count(), t.c_str());
  }
}

// ---------------------------------------------------------------- Sort

// What the rows of a sort case hold. Ties (-0.0 among them) tell the index order of equal
// values; NaNs make the comparison no ordering, so where they go tells the algorithm's every
// step; Killer rows drive the introsort into its heap sort, and KillerTies rows do so with
// pairs in the part it heap-sorts that tie in value and in their narrowed index but not in
// the sign of zero (s8 indices, rows of over 256), so that the heap sort's every step shows.
enum class SortFill { Noise, Ties, Specials, NaNs, AllNaN, Sorted, Reversed, Equal, Killer, KillerNaN, KillerTies };

// An element before it is stored: a number, or a NaN of the given sign, payload and kind.
struct SortVal {
  double v = 0;
  bool nan = false, neg = false, quiet = true;
  uint32_t payload = 0;
  bool negZero = false;
};

void storeSortVal(Tensor& t, int64_t i, const SortVal& s) {
  switch (t.dt) {
    case DType::F32: {
      uint32_t b;
      if (s.nan) b = (s.neg ? 0x80000000u : 0) | 0x7f800000u | (s.quiet ? 0x400000u : 0) | ((s.payload & 0x3fffffu) | (s.quiet ? 0 : 1));
      else if (s.negZero) b = 0x80000000u;
      else {
        const float f = float(s.v);
        std::memcpy(&b, &f, 4);
      }
      std::memcpy(&t.at<uint32_t>(i), &b, 4);
      break;
    }
    case DType::F16: {
      uint16_t b;
      if (s.nan) b = uint16_t((s.neg ? 0x8000u : 0) | 0x7c00u | (s.quiet ? 0x200u : 0) | ((s.payload & 0x1ffu) | (s.quiet ? 0 : 1)));
      else if (s.negZero) b = 0x8000u;
      else {
        const f16 h = (f16)float(s.v);
        std::memcpy(&b, &h, 2);
      }
      std::memcpy(&t.at<uint16_t>(i), &b, 2);
      break;
    }
    case DType::S8: t.at<int8_t>(i) = int8_t(std::clamp(s.v, -128.0, 127.0)); break;
    case DType::S16: t.at<int16_t>(i) = int16_t(std::clamp(s.v, -32768.0, 32767.0)); break;
    case DType::S32: t.at<int32_t>(i) = int32_t(std::clamp(s.v, -2147483648.0, 2147483647.0)); break;
    default: t.at<int64_t>(i) = s.v >= 9.2e18 ? INT64_MAX : s.v <= -9.2e18 ? INT64_MIN : int64_t(s.v); break;
  }
}

bool isFloat(DType t) { return t == DType::F32 || t == DType::F16; }

SortVal randomNaN() {
  SortVal s;
  s.nan = true;
  s.neg = rng() & 1;
  s.quiet = rng() % 4 != 0;
  s.payload = rng();
  return s;
}

// The extremes of each type, and its specials: +-inf, the smallest and largest subnormals,
// +-0, NaNs of both signs, quiet and signalling.
std::vector<SortVal> sortSpecials(DType t) {
  std::vector<SortVal> v;
  auto num = [&](double x) { SortVal s; s.v = x; v.push_back(s); };
  if (isFloat(t)) {
    const bool h = t == DType::F16;
    num(HUGE_VAL), num(-HUGE_VAL), num(h ? 65504.0 : 3.4028234663852886e38), num(h ? -65504.0 : -3.4028234663852886e38);
    num(std::ldexp(1.0, h ? -24 : -149)), num(-std::ldexp(1.0, h ? -24 : -149));
    num(h ? std::ldexp(1023.0, -24) : std::ldexp(8388607.0, -149)), num(std::ldexp(1.0, h ? -14 : -126));
    num(0.0), num(1.0), num(-1.0);
    SortVal z;
    z.negZero = true;
    v.push_back(z);
    for (int k = 0; k < 4; ++k) {
      SortVal n = randomNaN();
      n.neg = k & 1;
      n.quiet = k < 2;
      v.push_back(n);
    }
  } else {
    const double lo = t == DType::S8 ? -128 : t == DType::S16 ? -32768 : t == DType::S32 ? -2147483648.0 : -9.3e18;
    const double hi = t == DType::S8 ? 127 : t == DType::S16 ? 32767 : t == DType::S32 ? 2147483647.0 : 9.3e18;
    num(lo), num(hi), num(lo + 1), num(t == DType::S64 ? 9.2e18 : hi - 1), num(0), num(-1), num(1);
  }
  return v;
}

// McIlroy's adversary ("A Killer Adversary for Quicksort", 1999) against libstdc++'s std::sort
// under the vendor's comparison: each value is fixed only when the sort compares it, so that
// every partition comes out as lopsided as it can, until the introsort runs out of depth and
// heap-sorts. Positions in `nan` stay NaN (false both ways, fixing nothing). Values 0 .. n-1.
std::vector<double> killerRow(int64_t n, bool desc, const std::vector<bool>& nan) {
  const int64_t gas = n - 1;
  std::vector<int64_t> val(static_cast<size_t>(n), gas), ix(static_cast<size_t>(n), 0);
  int64_t solid = 0, candidate = 0;
  for (int64_t i = 0; i < n; ++i) ix[size_t(i)] = i;
  auto cmp = [&](int64_t x, int64_t y) {
    if (val[size_t(x)] == gas && val[size_t(y)] == gas) val[size_t(x == candidate ? x : y)] = solid++;
    if (val[size_t(x)] == gas) candidate = x;
    else if (val[size_t(y)] == gas) candidate = y;
    return val[size_t(x)] - val[size_t(y)];
  };
  std::sort(ix.begin(), ix.end(), [&](int64_t a, int64_t b) {
    if (nan[size_t(a)] || nan[size_t(b)]) return false;
    const int64_t c = desc ? cmp(b, a) : cmp(a, b);
    return c < 0 || (c == 0 && a < b);
  });
  return std::vector<double>(val.begin(), val.end());
}

// The adversary again, but only for its first `freezes` decisions; every value it did not fix
// is 0, the ties between them decided by the narrowed (s8) index. The partitions are as
// lopsided as before for long enough to exhaust the introsort's depth (24 decisions do for
// 300 to 2000 elements; an instrumented copy of the kernel's introsort showed it), and what is
// left to heap-sort is mostly zeros, of which those 256 apart tie.
std::vector<double> killerTiesRow(int64_t n, bool desc, int64_t freezes) {
  const int64_t gas = INT64_MAX;
  std::vector<int64_t> val(static_cast<size_t>(n), gas), ix(static_cast<size_t>(n), 0);
  int64_t solid = 0, candidate = 0;
  for (int64_t i = 0; i < n; ++i) ix[size_t(i)] = i;
  auto v = [&](int64_t x) { return val[size_t(x)] == gas ? int64_t(0) : val[size_t(x)]; };
  std::sort(ix.begin(), ix.end(), [&](int64_t a, int64_t b) {
    if (val[size_t(a)] == gas && val[size_t(b)] == gas && solid < freezes) {
      val[size_t(a == candidate ? a : b)] = desc ? n - solid : solid - n;
      ++solid;
    }
    if (val[size_t(a)] == gas) candidate = a;
    else if (val[size_t(b)] == gas) candidate = b;
    const int64_t x = v(a), y = v(b);
    return (desc ? x > y : x < y) || (x == y && int8_t(a) < int8_t(b));
  });
  std::vector<double> out(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) out[size_t(i)] = double(v(i));
  return out;
}

SortVal sortValue(DType t, SortFill f, int64_t k, int64_t n, const std::vector<double>& killer, const std::vector<bool>& nanAt) {
  static const double ties[] = {-2, -1, 0, 1, 2};
  SortVal s;
  const bool fl = isFloat(t);
  auto tie = [&] {
    SortVal x;
    x.v = ties[rng() % 5];
    if (fl && x.v == 0 && (rng() & 1)) x.negZero = true;
    return x;
  };
  switch (f) {
    case SortFill::Noise:
      if (fl) s.v = std::normal_distribution<double>(0.0, t == DType::F16 ? 100.0 : 1e3)(rng);
      else if (t == DType::S64) s.v = double(int64_t(uint64_t(rng()) << 32 | rng()) >> (rng() % 64));
      else s.v = double(int64_t(int32_t(rng())) >> (t == DType::S8 ? 24 : t == DType::S16 ? 16 : rng() % 32));
      return s;
    case SortFill::Ties: return tie();
    case SortFill::Specials: {
      if (rng() % 3) return tie();
      const auto sp = sortSpecials(t);
      return sp[rng() % sp.size()];
    }
    case SortFill::NaNs: {   // (integers have no NaN: a NaN is stored as 0)
      if (rng() % 100 < 35) return randomNaN();
      if (rng() % 2) return tie();
      const auto sp = sortSpecials(t);
      return sp[rng() % (fl ? 11 : sp.size())];   // a float's first 11 specials are numbers
    }
    case SortFill::AllNaN: return randomNaN();
    case SortFill::Sorted: s.v = double(k / 3); return s;
    case SortFill::Reversed: s.v = double((n - k) / 3); return s;
    case SortFill::Equal:
      if (fl && (rng() & 1)) s.negZero = true;
      return s;
    case SortFill::Killer:
    case SortFill::KillerNaN:
      if (nanAt[size_t(k)]) return randomNaN();
      s.v = killer[size_t(k)];
      return s;
    case SortFill::KillerTies:
      s.v = killer[size_t(k)];
      s.negZero = s.v == 0 && (rng() & 1);
      return s;
  }
  return s;
}

// The vendor's Sort and ours on the same input: both outputs, padding included, bit for bit.
// Pads are per dimension, as for Tensor; `refuse`: ours must not take the case.
struct SortPads {
  std::vector<int64_t> in, vals, idx;
};
void sortCase(const char* what, DType vt, DType it, std::vector<int64_t> shape, int64_t dim, bool desc, bool stable,
              SortFill fill, const SortPads& pad = {}, bool refuse = false) {
  Tensor in(vt, shape, pad.in), vals(vt, shape, pad.vals), idx(it, shape, pad.idx);
  const int r = int(shape.size());
  const int64_t d = dim < 0 ? dim + r : dim;
  const int64_t n = d >= 0 && d < r ? shape[size_t(d)] : 1;
  int64_t inner = 1;
  for (int k = int(d) + 1; k < r; ++k) inner *= shape[size_t(k)];
  std::vector<bool> nanAt(size_t(n), false);
  if (fill == SortFill::KillerNaN)
    for (int64_t k = 0; k < n; ++k) nanAt[size_t(k)] = k % 61 == 17;
  const std::vector<double> killer = fill == SortFill::Killer || fill == SortFill::KillerNaN ? killerRow(n, desc, nanAt)
                                     : fill == SortFill::KillerTies                         ? killerTiesRow(n, desc, 24)
                                                                                            : std::vector<double>{};
  if (!refuse)   // (refused cases may have types storeSortVal does not write)
    for (int64_t i = 0; i < in.count(); ++i) storeSortVal(in, i, sortValue(vt, fill, (i / inner) % n, n, killer, nanAt));

  auto operands = [&](Tensor& v, Tensor& x) {
    CpuOperands o;
    o.outputs = 2;
    o.tensors = {v.desc(), x.desc(), in.desc()};
    const Tensor* all[3] = {&v, &x, &in};
    o.overlap.assign(3, std::vector<bool>(3, false));
    o.same.assign(3, std::vector<bool>(3, false));
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) o.overlap[a][b] = o.same[a][b] = all[a] == all[b];
    o.attrs = {aI64(dim), aBool(desc), aBool(stable)};
    return o;
  };
  Tensor va = vals, ia = idx, vb = vals, ib = idx;
  std::string why;
  auto mine = makeCpuKernel("native::Sort", operands(vb, ib), &why);
  if (refuse) {
    std::printf("%s %-52s %s\n", mine ? "FAIL" : "ok  ", what, mine ? "ours took it" : ("refused: " + why).c_str());
    failures += mine != nullptr;
    return;
  }
  const ude::Kernel* theirs = stock("native::Sort");
  if (!theirs || !mine) {
    std::printf("FAIL %-52s %s\n", what, !theirs ? "no stock kernel" : ("ours refuses: " + why).c_str());
    ++failures;
    return;
  }
  std::vector<ude::Variable> v{ude::Variable(va.ref()), ude::Variable(ia.ref()), ude::Variable(in.ref()),
                               ude::Variable(dim), ude::Variable(desc), ude::Variable(stable)};
  std::vector<ude::Variable*> stack;
  for (auto& q : v) stack.push_back(&q);
  const ude::Status st = theirs->invoke(stack);
  if (st.failed()) {
    std::printf("FAIL %-52s stock failed: %s\n", what, std::string(st.getMsg()).c_str());
    ++failures;
    return;
  }
  auto run = [&] { mine->run({vb.buf.data(), ib.buf.data(), in.buf.data()}, threads); };
  try {
    mine->prepare({nullptr, nullptr, nullptr});
    run();
  } catch (const std::exception& e) {
    std::printf("FAIL %-52s ours threw: %s\n", what, e.what());
    ++failures;
    return;
  }
  int64_t dv = 0, di = 0, first = -1;
  for (int64_t i = 0; i < vals.count(); ++i) {
    const bool a = std::memcmp(&va.at<uint8_t>(i), &vb.at<uint8_t>(i), bpurt::dtypeSize(vt)) != 0;
    const bool b = std::memcmp(&ia.at<uint8_t>(i), &ib.at<uint8_t>(i), bpurt::dtypeSize(it)) != 0;
    if ((a || b) && first < 0) first = i;
    dv += a, di += b;
  }
  const bool padDiffer = va.buf != vb.buf || ia.buf != ib.buf;   // everything, padding included
  std::string t;
  if (timing) {
    char s[96];
    std::snprintf(s, sizeof s, "  stock %8.2f ms  ours %7.2f ms", msOf([&] { (void)theirs->invoke(stack); }), msOf(run));
    t = s;
  }
  if (dv || di || padDiffer) {
    ++failures;
    std::printf("FAIL %-52s %lld values and %lld indices of %lld differ (first %lld)%s\n", what, (long long)dv, (long long)di,
                (long long)vals.count(), (long long)first, padDiffer && !dv && !di ? ", and padding" : "");
  } else {
    std::printf("ok   %-52s %lld values and indices identical%s\n", what, (long long)vals.count(), t.c_str());
  }
}

// Every fill, both directions, both algorithms, for one type pair and layout.
void sortSweep(const char* tag, DType vt, DType it, std::vector<int64_t> shape, int64_t dim, const SortPads& pad = {}) {
  static const struct {
    SortFill f;
    const char* name;
  } fills[] = {{SortFill::Noise, "noise"},     {SortFill::Ties, "ties"},         {SortFill::Specials, "specials"},
               {SortFill::NaNs, "NaNs"},       {SortFill::AllNaN, "all NaN"},    {SortFill::Sorted, "sorted"},
               {SortFill::Reversed, "reversed"}, {SortFill::Equal, "all equal"}, {SortFill::Killer, "killer"},
               {SortFill::KillerNaN, "killer + NaNs"}};
  for (const auto& f : fills) {
    if (!isFloat(vt) && (f.f == SortFill::NaNs || f.f == SortFill::AllNaN || f.f == SortFill::KillerNaN)) continue;
    for (int desc = 0; desc < 2; ++desc)
      for (int stable = 0; stable < 2; ++stable) {
        if (stable && (f.f == SortFill::Killer || f.f == SortFill::KillerNaN)) continue;   // a quicksort's adversary
        char what[96];
        std::snprintf(what, sizeof what, "sort %s %s %s%s", tag, f.name, desc ? "desc" : "asc", stable ? " stable" : "");
        sortCase(what, vt, it, shape, dim, desc, stable, f.f, pad);
      }
  }
}

int main(int argc, char** argv) {
  timing = argc > 1 && std::strcmp(argv[1], "--time") == 0;
  std::printf("%s\n", hbDNNGetVersion());
  threads.count = 2;
  threads.pool = new bpurt::cpu::WorkerPool(threads.count);

  quantizeCase("quantize backbone [1,64,496,432] rows->448", {1, 64, 496, 432}, {0, 0, 0, 16}, 0.0001471);
  quantizeCase("quantize VFE voxels [11546,32,4]", {11546, 32, 4}, {}, 0.002107);
  quantizeCase("quantize VFE [11546,32,3] rows->4", {11546, 32, 3}, {0, 0, 1}, 0.002107);
  quantizeCase("quantize VFE [11546]", {11546}, {}, 0.0009766);
  quantizeCase("quantize VFE coords [11546,4]", {11546, 4}, {}, 0.0141);
  quantizeCase("quantize DAv2 [1,3,518,686] rows->704", {1, 3, 518, 686}, {0, 0, 0, 18}, 7.897e-05);
  quantizeCase("quantize zero point 3 (refused)", {7, 33}, {}, 0.01, 3);
  quantizeCase("quantize narrow range (refused)", {7, 33}, {}, 0.01, 0, true);
  quantizeCase("quantize with an axis (refused)", {7, 33}, {}, 0.01, 0, false, true);

  dequantizeCase("dequantize backbone [1,384,248,216] rows<-256", DType::S16, {1, 384, 248, 216}, {0, 0, 0, 40}, {4.641e-05});
  dequantizeCase("dequantize VFE [11546,32,1]", DType::S16, {11546, 32, 1}, {}, {6.101e-05});
  dequantizeCase("dequantize VFE [11546,64]", DType::S16, {11546, 64}, {}, {0.0003946});
  dequantizeCase("dequantize DAv2 [1,518,686] rows<-704", DType::S16, {1, 518, 686}, {0, 0, 18}, {0.000548});
  dequantizeCase("dequantize s32 one scale", DType::S32, {37, 55}, {0, 9}, {0.000731});
  dequantizeCase("dequantize yolov8 s32 [1,80,80,80] axis 3 rows<-96", DType::S32, {1, 80, 80, 80}, {0, 0, 0, 16}, scales(80), 3);
  dequantizeCase("dequantize yolov8 s32 [1,20,20,80] axis 3 rows<-96", DType::S32, {1, 20, 20, 80}, {0, 0, 0, 16}, scales(80), 3);
  dequantizeCase("dequantize s32 axis 1 of [3,7,11]", DType::S32, {3, 7, 11}, {0, 0, 5}, scales(7), 1);
  dequantizeCase("dequantize s16 axis 0 of [5,9]", DType::S16, {5, 9}, {0, 3}, scales(5), 0);
  dequantizeCase("dequantize zero point -5 (refused)", DType::S16, {9, 17}, {}, {0.01}, -1, -5);

  castCase("cast VFE f32 -> s32 [11546,1]", DType::F32, DType::S32, {11546, 1}, false);
  castCase("cast f32 -> s32, saturate", DType::F32, DType::S32, {3001}, true);
  castCase("cast EdgeSAM s8 -> s64 [1,4,256,256]", DType::S8, DType::S64, {1, 4, 256, 256}, false);
  castCase("cast EdgeSAM s32 -> s64 [1,4,256]", DType::S32, DType::S64, {1, 4, 256}, false);
  castCase("cast EdgeSAM s64 -> s32 [1,4,256,1]", DType::S64, DType::S32, {1, 4, 256, 1}, false);
  castCase("cast EdgeSAM s64 -> s8 [1,4,1]", DType::S64, DType::S8, {1, 4, 1}, false);
  castCase("cast s64 -> s32 wide range", DType::S64, DType::S32, {4099}, false);
  castCase("cast s64 -> s8 wide range", DType::S64, DType::S8, {4099}, false);
  castCase("cast s64 -> s32, saturate", DType::S64, DType::S32, {4099}, true);
  castCase("cast s64 -> s8, saturate", DType::S64, DType::S8, {4099}, true);

  reduceSumCase("reducesum EdgeSAM [1,4,256,256] axis 3 keep, mask values", {1, 4, 256, 256}, {}, 3, true, 8);
  reduceSumCase("reducesum EdgeSAM [1,4,256] axis 2 keep", {1, 4, 256}, {}, 2, true, 16);
  reduceSumCase("reducesum [64,257] axis -1 keep, full range", {64, 257}, {}, -1, true, 64);
  reduceSumCase("reducesum [9,13,6] axis 2, rows padded, no keep", {9, 13, 6}, {0, 0, 3}, 2, false, 40);
  reduceSumCase("reducesum [300,40] axis 1 keep, 31-bit values", {300, 40}, {}, 1, true, 31);
  reduceSumCase("reducesum over axis 0 (refused)", {5, 6}, {}, 0, true, 8, true);

  softmaxCase("softmax OCR cls [1,2]", {1, 2}, {}, 3.f);
  softmaxCase("softmax OCR rec [1,40,18385] rows<-18400", {1, 40, 18385}, {0, 0, 15}, 4.f);
  softmaxCase("softmax [1,40,18385] wide spread", {1, 40, 18385}, {0, 0, 15}, 30.f);
  softmaxCase("softmax [57,3]", {57, 3}, {}, 3.f);
  softmaxCase("softmax [200,11] with -inf and underflow", {200, 11}, {}, 8.f, true);
  softmaxCase("softmax [33,64] with -inf and ties", {33, 64}, {0, 3}, 3.f, true);

  resizeCase("resize LingBot [240,320,64] x2", {1, 240, 320, 64}, {1, 480, 640, 64}, {-0.25, -0.25}, {0.5, 0.5});
  resizeCase("resize mono3d align_corners [24,80,256]->[48,160]", {1, 24, 80, 256}, {1, 48, 160, 256}, {0.0, 0.0},
             {23.0 / 47.0, 79.0 / 159.0});
  resizeCase("resize batch 2, padded, odd steps", {2, 13, 17, 6}, {2, 9, 23, 6}, {0.3, -0.7}, {1.37, 0.71}, true, {0, 0, 0, 2},
             {0, 0, 1, 3});
  resizeCase("resize zero padding (refused)", {1, 13, 17, 6}, {1, 26, 34, 6}, {-0.25, -0.25}, {0.5, 0.5}, false);

  greaterCase("greater VFE [11546,1] > const [1,32]", {11546, 1}, {1, 32}, {11546, 32}, true);
  greaterCase("greater same shape [37,41]", {37, 41}, {37, 41}, {37, 41}, false);
  greaterCase("greater [5,1,7] > [4,7]", {5, 1, 7}, {4, 7}, {5, 4, 7}, false);
  greaterCase("greater [6,9] > [6,1]", {6, 9}, {6, 1}, {6, 9}, false);

  scatterColumnCase("scatterND VFE col 0, padded const data, const indices", 0, true, false, true);
  scatterColumnCase("scatterND VFE col 1, dense data, const indices", 1, false, false, true);
  scatterColumnCase("scatterND VFE col 2, in place, indices not const", 2, false, true, false);
  scatterRandomCase("scatterND repeated targets", 0, "none", false);
  scatterRandomCase("scatterND repeated targets, const indices", 0, "none", true);
  scatterRandomCase("scatterND negative index", 1, "none", false);
  scatterRandomCase("scatterND index out of range (throws)", 2, "none", false);
  scatterRandomCase("scatterND reduction add (refused)", 0, "add", false);

  // the packages' tables have 151936 / 200064 rows; a tenth of that shows the same layout
  gatherCase("gatherND phi4-mini [20006,3072] by [256,1] s32", 20006, 3072, 256, DType::S32);
  gatherCase("gatherND qwen [15193,1536] by [1,1] s32", 15193, 1536, 1, DType::S32);
  gatherCase("gatherND [1000,64] by [77,1] s64", 1000, 64, 77, DType::S64);
  gatherCase("gatherND negative index (throws)", 100, 16, 9, DType::S32, -1);
  gatherCase("gatherND index past the table (throws)", 100, 16, 9, DType::S32, 1);
  gatherTuplesCase("gatherND [6,5,7] padded by [3,4,2] tuples");

  viewCase("view [2,3,5] -> [5,6] elsewhere (refused)");
  viewManyCase();

  castCase("cast siglip s64 -> s16 [1,256]", DType::S64, DType::S16, {1, 256}, false);
  castCase("cast s64 -> s16 wide range", DType::S64, DType::S16, {4099}, false);
  castCase("cast s64 -> s16, saturate", DType::S64, DType::S16, {4099}, true);

  const float epsOsnet = 9.999999747378752e-06f, epsSiglip = 9.999999974752427e-07f;
  layerNormCase("layernorm noaffine OSNet [1,128,64,64] axes 1,2", DType::F32, {1, 128, 64, 64}, {}, {1, 2}, false, epsOsnet);
  layerNormCase("layernorm noaffine [1,24,20,18] axes 1,2 (lane tail)", DType::F32, {1, 24, 20, 18}, {}, {1, 2}, false, epsOsnet);
  layerNormCase("layernorm noaffine [2,9,7,5] axes 1,2, rows padded", DType::F32, {2, 9, 7, 5}, {0, 0, 0, 3}, {1, 2}, false, epsOsnet);
  layerNormCase("layernorm noaffine [37,300] axis 1", DType::F32, {37, 300}, {}, {1}, false, epsOsnet);
  layerNormCase("layernorm noaffine f16 [1,16,12,20] axes 1,2", DType::F16, {1, 16, 12, 20}, {}, {1, 2}, false, epsOsnet);
  layerNormCase("layernorm f32 [1,64,1152] axis 2", DType::F32, {1, 64, 1152}, {}, {2}, true, epsSiglip);
  layerNormCase("layernorm f32 [3,17,200] axis 2, rows padded", DType::F32, {3, 17, 200}, {0, 0, 8}, {2}, true, epsSiglip);
  layerNormCase("layernorm f32 [5,6,7,8] axes 2,3", DType::F32, {5, 6, 7, 8}, {}, {2, 3}, true, epsSiglip);
  layerNormCase("layernorm siglip f16 [1,256,1152] axis 2", DType::F16, {1, 256, 1152}, {}, {2}, true, epsSiglip);
  layerNormCase("layernorm affine over axis 1 of 3 (refused)", DType::F32, {4, 5, 6}, {}, {1}, true, epsSiglip, true);

  linearCase("linear siglip f16 [1,256,1152] x [1152,1152]^T", DType::F16, {1, 256}, 1152, 1152);
  linearCase("linear siglip f16 [1,256,1152] x [4304,1152]^T", DType::F16, {1, 256}, 1152, 4304);
  linearCase("linear f16 [7,33] x [19,33]^T", DType::F16, {7}, 33, 19);
  linearCase("linear f32 [2,5,300] x [77,300]^T", DType::F32, {2, 5}, 300, 77);
  linearCase("linear f32 [1,512] x [365,512]^T", DType::F32, {1}, 512, 365);

  matmulStockCase("matmul stock r18 fc [1,512] x [512,365] rows->384", 1, 512, 365, 19);
  matmulStockCase("matmul stock [37,129] x [129,70]", 37, 129, 70, 0);
  matmulStockCase("matmul stock [64,1024] x [1024,256]", 64, 1024, 256, 0);

  blockQuantizeCase("blockquantize pi05 [532,2048] block 2048", 532, 2048, 2048);
  blockQuantizeCase("blockquantize [9,256] block 64", 9, 256, 64);
  blockQuantizeCase("blockquantize [6,100] block 100 (no vector tail)", 6, 100, 100);
  blockQuantizedMatmulCase("blockquantized matmul [64,2048] x [512,2048]^T", 64, 2048, 512);
  blockQuantizedMatmulCase("blockquantized matmul [9,100] x [13,100]^T (tails)", 9, 100, 13);

  // The layouts and types toolchain 4.7.5 gave its CPU Sort in small graphs: the last axis
  // (it transposes around the node for any other), indices of the smallest type that holds
  // n - 1, rows padded where a BPU node wrote the input; f32 where the graph is quantised
  // (the values are dequantised before the node).
  sortSweep("f32 [1,8,64] s8", DType::F32, DType::S8, {1, 8, 64}, 2);
  sortSweep("f32 [2,300] s16", DType::F32, DType::S16, {2, 300}, 1);
  sortSweep("f32 [3,40] rows<-64 s32", DType::F32, DType::S32, {3, 40}, 1, {{0, 24}, {0, 24}, {}});
  sortSweep("f32 [2,300] s64", DType::F32, DType::S64, {2, 300}, 1);
  sortSweep("f32 [3,30] rows<-32 s8", DType::F32, DType::S8, {3, 30}, 1, {{0, 2}, {0, 2}, {}});
  sortSweep("f32 [2,8,24] rows<-32 s8", DType::F32, DType::S8, {2, 8, 24}, 2, {{0, 0, 8}, {0, 0, 8}, {0, 0, 8}});
  sortSweep("f16 [1,256] s16", DType::F16, DType::S16, {1, 256}, 1);
  sortSweep("f16 [4,40] s8", DType::F16, DType::S8, {4, 40}, 1);
  sortSweep("s8 [2,64] s8", DType::S8, DType::S8, {2, 64}, 1);
  sortSweep("s8 [3,17] s8", DType::S8, DType::S8, {3, 17}, 1);
  sortSweep("s16 [2,300] s16", DType::S16, DType::S16, {2, 300}, 1);
  sortSweep("s32 [4,50] s8", DType::S32, DType::S8, {4, 50}, 1);
  sortSweep("s64 [2,70] s8", DType::S64, DType::S8, {2, 70}, 1);
  for (SortFill f : {SortFill::Noise, SortFill::NaNs, SortFill::Ties})
    for (int desc = 0; desc < 2; ++desc)
      for (int stable = 0; stable < 2; ++stable)
        sortCase("sort f32 [1,5000] s16, noise / NaNs / ties", DType::F32, DType::S16, {1, 5000}, 1, desc, stable, f);
  // Rows of 48 elements and more without NaNs are radix-sorted here (shorter ones go through
  // std::sort): long rows of every type, few distinct values (most byte passes skipped),
  // sorted, reversed and equal rows.
  sortSweep("f32 [2,1500] s16", DType::F32, DType::S16, {2, 1500}, 1);
  sortSweep("f16 [2,1000] s16", DType::F16, DType::S16, {2, 1000}, 1);
  sortSweep("s8 [1,1000] s16", DType::S8, DType::S16, {1, 1000}, 1);
  sortSweep("s16 [2,2000] s16", DType::S16, DType::S16, {2, 2000}, 1);
  sortSweep("s32 [1,3000] s16", DType::S32, DType::S16, {1, 3000}, 1);
  // Enough rows to be split across the worker threads (over 1 MiB of work).
  for (SortFill f : {SortFill::Noise, SortFill::NaNs, SortFill::Ties})
    for (int desc = 0; desc < 2; ++desc)
      for (int stable = 0; stable < 2; ++stable) {
        sortCase("sort f32 [64,1000] s16, rows across threads", DType::F32, DType::S16, {64, 1000}, 1, desc, stable, f);
        sortCase("sort f16 [512,128] s8, rows across threads", DType::F16, DType::S8, {512, 128}, 1, desc, stable, f);
      }
  // Other axes, which the vendor's kernel transposes to the last itself; a negative axis.
  sortSweep("f32 [2,37,5] axis 1 s8", DType::F32, DType::S8, {2, 37, 5}, 1, {{0, 0, 3}, {0, 0, 3}, {}});
  sortSweep("s32 [9,6] axis 0 s8", DType::S32, DType::S8, {9, 6}, 0);
  sortCase("sort f16 [3,50,4] axis 1 NaNs desc", DType::F16, DType::S8, {3, 50, 4}, 1, true, false, SortFill::NaNs);
  sortCase("sort f32 [3,100] axis -1 NaNs asc stable", DType::F32, DType::S8, {3, 100}, -1, false, true, SortFill::NaNs);
  // Every value type with every index type.
  for (DType vt : {DType::F32, DType::F16, DType::S8, DType::S16, DType::S32, DType::S64})
    for (DType it : {DType::S8, DType::S16, DType::S32, DType::S64}) {
      char what[96];
      std::snprintf(what, sizeof what, "sort %s [5,33] by %s indices, specials desc", bpurt::dtypeName(vt), bpurt::dtypeName(it));
      sortCase(what, vt, it, {5, 33}, 1, true, false, SortFill::Specials);
    }
  // Indices narrowed past their type (the compiler picks a type that holds them): ties among
  // the repeated narrowed indices are decided by the algorithm.
  for (SortFill f : {SortFill::Ties, SortFill::NaNs, SortFill::Noise})
    for (int stable = 0; stable < 2; ++stable) {
      sortCase("sort f32 [2,700] s8 indices wrap", DType::F32, DType::S8, {2, 700}, 1, false, stable, f);
      sortCase("sort f16 [2,300] s8 indices wrap", DType::F16, DType::S8, {2, 300}, 1, true, stable, f);
      sortCase("sort s16 [1,70000] s16 indices wrap", DType::S16, DType::S16, {1, 70000}, 1, true, stable, f);
    }
  // The introsort's heap sort, over pairs that tie (above).
  for (int64_t n : {300, 600, 1000, 2000})
    for (int desc = 0; desc < 2; ++desc) {
      char what[96];
      std::snprintf(what, sizeof what, "sort f32 [3,%lld] s8, heap sort over ties %s", (long long)n, desc ? "desc" : "asc");
      sortCase(what, DType::F32, DType::S8, {3, n}, 1, desc, false, SortFill::KillerTies);
      std::snprintf(what, sizeof what, "sort f16 [3,%lld] s8, heap sort over ties %s", (long long)n, desc ? "desc" : "asc");
      sortCase(what, DType::F16, DType::S8, {3, n}, 1, desc, false, SortFill::KillerTies);
    }
  // Sizes around the thresholds of the two algorithms (16 for the introsort, runs of 7).
  for (int64_t n : {1, 2, 3, 7, 8, 14, 15, 16, 17, 18, 29, 33, 4097})
    for (int stable = 0; stable < 2; ++stable) {
      char what[96];
      std::snprintf(what, sizeof what, "sort f32 [7,%lld] s16, NaNs desc%s", (long long)n, stable ? " stable" : "");
      sortCase(what, DType::F32, DType::S16, {7, n}, 1, true, stable, SortFill::NaNs);
      std::snprintf(what, sizeof what, "sort f16 [7,%lld] s16, NaNs asc%s", (long long)n, stable ? " stable" : "");
      sortCase(what, DType::F16, DType::S16, {7, n}, 1, false, stable, SortFill::NaNs);
    }
  // Refused: types and attributes no file has shown.
  sortCase("sort u8 values (refused)", DType::U8, DType::S8, {2, 9}, 1, false, false, SortFill::Noise, {}, true);
  sortCase("sort bool values (refused)", DType::Bool, DType::S8, {2, 9}, 1, false, false, SortFill::Noise, {}, true);
  sortCase("sort f32 by u16 indices (refused)", DType::F32, DType::U16, {2, 9}, 1, false, false, SortFill::Noise, {}, true);
  sortCase("sort f32 by f32 indices (refused)", DType::F32, DType::F32, {2, 9}, 1, false, false, SortFill::Noise, {}, true);
  sortCase("sort axis 2 of a rank-2 tensor (refused)", DType::F32, DType::S8, {2, 9}, 2, false, false, SortFill::Noise, {}, true);
  sortCase("sort axis -3 of a rank-2 tensor (refused)", DType::F32, DType::S8, {2, 9}, -3, false, false, SortFill::Noise, {}, true);
  {
    // values written over the input
    Tensor x(DType::F32, {2, 9}), i(DType::S8, {2, 9});
    CpuOperands o;
    o.outputs = 2;
    o.tensors = {x.desc(), i.desc(), x.desc()};
    o.overlap = {{true, false, true}, {false, true, false}, {true, false, true}};
    o.same = o.overlap;
    o.attrs = {aI64(1), aBool(false), aBool(false)};
    std::string why;
    const bool took = makeCpuKernel("native::Sort", o, &why) != nullptr;
    std::printf("%s %-52s %s\n", took ? "FAIL" : "ok  ", "sort in place (refused)", took ? "ours took it" : ("refused: " + why).c_str());
    failures += took;
  }

  std::printf("%s\n", failures ? "FAILED" : "all identical");
  return failures != 0;
}
