// Python bindings: the compiled half of the `bpurt` package (python/bpurt/__init__.py).
//
// Arrays are numpy views straight onto BPU memory, kept alive by the Buffer they view: what
// is written into an input view is what the BPU reads (after a clean), and output views
// show what the BPU wrote (after an invalidate, which run() does). Calls that wait for the
// BPU release the GIL.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "bpurt/bpurt.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using bpurt::Buffer;
using bpurt::DType;
using bpurt::Graph;
using bpurt::Model;
using bpurt::TensorInfo;

// numpy dtype of a bpurt element type; nullopt for packed 4-bit, shown as raw bytes.
std::optional<nb::dlpack::dtype> npType(DType t) {
  using C = nb::dlpack::dtype_code;
  auto d = [](C c, int bits) { return nb::dlpack::dtype{(uint8_t)c, (uint8_t)bits, 1}; };
  switch (t) {
    case DType::S8: return d(C::Int, 8);
    case DType::U8: return d(C::UInt, 8);
    case DType::Bool: return d(C::Bool, 8);
    case DType::S16: return d(C::Int, 16);
    case DType::U16: return d(C::UInt, 16);
    case DType::F16: return d(C::Float, 16);
    case DType::S32: return d(C::Int, 32);
    case DType::U32: return d(C::UInt, 32);
    case DType::F32: return d(C::Float, 32);
    case DType::S64: return d(C::Int, 64);
    case DType::U64: return d(C::UInt, 64);
    case DType::F64: return d(C::Float, 64);
    default: return std::nullopt;
  }
}

using Array = nb::ndarray<nb::numpy>;

// A view of `buf` from byte `offset`: `dims` elements of `type`, `strides` in bytes. Strides
// that are not whole elements (or a 4-bit type) give the raw bytes instead, shape [n].
Array view(std::shared_ptr<Buffer> buf, uint64_t offset, DType type, const std::vector<int64_t>& dims,
           const std::vector<int64_t>& strides, uint64_t span) {
  if (offset > buf->size() || buf->size() - offset < span)
    throw bpurt::Error("view: " + std::to_string(span) + " bytes from offset " + std::to_string(offset) + " do not fit in a " +
                       std::to_string(buf->size()) + "-byte buffer");
  void* data = static_cast<uint8_t*>(buf->data()) + offset;
  nb::capsule owner(new std::shared_ptr<Buffer>(std::move(buf)),
                    [](void* p) noexcept { delete static_cast<std::shared_ptr<Buffer>*>(p); });
  const auto np = npType(type);
  const int64_t es = (int64_t)bpurt::dtypeSize(type);
  bool whole = np.has_value() && dims.size() == strides.size();
  for (int64_t s : strides) whole = whole && s >= 0 && s % es == 0;
  if (!whole) {
    size_t n = (size_t)span;
    return Array(data, 1, &n, owner, nullptr, nb::dtype<uint8_t>());
  }
  std::vector<size_t> shape(dims.begin(), dims.end());
  std::vector<int64_t> st(strides.size());
  for (size_t k = 0; k < strides.size(); ++k) st[k] = strides[k] / es;
  return Array(data, shape.size(), shape.data(), owner, st.data(), *np);
}

uint64_t spanOf(const TensorInfo& t, const std::vector<int64_t>& strides) {
  if (t.dims.empty()) return bpurt::dtypeSize(t.dtype);
  uint64_t last = 0;
  for (size_t k = 0; k < t.dims.size(); ++k) {
    if (t.dims[k] == 0) return 0;
    last += (uint64_t)(t.dims[k] - 1) * (uint64_t)strides[k];
  }
  return last + bpurt::dtypeSize(t.dtype);
}

Array tensorView(Graph& g, size_t i, bool input) {
  const TensorInfo& t = input ? g.input(i) : g.output(i);
  auto buf = input ? g.inputBuffer(i) : g.outputBuffer(i);
  const auto* base = static_cast<const uint8_t*>(buf->data());
  const auto* at = static_cast<const uint8_t*>(input ? g.inputData(i) : g.outputData(i));
  const std::vector<int64_t> strides = input ? g.inputStrides(i) : t.strides;
  return view(buf, (uint64_t)(at - base), t.dtype, t.dims, strides, spanOf(t, strides));
}

// A Python callable run on a stream's thread. The callable is only touched, and only let go
// of, with the GIL held; a Python exception becomes a bpurt::Error there, so nothing that
// refers to Python objects outlives the GIL.
struct PyCall {
  nb::object fn;
  ~PyCall() {
    if (!Py_IsInitialized()) {
      fn.release();   // the interpreter is gone: leak rather than touch it
      return;
    }
    nb::gil_scoped_acquire g;
    fn.reset();
  }
  void operator()() const {
    nb::gil_scoped_acquire g;
    try {
      fn();
    } catch (nb::python_error& e) {
      throw bpurt::Error(e.what());
    }
  }
};

// A Stream with the Graph objects its queued launches use kept alive until synchronize().
struct PyStream {
  std::unique_ptr<bpurt::Stream> s;
  std::mutex mu;
  std::vector<nb::object> keep;

  void hold(nb::object o) {
    std::lock_guard<std::mutex> l(mu);
    keep.push_back(std::move(o));
  }
  void drop() {
    std::vector<nb::object> k;
    {
      std::lock_guard<std::mutex> l(mu);
      k.swap(keep);
    }
  }
};

std::vector<bpurt::Binding> bindings(const nb::handle& h) {
  std::vector<bpurt::Binding> v;
  if (h.is_none()) return v;
  if (nb::isinstance<nb::dict>(h)) {
    for (auto [k, val] : nb::borrow<nb::dict>(h)) {
      bpurt::Binding b;
      b.index = nb::cast<size_t>(k);
      if (nb::isinstance<nb::tuple>(val)) {
        auto t = nb::borrow<nb::tuple>(val);
        b.buffer = nb::cast<std::shared_ptr<Buffer>>(t[0]);
        b.offset = nb::cast<uint64_t>(t[1]);
      } else {
        b.buffer = nb::cast<std::shared_ptr<Buffer>>(val);
      }
      v.push_back(b);
    }
    return v;
  }
  for (auto item : h) {
    auto t = nb::borrow<nb::tuple>(item);
    bpurt::Binding b;
    b.index = nb::cast<size_t>(t[0]);
    b.buffer = nb::cast<std::shared_ptr<Buffer>>(t[1]);
    if (t.size() > 2) b.offset = nb::cast<uint64_t>(t[2]);
    v.push_back(b);
  }
  return v;
}

bpurt::RunOptions runOptions(bool clean, bool invalidate, const std::optional<std::vector<size_t>>& only, int timeout_ms = 0) {
  bpurt::RunOptions o;
  o.timeout_ms = timeout_ms;
  o.clean_inputs = clean;
  o.invalidate_outputs = invalidate;
  if (only) o.invalidate = *only;
  return o;
}

nb::dict memoryDict(const bpurt::BpuMemory& m) {
  nb::dict d;
  d["capacity"] = m.capacity;
  d["used"] = m.used;
  d["free"] = m.free;
  d["largest_region"] = m.largest_region;
  d["spans_regions"] = m.spans_regions;
  d["complete"] = m.complete;
  nb::list regions;
  for (const auto& r : m.regions) {
    nb::dict x;
    x["name"] = r.name;
    x["size"] = r.size;
    regions.append(x);
  }
  d["regions"] = regions;
  nb::list users;
  for (const auto& u : m.users) {
    nb::dict x;
    x["pid"] = u.pid;
    x["name"] = u.name;
    x["user"] = u.user;
    x["bytes"] = u.bytes;
    x["buffers"] = u.buffers;
    x["uses_bpu"] = u.uses_bpu;
    users.append(x);
  }
  d["users"] = users;
  return d;
}

}  // namespace

NB_MODULE(_bpurt, m) {
  m.doc() = "bpurt: run compiled BPU graphs (.hbm) through libbpu alone";
  m.attr("__version__") = bpurt::version();
  m.attr("ANY_CORE") = bpurt::kAnyCore;   // Graph(core=ANY_CORE): each run goes to the least busy core
  nb::exception<bpurt::Error>(m, "Error");

  nb::class_<TensorInfo>(m, "TensorInfo")
      .def_ro("name", &TensorInfo::name)
      .def_prop_ro("dtype", [](const TensorInfo& t) { return std::string(bpurt::dtypeName(t.dtype)); })
      .def_ro("dims", &TensorInfo::dims)
      .def_ro("strides", &TensorInfo::strides, "bytes per index step; -1: given at run time")
      .def_ro("byte_size", &TensorInfo::byte_size)
      .def_ro("buffer_size", &TensorInfo::buffer_size)
      .def_ro("offset", &TensorInfo::offset)
      .def_ro("alignment", &TensorInfo::alignment)
      .def_ro("scales", &TensorInfo::scales)
      .def_ro("zero_points", &TensorInfo::zero_points)
      .def_ro("quant_axis", &TensorInfo::quant_axis)
      .def("__repr__", [](const TensorInfo& t) {
        std::string s = "TensorInfo(" + t.name + ", " + bpurt::dtypeName(t.dtype) + " [";
        for (size_t k = 0; k < t.dims.size(); ++k) s += (k ? "," : "") + std::to_string(t.dims[k]);
        return s + "])";
      });

  nb::class_<bpurt::GraphInfo>(m, "GraphInfo")
      .def_ro("name", &bpurt::GraphInfo::name)
      .def_ro("inputs", &bpurt::GraphInfo::inputs)
      .def_ro("outputs", &bpurt::GraphInfo::outputs)
      .def_ro("bpu_nodes", &bpurt::GraphInfo::bpu_nodes)
      .def_ro("cpu_nodes", &bpurt::GraphInfo::cpu_nodes)
      .def_ro("bpu_tasks", &bpurt::GraphInfo::bpu_tasks)
      .def_ro("cores", &bpurt::GraphInfo::cores)
      .def_ro("temporary_bytes", &bpurt::GraphInfo::temporary_bytes)
      .def_ro("intermediate_bytes", &bpurt::GraphInfo::intermediate_bytes)
      .def_ro("cpu_ops", &bpurt::GraphInfo::cpu_ops)
      .def_ro("unsupported", &bpurt::GraphInfo::unsupported, "why it cannot run here; empty: it can")
      .def_ro("description", &bpurt::GraphInfo::description)
      .def("__repr__", [](const bpurt::GraphInfo& g) {
        return "GraphInfo(" + g.name + ", " + std::to_string(g.inputs.size()) + " inputs, " + std::to_string(g.outputs.size()) +
               " outputs, " + std::to_string(g.bpu_nodes) + " BPU + " + std::to_string(g.cpu_nodes) + " CPU nodes" +
               (g.unsupported.empty() ? "" : ", unsupported") + ")";
      });

  nb::class_<Buffer>(m, "Buffer")
      .def_static("create", &Buffer::create, "size"_a, "BPU memory, zero-filled and cache-clean")
      .def_prop_ro("size", &Buffer::size)
      .def_prop_ro("device_address", &Buffer::deviceAddress)
      .def_prop_ro("address", [](const Buffer& b) { return reinterpret_cast<uintptr_t>(b.data()); },
                   "the CPU address of its first byte")
      .def_static(
          "containing",
          [](uintptr_t address) -> nb::object {
            uint64_t off = 0;
            auto b = Buffer::containing(reinterpret_cast<const void*>(address), &off);
            if (!b) return nb::none();
            return nb::make_tuple(b, off);
          },
          "address"_a, "(buffer, offset) of the live Buffer holding this CPU address, or None")
      .def("clean", &Buffer::clean, "offset"_a = 0, "length"_a = UINT64_MAX, "write CPU caches back (after the CPU wrote)")
      .def("invalidate", &Buffer::invalidate, "offset"_a = 0, "length"_a = UINT64_MAX,
           "drop CPU cache lines (after the BPU wrote)")
      .def(
          "numpy",
          [](std::shared_ptr<Buffer> b, const std::string& dtype, std::optional<std::vector<int64_t>> shape, uint64_t offset) {
            DType t = DType::Unknown;
            for (int k = 1; k <= (int)DType::F64; ++k)
              if (dtype == bpurt::dtypeName((DType)k)) t = (DType)k;
            if (t == DType::Unknown || t == DType::S4x2) throw bpurt::Error("Buffer.numpy: unknown dtype " + dtype);
            const int64_t es = (int64_t)bpurt::dtypeSize(t);
            std::vector<int64_t> dims = shape ? *shape : std::vector<int64_t>{(int64_t)((b->size() - std::min(offset, b->size())) / es)};
            std::vector<int64_t> strides(dims.size());
            int64_t s = es;
            for (size_t k = dims.size(); k-- > 0;) {
              strides[k] = s;
              s *= dims[k];
            }
            return view(b, offset, t, dims, strides, (uint64_t)s);
          },
          "dtype"_a = "u8", "shape"_a = nb::none(), "offset"_a = 0,
          "a numpy view of the buffer (dtype by bpurt name: u8, s16, f32, ...); it keeps the buffer alive");

  nb::class_<bpurt::Scratch>(m, "Scratch")
      .def_static("create", &bpurt::Scratch::create)
      .def_prop_ro("size", &bpurt::Scratch::size);

  nb::class_<Model>(m, "Model")
      .def_static(
          "open",
          [](const std::string& path, uint64_t one_block_max) {
            bpurt::LoadOptions o;
            o.one_block_max = one_block_max;
            nb::gil_scoped_release r;
            return Model::open(path, o);
          },
          "path"_a, "one_block_max"_a = 1ull << 30, "load a .hbm (once per process: the same path gives the same Model)")
      .def_static("describe", &Model::describe, "path"_a, "describe every graph of a file without loading it")
      .def_static("file_description", &Model::fileDescription, "path"_a,
                  "the file's own description (hbDNNGetHBMDesc's; JSON for LLM toolchain models), read without loading")
      .def_prop_ro("description", &Model::description)
      .def_prop_ro("path", &Model::path)
      .def_prop_ro("march", &Model::march)
      .def_prop_ro("toolkit", &Model::toolkit)
      .def_prop_ro("graph_names", &Model::graphNames)
      .def("info", &Model::info, "graph"_a)
      .def_prop_ro("scratch", &Model::scratch)
      .def_prop_ro("image_bytes", &Model::imageBytes)
      .def_prop_ro("image_blocks", &Model::imageBlocks);

  nb::class_<Graph>(m, "Graph")
      .def(
          "__init__",
          [](Graph* self, std::shared_ptr<Model> model, std::optional<std::string> name, std::shared_ptr<bpurt::Scratch> scratch,
             int cpu_threads, uint32_t priority, int timeout_ms, uint32_t core, const std::string& matmul) {
            bpurt::GraphOptions o;
            o.scratch = std::move(scratch);
            o.cpu_threads = cpu_threads;
            o.priority = priority;
            o.timeout_ms = timeout_ms;
            o.core = core;
            if (matmul == "fused") o.matmul = bpurt::MatMulKernel::Fused;
            else if (matmul != "stock") throw nb::value_error("matmul must be 'stock' or 'fused'");
            const std::string n = name ? *name : model->graphNames().at(0);
            new (self) Graph(std::move(model), n, o);
          },
          "model"_a, "name"_a = nb::none(), "scratch"_a.none() = nb::none(), "cpu_threads"_a = 0, "priority"_a = 0,
          "timeout_ms"_a = 60000, "core"_a = 0, "matmul"_a = "stock",
          "core: the BPU core a graph compiled for one core runs on (boards with several, e.g. 0..3 on the S600). "
          "matmul: 'stock' computes f32 MatMul nodes bit for bit as the vendor runtime does, 'fused' with fused "
          "multiply-adds (faster; what BLLM's CPU plugin computes)")
      .def("reset", &Graph::reset, nb::call_guard<nb::gil_scoped_release>(),
           "after a run failed on the BPU (a timeout): free its cancelled tasks so the graph runs again")
      .def_prop_ro("broken", &Graph::broken, "a run failed on the BPU and reset() has not been called since")
      .def_prop_ro("info", &Graph::info, nb::rv_policy::reference_internal)
      .def_prop_ro("inputs", [](const Graph& g) { return g.info().inputs; })
      .def_prop_ro("outputs", [](const Graph& g) { return g.info().outputs; })
      .def("input_index", &Graph::inputIndex, "name"_a)
      .def("output_index", &Graph::outputIndex, "name"_a)
      .def("input", [](Graph& g, size_t i) { return tensorView(g, i, true); }, "i"_a,
           "numpy view of input i in its bound buffer (strides as set)")
      .def("output", [](Graph& g, size_t i) { return tensorView(g, i, false); }, "i"_a, "numpy view of output i")
      .def("input_buffer", &Graph::inputBuffer, "i"_a)
      .def("output_buffer", &Graph::outputBuffer, "i"_a)
      .def("bind_input", &Graph::bindInput, "i"_a, "buffer"_a, "offset"_a = 0)
      .def("bind_output", &Graph::bindOutput, "i"_a, "buffer"_a, "offset"_a = 0)
      .def("set_input_strides", &Graph::setInputStrides, "i"_a, "strides"_a)
      .def("input_strides", &Graph::inputStrides, "i"_a)
      .def("prepare", &Graph::prepare, nb::call_guard<nb::gil_scoped_release>())
      .def(
          "run",
          [](Graph& g, bool clean_inputs, bool invalidate_outputs, std::optional<std::vector<size_t>> invalidate, int timeout_ms) {
            const auto o = runOptions(clean_inputs, invalidate_outputs, invalidate, timeout_ms);
            nb::gil_scoped_release r;
            g.run(o);
          },
          "clean_inputs"_a = true, "invalidate_outputs"_a = true, "invalidate"_a = nb::none(), "timeout_ms"_a = 0,
          "run once; by default inputs are cleaned first and outputs invalidated after")
      .def(
          "submit",
          [](Graph& g, bool clean_inputs, bool invalidate_outputs, std::optional<std::vector<size_t>> invalidate) {
            const auto o = runOptions(clean_inputs, invalidate_outputs, invalidate);
            nb::gil_scoped_release r;
            g.submit(o);
          },
          "clean_inputs"_a = true, "invalidate_outputs"_a = true, "invalidate"_a = nb::none())
      .def("wait", &Graph::wait, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("pending", &Graph::pending)
      .def_prop_ro("last_run", [](const Graph& g) {
        const auto& s = g.lastRun();
        nb::dict d;
        d["total_ms"] = s.total_ms;
        d["bpu_ms"] = s.bpu_ms;
        d["cpu_ms"] = s.cpu_ms;
        d["bpu_segments"] = s.bpu_segments;
        d["cpu_regions"] = s.cpu_regions;
        d["core"] = s.core;
        return d;
      })
      .def_prop_rw("priority", &Graph::priority, &Graph::setPriority);

  nb::class_<bpurt::Event>(m, "Event")
      .def(nb::init<>())
      .def("query", &bpurt::Event::query)
      .def("synchronize", &bpurt::Event::synchronize, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("failed", &bpurt::Event::failed)
      .def_static("elapsed_ms", &bpurt::Event::elapsedMs, "start"_a, "end"_a);

  nb::class_<PyStream>(m, "Stream")
      .def(
          "__init__",
          [](PyStream* self, int priority, const std::string& name) {
            bpurt::StreamOptions o;
            o.priority = priority;
            o.name = name;
            new (self) PyStream();
            self->s = std::make_unique<bpurt::Stream>(o);
          },
          "priority"_a = -1, "name"_a = "")
      .def(
          "launch",
          [](PyStream& s, nb::object graph, nb::handle inputs, nb::handle outputs, nb::handle strides, bool clean_inputs,
             bool invalidate_outputs, std::optional<std::vector<size_t>> invalidate) {
            Graph& g = nb::cast<Graph&>(graph);
            bpurt::LaunchArgs a;
            a.inputs = bindings(inputs);
            a.outputs = bindings(outputs);
            if (!strides.is_none())
              for (auto [k, v] : nb::borrow<nb::dict>(strides))
                a.strides.emplace_back(nb::cast<size_t>(k), nb::cast<std::vector<int64_t>>(v));
            a.run = runOptions(clean_inputs, invalidate_outputs, invalidate);
            s.hold(graph);
            s.s->launch(g, std::move(a));
          },
          "graph"_a, "inputs"_a = nb::none(), "outputs"_a = nb::none(), "strides"_a = nb::none(), "clean_inputs"_a = false,
          "invalidate_outputs"_a = true, "invalidate"_a = nb::none(),
          "queue a run of `graph`; inputs/outputs: {index: Buffer or (Buffer, offset)} bound first")
      .def(
          "host",
          [](PyStream& s, nb::object fn) {
            auto call = std::make_shared<PyCall>();
            call->fn = std::move(fn);
            s.s->host([call] { (*call)(); });
          },
          "fn"_a, "queue a Python callable, run on the stream's thread")
      .def("record", [](PyStream& s, bpurt::Event& e) { s.s->record(e); }, "event"_a)
      .def("wait", [](PyStream& s, const bpurt::Event& e) { s.s->wait(e); }, "event"_a)
      .def(
          "synchronize",
          [](PyStream& s) {
            {
              nb::gil_scoped_release r;
              try {
                s.s->synchronize();
              } catch (...) {
                nb::gil_scoped_acquire a;
                s.drop();
                throw;
              }
            }
            s.drop();
          },
          "wait for everything queued; raises the first failure")
      .def("query", [](PyStream& s) { return s.s->query(); })
      .def_prop_ro("name", [](PyStream& s) { return s.s->name(); })
      .def("close", [](PyStream& s) {
        {
          nb::gil_scoped_release r;
          s.s.reset(new bpurt::Stream());   // the old stream finishes its work in its destructor
        }
        s.drop();
      });

  m.def("device", [] {
    const auto d = bpurt::device();
    nb::dict r;
    r["board"] = d.board;
    r["cores"] = d.cores;
    r["marches"] = d.marches;
    return r;
  });
  m.def("bpu_memory", [] { return memoryDict(bpurt::bpuMemory()); }, "BPU memory, read from /proc (allocates nothing)");
  m.def("bpu_memory_of", [](int pid) { return bpurt::bpuMemoryOf(pid); }, "pid"_a, "bytes of BPU memory a process holds");
  m.def("bpu_status", [] {
    const auto s = bpurt::bpuStatus();
    nb::dict d;
    d["board"] = s.board;
    d["load"] = s.load;
    d["temp_c"] = std::isnan(s.temp_c) ? nb::none() : nb::cast(s.temp_c);
    nb::list cores;
    for (const auto& c : s.cores) {
      nb::dict x;
      x["index"] = c.index;
      x["load"] = c.load;
      x["queue_free"] = c.queue_free;
      x["power"] = c.power;
      x["freq"] = c.freq;
      x["governor"] = c.governor;
      cores.append(x);
    }
    d["cores"] = cores;
    return d;
  });
  m.def("trace_start", &bpurt::traceStart, "path"_a);
  m.def("trace_stop", &bpurt::traceStop);
  m.def("tracing", &bpurt::tracing);
  m.def("allocated_bytes", &bpurt::allocatedBytes, "BPU memory this process holds through bpurt");
  m.def("priority_from_ucp", &bpurt::priorityFromUcp, "ucp_priority"_a);

  // ---------------------------------------------------------------- bpurt::ops (bpurt/ops.py)
  using S8Matrix = nb::ndarray<const int8_t, nb::ndim<2>, nb::device::cpu>;
  using S32Matrix = nb::ndarray<int32_t, nb::ndim<2>, nb::device::cpu>;
  m.def(
      "_gemm_s8s32",
      [](S8Matrix a, S8Matrix b, S32Matrix c, const std::string& device, int threads) {
        const int64_t M = int64_t(a.shape(0)), K = int64_t(a.shape(1)), N = int64_t(b.shape(1));
        if (int64_t(b.shape(0)) != K) throw nb::value_error("a is M x K and b K x N: their K differ");
        if (int64_t(c.shape(0)) != M || int64_t(c.shape(1)) != N) throw nb::value_error("out must be M x N");
        for (int64_t st : {int64_t(a.stride(1)), int64_t(b.stride(1)), int64_t(c.stride(1))})
          if (st != 1) throw nb::value_error("rows must be contiguous (the last axis of stride 1)");
        bpurt::ops::GemmOptions o;
        o.cpu_threads = threads;
        if (device == "bpu") o.device = bpurt::ops::Device::Bpu;
        else if (device == "cpu") o.device = bpurt::ops::Device::Cpu;
        else if (device != "auto") throw nb::value_error("device is 'auto', 'bpu' or 'cpu'");
        const int64_t lda = M > 1 ? int64_t(a.stride(0)) : K, ldb = K > 1 ? int64_t(b.stride(0)) : N;
        const int64_t ldc = M > 1 ? int64_t(c.stride(0)) : N;
        nb::gil_scoped_release r;
        bpurt::ops::gemmS8S32(M, N, K, a.data(), lda, b.data(), ldb, c.data(), ldc, o);
      },
      "a"_a, "b"_a, "out"_a, "device"_a = "auto", "threads"_a = 0);
  auto devName = [](bpurt::ops::Device d) {
    return d == bpurt::ops::Device::Bpu ? "bpu" : d == bpurt::ops::Device::Cpu ? "cpu" : "auto";
  };
  m.def("_gemm_last", [devName] {
    const auto& r = bpurt::ops::lastGemm();
    nb::dict d;
    d["device"] = devName(r.device);
    d["tile"] = r.tile;
    d["launches"] = r.launches;
    d["estimate_ms"] = r.estimate_ms;
    d["total_ms"] = r.total_ms;
    d["bpu_ms"] = r.bpu_ms;
    d["stage_ms"] = r.stage_ms;
    d["store_ms"] = r.store_ms;
    d["wait_ms"] = r.wait_ms;
    return d;
  });
  m.def("_gemm_kernels", [] {
    const auto& k = bpurt::ops::gemmKernels();
    nb::dict d;
    d["found"] = k.found;
    d["path"] = k.path;
    d["march"] = k.march;
    d["why_not"] = k.why_not;
    d["bytes"] = k.bytes;
    nb::list tiles;
    for (const auto& t : k.tiles) {
      nb::dict e;
      e["graph"] = t.graph;
      e["m"] = t.m;
      e["k"] = t.k;
      e["n"] = t.n;
      e["ms"] = t.ms;
      tiles.append(e);
    }
    d["tiles"] = tiles;
    return d;
  });
  m.def(
      "_gemm_estimate",
      [](int64_t M, int64_t K, int64_t N, int threads) {
        const auto e = bpurt::ops::estimateGemm(M, N, K, threads);
        nb::dict d;
        d["bpu_ms"] = e.bpu_ms;
        d["cpu_ms"] = e.cpu_ms;
        d["tile"] = e.tile;
        d["launches"] = e.launches;
        return d;
      },
      "m"_a, "k"_a, "n"_a, "threads"_a = 0);
  m.def("_gemm_release_buffers", &bpurt::ops::releaseGemmBuffers);
}
