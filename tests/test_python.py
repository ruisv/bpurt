"""The Python package on the board.

    BPURT_TEST_MODELS="a.hbm b.hbm" PYTHONPATH=build/python pytest -q tests/test_python.py

BPURT_TEST_MODELS lists small models (each graph's first input is filled with random data).
With BPURT_REF_PYTHON naming a Python that has the vendor's `hbm_runtime` (libdnn), every
output is also compared, element for element, with what the vendor runtime gives (graphs with
MatMul CPU nodes too: a Graph's default MatMul is the vendor's arithmetic).
"""
import json
import os
import subprocess
import sys
import tempfile
import threading

import numpy as np
import pytest

import bpurt

MODELS = os.environ.get("BPURT_TEST_MODELS", "").split()
REF_PYTHON = os.environ.get("BPURT_REF_PYTHON", "")

needs_models = pytest.mark.skipif(not MODELS, reason="set BPURT_TEST_MODELS to model files")


def random_inputs(g, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(len(g.inputs)):
        v = g.input(i)
        if v.dtype.kind == "f":
            out.append(rng.uniform(-1, 1, v.shape).astype(v.dtype))
        elif v.dtype.kind in "iu":
            lo, hi = (0, 64) if v.dtype.kind == "u" else (-32, 32)
            out.append(rng.integers(lo, hi, v.shape).astype(v.dtype))
        else:
            out.append(rng.integers(0, 2, v.shape).astype(v.dtype))
    return out


def plain_graph(path):
    """The first graph of `path`, unless it takes run-time strides (image planes)."""
    m = bpurt.Model.open(path)
    g = bpurt.Graph(m)
    if any(s < 0 for t in g.inputs for s in t.strides):
        return None
    return g


def test_device_and_status():
    d = bpurt.device()
    assert d["cores"] >= 1 and d["marches"]
    mem = bpurt.bpu_memory()
    assert mem["capacity"] > 0 and 0 <= mem["used"] <= mem["capacity"]
    s = bpurt.bpu_status()
    assert len(s["cores"]) == d["cores"]


@needs_models
@pytest.mark.parametrize("path", MODELS)
def test_describe_matches_graph(path):
    infos = bpurt.Model.describe(path)
    m = bpurt.Model.open(path)
    assert [i.name for i in infos] == m.graph_names
    g = bpurt.Graph(m, infos[0].name)
    assert [t.name for t in g.inputs] == [t.name for t in infos[0].inputs]
    assert not g.info.unsupported


@needs_models
@pytest.mark.parametrize("path", MODELS)
def test_call_is_repeatable_and_views_match(path):
    g = plain_graph(path)
    if g is None:
        pytest.skip("image inputs")
    x = random_inputs(g)
    a = g(*x)
    b = g(*x)
    for u, v in zip(a, b):
        assert np.array_equal(u.view(np.uint8), v.view(np.uint8))
    # the views show the same elements the copies hold
    for i, u in enumerate(a):
        assert np.array_equal(g.output(i).view(np.uint8), u.view(np.uint8))
    assert g.last_run["total_ms"] > 0


@needs_models
@pytest.mark.parametrize("path", MODELS)
def test_stream_matches_run(path):
    g = plain_graph(path)
    if g is None:
        pytest.skip("image inputs")
    frames = [random_inputs(g, seed) for seed in range(4)]
    want = [g(*f) for f in frames]

    # Every frame's buffers are filled before the first launch: once launched, the graph
    # belongs to the stream until it is done, so it is not used to reach the views meanwhile.
    ins, outs = [], []
    for f in frames:
        b = {}
        for i, a in enumerate(f):
            b[i] = bpurt.Buffer.create(g.inputs[i].buffer_size)
            g.bind_input(i, b[i])
            np.copyto(g.input(i), a)   # the view has the input's strides
        ins.append(b)
        outs.append({i: bpurt.Buffer.create(t.buffer_size) for i, t in enumerate(g.outputs)})

    s = bpurt.Stream(name="py")
    seen = []
    for k in range(len(frames)):
        s.launch(g, inputs=ins[k], outputs=outs[k], clean_inputs=True)
        s.host(lambda k=k: seen.append((k, threading.get_ident())))
    done = bpurt.Event()
    s.record(done)
    s.synchronize()
    assert done.query() and not done.failed
    assert [k for k, _ in seen] == list(range(len(frames)))
    assert all(t != threading.get_ident() for _, t in seen)
    for k in range(len(frames)):
        for i, t in enumerate(g.outputs):
            g.bind_output(i, outs[k][i])
            got = g.output(i)   # a view of that buffer, with the output's strides
            assert np.array_equal(got.view(np.uint8), want[k][i].view(np.uint8)), f"frame {k} output {t.name}"


def test_stream_failure_is_raised_once():
    s = bpurt.Stream(name="fail")
    ran = []

    def boom():
        raise ValueError("deliberate")

    s.host(boom)
    s.host(lambda: ran.append(1))
    e = bpurt.Event()
    s.record(e)
    with pytest.raises(bpurt.Error, match="deliberate"):
        s.synchronize()
    assert not ran and e.failed
    s.host(lambda: ran.append(2))
    s.synchronize()
    assert ran == [2]


def test_buffer_view_keeps_buffer_alive():
    b = bpurt.Buffer.create(4096)
    v = b.numpy("f32", [1024])
    del b
    v[:] = 1.5
    assert float(v.sum()) == 1536.0


@needs_models
def test_trace_file(tmp_path):
    g = plain_graph(MODELS[0])
    if g is None:
        pytest.skip("image inputs")
    path = str(tmp_path / "trace.json")
    bpurt.trace_start(path)
    g(*random_inputs(g))
    bpurt.trace_stop()
    ev = json.load(open(path))["traceEvents"]
    cats = {e.get("cat") for e in ev if e["ph"] == "X"}
    assert "graph" in cats and "bpu" in cats


REF_SCRIPT = r"""
import sys, numpy as np
from hbm_runtime import HB_HBMRuntime
path, graph, inp, out = sys.argv[1:5]
r = HB_HBMRuntime(path)
x = dict(np.load(inp))
res = r.run({graph: x})[graph]
np.savez(out, **{k: np.ascontiguousarray(v) for k, v in res.items()})
"""


@needs_models
@pytest.mark.skipif(not REF_PYTHON, reason="set BPURT_REF_PYTHON to a Python with hbm_runtime")
@pytest.mark.parametrize("path", MODELS)
def test_against_vendor_runtime(path, tmp_path):
    g = plain_graph(path)
    if g is None:
        pytest.skip("image inputs")
    x = random_inputs(g, 7)
    ours = g(*x)
    inp, out = str(tmp_path / "in.npz"), str(tmp_path / "out.npz")
    np.savez(inp, **{t.name: a for t, a in zip(g.inputs, x)})
    script = tmp_path / "ref.py"
    script.write_text(REF_SCRIPT)
    subprocess.run([REF_PYTHON, str(script), path, g.info.name, inp, out], check=True, capture_output=True)
    ref = np.load(out)
    for t, a in zip(g.outputs, ours):
        r = ref[t.name].reshape(a.shape)
        assert r.dtype == a.dtype, f"{t.name}: {r.dtype} vs {a.dtype}"
        assert np.array_equal(r.view(np.uint8), a.view(np.uint8)), f"{t.name} differs from the vendor runtime"


@needs_models
@pytest.mark.parametrize("path", MODELS)
def test_image_strides(path):
    """Image planes at padded row strides give the outputs the tightest strides give."""
    m = bpurt.Model.open(path)
    g = bpurt.Graph(m)
    planes = [i for i, t in enumerate(g.inputs) if any(s < 0 for s in t.strides)]
    if not planes:
        pytest.skip("no image inputs")
    rng = np.random.default_rng(3)
    pixels = {i: rng.integers(0, 256, g.inputs[i].dims, dtype=np.uint8) for i in planes}
    others = [i for i in range(len(g.inputs)) if i not in planes]
    fill = {i: a for i, a in zip(others, random_inputs(g)) if i in others}

    def run(pad):
        for i, t in enumerate(g.inputs):
            if i in planes:
                n, h, w, c = t.dims
                row = w * c
                pitch = -(-row // t.alignment) * t.alignment + pad * t.alignment
                g.set_input_strides(i, [pitch * h, pitch, c, 1])
                g.bind_input(i, bpurt.Buffer.create(pitch * h * n))
                np.copyto(g.input(i), pixels[i])
            else:
                np.copyto(g.input(i), fill[i])
        g.run()
        return [g.output(k).copy() for k in range(len(g.outputs))]

    tight = run(0)
    for pad in (1, 3):
        for a, b in zip(tight, run(pad)):
            assert np.array_equal(a.view(np.uint8), b.view(np.uint8)), f"padded by {pad} x alignment"


# ---------------------------------------------------------------- arrays in BPU memory


def test_empty_is_bpu_memory():
    a = bpurt.empty((480, 640, 3), np.uint8)
    b, off = bpurt.buffer_of(a)
    assert off == 0 and b.size >= a.nbytes and a.shape == (480, 640, 3)
    roi = a[20:70, 10:110]
    b2, off2 = bpurt.buffer_of(roi)
    assert b2.address == b.address and off2 == 20 * a.strides[0] + 10 * a.strides[1]
    with pytest.raises(ValueError):
        bpurt.buffer_of(np.zeros(16, np.uint8))
    a[:] = 7
    bpurt.clean(a)
    bpurt.invalidate(roi)
    assert int(roi.sum()) == 7 * roi.size


@needs_models
@pytest.mark.parametrize("path", MODELS)
def test_bind_arrays(path):
    """Inputs given as arrays in BPU memory (empty_for, or empty for image planes, whose
    strides are taken from the array) give the outputs that copying into the graph's own
    inputs gives; an array in ordinary memory, or of another layout, is refused."""
    m = bpurt.Model.open(path)
    own = bpurt.Graph(m, scratch=bpurt.Scratch.create())
    ref = bpurt.Graph(m)
    rng = np.random.default_rng(5)
    data = []
    for i, t in enumerate(ref.inputs):
        v = ref.input(i)
        x = (rng.integers(0, 64, v.shape).astype(v.dtype) if v.dtype.kind in "iub"
             else rng.uniform(-1, 1, v.shape).astype(v.dtype))
        np.copyto(v, x)
        data.append(x)
    ref.run()
    want = [ref.output(k).copy() for k in range(len(ref.outputs))]

    for i, t in enumerate(own.inputs):
        if any(s < 0 for s in t.strides):   # an image plane: a wider frame, the plane a view into it
            n, h, w, c = t.dims
            frame = bpurt.empty((h, w + 64, c), data[i].dtype)
            a = frame[:, :w, :]
            a[...] = data[i].reshape(h, w, c)
        else:
            a = bpurt.empty_for(t)
            a[...] = data[i]
        own.bind_input(i, a)
    own.run(clean_inputs=True)
    for k, w_ in enumerate(want):
        assert np.array_equal(own.output(k).view(np.uint8), w_.view(np.uint8)), f"output {k}"

    with pytest.raises(ValueError):
        own.bind_input(0, np.zeros(own.inputs[0].dims, data[0].dtype))


def test_opencv_writes_in_place():
    cv2 = pytest.importorskip("cv2")
    src = np.random.default_rng(1).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    dst = bpurt.empty((480, 640, 3), np.uint8)
    out = cv2.resize(src, (640, 480), dst=dst)
    assert out.__array_interface__["data"][0] == dst.__array_interface__["data"][0]   # written in place
    assert np.array_equal(dst, cv2.resize(src, (640, 480)))
    bpurt.buffer_of(out)


# ---------------------------------------------------------------- bpurt.ops

def _ref(a, b):
    return (a.astype(np.int64) @ b.astype(np.int64)).astype(np.uint64).astype(np.uint32).view(np.int32)


@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (7, 13, 5), (300, 777, 129), (512, 512, 512), (513, 2100, 640),
                                   (64, 9000, 64)])
@pytest.mark.parametrize("device", ["cpu", "bpu", "auto"])
def test_gemm_s8_exact(m, k, n, device):
    if device == "bpu" and not bpurt.ops.kernels()["found"]:
        with pytest.raises(bpurt.Error):
            bpurt.ops.gemm_s8(np.ones((m, k), np.int8), np.ones((k, n), np.int8), device="bpu")
        return
    rng = np.random.default_rng(m * 7 + k * 3 + n)
    a = rng.integers(-128, 128, (m, k), dtype=np.int8)
    b = rng.integers(-128, 128, (k, n), dtype=np.int8)
    c = bpurt.ops.gemm_s8(a, b, device=device)
    assert c.dtype == np.int32 and c.shape == (m, n)
    np.testing.assert_array_equal(c, _ref(a, b))
    last = bpurt.ops.last()
    if device != "auto":
        assert last["device"] == device
    assert last["total_ms"] > 0


def test_gemm_s8_layouts_and_out():
    rng = np.random.default_rng(5)
    big = rng.integers(-128, 128, (700, 1300), dtype=np.int8)
    a = big[:600, 3:1003]                 # rows with a stride wider than the row
    b = rng.integers(-128, 128, (1000, 900), dtype=np.int8)[:, ::-1]   # reversed columns: copied
    out = np.zeros((600, 900 + 16), np.int32)[:, :900]
    for device in ("cpu",) + (("bpu",) if bpurt.ops.kernels()["found"] else ()):
        out[:] = 0
        r = bpurt.ops.gemm_s8(a, b, out=out, device=device)
        assert r is out
        np.testing.assert_array_equal(out, _ref(a, np.ascontiguousarray(b)))
    with pytest.raises(TypeError):
        bpurt.ops.gemm_s8(a.astype(np.int16), b)
    with pytest.raises(ValueError):
        bpurt.ops.gemm_s8(a, b[:10])


def test_gemm_s8_in_bpu_memory():
    rng = np.random.default_rng(6)
    a = bpurt.empty((1024, 1024), np.int8)
    b = bpurt.empty((1024, 1024), np.int8)
    a[:] = rng.integers(-128, 128, a.shape, dtype=np.int8)
    b[:] = rng.integers(-128, 128, b.shape, dtype=np.int8)
    c = bpurt.empty((1024, 1024), np.int32)
    bpurt.ops.gemm_s8(a, b, out=c)
    np.testing.assert_array_equal(c, _ref(a, b))


def test_gemm_s8_estimate_and_kernels():
    k = bpurt.ops.kernels()
    assert set(k) >= {"found", "path", "march", "why_not", "bytes", "tiles"}
    e = bpurt.ops.estimate(2048, 2048, 2048)
    assert e["cpu_ms"] > 0
    if k["found"]:
        assert e["bpu_ms"] < e["cpu_ms"] and e["tile"].startswith("gemm_s8s32_") and e["launches"] >= 1
        assert bpurt.ops.estimate(64, 64, 64)["cpu_ms"] < bpurt.ops.estimate(64, 64, 64)["bpu_ms"]
    else:
        assert k["why_not"] and e["bpu_ms"] == float("inf")


def test_gemm_s8_threads_at_once():
    rng = np.random.default_rng(8)
    pairs = [(rng.integers(-128, 128, (700, 800), dtype=np.int8), rng.integers(-128, 128, (800, 600), dtype=np.int8))
             for _ in range(4)]
    results = [None] * 8
    errors = []

    def work(i):
        try:
            a, b = pairs[i % 4]
            results[i] = bpurt.ops.gemm_s8(a, b, device="bpu" if bpurt.ops.kernels()["found"] and i % 2 else "cpu")
        except Exception as e:    # pragma: no cover - reported below
            errors.append(e)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors
    for i in range(8):
        a, b = pairs[i % 4]
        np.testing.assert_array_equal(results[i], _ref(a, b))


def test_gemm_s8_after_release_buffers():
    rng = np.random.default_rng(9)
    a = rng.integers(-128, 128, (900, 1100), dtype=np.int8)
    b = rng.integers(-128, 128, (1100, 1300), dtype=np.int8)
    want = _ref(a, b)
    for _ in range(2):
        np.testing.assert_array_equal(bpurt.ops.gemm_s8(a, b), want)
        bpurt.ops.release_buffers()
    if bpurt.ops.kernels()["found"]:
        np.testing.assert_array_equal(bpurt.ops.gemm_s8(a, b, device="bpu"), want)
