"""Build bpurt's int8 GEMM kernel pack: s8 x s8 -> s32 tile graphs, linked into one .hbm per march.

Runs on the convert host, inside the OpenExplorer container (hbdk4); nothing is compiled on the
board. Each tile graph computes C[T, N] = A[T, K] . B[K, N] with A and B given at run time,
every element an exact 32-bit integer sum. The graphs are built with the hbdk4 leap API, not
through hb_compile: the scales are fixed at 1, there is no calibration, and the quantize /
dequantize at the boundary are removed, so inputs and outputs are raw integers.

    python3 gen_gemm.py <outdir> <march> [<tiles>]

<march>: nash-m (RDK S100 / S100P). nash-p (RDK S600) compiles too, but its tensor engine keeps
about 16 significant bits once a sum passes 2^16, so bpurt does not load a nash-p pack. <tiles>: a
comma-separated list of TxKxN (default: the shipped set, TILES below). Writes <outdir>/gemm_<march>.hbm and
<outdir>/gemm_<march>.json (the manifest bpurt reads), and refuses any graph that puts a node
on the CPU or whose tensors are not plain row-major.
"""
import hashlib
import json
import os
import re
import sys
import time

from hbdk4.compiler import compile as hbcompile, convert, leap as L, link

# The shipped set, per family of C block Tm x Tn, the ladder of K each is built for. A K beyond
# the top rung is cut into chunks whose sums the CPU adds. Shapes whose time falls off a cliff
# (2048 x 3072 x 2048 takes ten times 2048 x 1536 x 2048: measured, cause unknown) are left out.
FAMILIES = {
    (2048, 2048): (512, 1024, 1536, 2048),          # large squares
    (1024, 1024): (512, 1024, 2048, 3072, 4096),
    (512, 512): (512, 1024, 2048, 4096, 8192),
    (128, 2048): (512, 1024, 2048, 4096, 8192),     # short and wide: a few rows against a wide B
    (256, 2048): (512, 1024, 2048, 4096, 8192),
    (2048, 128): (512, 1024, 2048, 4096),           # tall and narrow: many rows, few columns
    (2048, 256): (512, 1024, 2048, 4096),
}
TILES = [(tm, k, tn) for (tm, tn), ks in FAMILIES.items() for k in ks]


def q8(x):
    # hbdk takes the scale as max / 2^(bits-1) from a symmetric range: [-128, 128] is scale 1.
    return L.const_fake_quant(x, [-128.0], [128.0], 8, True)


def tile_fn(T, K, N):
    def fn(a, b):
        # The result is fake-quantised to 32 bits at scale 1, so that it stays the s32 accumulator
        # on every march (left alone, nash-p hands it out as f32, exact only below 2^24).
        return L.const_fake_quant(L.matmul(q8(a), q8(b)), [-2.0 ** 31], [2.0 ** 31], 32, True)
    return fn, [L.TensorType([1, T, K], L.float32), L.TensorType([1, K, N], L.float32)]


def toolkit():
    from importlib import metadata
    for dist in ("hbdk4-compiler", "hbdk4_compiler", "hbdk4"):
        try:
            return f"{dist} {metadata.version(dist)}"
        except metadata.PackageNotFoundError:
            pass
    return "hbdk4"


def graph_name(T, K, N):
    return f"gemm_s8s32_{T}x{K}x{N}"


def build(T, K, N, march, out):
    name = graph_name(T, K, N)
    fn, types = tile_fn(T, K, N)
    t0 = time.time()
    mod = L.leap_export(fn, *types, name=name).module
    cm = convert(mod, march)
    cm.functions[0].remove_io_op(["Quantize", "Dequantize"])
    txt = str(cm.module)
    cpu = sorted(set(re.findall(r"(hbtl\.\w+|native::\w+|b30vpu\.\w+|b30spu\.\w+)", txt)))
    if cpu:
        raise SystemExit(f"{name}: nodes off the tensor engine: {cpu}")
    sig = re.search(r"func\.func @\w+\((.*?)\) -> \((.*?)\) \{", txt)
    want_in = [f"tensor<1x{T}x{K}xsi8", f"tensor<1x{K}x{N}xsi8"]
    if [s for s in want_in if s not in sig.group(1)] or f"tensor<1x{T}x{N}xsi32" not in sig.group(2):
        raise SystemExit(f"{name}: unexpected signature {sig.group(0)[:300]}")
    hbo = hbcompile(cm, f"{out}/{name}.hbo", march, opt=2, jobs=16)
    return hbo, round(time.time() - t0, 1)


def main():
    out, march = sys.argv[1], sys.argv[2]
    tiles = TILES
    if len(sys.argv) > 3:
        tiles = [tuple(int(v) for v in t.split("x")) for t in sys.argv[3].split(",")]
    os.makedirs(out, exist_ok=True)
    tag = march.replace("-", "")
    hbos, graphs = [], []
    for T, K, N in tiles:
        hbo, secs = build(T, K, N, march, out)
        hbos.append(hbo)
        graphs.append({"graph": graph_name(T, K, N), "m": T, "k": K, "n": N, "compile_s": secs})
        print(json.dumps(graphs[-1]), flush=True)
    hbm = f"{out}/gemm_{tag}.hbm"
    link(hbos, hbm)
    for g in graphs:
        os.remove(f"{out}/{g['graph']}.hbo")
    digest = hashlib.sha256(open(hbm, "rb").read()).hexdigest()
    # One graph per line ("ms" is filled in on the board by time_pack.py), so that the library
    # reads the times without a JSON parser.
    head = {
        "format": 1,
        "op": "gemm_s8s32",
        "march": march,
        "hbm": os.path.basename(hbm),
        "sha256": digest,
        "bytes": os.path.getsize(hbm),
        "toolkit": toolkit(),
        "semantics": "C[m,n] = sum_k A[m,k] * B[k,n], exact in int32; A [1,m,k], B [1,k,n], C [1,m,n], row-major",
    }
    lines = ["{"] + [f" {json.dumps(k)}: {json.dumps(v)}," for k, v in head.items()] + [' "graphs": [']
    rows = [json.dumps({"graph": g["graph"], "m": g["m"], "k": g["k"], "n": g["n"], "ms": None}) for g in graphs]
    lines += ["  " + r + ("," if i + 1 < len(rows) else "") for i, r in enumerate(rows)] + [" ]", "}"]
    open(f"{out}/gemm_{tag}.json", "w").write("\n".join(lines) + "\n")
    json.load(open(f"{out}/gemm_{tag}.json"))   # still valid JSON
    print(json.dumps({k: head[k] for k in ("hbm", "bytes", "sha256")}))


if __name__ == "__main__":
    main()
