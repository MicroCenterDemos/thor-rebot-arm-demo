"""Download + convert the WiLoR hand model files into models/wilor/.

    python -m wilor_hand.setup_weights          # idempotent; install.sh runs it

Sources (Hugging Face, warmshao/WiLoR-mini/pretrained_models): the WiLoR
checkpoint (~2.6 GB), the YOLO hand detector (~54 MB), MANO_RIGHT.pkl and the
MANO mean parameters. Converted outputs, which are all the app loads:

    wilor_fp16.pt         backbone + refinement weights only, fp16 (~1.3 GB)
    mano_right.npz        MANO arrays as plain numpy (no chumpy/scipy needed)
    mano_mean_params.npz  as downloaded
    detector_safe.pt      YOLO hand detector: architecture config + plain state dict

Nothing here unpickles downloaded data unrestricted: the checkpoint and the
detector go through torch.load(weights_only=True) (the detector's class
references mapped to inert placeholders), MANO_RIGHT.pkl through an
allow-list unpickler that can only rebuild numpy arrays, and the app later
loads only the converted files, also with weights_only=True. The raw
downloads are deleted after conversion.

Licensing: WiLoR's weights are for non-commercial research use, and MANO is
under the MANO license (https://mano.is.tue.mpg.de/license.html) - check both
fit your use before deploying.
"""
from __future__ import annotations

import pickle
import sys
import urllib.request
from pathlib import Path

import numpy as np  # before torch: on Jetson, torch's bundled BLAS breaks a later numpy import

ROOT = Path(__file__).resolve().parent.parent
WILOR_DIR = ROOT / "models" / "wilor"
HF_BASE = "https://huggingface.co/warmshao/WiLoR-mini/resolve/main/pretrained_models/"

WEIGHTS = WILOR_DIR / "wilor_fp16.pt"
MANO_NPZ = WILOR_DIR / "mano_right.npz"
MEAN_NPZ = WILOR_DIR / "mano_mean_params.npz"
DETECTOR = WILOR_DIR / "detector_safe.pt"
_DETECTOR_RAW = WILOR_DIR / "detector.pt"
_CKPT = WILOR_DIR / "wilor_final.ckpt"
_MANO_PKL = WILOR_DIR / "MANO_RIGHT.pkl"


def ready() -> bool:
    return all(p.exists() for p in (WEIGHTS, MANO_NPZ, MEAN_NPZ, DETECTOR))


def _download(name: str, dest: Path) -> None:
    if dest.exists():
        return
    part = dest.with_suffix(dest.suffix + ".part")
    url = HF_BASE + name
    print(f"[wilor] downloading {name} ...", flush=True)
    req = urllib.request.Request(url)
    have = part.stat().st_size if part.exists() else 0
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:  # server ignored the range: start over
            have = 0
        total = have + int(r.headers.get("Content-Length", 0) or 0)
        with open(part, "ab" if have else "wb") as f:
            done, last = have, -1
            while chunk := r.read(1 << 22):
                f.write(chunk)
                done += len(chunk)
                pct = int(100 * done / total) if total else -1
                if pct != last and pct % 5 == 0:
                    print(f"[wilor]   {name}: {pct}%", flush=True)
                    last = pct
    part.rename(dest)


# -- MANO_RIGHT.pkl -> npz, without chumpy and without unrestricted unpickling
class _Inert:
    """Placeholder for chumpy / scipy objects: only records pickled state."""
    def __init__(self, *a, **k):
        self.state = None

    def __setstate__(self, st):
        self.state = st


_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("__builtin__", "set"), ("builtins", "set"), ("__builtin__", "object"), ("builtins", "object"),
    ("copy_reg", "_reconstructor"), ("copyreg", "_reconstructor"),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        top = module.split(".")[0]
        if top in ("chumpy", "scipy"):
            return _Inert
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def _chumpy_array(obj) -> np.ndarray:
    if isinstance(obj, np.ndarray):
        return obj
    st = obj.state
    if "x" in st:                                   # plain Ch
        return np.asarray(st["x"])
    if "a" in st and "idxs" in st:                  # chumpy reordering.Select
        a = _chumpy_array(st["a"]).ravel()
        return a[np.asarray(st["idxs"]).ravel()].reshape(st["preferred_shape"])
    raise ValueError(f"unsupported chumpy object with keys {list(st)}")


def _sparse_dense(obj) -> np.ndarray:
    if isinstance(obj, np.ndarray):
        return obj
    st = obj.state
    shape = st.get("_shape") or st.get("shape")
    data, indices, indptr = (np.asarray(st[k]) for k in ("data", "indices", "indptr"))
    out = np.zeros(shape, dtype=np.float64)
    for col in range(shape[1]):                      # CSC: indptr runs over columns
        s, e = indptr[col], indptr[col + 1]
        out[indices[s:e], col] = data[s:e]
    return out


def convert_mano() -> None:
    if MANO_NPZ.exists():
        return
    _download("MANO_RIGHT.pkl", _MANO_PKL)
    with open(_MANO_PKL, "rb") as f:
        d = _SafeUnpickler(f, encoding="latin1").load()
    tmp = MANO_NPZ.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        v_template=_chumpy_array(d["v_template"]).astype(np.float32),
        shapedirs=_chumpy_array(d["shapedirs"]).astype(np.float32),
        posedirs=_chumpy_array(d["posedirs"]).astype(np.float32),
        J_regressor=_sparse_dense(d["J_regressor"]).astype(np.float32),
        weights=_chumpy_array(d["weights"]).astype(np.float32),
        kintree_table=np.asarray(d["kintree_table"]).astype(np.int64),
    )
    tmp.rename(MANO_NPZ)
    _MANO_PKL.unlink(missing_ok=True)
    print(f"[wilor] wrote {MANO_NPZ.name}")


def convert_weights() -> None:
    if WEIGHTS.exists():
        return
    import torch

    _download("wilor_final.ckpt", _CKPT)
    print("[wilor] converting checkpoint (fp16, inference weights only) ...", flush=True)
    ckpt = torch.load(_CKPT, map_location="cpu", weights_only=True)
    sd = ckpt.get("state_dict", ckpt)
    keep = {k: (v.half() if v.is_floating_point() and k.startswith("backbone.") else v)
            for k, v in sd.items() if k.startswith(("backbone.", "refine_net."))}
    if not keep:
        raise RuntimeError("checkpoint has no backbone./refine_net. weights")
    tmp = WEIGHTS.with_suffix(".tmp")
    torch.save(keep, tmp)
    tmp.rename(WEIGHTS)
    _CKPT.unlink(missing_ok=True)
    print(f"[wilor] wrote {WEIGHTS.name} ({WEIGHTS.stat().st_size / 1e9:.2f} GB)")


def convert_detector() -> None:
    """detector.pt is a pickled Ultralytics model *object* (YOLOv8m-pose,
    classes left/right hand); Ultralytics would unpickle it unrestricted. It
    is loaded here with weights_only=True instead, every non-tensor class in
    it mapped to an inert placeholder, and only the architecture config plus
    a plain {name: tensor} state dict are kept. The app rebuilds the network
    from Ultralytics' own source with that config."""
    if DETECTOR.exists():
        return
    import torch

    _download("detector.pt", _DETECTOR_RAW)

    class Inert:
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, st):
            if isinstance(st, dict):
                self.__dict__.update(st)

        def __setitem__(self, k, v):
            pass

    subs = [(Inert, "wilor_setup.Inert")]
    for n in torch.serialization.get_unsafe_globals_in_checkpoint(str(_DETECTOR_RAW)):
        if n == "builtins.getattr":
            subs.append((lambda *a: Inert(), n))
        elif n == "dill._dill._load_type":
            subs.append((lambda *a: Inert, n))
        else:
            subs.append((type(n.rsplit(".", 1)[1], (Inert,), {}), n))
    with torch.serialization.safe_globals(subs):
        ck = torch.load(_DETECTOR_RAW, map_location="cpu", weights_only=True)
    m = ck.get("ema") or ck["model"]

    sd = {}

    def walk(mod, prefix):
        for k, v in (getattr(mod, "_parameters", None) or {}).items():
            if v is not None:
                sd[prefix + k] = v.detach().clone().half() if v.is_floating_point() else v.detach().clone()
        nonp = getattr(mod, "_non_persistent_buffers_set", None)
        nonp = nonp if isinstance(nonp, (set, frozenset)) else set()
        for k, v in (getattr(mod, "_buffers", None) or {}).items():
            if v is not None and k not in nonp:
                sd[prefix + k] = v.detach().clone()
        for k, child in (getattr(mod, "_modules", None) or {}).items():
            if child is not None:
                walk(child, f"{prefix}{k}.")

    walk(m, "")
    out = {"yaml": m.yaml, "names": {int(k): str(v) for k, v in dict(m.names).items()}, "state_dict": sd}
    tmp = DETECTOR.with_suffix(".tmp")
    torch.save(out, tmp)
    tmp.rename(DETECTOR)
    _DETECTOR_RAW.unlink(missing_ok=True)
    print(f"[wilor] wrote {DETECTOR.name} ({len(sd)} tensors, classes {out['names']})")


def main() -> int:
    WILOR_DIR.mkdir(parents=True, exist_ok=True)
    _download("mano_mean_params.npz", MEAN_NPZ)
    convert_detector()
    convert_mano()
    convert_weights()
    print("[wilor] model files ready" if ready() else "[wilor] incomplete")
    return 0 if ready() else 1


if __name__ == "__main__":
    sys.exit(main())
