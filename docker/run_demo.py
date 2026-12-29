"""Run demo.ipynb unmodified, compare its figures with the stored ones and check two details of the code."""
import base64
import io
import os
import sys
import tempfile
from pathlib import Path

import nbformat
import numpy as np
from nbclient import NotebookClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
STORED = {"i_autannes": 142, "v_boat": 111}  # numbers written in the stored figures


def figures(nb):
    return [np.asarray(Image.open(io.BytesIO(base64.b64decode(o["data"]["image/png"]))).convert("RGB")).astype(int)
            for c in nb.cells for o in c.get("outputs", []) if "image/png" in o.get("data", {})]


def main():
    os.chdir(ROOT)
    out = Path(os.environ.get("DEMO_OUT") or tempfile.mkdtemp())
    # the notebook stays unmodified: an IPython startup file installs the helpers of light_run.py in its kernel
    startup = out / "ipython" / "profile_default" / "startup"
    startup.mkdir(parents=True, exist_ok=True)
    (startup / "00-light.py").write_text("import sys\nsys.path[:0] = [%r, %r]\nimport light_run\nlight_run.install()\n"
                                         % (str(ROOT), str(ROOT / "docker")))
    os.environ["IPYTHONDIR"] = str(out / "ipython")
    stored = nbformat.read("demo.ipynb", as_version=4)
    new = nbformat.read("demo.ipynb", as_version=4)
    NotebookClient(new, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(new, str(out / "demo_executed.ipynb"))
    for i, (a, b) in enumerate(zip(figures(stored), figures(new))):
        Image.fromarray(b.astype(np.uint8)).save(out / f"figure_{i}.png")
        diff = np.abs(a - b).max(axis=2) if a.shape == b.shape else None
        print(f"[demo] figure {i}: stored {a.shape[:2]}, new {b.shape[:2]}, pixels that differ by > 10: "
              + ("different size" if diff is None else f"{(diff > 10).mean():.4%}"))

    # imported only now, to leave the memory to the notebook
    import torch
    import light_run
    from ca2point.extractor import CA2PointExtractor
    from ca2point.matcher import MNNMatcher
    from ca2point.utils import read_image
    light_run.install()
    weights = torch.load("weights/model-49.pt", map_location="cpu", weights_only=True)  # only tensors inside
    tensors = [t for t in weights.values() if t.is_floating_point()]
    tiny = sum(int(((t.view(torch.int32) & 0x7F800000 == 0) & (t.view(torch.int32) & 0x7FFFFF != 0)).sum())
               for t in tensors if t.dtype == torch.float32)
    print(f"[demo] weights: {sum(t.numel() for t in tensors)} values, {tiny} denormal")
    extractor, matcher, ok = CA2PointExtractor(), MNNMatcher(), True
    for name, expected in STORED.items():
        d = ROOT / "assets" / name
        (k0, d0, _), (k1, d1, _) = (extractor.extract(read_image(d / f"{i}.ppm")) for i in (1, 4))
        h = torch.from_numpy(np.loadtxt(str(d / "H_1_4")))
        total = len(matcher.matcher.match(d0.numpy(), d1.numpy()))
        kept = len(matcher.match(d0, d1, k0, k1, h))
        ok &= abs(kept - expected) <= 0.02 * expected
        print(f"[demo] {name}: keypoints {len(k0)} / {len(k1)}, mutual nearest neighbours {total}, "
              f"kept by the ground-truth filter (3 px) {kept}, stored figure {expected}")
    same = len(matcher.match(d0, d0, k0, k0, torch.eye(3)))
    print(f"[check] image matched with itself, {len(k0)} correct matches: matcher returns {same}")
    print(f"[demo] output in {out}")
    print("[demo] RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
