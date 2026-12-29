"""HPatches evaluation: CA2Point (released code and a corrected read-out), RootSIFT, ORB, ALIKED (needs LightGlue in PYTHONPATH).

usage: eval_hpatches.py <hpatches-sequences-release> <out> <480|native> [n sequences]
One npz per sequence, method and keypoint budget: keypoints, mutual NN matches, H estimated, corner errors.
Method ca2 is the released extract(): the network is run once, descriptors are read only at the keypoints (checked equal).
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import light_run
from ca2point.extractor import CA2PointExtractor, resize_image

LARGE = {"i_contruction", "i_crownnight", "i_dc", "i_pencils", "i_whitebuilding", "v_artisans", "v_astronautis", "v_talent"}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class CA2:
    def __init__(self):
        light_run.install()
        self.ex = CA2PointExtractor(device=DEV)
        self.fallback, self.failed = [], []

    def __call__(self, im):
        if im.shape[0] * im.shape[1] > 8e5:
            torch.cuda.empty_cache()
        try:
            return self.run(im, DEV)
        except torch.cuda.OutOfMemoryError:
            pass
        torch.cuda.empty_cache()
        self.fallback.append(im.shape)
        try:
            with torch.autocast("cuda", dtype=torch.float16):  # half precision when the image does not fit
                return self.run(im, DEV)
        except torch.cuda.OutOfMemoryError:
            self.failed.append(im.shape)  # the sequence is left out for ca2 (never resized silently)
        torch.cuda.empty_cache()
        return {}

    def run(self, im, dev):
        ex, b = self.ex, self.ex.remove_borders
        rh, rw, fh, fw = resize_image(*im.shape[:2])
        x = cv2.resize(im, (rw, rh), interpolation=cv2.INTER_LINEAR)
        x = (torch.from_numpy(x).to(torch.float32) * 2. / 255. - 1.).permute([2, 0, 1]).contiguous()
        with torch.no_grad():
            score, desc, weight = ex.model(x[None].to(dev))
            score, weight = score.float(), weight.float()
            prob = torch.sigmoid(score)[0, 0]
            prob[:b, :] = prob[:, :b] = prob[-b:, :] = prob[:, -b:] = -1
            prob = ex._CA2PointExtractor__simple_nms(prob, ex.nms_radius)
            rows, cols = torch.where(prob >= ex.det_thresh)
            kr = torch.stack([cols, rows], dim=1)
            k = kr.clone()
            k[:, 0] = k[:, 0] * fw  # integer tensor: the released code truncates here
            k[:, 1] = k[:, 1] * fh

            def read(p):
                d = torch.nn.functional.normalize(desc[0][:, p[:, 1], p[:, 0]].float(), dim=0) * weight[0][:, p[:, 1], p[:, 0]]
                return d.T.to(DEV)
            s = prob[rows, cols].cpu().numpy()
            # corrected: descriptor at the detected pixel, keypoint scaled as a float (cv2 pixel-centre convention)
            kf = (kr.cpu().numpy() + 0.5) * np.array([fw, fh]) - 0.5
            return {"ca2": (k.cpu().numpy().astype(np.float32), read(k), s),
                    "ca2fix": (kf.astype(np.float32), read(kr), s)}


class Classic:
    def __init__(self):
        self.sift, self.orb = cv2.SIFT_create(5000), cv2.ORB_create(5000)

    def __call__(self, im):
        g, res = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), {}
        for name, det in (("rootsift", self.sift), ("orb", self.orb)):
            k, d = det.detectAndCompute(g, None)
            if name == "orb":
                d = np.unpackbits(d, axis=1).astype(np.float32)
            else:
                d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9))
            res[name] = (np.float32([p.pt for p in k]), torch.from_numpy(d).to(DEV), np.array([p.response for p in k]))
        return res


class Aliked:
    def __init__(self):
        from lightglue import ALIKED
        self.m = ALIKED(max_num_keypoints=5000, detection_threshold=0.2).eval().to(DEV)

    def __call__(self, im):
        with torch.no_grad():
            f = self.m({"image": torch.from_numpy(im).permute(2, 0, 1)[None].float().to(DEV) / 255})
        return {"aliked": (f["keypoints"][0].cpu().numpy(), f["descriptors"][0], f["keypoint_scores"][0].cpu().numpy())}


def mnn(a, b):
    if not len(a) or not len(b):
        return np.zeros((0, 2), int)
    d = -torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist") if len(a) * len(b) < 4e6 else \
        2 * a @ b.T - (a ** 2).sum(1)[:, None] - (b ** 2).sum(1)[None]
    ab, ba = d.argmax(1), d.argmax(0)
    i = torch.arange(len(a), device=a.device)
    ok = ba[ab] == i
    return torch.stack([i[ok], ab[ok]], 1).cpu().numpy()


def warp(p, h):
    q = np.c_[p, np.ones(len(p))] @ h.T
    return q[:, :2] / q[:, 2:]


def inside(p, shape):
    return (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] <= shape[1] - 1) & (p[:, 1] <= shape[0] - 1)


def main():
    root, out, mode = Path(sys.argv[1]), Path(sys.argv[2]) / sys.argv[3], sys.argv[3]
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    ca2, methods = CA2(), [Classic(), Aliked()]
    methods.insert(0, ca2)
    seqs = sorted(p.name for p in root.iterdir() if p.is_dir())
    if mode == "native":
        seqs = [s for s in seqs if s not in LARGE]
    if len(sys.argv) > 4:
        seqs = seqs[:: max(1, len(seqs) // int(sys.argv[4]))]
    t0, checked = time.time(), 0
    for n, seq in enumerate(seqs):
        if (out / f"{seq}__aliked__2048.npz").exists():  # written last: resume an interrupted run
            continue
        ims, scale = [], []
        for i in range(1, 7):
            im = cv2.cvtColor(cv2.imread(str(root / seq / f"{i}.ppm")), cv2.COLOR_BGR2RGB)
            h, w = im.shape[:2]
            if mode == "480":
                f = 480 / min(h, w)
                im = cv2.resize(im, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
            sx, sy = im.shape[1] / w, im.shape[0] / h  # pixel-centre convention
            scale.append(np.array([[sx, 0, sx / 2 - .5], [0, sy, sy / 2 - .5], [0, 0, 1]]))
            ims.append(im)
        if mode == "480" and n % 10 == 0:  # is my read-out the released extract()?
            k, d, _ = ca2.ex.extract(ims[1])
            mine = ca2(ims[1])["ca2"]
            same = np.array_equal(k.cpu().numpy(), mine[0]) and torch.allclose(d, mine[1], atol=1e-5)
            checked += same
            if not same:
                print("DIFFERENT from extract():", seq, len(k), len(mine[0]))
            del k, d
        feats = [{} for _ in ims]
        for m in methods:
            for i, im in enumerate(ims):
                feats[i].update(m(im))
        shapes = np.array([im.shape[:2] for im in ims])
        names = [n for n in feats[0] if all(n in f for f in feats)]
        if "ca2" not in names:
            print("no ca2 result (GPU memory):", seq, flush=True)
        for name in names:
            for budget in (0, 2048):
                fs = []
                for f in feats:
                    k, d, s = f[name]
                    if budget and len(k) > budget:
                        top = np.argsort(-s, kind="stable")[:budget]
                        k, d = k[top], d[torch.from_numpy(top.copy()).to(d.device)]
                    fs.append((k, d))
                save = {"shapes": shapes}
                for i, (k, _) in enumerate(fs):
                    save[f"k{i + 1}"] = k.astype(np.float32)
                for i in range(2, 7):
                    H = scale[i - 1] @ np.loadtxt(str(root / seq / f"H_1_{i}")) @ np.linalg.inv(scale[0])
                    (ka, da), (kb, db) = fs[0], fs[i - 1]
                    m = mnn(da, db)
                    va = inside(warp(ka, H), shapes[i - 1])
                    vb = inside(warp(kb, np.linalg.inv(H)), shapes[0])
                    ia, ib = np.where(va)[0], np.where(vb)[0]
                    mc = mnn(da[torch.from_numpy(ia).to(DEV)], db[torch.from_numpy(ib).to(DEV)])
                    mc = np.c_[ia[mc[:, 0]], ib[mc[:, 1]]]
                    c = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * (shapes[0][::-1] - 1.0)
                    for tag, mm in (("", m), ("c", mc)):  # all keypoints; co-visible keypoints only
                        cv2.setRNGSeed(0)
                        he = None
                        if len(mm) >= 4:
                            he, _ = cv2.findHomography(ka[mm[:, 0]], kb[mm[:, 1]], cv2.RANSAC, 3.0, maxIters=10000, confidence=0.9999)
                        err = np.inf if he is None else np.linalg.norm(warp(c, he) - warp(c, H), axis=1).mean()
                        save.update({f"m{tag}{i}": mm.astype(np.int32), f"Hest{tag}{i}": np.full((3, 3), np.nan) if he is None else he,
                                     f"corner{tag}{i}": err})
                    save[f"H{i}"] = H
                np.savez_compressed(out / f"{seq}__{name}__{budget}.npz", **save)
        if n % 10 == 0:
            print(f"{n + 1}/{len(seqs)} {seq} {time.time() - t0:.0f} s", flush=True)
    print(f"done {len(seqs)} sequences in {time.time() - t0:.0f} s; equal to extract(): {checked}; half-precision images: {len(ca2.fallback)}",
          sorted(set(ca2.fallback)))


if __name__ == "__main__":
    main()
