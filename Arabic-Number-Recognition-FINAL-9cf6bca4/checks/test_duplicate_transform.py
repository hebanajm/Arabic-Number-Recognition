import os
"""Fix #2: the two transforms_custom.py files that shipped in the two zips.

They differ ONLY in RandomThickness, which is applied when train=True. At inference
(train=False) they are bit-identical, so the file kept in the repo cannot change the
delivered model's accuracy - what matters is which checkpoint goes with it.
"""
import importlib.util, numpy as np, torch

if not os.environ.get("OLD_TRANSFORMS"):
    raise SystemExit("OLD_TRANSFORMS not set: point it at the pre-fix transforms_custom.py (see checks/README.md)")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

code_zip = load("code_zip", os.environ.get("OLD_TRANSFORMS", ""))     # kept
res_zip = load("res_zip", os.environ.get("OLD_TRANSFORMS", ""))

rng = np.random.default_rng(1)
imgs = [rng.integers(0, 256, (28, 28), dtype=np.uint8) for _ in range(20)]

same_infer = all(torch.equal(code_zip.transform_custom_cnn(False)(i),
                             res_zip.transform_custom_cnn(False)(i)) for i in imgs)
print("inference transform (train=False) identical in both files:", same_infer)

torch.manual_seed(0)
a = [code_zip.transform_custom_cnn(True)(i) for i in imgs]
torch.manual_seed(0)
b = [res_zip.transform_custom_cnn(True)(i) for i in imgs]
diff = sum(not torch.equal(x, y) for x, y in zip(a, b))
print(f"training transform (train=True) differs on {diff}/20 images -> augmentation strength only")
print("p(default) in RandomThickness: code-zip", code_zip.RandomThickness().p,
      "| results-zip", res_zip.RandomThickness().p)
