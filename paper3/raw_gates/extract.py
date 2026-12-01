"""Read the raw 4 x 64 signal of every WSN-FaultBench window back from its 256 x 256 benchmark image
(one row per 64-row band, every fourth column) into <out>.part.npz. Resumable: rerun until it reports all windows.
Usage: python extract.py <benchmark_dir_with_images/> raw_data/raw"""
import numpy as np, os, sys, time
from PIL import Image
root = sys.argv[1]; out = sys.argv[2]
ids = sorted(f[:-4] for f in os.listdir(os.path.join(root, 'images')) if f.endswith('.png'))
done = {}
if os.path.exists(out + '.part.npz'):
    z = np.load(out + '.part.npz'); done = dict(zip(z['ids'].tolist(), z['x']))
t0 = time.time()
for i in ids:
    if i in done: continue
    a = np.array(Image.open(os.path.join(root, 'images', i + '.png')).convert('L'))
    done[i] = a[0:256:64][:, 0:256:4].copy()
    if time.time() - t0 > 150: break
k = sorted(done); np.savez(out + '.part.npz', ids=np.array(k), x=np.stack([done[j] for j in k]))
print(len(k), 'of', len(ids))
