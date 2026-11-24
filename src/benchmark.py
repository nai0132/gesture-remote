"""
TFLite 모델 크기/추론 속도 측정 (경량화 비교표용). 라즈베리파이에서 실행.

    python benchmark.py ../models/*.tflite
"""
import os
import sys
import time

import numpy as np

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    import tensorflow.lite as tflite


def bench(path, warmup=10, runs=100):
    it = tflite.Interpreter(model_path=path, num_threads=4)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    x = np.random.randint(0, 256, inp["shape"]).astype(inp["dtype"])
    for _ in range(warmup):
        it.set_tensor(inp["index"], x)
        it.invoke()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        it.set_tensor(inp["index"], x)
        it.invoke()
        t.append((time.perf_counter() - t0) * 1000)
    return os.path.getsize(path) / 1e6, np.mean(t), np.std(t)


if __name__ == "__main__":
    print(f"{'model':40s} {'size(MB)':>9s} {'mean(ms)':>9s} {'std':>6s} {'FPS':>6s}")
    for p in sys.argv[1:]:
        size, mean, std = bench(p)
        print(f"{os.path.basename(p):40s} {size:9.2f} {mean:9.1f} {std:6.1f} {1000 / mean:6.1f}")
