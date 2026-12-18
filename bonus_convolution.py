"""
bonus_convolution.py
====================
(보너스 1) NumPy로 직접 구현한 가우시안 블러를 OpenCV와 비교합니다.

    1. 정확도: cv2.GaussianBlur 결과와의 픽셀 차이 (최대 / 평균)
    2. 속도: 이중 for문 vs 벡터화(시프트 누적) vs 완전 벡터화(stride + einsum)
             vs 분리 가능 필터 vs OpenCV

이중 for문 버전은 매우 느리므로 작은 크롭(기본 120x120)에서만 측정하고,
나머지는 검출에 쓰는 크기(500px 높이) 이미지 전체에서 측정합니다.

출력:
    reports/bonus_convolution_log.txt
    figures/bonus_convolution.png

사용법:
    python bonus_convolution.py
    python bonus_convolution.py --ksize 7 --crop 200
"""

import argparse
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

from plot_style import use_korean_font
from scanner import imread, resize_for_detection
from scanner.convolution import gaussian_blur

ROOT = os.path.dirname(os.path.abspath(__file__))


def timeit(fn, repeat=3):
    best = float("inf")
    out = None
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


def main():
    parser = argparse.ArgumentParser(description="NumPy 가우시안 블러 vs OpenCV")
    parser.add_argument("--image", default=os.path.join(ROOT, "data", "images", "05.png"))
    parser.add_argument("--ksize", type=int, default=5)
    parser.add_argument("--crop", type=int, default=120, help="이중 for문 비교용 크롭 크기")
    args = parser.parse_args()
    use_korean_font()

    small, _ = resize_for_detection(imread(args.image))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    c = args.crop
    y0, x0 = gray.shape[0] // 3, gray.shape[1] // 3
    crop = gray[y0:y0 + c, x0:x0 + c]
    k = args.ksize
    lines = [f"이미지: {os.path.relpath(args.image, ROOT)}, 커널 {k}x{k}", ""]

    # 1) 이중 for문 vs 벡터화 (작은 크롭)
    lines.append(f"[크롭 {c}x{c}] 이중 for문 vs 벡터화")
    t_cv, ref_c = timeit(lambda: cv2.GaussianBlur(crop, (k, k), 0))
    crop_times = {}
    for m in ["loop", "vectorized", "strided", "separable"]:
        t, out = timeit(lambda m=m: gaussian_blur(crop, k, method=m), repeat=1 if m == "loop" else 5)
        diff = np.abs(out.astype(int) - ref_c.astype(int))
        crop_times[m] = t
        lines.append(f"  {m:<11} {t * 1000:9.2f} ms   OpenCV와 차이 최대 {diff.max()}, 평균 {diff.mean():.3f}")
    lines.append(f"  {'opencv':<11} {t_cv * 1000:9.2f} ms")
    lines.append(f"  -> 벡터화가 이중 for문보다 {crop_times['loop'] / crop_times['vectorized']:.0f}배 빠름")
    lines.append("")

    # 2) 전체 이미지 (for문 제외)
    h, w = gray.shape
    lines.append(f"[전체 {w}x{h}] 벡터화 버전 vs OpenCV")
    t_cv_full, ref = timeit(lambda: cv2.GaussianBlur(gray, (k, k), 0), repeat=10)
    full_times = {}
    for m in ["vectorized", "strided", "separable"]:
        t, out = timeit(lambda m=m: gaussian_blur(gray, k, method=m), repeat=5)
        diff = np.abs(out.astype(int) - ref.astype(int))
        full_times[m] = t
        lines.append(f"  {m:<11} {t * 1000:9.2f} ms   OpenCV와 차이 최대 {diff.max()}, 평균 {diff.mean():.3f}")
    lines.append(f"  {'opencv':<11} {t_cv_full * 1000:9.2f} ms")
    est_loop = crop_times["loop"] * (h * w) / (c * c)
    lines.append(f"  (이중 for문으로 전체를 처리하면 약 {est_loop:.1f} s 예상: 크롭 시간 x 픽셀 수 비율)")
    lines.append("")
    # uint8 입력에서 OpenCV는 고정소수점 근사를 쓰기 때문에 1~4 정도 차이가 납니다.
    # 실수(float64) 입력끼리 비교하면 수식이 완전히 같다는 것을 확인할 수 있습니다.
    from scanner.convolution import convolve_vectorized, gaussian_kernel
    ref64 = cv2.GaussianBlur(gray.astype(np.float64), (k, k), 0)
    mine64 = convolve_vectorized(gray, gaussian_kernel(k))
    lines.append("[float64 입력 비교] OpenCV의 uint8 고정소수점 근사를 제외한 순수 수식 비교")
    lines.append(f"  최대 차이 {np.abs(mine64 - ref64).max():.2e}  (0이면 OpenCV와 같은 연산)")
    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", "bonus_convolution_log.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    mine = gaussian_blur(gray, k, method="vectorized")
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.5))
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("원본 Grayscale")
    axes[1].imshow(mine, cmap="gray")
    axes[1].set_title(f"NumPy 가우시안 블러 {k}x{k}")
    axes[2].imshow(np.abs(mine.astype(int) - ref.astype(int)), cmap="magma", vmin=0, vmax=2)
    axes[2].set_title("OpenCV와의 차이 (0~2)")
    for ax in axes[:3]:
        ax.axis("off")
    names = ["loop\n(크롭)", "vectorized\n(크롭)", "strided\n(크롭)", "separable\n(크롭)", "opencv\n(크롭)"]
    vals = [crop_times["loop"], crop_times["vectorized"], crop_times["strided"], crop_times["separable"], t_cv]
    axes[3].bar(names, np.array(vals) * 1000, color=["#c62828", "#1565c0", "#1565c0", "#1565c0", "#555"])
    axes[3].set_yscale("log")
    axes[3].yaxis.set_major_formatter(plt.FormatStrFormatter("%g"))
    axes[3].set_ylabel("실행 시간 (ms, 로그 축)")
    axes[3].set_title(f"{c}x{c} 크롭 처리 시간")
    axes[3].tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "bonus_convolution.png"), dpi=100)
    print("저장: reports/bonus_convolution_log.txt, figures/bonus_convolution.png")


if __name__ == "__main__":
    main()
