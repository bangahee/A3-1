"""
eda.py
======
이미지 탐색적 분석 (EDA): 픽셀 밝기 분포로 "쉬운 이미지"와 "어려운 이미지"의 차이를 봅니다.

이미지는 (Height, Width, Channel) 모양의 3차원 NumPy 배열입니다. Grayscale로 바꾸면
(H, W) 2차원 배열이 되고, np.bincount 로 0~255 각 밝기 값의 개수(히스토그램)를 셉니다.

분석 내용:
    1. 20장 각각의 Grayscale 히스토그램 + 통계(평균, 표준편차, 5/95 백분위, 동적 범위)
    2. 조건별 평균 히스토그램 비교 (쉬운 케이스 vs 어려운 케이스)
    3. "왜 어두운 이미지에서 엣지 검출이 어려운가": 같은 이미지를 어둡게 만들면
       히스토그램이 좁아지고, 픽셀 간 차이(기울기)가 같은 비율로 줄어
       고정된 Canny 임계값을 넘는 엣지가 사라지는 것을 보여줌

출력:
    reports/eda_stats.csv
    figures/eda_histograms.png       20장 히스토그램
    figures/eda_condition_compare.png 조건별 평균 히스토그램 + 통계 상자 그림
    figures/eda_dark_edges.png        밝기 배율에 따른 히스토그램과 Canny 엣지 변화

사용법:
    python eda.py
"""

import csv
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

from plot_style import use_korean_font
from scanner import Params, imread, preprocess, resize_for_detection
from scanner.evaluation import load_conditions

ROOT = os.path.dirname(os.path.abspath(__file__))
COND_COLORS = {"단순 배경 + 정면": "#1f77b4", "그림자 있음": "#7f7f7f",
               "45도 이상 기울어짐": "#2ca02c", "복잡한 배경": "#d62728"}


def gray_histogram(gray):
    """0~255 밝기별 픽셀 수를 NumPy만으로 셉니다 (cv2.calcHist 와 같은 결과)."""
    return np.bincount(gray.ravel(), minlength=256)


def stats(gray):
    p5, p50, p95 = np.percentile(gray, [5, 50, 95])
    # 인접 픽셀 차이의 절댓값 평균: 밝기 변화(기울기)가 얼마나 큰지 나타내는 간단한 지표
    grad = np.abs(np.diff(gray.astype(np.int16), axis=1)).mean()
    return {"mean": gray.mean(), "std": gray.std(), "p5": p5, "median": p50, "p95": p95,
            "dynamic_range": p95 - p5, "dark_ratio": (gray < 80).mean(), "mean_abs_grad": grad}


def main():
    use_korean_font()
    rows = load_conditions()
    grays, hists, recs = {}, {}, []
    for r in rows:
        image = imread(os.path.join(ROOT, "data", "images", f"{r['id']}.png"))
        small, _ = resize_for_detection(image)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        grays[r["id"]] = gray
        hists[r["id"]] = gray_histogram(gray) / gray.size
        s = stats(gray)
        edges = cv2.Canny(preprocess(small, Params().blur), Params().canny_low, Params().canny_high)
        s["edge_density"] = (edges > 0).mean()
        recs.append({"id": r["id"], "condition": r["condition"], **s})

    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    keys = ["id", "condition", "mean", "std", "p5", "median", "p95", "dynamic_range",
            "dark_ratio", "mean_abs_grad", "edge_density"]
    with open(os.path.join(ROOT, "reports", "eda_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for rec in recs:
            w.writerow([rec[k] if isinstance(rec[k], str) else round(float(rec[k]), 4) for k in keys])

    # 1. 20장 히스토그램
    fig, axes = plt.subplots(4, 5, figsize=(16, 10), sharex=True)
    for ax, rec in zip(axes.flat, recs):
        ax.fill_between(range(256), hists[rec["id"]], color=COND_COLORS[rec["condition"]], alpha=0.8)
        ax.set_title(f"{rec['id']} {rec['condition']}\n평균 {rec['mean']:.0f} · 표준편차 {rec['std']:.0f}",
                     fontsize=9)
        ax.set_xlim(0, 255)
        ax.tick_params(labelsize=7)
    fig.suptitle("20장 Grayscale 히스토그램 (x: 밝기 0~255, y: 픽셀 비율)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "eda_histograms.png"), dpi=110)
    plt.close(fig)

    # 2. 조건별 평균 히스토그램 + 통계 상자 그림
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for cond, color in COND_COLORS.items():
        ids = [rec["id"] for rec in recs if rec["condition"] == cond]
        axes[0].plot(np.mean([hists[i] for i in ids], axis=0), color=color, lw=2, label=cond)
    axes[0].set_title("조건별 평균 히스토그램")
    axes[0].set_xlabel("밝기")
    axes[0].set_ylabel("픽셀 비율")
    axes[0].legend(fontsize=8)
    for ax, key, title in [(axes[1], "dynamic_range", "동적 범위 (95 - 5 백분위)"),
                           (axes[2], "dark_ratio", "어두운 픽셀(< 80) 비율")]:
        data = [[rec[key] for rec in recs if rec["condition"] == c] for c in COND_COLORS]
        ax.boxplot(data, tick_labels=[c.replace(" ", "\n") for c in COND_COLORS])
        for k, vals in enumerate(data):
            ax.scatter(np.full(len(vals), k + 1), vals, color=list(COND_COLORS.values())[k], zorder=3)
        ax.set_title(title)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "eda_condition_compare.png"), dpi=110)
    plt.close(fig)

    # 3. 밝기를 낮추면 엣지가 사라지는 이유 (쉬운 이미지 05 사용)
    base = grays["05"].astype(np.float32)
    factors = [1.0, 0.5, 0.25, 0.12]
    p = Params()
    fig, axes = plt.subplots(3, len(factors), figsize=(16, 11))
    lines = []
    for k, a in enumerate(factors):
        dark = np.clip(base * a, 0, 255).astype(np.uint8)       # 모든 픽셀에 같은 배율을 곱함
        blurred = cv2.GaussianBlur(dark, (p.blur, p.blur), 0)
        edges = cv2.Canny(blurred, p.canny_low, p.canny_high)
        gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
        mag = np.hypot(gx, gy)
        axes[0, k].imshow(dark, cmap="gray", vmin=0, vmax=255)
        axes[0, k].set_title(f"밝기 x{a}  (평균 {dark.mean():.0f})")
        axes[1, k].fill_between(range(256), gray_histogram(dark) / dark.size, color="#555")
        axes[1, k].set_xlim(0, 255)
        axes[1, k].set_title(f"히스토그램 (동적 범위 {np.ptp(np.percentile(dark, [5, 95])):.0f})")
        axes[2, k].imshow(edges, cmap="gray")
        axes[2, k].set_title(f"Canny {p.canny_low}/{p.canny_high}: 엣지 픽셀 {int((edges > 0).sum())}개\n"
                             f"기울기 99백분위 {np.percentile(mag, 99):.0f}")
        for ax in (axes[0, k], axes[2, k]):
            ax.axis("off")
        lines.append(f"밝기 x{a}: 평균 {dark.mean():6.1f}, 기울기 99백분위 {np.percentile(mag, 99):7.1f}, "
                     f"엣지 픽셀 {int((edges > 0).sum())}")
    fig.suptitle("같은 문서를 어둡게 하면: 분포가 좁아지고 → 기울기가 같은 비율로 줄고 → 고정 임계값 아래로 엣지가 사라짐",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "eda_dark_edges.png"), dpi=100)
    plt.close(fig)

    print(f"{'id':>3} {'조건':<12} {'평균':>6} {'표준편차':>6} {'동적범위':>6} {'어두운비율':>6} {'엣지밀도':>6}")
    for rec in recs:
        print(f"{rec['id']:>3} {rec['condition']:<12} {rec['mean']:6.1f} {rec['std']:6.1f} "
              f"{rec['dynamic_range']:6.0f} {rec['dark_ratio']:6.2f} {rec['edge_density']:6.3f}")
    print()
    for cond in COND_COLORS:
        sel = [rec for rec in recs if rec["condition"] == cond]
        print(f"{cond:<12} 평균 밝기 {np.mean([r['mean'] for r in sel]):6.1f}  "
              f"동적 범위 {np.mean([r['dynamic_range'] for r in sel]):6.1f}  "
              f"어두운 비율 {np.mean([r['dark_ratio'] for r in sel]):.2f}  "
              f"엣지 밀도 {np.mean([r['edge_density'] for r in sel]):.3f}")
    print()
    print("\n".join(lines))
    print("\n저장: reports/eda_stats.csv, figures/eda_histograms.png, "
          "figures/eda_condition_compare.png, figures/eda_dark_edges.png")


if __name__ == "__main__":
    main()
