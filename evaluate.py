"""
evaluate.py
===========
정량적 성능 평가: 하나의 고정된 파라미터(Params 기본값)로 20장 전체를 처리하고,
정답 꼭짓점과 비교해 성공 / 부분 성공 / 실패를 판정합니다.

판정 기준 (scanner/evaluation.py):
    최대 꼭짓점 오차 ≤ 이미지 대각선의 3%  → 성공
    3% 초과 ~ 6% 이하                     → 부분 성공 (성공률에는 포함하지 않음)
    그 외 또는 검출 실패                    → 실패

출력:
    output/detect_XX.jpg, output/scanned_XX.png, output/warped_XX.png   이미지별 결과
    reports/evaluation_results.csv          이미지별 판정, 오차, 검출 좌표
    reports/evaluation_log.txt              조건별 성공률 표
    figures/evaluation_overview.png         20장 검출 결과 한눈에 보기
    figures/scan_examples.png               성공 사례의 원본 → 스캔 결과

사용법:
    python evaluate.py
    python evaluate.py --blur 5 --low 30 --high 100   # 다른 고정 파라미터로 평가
"""

import argparse
import csv
import os
from collections import OrderedDict

import cv2
import matplotlib.pyplot as plt

from app import save_result
from plot_style import use_korean_font
from scanner import Params, draw_detection, imread, scan
from scanner.evaluation import judge, load_conditions, load_ground_truth, verdict

ROOT = os.path.dirname(os.path.abspath(__file__))
COLORS = {"성공": "#2e7d32", "부분 성공": "#ef6c00", "실패": "#c62828"}


def evaluate(params, save_images=True, verbose=True):
    """20장을 평가해 이미지별 결과 dict 목록을 반환합니다."""
    gt = load_ground_truth()
    records = []
    for row in load_conditions():
        image = imread(os.path.join(ROOT, "data", "images", f"{row['id']}.png"))
        result = scan(image, params)
        _, err, rel = judge(result["quad"], gt[row["id"]]["quads"], image.shape)
        v = verdict(rel)
        if save_images:
            save_result(image, result, row["id"])
        rec = {
            "id": row["id"], "condition": row["condition"], "verdict": v,
            "detected": result["quad"] is not None,
            "max_corner_error_px": "" if err == float("inf") else round(err, 1),
            "error_ratio": "" if err == float("inf") else round(rel, 4),
            "quad": "" if result["quad"] is None else result["quad"].round().astype(int).tolist(),
            "gt_note": gt[row["id"]]["note"],
            "image": image, "result": result,
        }
        records.append(rec)
        if verbose:
            e = "검출 없음" if err == float("inf") else f"오차 {err:6.1f}px ({rel * 100:4.1f}%)"
            print(f"{row['id']} {row['condition']:<12} {v:<6} {e}")
    return records


def summary_table(records):
    """조건별 (테스트 수, 성공, 부분 성공, 실패, 성공률) 표를 만듭니다."""
    groups = OrderedDict()
    for r in records:
        groups.setdefault(r["condition"], []).append(r["verdict"])
    groups["전체"] = [r["verdict"] for r in records]
    rows = []
    for cond, vs in groups.items():
        n, s, p = len(vs), vs.count("성공"), vs.count("부분 성공")
        rows.append((cond, n, s, p, n - s - p, 100.0 * s / n))
    return rows


def plot_overview(records, path):
    fig, axes = plt.subplots(4, 5, figsize=(15, 13))
    for ax, r in zip(axes.flat, records):
        vis = draw_detection(r["image"], r["result"], thickness=8)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ratio = f" ({float(r['error_ratio']) * 100:.1f}%)" if r["error_ratio"] != "" else ""
        ax.set_title(f"{r['id']} {r['condition']}\n{r['verdict']}{ratio}",
                     color=COLORS[r["verdict"]], fontsize=10)
        ax.axis("off")
    fig.suptitle("고정 파라미터 평가 결과 (빨강 = 검출된 문서, 초록 = 후보 윤곽선)", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_examples(records, path, ids=("03", "14", "19", "20")):
    picked = [r for r in records if r["id"] in ids and r["result"]["scanned"] is not None]
    if not picked:
        return
    fig, axes = plt.subplots(2, len(picked), figsize=(4 * len(picked), 9))
    axes = axes.reshape(2, -1)
    for k, r in enumerate(picked):
        vis = draw_detection(r["image"], r["result"], thickness=8)
        axes[0, k].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        axes[0, k].set_title(f"{r['id']} 원본 + 검출 ({r['condition']})", fontsize=10)
        axes[1, k].imshow(r["result"]["scanned"], cmap="gray")
        h, w = r["result"]["scanned"].shape[:2]
        axes[1, k].set_title(f"투시 변환 + 적응형 이진화 ({w}x{h})", fontsize=10)
        for ax in axes[:, k]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    d = Params()
    parser = argparse.ArgumentParser(description="20장 정량 평가")
    parser.add_argument("--blur", type=int, default=d.blur)
    parser.add_argument("--low", type=int, default=d.canny_low)
    parser.add_argument("--high", type=int, default=d.canny_high)
    parser.add_argument("--close", type=int, default=d.close)
    parser.add_argument("--no-images", action="store_true", help="output/ 이미지 저장 생략")
    args = parser.parse_args()
    params = Params(blur=args.blur, canny_low=args.low, canny_high=args.high, close=args.close)
    use_korean_font()

    print("파라미터:", params.as_dict())
    records = evaluate(params, save_images=not args.no_images)

    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    keys = ["id", "condition", "verdict", "detected", "max_corner_error_px", "error_ratio",
            "quad", "gt_note"]
    with open(os.path.join(ROOT, "reports", "evaluation_results.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in keys})

    lines = [f"파라미터: {params.as_dict()}", "",
             "| 조건 | 테스트 수 | 성공 | 부분 성공 | 실패 | 성공률 |", "|---|---|---|---|---|---|"]
    for cond, n, s, p, fail, rate in summary_table(records):
        lines.append(f"| {cond} | {n} | {s} | {p} | {fail} | {rate:.0f}% |")
    text = "\n".join(lines)
    print()
    print(text)
    with open(os.path.join(ROOT, "reports", "evaluation_log.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    plot_overview(records, os.path.join(ROOT, "figures", "evaluation_overview.png"))
    plot_examples(records, os.path.join(ROOT, "figures", "scan_examples.png"))
    print("\n저장: reports/evaluation_results.csv, reports/evaluation_log.txt, "
          "figures/evaluation_overview.png, figures/scan_examples.png, output/")


if __name__ == "__main__":
    main()
