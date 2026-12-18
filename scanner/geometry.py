"""
geometry.py
===========
문서의 네 꼭짓점을 정렬하고, 투시 변환(Perspective Transform)으로 반듯하게 펴는 함수들.

좌표 정렬은 미션 제약에 따라 외부 기하 라이브러리 없이 NumPy 연산만으로 직접 구현합니다.
"""

import cv2
import numpy as np


def order_points(pts):
    """임의 순서의 꼭짓점 4개를 [좌상, 우상, 우하, 좌하] 순서로 정렬합니다.

    원리 (무게중심 기준 각도 정렬):
      1. 네 점의 무게중심 c 를 구합니다. 볼록 사각형이면 c 는 항상 사각형 내부에 있습니다.
      2. 각 점에 대해 c 에서 바라본 각도 atan2(y - cy, x - cx) 를 계산합니다.
         이미지 좌표계는 y축이 아래를 향하므로, 각도가 커지는 방향이 화면에서 "시계 방향"입니다.
      3. 각도 오름차순으로 정렬하면 시계 방향으로 한 바퀴 도는 순서가 됩니다.
      4. 그중 x + y 가 가장 작은 점(원점에 가장 가까운 점)을 좌상으로 보고, 그 점이
         맨 앞에 오도록 순서를 회전시키면 [좌상, 우상, 우하, 좌하] 가 됩니다.

    흔히 쓰는 "x+y 최소 = 좌상, y-x 최소 = 우상" 방식은 문서가 45도 돌아가 있으면
    두 점의 값이 같아져 같은 점이 두 번 뽑힐 수 있습니다. 각도 정렬은 항상 서로 다른
    네 점을 시계 방향으로 돌려주므로 이런 중복이 생기지 않습니다.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    clockwise = pts[np.argsort(angles)]
    start = int(np.argmin(clockwise.sum(axis=1)))
    return np.roll(clockwise, -start, axis=0)


def order_points_sum_diff(pts):
    """비교용: x+y, y-x 의 최솟값/최댓값으로 정렬하는 단순한 방식.

    문서가 정확히 45도 회전하면 실패할 수 있음을 테스트에서 보여주기 위해 남겨 둡니다.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _dist(a, b):
    return float(np.sqrt(((a - b) ** 2).sum()))


def target_size(ordered):
    """(보너스 2) 원본 좌표 사이의 거리로 결과 이미지의 가로·세로 크기를 정합니다.

    위·아래 변 중 긴 쪽을 가로, 왼쪽·오른쪽 변 중 긴 쪽을 세로로 씁니다.
    원근 때문에 먼 쪽 변이 짧게 찍히므로 긴 변을 택해야 해상도 손실이 적습니다.
    """
    tl, tr, br, bl = ordered
    width = max(_dist(tl, tr), _dist(bl, br))
    height = max(_dist(tl, bl), _dist(tr, br))
    return max(int(round(width)), 1), max(int(round(height)), 1)


def four_point_transform(image, pts, size=None):
    """네 꼭짓점으로 둘러싸인 영역을 정면에서 본 직사각형으로 펴서 반환합니다.

    size 를 주지 않으면 target_size 로 종횡비를 자동 결정합니다.
    반환값: (펴진 이미지, 정렬된 꼭짓점, 3x3 투시 변환 행렬)
    """
    ordered = order_points(pts)
    w, h = size if size is not None else target_size(ordered)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    # 3x3 행렬 M 은 [x', y', w']ᵀ = M · [x, y, 1]ᵀ 로 점을 옮기고, (x'/w', y'/w') 가 결과 좌표가 됩니다.
    M = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(image, M, (w, h))
    return warped, ordered, M
