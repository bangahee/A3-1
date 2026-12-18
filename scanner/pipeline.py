"""
pipeline.py
===========
문서 스캐너의 이미지 처리 파이프라인.

    원본 → (축소) → Grayscale → 가우시안 블러 → Canny 엣지
         → 모폴로지 닫힘 → 윤곽선 추출 → 면적 필터링 → 볼록 껍질 → approxPolyDP(꼭짓점 4개)
         → 좌표 정렬 → 투시 변환(원본 해상도) → 적응형 이진화

검출은 높이 DETECT_HEIGHT 픽셀로 줄인 이미지에서 하고, 찾은 꼭짓점을 원래 크기로
되돌린 뒤 원본 해상도 이미지를 펴서 글씨가 뭉개지지 않게 합니다.
GUI 코드와 분리되어 있어 app.py, webcam.py, evaluate.py 가 모두 이 모듈을 재사용합니다.
"""

from dataclasses import asdict, dataclass

import os

import cv2
import numpy as np

from .geometry import four_point_transform

DETECT_HEIGHT = 500


@dataclass
class Params:
    """파이프라인의 모든 "사람이 정한 규칙" 값을 한곳에 모읍니다.

    기본값은 param_sweep.py 의 5,760개 조합 중 20장 전체에서 가장 많이 성공한 조합입니다.
    """
    blur: int = 7               # 가우시안 블러 커널 크기 (홀수)
    canny_low: int = 50         # Canny 하한 임계값
    canny_high: int = 150       # Canny 상한 임계값
    close: int = 7              # 끊어진 엣지를 잇는 모폴로지 닫힘 커널 크기 (0이면 사용 안 함)
    use_hull: bool = True       # 윤곽선의 볼록 껍질(convex hull)로 사각형 근사
    retr_list: bool = True      # True면 바깥 윤곽선뿐 아니라 안쪽 윤곽선도 후보로 사용 (RETR_LIST)
    min_area_ratio: float = 0.03  # 이미지 면적 대비 최소 문서 면적
    epsilon: float = 0.02       # approxPolyDP 허용 오차 (둘레 대비 비율)
    block_size: int = 21        # 적응형 이진화 이웃 크기 (홀수)
    C: int = 10                 # 적응형 이진화에서 평균에서 빼는 상수

    def as_dict(self):
        return asdict(self)


def odd(k):
    """커널 크기는 홀수여야 하므로 짝수면 1을 더합니다 (최소 1)."""
    k = max(int(k), 1)
    return k if k % 2 == 1 else k + 1


def resize_for_detection(image, height=DETECT_HEIGHT):
    """높이를 height 로 맞춰 축소하고, (축소 이미지, 원본/축소 배율)을 반환합니다."""
    ratio = image.shape[0] / float(height)
    width = int(round(image.shape[1] / ratio))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), ratio


def preprocess(image, blur):
    """컬러 → Grayscale → 가우시안 블러.

    image 는 (H, W, 3) uint8 배열이고 채널 순서는 B, G, R 입니다 (image[:, :, 0] 이 파랑).
    Grayscale 은 채널 축을 가중합으로 없애 (H, W) 2차원 배열을 만듭니다:
        gray = 0.114 * B + 0.587 * G + 0.299 * R
    이미 (H, W) 인 흑백 이미지(image.ndim == 2)는 그대로 씁니다.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    k = odd(blur)
    return cv2.GaussianBlur(gray, (k, k), 0) if k > 1 else gray


def detect_edges(blurred, low, high, close=7):
    """Canny 엣지 검출 후, 모폴로지 닫힘(팽창 → 침식)으로 끊어진 외곽선을 잇습니다.

    그림자·낮은 대비 때문에 문서 외곽선이 군데군데 끊기면 닫힌 윤곽선이 만들어지지 않아
    면적 필터에서 모두 탈락합니다. close x close 커널로 닫힘 연산을 하면 그 크기보다
    작은 틈이 메워집니다.
    """
    edges = cv2.Canny(blurred, low, high)
    if close > 1:
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    return edges


def find_document(edges, min_area_ratio=0.03, epsilon=0.02, use_hull=True, retr_list=True):
    """엣지 이미지에서 문서로 보이는 사각형을 찾습니다.

    규칙:
      1. 바깥쪽 닫힌 윤곽선만 사용한다 (RETR_EXTERNAL).
         retr_list=True 이면 안쪽 윤곽선까지 모두 후보로 쓴다 (RETR_LIST). 배경 무늬가
         문서 외곽선과 이어져 바깥 윤곽선이 배경 전체가 되어 버릴 때 문서를 되찾을 수 있다.
      2. 면적이 이미지의 min_area_ratio 미만이면 노이즈로 보고 버린다.
      3. (use_hull) 윤곽선을 볼록 껍질로 바꾼다. 펜·손가락·구겨짐 때문에 안쪽으로
         파인 부분이 사라져 사각형 근사가 쉬워진다.
      4. 면적이 큰 순서로 approxPolyDP 를 적용해, 꼭짓점이 정확히 4개이고
         볼록한 첫 번째 도형을 문서로 본다.

    반환값: (꼭짓점 4개 (4,2) 또는 None, 면적 필터를 통과한 윤곽선 목록)
    """
    mode = cv2.RETR_LIST if retr_list else cv2.RETR_EXTERNAL
    contours, _ = cv2.findContours(edges, mode, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_ratio * edges.shape[0] * edges.shape[1]
    candidates = sorted((c for c in contours if cv2.contourArea(c) >= min_area),
                        key=cv2.contourArea, reverse=True)
    for c in candidates:
        if use_hull:
            c = cv2.convexHull(c)
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, epsilon * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32), candidates
    return None, candidates


def binarize(warped, block_size=21, C=10):
    """적응형 이진화: 픽셀마다 주변 block_size 영역의 가우시안 가중 평균 - C 를 임계값으로 씁니다.

    하나의 전역 임계값과 달리 조명이 어두운 영역에서는 임계값도 함께 낮아지므로
    완만한 그림자나 조명 얼룩이 있어도 글씨를 살릴 수 있습니다.
    """
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, odd(max(block_size, 3)), C)


def scan(image, params=None):
    """파이프라인 전체를 실행하고 단계별 결과를 dict 로 반환합니다.

    반환 dict 키:
      small, ratio      : 검출용 축소 이미지와 배율
      blurred, edges    : 전처리·엣지 결과 (축소 크기)
      contours          : 면적 필터를 통과한 윤곽선 (축소 좌표)
      quad              : 원본 좌표계의 꼭짓점 4개 또는 None
      warped, scanned   : 투시 변환 결과(컬러)와 이진화 결과 (검출 실패 시 None)
    """
    p = params or Params()
    small, ratio = resize_for_detection(image)
    blurred = preprocess(small, p.blur)
    edges = detect_edges(blurred, p.canny_low, p.canny_high, p.close)
    quad_small, contours = find_document(edges, p.min_area_ratio, p.epsilon, p.use_hull,
                                        p.retr_list)

    result = {"small": small, "ratio": ratio, "blurred": blurred, "edges": edges,
              "contours": contours, "quad": None, "warped": None, "scanned": None}
    if quad_small is not None:
        quad = quad_small * ratio
        warped, ordered, _ = four_point_transform(image, quad)
        result.update(quad=ordered, warped=warped,
                      scanned=binarize(warped, p.block_size, p.C))
    return result


def draw_detection(image, result, color=(0, 0, 255), thickness=None):
    """원본 위에 후보 윤곽선(초록)과 검출된 사각형(빨강)을 그려서 반환합니다."""
    vis = image.copy()
    t = thickness or max(2, image.shape[0] // 250)
    scaled = [(c * result["ratio"]).astype(np.int32) for c in result["contours"]]
    cv2.drawContours(vis, scaled, -1, (0, 200, 0), max(1, t // 2))
    if result["quad"] is not None:
        q = result["quad"].astype(np.int32)
        cv2.polylines(vis, [q], True, color, t)
        for (x, y), label in zip(q, ["TL", "TR", "BR", "BL"]):
            cv2.circle(vis, (int(x), int(y)), t * 3, color, -1)
            cv2.putText(vis, label, (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        t * 0.4, color, max(1, t // 2))
    return vis


def imread(path):
    """한글 경로도 읽을 수 있도록 np.fromfile + imdecode 로 이미지를 읽습니다.

    파일이 없거나(빈 경로·폴더 포함) 이미지로 해석할 수 없으면 원인을 담은
    FileNotFoundError / ValueError 를 일으킵니다. 호출하는 쪽에서 잡아 안내합니다.
    """
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"파일이 없습니다: {path!r}")
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"이미지 파일로 읽을 수 없습니다 (지원 형식: jpg, png 등): {path}")
    return image


def imwrite(path, image):
    """한글 경로에도 저장할 수 있도록 imencode + tofile 을 사용합니다."""
    ext = "." + path.rsplit(".", 1)[-1]
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise IOError(f"이미지를 저장할 수 없습니다: {path}")
    buf.tofile(path)
