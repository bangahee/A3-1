# 문서 스캐너 (OpenCV + NumPy)

휴대폰으로 비스듬하게 찍은 문서를 자동으로 찾아 **정면에서 본 것처럼 반듯하게 펴 주는** 문서 스캐너입니다. 노이즈 제거 → 엣지 검출 → 윤곽선 추출 → 투시 변환 → 적응형 이진화로 이어지는 이미지 처리 파이프라인을 직접 설계하고, 20장의 테스트 이미지로 **"사람이 설계한 규칙"이 어디까지 통하고 어디서 무너지는지** 정량적으로 분석했습니다.

프로젝트는 **구현 → 평가 → 분석**의 3단계로 진행됩니다.

1. **구현**: 트랙바로 파라미터를 실시간 조절하며 처리 과정을 5개 윈도우로 확인하는 스캐너 앱을 만듭니다.
2. **평가**: 20장에 정답 꼭짓점을 표시하고, 하나의 고정 파라미터로 성공률을 측정합니다.
3. **분석**: 5,760개 파라미터 조합을 전수 탐색해 "모든 이미지에 통하는 최적 파라미터는 없다"는 것을 데이터로 보입니다.

![실행 화면 (5단계)](figures/app_stages_19.png)

## 결과 요약

| 항목 | 기준 | 결과 |
|---|---|---|
| 스캐너 앱 (`app.py`) | 경로 입력 즉시 실행, 단계별 윈도우, 트랙바 | ✅ 5개 윈도우 + 트랙바 6개 (블러, Canny low/high, 닫힘, 이진화 블록/C) |
| 문서 검출·변환 (`scanner/`) | 4꼭짓점 검출 → 반듯한 직사각형 → 적응형 이진화 | ✅ 성공 시 꼭짓점 오차 대각선의 **0.2~2.4%** |
| 웹캠 보드 (`webcam.py`, 선택) | 실시간 윤곽선, `s` 저장, `q` 종료 | ✅ |
| 정량 평가 (`evaluate.py`) | 20장 조건별 성공률 표 | ✅ 전체 **8/20 (40%)**: 단순 80%, 그림자 0%, 45도 이상 20%, 복잡한 배경 60% |
| 실패 원인 분석 (`analyze_failures.py`) | 3건 이상 | ✅ 8건 상세 분석 + 12건 원인 분류 |
| 파라미터 딜레마 (`param_sweep.py`) | 데이터로 답하기 | ✅ 5,760개 조합: 전역 최적 **8장** vs 이미지별 최적 **10장** |
| 보너스 1: 컨볼루션 직접 구현 | 이중 for문 vs 벡터화 속도 비교 | ✅ 벡터화가 **약 77배** 빠름, float64 기준 OpenCV와 차이 **0** |
| 보너스 2: 종횡비 자동 보정 | 원본 좌표 간 거리로 결정 | ✅ `scanner/geometry.py` `target_size` |
| 보너스 3: PDF 내보내기 | 처리된 이미지를 PDF로 | ✅ `export_pdf.py`, 앱에서 `p` 키 |

분석 결과는 [`reports/ANALYSIS_REPORT.md`](reports/ANALYSIS_REPORT.md)에 정리했습니다.

## 설치 방법

Python 3.8 이상이 필요합니다.

```bash
git clone https://github.com/bangahee/A3-1.git
cd A3-1
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # opencv-python, numpy, matplotlib, Pillow(보너스 3)
python download_data.py            # 표준 테스트 이미지 20장 (~48 MB) → data/images/01~20.png
```

## 실행 방법 (권장 순서)

```bash
# 0. 단위 테스트 (좌표 정렬, 투시 변환, 컨볼루션, 판정)
python -m unittest discover tests -v

# 1. 스캐너 앱: 5개 윈도우 + 트랙바 (s: 저장, p: PDF, q/ESC: 종료)
python app.py data/images/03.png
python app.py                                  # 실행 후 경로 입력

# 1-1. GUI가 없는 환경(Colab 등): 파라미터를 인자로 받고 결과를 파일로 저장
python app.py data/images/07.png --no-gui --blur 9 --low 10 --high 75 --close 11

# 2. 웹캠 보드 (선택)
python webcam.py

# 3. 이미지 탐색적 분석 (히스토그램, 밝기와 엣지의 관계)
python eda.py

# 4. 정량 평가: 고정 파라미터로 20장 성공률 측정
python evaluate.py

# 5. 파라미터 딜레마: 5,760개 조합 전수 탐색
python param_sweep.py

# 6. 실패 원인 분석 (param_sweep.py 다음에 실행)
python analyze_failures.py

# 7. 보너스: NumPy 컨볼루션, PDF 내보내기
python bonus_convolution.py
python export_pdf.py "output/scanned_*.png"
```

노트북 CPU(Apple Silicon) 기준 실행 시간은 평가 약 2초, EDA 약 2초, 파라미터 탐색 약 42초, 실패 분석 약 30초, 보너스 1 약 1초입니다.

### 실행 결과물 (생성되는 파일)

| 스크립트 | 생성 파일 |
|---|---|
| `app.py` | `output/detect_*.jpg`, `output/scanned_*.png`, `output/warped_*.png` (`s` 키), `--no-gui` 시 단계별 이미지와 `output/*_stages.png` |
| `evaluate.py` | `reports/evaluation_results.csv`, `reports/evaluation_log.txt`, `figures/evaluation_overview.png`, `figures/scan_examples.png`, `output/` 20장 결과 |
| `eda.py` | `reports/eda_stats.csv`, `figures/eda_histograms.png`, `figures/eda_condition_compare.png`, `figures/eda_dark_edges.png` (`reports/eda_log.txt`는 `python eda.py > reports/eda_log.txt`) |
| `param_sweep.py` | `reports/param_sweep.csv`, `reports/param_sweep_log.txt`, `figures/param_success_matrix.png` |
| `analyze_failures.py` | `reports/failure_analysis_log.txt`, `figures/failure_*.png` |
| `bonus_convolution.py` | `reports/bonus_convolution_log.txt`, `figures/bonus_convolution.png` |
| `export_pdf.py` | `output/scanned.pdf` |

`output/`은 실행할 때마다 다시 만들어지므로 커밋하지 않습니다. README와 리포트의 그래프는 `figures/`에 있습니다.

## 재현성

이 프로젝트에는 무작위성이 없습니다. 같은 이미지와 같은 파라미터는 항상 같은 결과를 냅니다. 결과에 영향을 주는 것은 세 가지입니다.

| 항목 | 위치 | 설명 |
|---|---|---|
| 테스트 이미지 | `download_data.py` | zip의 한국어 파일 이름을 `data/conditions.csv`와 대응시켜 `01~20.png`로 저장 |
| 정답 꼭짓점 | `data/ground_truth.json` | 이미지마다 직접 표시한 문서 꼭짓점. 꼭짓점이 화면 밖이면 빈 목록 |
| 고정 파라미터 | `scanner/pipeline.py` `Params` | 블러 7, Canny 50/150, 닫힘 7, 볼록 껍질, RETR_LIST, 최소 면적 3% |

다른 고정 파라미터로 평가하려면 `python evaluate.py --blur 5 --low 30 --high 100`처럼 실행합니다. 이 README와 리포트의 모든 수치는 기본값으로 얻은 결과입니다.

## 프로젝트 구조

```
A3-1/
├── scanner/
│   ├── pipeline.py        # 파이프라인: 전처리 → 엣지 → 윤곽선 → 변환 → 이진화 (Params)
│   ├── geometry.py        # 좌표 정렬(직접 구현), 종횡비 계산, 투시 변환
│   ├── evaluation.py      # 정답 비교, 성공/부분 성공/실패 판정
│   └── convolution.py     # 보너스 1: NumPy 가우시안 블러 (for문 / 벡터화 / 분리 가능)
├── data/
│   ├── conditions.csv     # 이미지별 조건 (조명, 각도, 배경)
│   ├── ground_truth.json  # 정답 꼭짓점
│   └── images/            # download_data.py 로 생성 (커밋 안 함)
├── tests/test_scanner.py  # 단위 테스트
├── app.py                 # 스캐너 앱 (트랙바 GUI / --no-gui)
├── webcam.py              # 웹캠 보드 (선택)
├── eda.py                 # 이미지 탐색적 분석
├── evaluate.py            # 정량 평가
├── param_sweep.py         # 파라미터 전수 탐색
├── analyze_failures.py    # 실패 원인 분석
├── bonus_convolution.py   # 보너스 1: 속도·정확도 비교
├── export_pdf.py          # 보너스 3: PDF 내보내기
├── download_data.py       # 표준 테스트셋 내려받기
├── plot_style.py          # 그래프 한글 폰트 설정
├── figures/               # 생성된 그래프
└── reports/               # 분석 리포트, 실행 로그, CSV
```

### 모듈 간 의존 관계

```
   scanner.geometry ← scanner.pipeline ← app.py ← evaluate.py
          ↑                 ↑               └── (p 키) export_pdf.py
   scanner.evaluation       ├── webcam.py
                            ├── eda.py
                            └── param_sweep.py ← analyze_failures.py
```

* **pipeline**은 GUI를 전혀 모릅니다. 이미지와 `Params`를 받아 단계별 결과 dict를 돌려줄 뿐이므로, 앱·웹캠·평가 스크립트가 같은 코드를 재사용합니다.
* **geometry**는 OpenCV의 `getPerspectiveTransform`/`warpPerspective`만 사용하고, 좌표 정렬은 NumPy로 직접 구현했습니다.
* **evaluation**은 파이프라인과 독립적으로 "꼭짓점 4개 vs 정답 4개"만 비교합니다.

## 이미지는 NumPy 배열 (H, W, C)

OpenCV가 읽은 이미지는 `(높이, 너비, 채널)` 모양의 `uint8` 3차원 배열이고, 채널 순서는 **B, G, R**입니다. 좌표는 (x, y)로 말하지만 배열 접근은 `image[y, x]`(행 = y, 열 = x)입니다. 아래 값은 `data/images/14.png`(명함)로 직접 실행한 결과입니다.

| 조작 | 코드 | 결과 | 이 프로젝트에서 쓰는 곳 |
|---|---|---|---|
| 모양·자료형 | `image.shape`, `image.dtype` | `(941, 1672, 3)`, `uint8` | `resize_for_detection`: `ratio = image.shape[0] / 500` |
| 픽셀 하나 (B, G, R) | `image[470, 860]` | `[99, 62, 51]` | |
| 채널 하나 (인덱싱) | `image[:, :, 0]` (B), `[:, :, 1]` (G), `[:, :, 2]` (R) | 각각 `(941, 1672)` 2차원, 평균 86.4 / 90.5 / 99.5 | |
| BGR → RGB (채널 뒤집기) | `image[:, :, ::-1]` | `[51, 62, 99]`, 복사 없는 뷰 | `export_pdf.py`는 같은 일을 `cvtColor(BGR2RGB)`로 함 |
| Grayscale = 채널 가중합 | `image @ [0.114, 0.587, 0.299]` | `(941, 1672)`, `cvtColor` 결과와 최대 차이 1 (반올림) | `preprocess`: `image.ndim == 3`이면 `cvtColor(BGR2GRAY)` |
| 영역 자르기 (슬라이싱) | `image[181:874, 207:1399]` | `(693, 1192, 3)`, 복사 없는 뷰 | `convolution.py`: `padded[i:i + h, j:j + w]` |
| 전체 연산 (브로드캐스팅) | `(image * 0.5).astype(np.uint8)` | 평균 밝기 92.2 → 45.8 | `eda.py` 어둡게 만들기 실험, `scan`: `quad_small * ratio` |
| 조건으로 세기 | `(gray > 200).mean()` | 0.014 (밝은 픽셀 1.4%) | `eda.py`: 어두운 픽셀(<80) 비율 |
| 히스토그램 | `np.bincount(gray.ravel(), minlength=256)` | 길이 256 배열 | `eda.py`의 히스토그램 |

채널 인덱싱과 Grayscale 가중합이 OpenCV 결과와 같은지는 `tests/test_scanner.py`의 `TestImageArray`가 확인합니다.

## 파이프라인 동작 원리

| 단계 | 함수 | 하는 일 | 원리 |
|---|---|---|---|
| 축소 | `resize_for_detection` | 높이 500px로 축소 | 검출 속도를 높이고 종이 질감 같은 미세 노이즈를 줄임. 찾은 꼭짓점은 원래 배율로 되돌려 **원본 해상도**를 폄 |
| 전처리 | `preprocess` | Grayscale + 가우시안 블러 | (H, W, 3) 배열 → (H, W) 배열. 블러는 가우시안 커널과 이미지 조각의 **내적(컨볼루션)** |
| 엣지 | `detect_edges` | Canny + 모폴로지 닫힘 | 밝기 기울기가 high 이상이면 엣지, low~high면 강한 엣지와 이어질 때만 엣지. 닫힘으로 끊긴 외곽선을 이음 |
| 윤곽선 | `find_document` | 면적 필터 → 볼록 껍질 → `approxPolyDP` | 꼭짓점이 정확히 4개이고 볼록한 가장 큰 도형을 문서로 봄 |
| 정렬 | `order_points` | 좌상-우상-우하-좌하 | 무게중심 기준 각도로 시계 방향 정렬 (45도 회전에도 안전) |
| 변환 | `four_point_transform` | 투시 변환 | 3×3 행렬 M이 `[x', y', w']ᵀ = M·[x, y, 1]ᵀ`로 점을 옮기고 `(x'/w', y'/w')`가 결과 좌표. 네 점 쌍으로 M의 8개 미지수를 결정 |
| 후처리 | `binarize` | 적응형 이진화 | 픽셀마다 주변 21×21 가우시안 가중 평균 − 10을 임계값으로 사용 → 완만한 그림자에 강함 |

### 사용 예시

```python
from scanner import Params, scan, imread, imwrite

image = imread("data/images/03.png")          # 한글 경로도 읽을 수 있음
result = scan(image, Params(blur=7, canny_low=50, canny_high=150))

if result["quad"] is not None:
    print(result["quad"])                      # 원본 좌표계의 [좌상, 우상, 우하, 좌하]
    imwrite("scan.png", result["scanned"])     # 투시 변환 + 적응형 이진화 결과
else:
    print("문서를 찾지 못했습니다")
```

```python
from scanner.convolution import gaussian_blur
blurred = gaussian_blur(gray, 5, method="vectorized")   # "loop" | "vectorized" | "strided" | "separable"
```

## 제약 사항 준수

* 사용 라이브러리: OpenCV, NumPy, Matplotlib(시각화), Pillow(보너스 3 PDF 전용)
* 딥러닝 프레임워크, OCR 라이브러리, scipy/shapely 등 외부 기하 라이브러리를 사용하지 않았습니다.
* 좌표 정렬은 `np.arctan2`, `np.argsort`, `np.roll`로 직접 구현했습니다.
* 촬영이 어려운 환경이어서 LMS의 표준 테스트셋 20장으로 평가했습니다.

## 한계 및 참고

* 정답 꼭짓점은 사람이 확대 이미지를 보고 표시한 값이라 ±10px 정도의 오차가 있을 수 있습니다. 구겨진 종이(16, 17)는 꼭짓점이 둥글게 말려 있어 근사값입니다.
* 20장 중 5장은 문서 꼭짓점이 사진 밖에 있어 어떤 방법으로도 "4꼭짓점 검출"이 불가능합니다. 이 5장을 빼면 성공률은 8/15 (53%)입니다.
* 기울어진 명함(14)처럼 꼭짓점은 정확해도 결과가 90도 돌아갈 수 있습니다. 글씨 방향은 기하학만으로 알 수 없습니다.
* macOS에서 웹캠을 쓰려면 터미널(또는 IDE)에 카메라 권한을 허용해야 합니다.
