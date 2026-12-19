# Building segmentation · Satellite imagery

How much detail is lost when a satellite image is resized before inference? This U-Net + ResNet34 pipeline compares full-image resizing with overlapping tiles on the same ground-truth masks. The included example uses **synthetic images** to verify the pipeline.

[실행 가이드](CPU_EXPERIMENT.md) · [추론 코드](codes/inference.py) · [합성 실험 로그](results/synthetic.json) · [2023년 원본 코드](https://github.com/kimseoungyun/DACON_CV_Segmentation/tree/ec978f8d65342c5098dfbe7f832161460b2dd96b)

## 2023년 대회에서 시작한 질문

[SW중심대학 공동 AI 경진대회](https://dacon.io/competitions/official/236092/overview/description)에서 위성사진의 건물 영역을 픽셀 단위로 구분했습니다. 2023년 7월 팀 프로젝트로, 당시 팀 기록은 277팀 중 35위입니다. 학습·추론 파이프라인과 평가 코드를 작성하고 U-Net 계열 모델, 손실 함수, CutMix 증강을 실험했습니다.

2026년에 코드를 다시 확인하면서 두 가지 문제가 눈에 띄었습니다. 검증할 때마다 관찰하는 영역이 바뀌었고, 추론할 때는 원본 전체를 축소해 작은 건물이 몇 픽셀로 줄어들 수 있었습니다. **검증 조건을 먼저 고정하고, 같은 이미지에서 추론 방식만 바꿔 비교**할 수 있게 정리했습니다.

## 검증을 어떻게 바꿨나

| 기존 코드에서 발견한 문제 | 결과에 미치는 영향 | 변경한 부분 |
| --- | --- | --- |
| 검증 표본에도 CutMix와 무작위 자르기가 적용될 수 있었습니다. | 같은 가중치로도 매번 다른 영역을 평가하게 됩니다. | [학습 전용 증강](codes/custom_dataset.py)으로 분리하고 검증 ID를 저장합니다. |
| 검증은 일부 영역을 자르고 제출할 때는 전체 영상을 축소했습니다. | 검증 점수가 제출 시의 처리 조건을 제대로 반영하기 어렵습니다. | [공통 추론 함수](codes/inference.py)를 사용해 원본 좌표계에서 같은 정답과 비교합니다. |
| 검증 카운터가 1부터 시작했고 배치 전체의 Dice를 집계했습니다. | 평균의 분모가 실제 배치 수와 다르고 배치 구성에 따라 점수가 달라질 수 있습니다. | [이미지별 지표](codes/utils.py)를 계산한 뒤 평균을 냅니다. 빈 마스크 쌍의 개수와 제외한 Dice도 기록합니다. |
| 검증과 제출에서 임계값과 같은 픽셀을 다르게 처리했습니다. | 경계값에서 두 마스크가 달라질 수 있습니다. | 두 경로 모두 같은 이진화 함수와 `>=` 기준을 사용합니다. |

위 내용은 당시 저장소의 로컬 검증 방식에 대한 점검입니다. 대회 서버에서 채점한 기존 순위는 그대로 구분해 기록합니다.

## 전체 축소와 중첩 타일 비교

![합성 입력과 전체 축소 및 타일 추론 결과](results/synthetic.png)

왼쪽부터 **합성 입력 · 전체 축소 · 중첩 타일**입니다. 초록은 정답과 겹친 영역, 주황은 과검출, 빨강은 누락입니다.

- **전체 축소**는 한 번에 추론한 확률 지도를 원본 크기로 복원합니다.
- **중첩 타일**은 원본 해상도로 나눠 여러 번 추론합니다. 겹치는 영역에서 중앙에 더 큰 가중치를 주고 확률을 합친 뒤 한 번만 이진화합니다.
- 전체 Dice와 IoU 외에 경계 IoU, 작은 연결 성분 적중률, 처리 시간도 남깁니다. 타일 추론의 추가 비용까지 비교하기 위해서입니다.

합성 10장 중 8장으로 학습하고 2장으로 검증했습니다. 같은 2장을 체크포인트 선정에도 사용했습니다. 이 예시는 학습부터 결과 CSV까지의 동작을 확인하는 용도입니다. 실제 위성영상에서 작은 건물 누락이 줄어드는지는 원본 데이터와 독립적인 검증 장면으로 확인해야 합니다.

## 실행

Python 3.12 환경에서 저장소 루트를 기준으로 실행합니다. 아래 예제에는 대회 데이터나 외부 가중치가 필요 없습니다.

```sh
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m codes.demo runs/sample
python -m codes.train --csv runs/sample/synthetic.csv --out runs/toy-fit --size 64 --epochs 10 --lr .00015
python -m codes.inference --csv runs/sample/synthetic.csv --weights runs/toy-fit/best.pth --split runs/toy-fit/split.json --size 64 --mode both --out runs/comparison
```

결과 폴더에 `per_image.csv`, `report.json`, 오류 영역을 표시한 PNG가 생성됩니다. 재실행할 때는 새 출력 폴더를 지정합니다. 실제 데이터의 장면별 분할과 제출 파일 점검은 [실행 가이드](CPU_EXPERIMENT.md)를 참고하세요.

### 선택 사항 · Intel NPU 추론

기본 실행 장치는 CPU입니다. Intel NPU 드라이버와 [OpenVINO](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html)가 있는 환경에서는 추론 명령에 `--device npu`를 추가할 수 있습니다. 학습과 타일 결합은 CPU에서 실행합니다.

```sh
python -m pip install openvino
python -m codes.inference --device npu --compare-cpu --csv runs/sample/synthetic.csv --weights runs/toy-fit/best.pth --split runs/toy-fit/split.json --size 64 --mode both --out runs/comparison-npu
```

[실행 장치](codes/npu.py)는 `report.json`의 `execution_devices`에 기록됩니다. NPU를 사용할 수 없거나 다른 장치가 실행되거나 출력에 무한대·NaN이 포함되면 중단합니다. 장치별 수치 차이가 임계값 근처의 픽셀에 영향을 줄 수 있으므로 실제 데이터 적용 전에는 같은 가중치의 CPU 결과와 대조하세요.


위 명령의 `--compare-cpu`는 같은 가중치와 임계값으로 CPU 마스크를 다시 계산합니다. `report.json`의 모드별 `cpu_comparison`과 `per_image.csv`에서 전체 픽셀 수, 판정이 달라진 픽셀 수, 확률 차이의 최댓값을 확인할 수 있습니다. CPU 대조 시간은 모델별 지연 시간 집계에서 제외합니다. 이 옵션은 NPU 평가용이며 제출 파일 생성과 함께 사용할 수 없습니다.

#### 임계값을 바꾸면 판정 차이가 얼마나 남을까?

같은 합성 검증 이미지 S6·S8과 소형 체크포인트를 사용했습니다. 두 장의 총 14,402픽셀에서 CPU와 Intel AI Boost NPU의 이진 판정이 달랐던 픽셀을 셌습니다. 입력 크기는 64, 타일 보폭은 48입니다.

| 임계값 | 전체 축소 | 중첩 타일 |
|---|---:|---:|
| 0.25 | 0 | 0 |
| 0.35 | 1 | 2 |
| 0.45, 0.50, 0.60, 0.75 각각 | 0 | 0 |

위 비교 명령에 `--threshold 0.35`처럼 임계값을 지정하고 매번 새 `--out` 경로를 사용하면 각 조건을 재검사할 수 있습니다. [이미지별 측정값](results/npu-thresholds.json)에는 장치별 양성 픽셀 수도 포함했습니다. 일치율은 장치 간 수치 차이를 보여줍니다. 실제 분할 임계값은 별도 검증 영상의 정답 마스크로 선택해야 합니다.
