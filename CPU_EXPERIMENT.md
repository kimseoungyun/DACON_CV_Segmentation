# 위성영상 건물 분할 | CPU 재현 안내

2023년 코드와 비교할 수 있는 별도 브랜치다. 2026년 12월 14일에 실제 U-Net ResNet34를 합성 이미지로 학습·평가했다. 대회 원본 데이터와 과거 체크포인트를 확보하지 못했다. 실제 대회 성능은 미측정이다.

## 바꾼 내용

- train과 val을 ID 또는 원본 장면 단위로 나누고 split.json을 저장한다. 검증에서 무작위 crop과 CutMix를 제거했다. 입력 CSV는 수정하지 않는다.
- 학습에서는 무작위 crop, 좌우 반전, 선택적 CutMix를 사용한다. 직사각형 이미지에서 잘못 쓰던 x와 y 순서를 고쳤다. 증강 구성과 무작위 초기화가 2023년 코드와 달라 과거 성적을 직접 재현한 실험으로 취급하지 않는다.
- 같은 원본 영상, 같은 가중치로 전체 축소와 중첩 타일을 비교한다. 타일 끝을 마지막 픽셀에 맞추고 작은 이미지는 가장자리로 채운다. 양의 하한을 둔 Hann 창으로 확률을 가중 평균한다. 최종 해상도에서 두 방식 모두 같은 기준으로 이진화한다.
- 검증 배치 수보다 하나 더 큰 값으로 나누던 문제를 제거했다. 각 이미지의 점수를 먼저 계산하고 이미지별 산술평균을 기록한다. 빈 정답과 빈 예측 쌍은 1로 처리하며 해당 쌍을 뺀 Dice도 표시한다.
- 경계 IoU는 각 마스크의 내부 2픽셀 띠를 사용한다. 작은 성분은 8방향 연결, 면적 256픽셀 이하가 기본이다. 해당 성분 픽셀의 50% 이상을 덮으면 적중으로 센다. 이 값은 객체 AP가 아니며 과대 예측에 민감하므로 Dice와 함께 본다. 시간은 이미지 읽기와 정답 평가를 제외한 전처리부터 이진화까지다.

## 설치 및 즉시 실행

Python 3.12, CPU 전용 torch와 torchvision을 사용했다. 루트에서 모듈로 실행한다. 출력 경로는 비어 있는 새 경로를 쓴다.

```sh
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m codes.demo runs/sample
python -m codes.custom_csv --csv runs/sample/synthetic.csv
python -m codes.train --csv runs/sample/synthetic.csv --out runs/toy-fit --size 64 --epochs 10 --lr .00015
python -m codes.inference --csv runs/sample/synthetic.csv --out runs/toy-evaluation --split runs/toy-fit/split.json --weights runs/toy-fit/best.pth --size 64
```

합성 직사각형 10장 중 8장으로 학습하고 2장으로 검증했다. 전체 축소와 중첩 타일의 출력 크기, 경계 연결, 마스크 변환과 점수 계산을 검증하는 용도다. 이 2장은 체크포인트 선정에도 쓰이므로 별도 테스트 성능을 뜻하지 않는다. [합성 실행 기록](results/synthetic.json)과 [학습 로그](results/history.jsonl)를 제공한다.

![Synthetic data only — input, resize and tile](results/synthetic.png)

왼쪽부터 합성 입력, 전체 축소, 중첩 타일이다. 녹색은 정답과 겹치는 영역, 주황색은 과검출, 빨간색은 누락이다.

## 실제 데이터 적용

CSV는 img_id,img_path,mask_rle 헤더가 필요하다. 이미지 경로는 CSV를 기준으로 해석한다. 마스크는 행 우선, 시작 위치가 1인 RLE다. 제출용 test.csv는 정답을 생략한다. 진단 도구는 원본 CSV를 읽기만 하며 픽셀이 동일한 이미지가 있으면 오류를 낸다.

```sh
python -m codes.custom_csv --csv data/train.csv
python -m codes.train --csv data/train.csv --groups data/groups.json --epochs 1 --size 224 --out runs/base
python -m codes.inference --csv data/train.csv --split runs/base/split.json --weights runs/base/best.pth --size 224 --stride 168 --threshold .35 --mode both --out runs/validation
python -m codes.inference --csv data/test.csv --weights runs/base/best.pth --mode tile --submit --out runs/sub
python -m codes.test_result --csv data/test.csv --submission runs/sub/submission.csv
```

groups.json은 {"TRAIN_00000":"scene_01", "TRAIN_00001":"scene_01"}처럼 모든 ID와 원본 장면을 매핑한다. 장면 정보가 없으면 --groups를 생략해 ID 기준으로 나누고 공간적 누수 가능성을 명시한다. 학습을 생략할 경우 분리된 검증 CSV와 신뢰할 수 있는 U-Net ResNet34 state_dict를 사용한다. 전체 훈련 CSV를 --split 없이 평가하면 학습 이미지가 포함될 수 있다. 결과 폴더에는 per_image.csv, report.json과 오류 패널이 저장된다. 미리보기를 남기지 않으려면 --previews 0을 지정한다.

공식 제출 전에는 제공된 sample_submission의 헤더·ID 순서·해상도·빈 마스크 규약을 대조한다. 업로드는 자동 실행하지 않는다.
