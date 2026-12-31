# 전라 방언 Whisper (음성 인식)

담당: 김철현

## 개요

119 신고 전화처럼 긴 통화를 **전라 방언을 들린 그대로** 받아 적는 음성 인식 모델입니다.
OpenAI Whisper large-v3 전체를 전라 방언 음성과 광주 119 신고 통화로 미세조정했습니다.
같은 모델에 `<|translate|>` 작업을 주면 방언을 표준어로 바꿔 적습니다.

## 파일

| 파일 | 설명 |
|---|---|
| `build_data.py` | AI Hub zip에서 학습 창(30초 이하)과 평가 목록을 만듭니다. 개인정보 구간은 무음으로 바꿉니다. |
| `add_std.py` | 만든 데이터에 표준어 정답을 덧붙입니다 (표준어 출력 학습용). |
| `audio_aug.py` | 16 kHz 변환과 전화 음질 흉내 (8 kHz, 대역 제한, μ-law, 잡음, 음량). |
| `train.py` | 전체 미세조정. 끝나면 `eval_long.py`로 평가까지 합니다. |
| `eval_long.py` | 통화·파일 전체를 순차 긴 음성 디코딩으로 받아 적고 CER을 잽니다. |
| `eval_dialect.py` | 학습 전 Whisper의 지역·발화 유형별 CER을 잽니다. |
| `decide_f.py` | 사전 실험(R1, R1b, R5) 결과로 최종 학습 설정을 정합니다. |
| `configs/` | 실험별 `train.py` 인자. 실제로 돌린 것은 R0, R1, R1b, R5, F입니다. |
| `deploy/transcribe.py` | 추론 스크립트 (점수를 낸 디코딩 설정 그대로). |
| `deploy/colab_demo.ipynb` | Colab에서 받아 적는 노트북. |
| `results/` | 실험별 점수 요약 (CER, 대체·탈락·삽입 비율). 전사문은 들어 있지 않습니다. |
| `requirements.txt` | 검증한 패키지 버전. |

## 학습

- 데이터
  - AI Hub 중·노년층 한국어 방언 데이터 (전라) Training: 227.5시간. 16 kHz 녹음을 전화 음질로 바꿔서 학습했습니다.
  - AI Hub 119 지능형 신고접수 음성 인식 데이터 (광주) Training: 227.5시간.
  - 두 데이터를 1:1로 섞어 총 455시간, 30초 이하 창 95,088개입니다.
- 학습/검증/테스트 분할 방식
  - 방언: AI Hub의 Training / Validation 구분을 따르고, Validation에 나오는 **화자**의 파일은 학습에서 뺐습니다. 평가는 Validation에서 유형당 100파일씩 300파일입니다.
  - 119: 학습은 Training, 평가는 Validation을 **통화 단위**로 나눈 검증 400통화와 테스트 2,176통화입니다.
- 주요 설정
  - 모델: `openai/whisper-large-v3` 전체 미세조정 (15억 파라미터)
  - 3,500 step, 실효 배치 64 (16 × 누적 4), 약 2.4 에폭
  - 학습률 1e-5, warmup 10%, 선형 감소
  - 시간 토큰 포함, 정답의 문장부호 제거
  - 창의 50%는 `<|translate|>` 토큰과 표준어 정답으로 학습 (표준어 출력)
- 환경: Python 3.11.9, torch 2.15.0, transformers 5.23.0, H200 GPU 1장

```bash
python build_data.py --out data            # AI Hub zip은 dataset/ 아래에 둡니다
python add_std.py --data data
python train.py --out runs/F $(cat configs/F.args)
```

## 결과

CER입니다. 공백과 문장부호를 지운 뒤 글자 단위로 비교했고, 낮을수록 좋습니다.

**전라 방언 (Validation 300파일, 학습에 쓰지 않은 화자, 전화 음질로 변환)**

| 유형 | 학습 전 (large-v3) | 학습 후 |
|---|---|---|
| 전체 (300파일, 학습 안 쓴 화자) | 0.284 | 0.168 |
| 따라말하기 | 0.260 | 0.095 |
| 질문에 답하기 | 0.282 | 0.164 |
| 2인 발화 | 0.287 | 0.175 |

**119 통화 전체 (상담원과 신고자 발화 모두)**

| 평가 세트 | 학습 전 (large-v3) | 학습 후 |
|---|---|---|
| 광주 119 검증 (400통화) | 0.447 | 0.139 |
| 광주 119 테스트 (2,176통화) | - | 0.145 |
| 서울·인천 119 (100통화) | 0.472 | 0.161 |

표준어 출력은 방언 300파일의 표준어 정답 기준으로 0.161입니다.

**사전 실험 (150시간, 1,000 step)**

| 실험 | 설정 | 광주 119 검증 | 전라 방언 | 서울·인천 119 |
|---|---|---|---|---|
| R0 | 학습 없음 | 0.447 | 0.284 | 0.472 |
| R1 | 방언 : 119 = 1 : 1 | 0.141 | 0.178 | 0.160 |
| R1b | 방언 : 119 = 3 : 1 | 0.148 | 0.174 | 0.162 |
| R5 | R1 + 표준어 병행 학습 | 0.143 | 0.181 | 0.156 |
| F (최종) | 1 : 1, 455시간, 3,500 step, 표준어 병행 | 0.139 | 0.168 | 0.161 |

이 표의 119 점수는 통화 전체를 받아 적은 값입니다. 저장소 최상위 README의 119 점수는 신고자 발화만 잘라서 잰 값이라 서로 다릅니다.

## 모델 받기

가중치는 용량 때문에 저장소에 올리지 않았습니다. [Google Drive 폴더](https://drive.google.com/drive/folders/1M8N3_Q0QWP82dwkoBsiWlr-jT3IwUtRC)에서 받을 수 있습니다.

받은 `whisper-jeolla-F.tar` (2.9 GB)를 풀면 `model/` 폴더가 나옵니다.

## 사용법

```bash
pip install "transformers==5.23.0" torch soundfile soxr

python deploy/transcribe.py call.wav --model model            # 방언 그대로
python deploy/transcribe.py calls/ --model model --std        # 폴더 전체, 표준어로
python deploy/transcribe.py calls/ --model model --out result.csv
```

파이썬에서 직접 부를 때는 `deploy/` 폴더 안에서 다음과 같이 씁니다.

```python
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transcribe import load, transcribe

proc = WhisperProcessor.from_pretrained("model")
model = WhisperForConditionalGeneration.from_pretrained("model", dtype=torch.float16).to("cuda").eval()
print(transcribe(model, proc, [load("call.wav")], "transcribe")[0])  # 표준어는 "translate"
```

- 입력은 wav, flac, mp3, ogg이며 샘플레이트와 길이는 상관없습니다. 30초가 넘는 통화도 끝까지 받아 적습니다.
- 점수는 `deploy/transcribe.py`의 디코딩 설정(시간 토큰, 온도 fallback, 반복 억제 기준값)으로 낸 값입니다. 다른 설정에서는 긴 통화에서 누락이나 반복이 생길 수 있습니다.
- 상담원과 신고자의 말을 구분하지 않고 모두 받아 적습니다. 출력에는 문장부호가 없습니다.
- 학습 데이터의 개인정보 구간을 무음으로 처리했기 때문에 이름·주소는 잘 받아 적지 못할 수 있습니다.

## 올리지 말 것

AI Hub 원본 데이터, 음성 파일, 원본 전사문이 들어간 결과 파일, 모델 가중치는 올리지 마세요.
