# 파이프라인 통합 · 평가 · 데모

담당: 신예은

## 파일

| 파일 | 설명 |
|---|---|
| `pipeline_experiments.ipynb` | 실제 119·TTS 평가셋 구성, 실험 A~E, CER, 반복 환각 정리, KoBART 오류 분석 |
| `demo_gradio.ipynb` | 음성 업로드·녹음 → 전라 Whisper → 긴급도 + 표준어 문장, 기본 Whisper와 비교 |

노트북 출력은 원본 전사문이 들어 있어서 지웠습니다. 결과 수치는 저장소 README와 [포스터](../docs/poster.pdf)에 있습니다.

## 실험

| 이름 | 분류기 입력 | 보는 것 |
|---|---|---|
| A | 정답 전사 | 상한선 |
| B | 정답 전사 → KoBART | 정규화만의 효과 |
| C | 기본 Whisper large-v3 | 기준선 |
| D | 전라 Whisper | 방언 학습 효과 (최종 구성) |
| E | 전라 Whisper → KoBART | 세 모델 전체 |

## 디코딩 설정

- `generate(language="korean", task="transcribe", max_new_tokens=400)`, greedy (빔 1, 온도 0, fallback 없음)
- `compression_ratio_threshold`, `logprob_threshold`, `no_speech_threshold`, `no_repeat_ngram_size`, `repetition_penalty` 미설정
- 입력: 8kHz 원본에서 신고자 발화 1~30초를 잘라 16kHz로 리샘플링, fp16, 배치 8
- 후처리: 같은 구절이 3번 넘게 연속되면 2번만 남김 (기본·전라 모델 동일 적용)

## 통계 검정

- CER: 발화별 Wilcoxon 부호순위 검정
- 분류: McNemar 검정 (정확 이항)

## 실행 환경

Google Colab T4, Python 3.13, torch 2.14.1, transformers 5.22.1, scikit-learn 1.9.1 (torchvision 제거)
