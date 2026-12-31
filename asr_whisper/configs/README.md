# run 설정
각 `<run>.args`는 `train.py`에 넘기는 인자다(`--out runs/<run>`은 실행 스크립트가 붙인다).
- R0: 학습 없이 기본 large-v3 평가(이전 문맥 사용/미사용 둘 다)
- R1(기준), R2a(16k), R2b(8k만): 실험 2(음질 처리)
- R1a(방언만), R1b(3:1), R1c(1:3): 실험 1(비율). `__BEST_AUDIO__`를 실험 2 결과로 채운 뒤 실행
- R3(타임스탬프 없음), R4(이전 문맥 프롬프트 50%): `__BEST_RATIO__`, `__BEST_AUDIO__`를 채운 뒤 실행
- R5(표준어 병행): R1과 같고, 창의 50%를 <|translate|> 토큰 + 표준어 정답으로 학습. 방언 출력(eval_prompt0)과 표준어 출력(eval_prompt0_std) 둘 다 평가
공통: 학습 데이터 150시간, 1,000 step(실효 batch 64 = 16×4), lr 1e-5, warmup 10%, 평가 E1dev·E2·E4
