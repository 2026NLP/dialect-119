"""R1·R5·R1b 결과로 최종 run F의 설정(configs/F.args)을 정한다. 사용: .venv/bin/python decide_f.py
- 표준어 병행: R5의 방언 출력 CER이 R1보다 E1dev·E2 모두 0.01 넘게 나빠지지 않으면 넣는다.
- 데이터 비율: R1b(3:1)의 E1dev CER이 R1(1:1)보다 0.005 넘게 나빠지지 않으면 방언 전체를 쓴다(자연 비율 약 3:1),
  나빠지면 방언을 줄여 119 전체와 1:1로 맞춘다. 결과가 없으면 검증된 R1 쪽(표준어 없음, 1:1)으로 간다.
"""
import json, os

ROOT = os.path.dirname(os.path.abspath(__file__))


def cer(run, s):
    f = f"{ROOT}/runs/{run}/eval_prompt0/summary.json"
    return json.load(open(f))[s]["cer"] if os.path.exists(f) else None


r1 = {s: cer("R1", s) for s in ["E1dev", "E2"]}
r5 = {s: cer("R5", s) for s in ["E1dev", "E2"]}
r1b = cer("R1b", "E1dev")
std = None not in r5.values() and all(r5[s] <= r1[s] + 0.01 for s in r5)
full = r1b is not None and r1b <= r1["E1dev"] + 0.005
args = "--steps 3500 --timestamps 1 --audio 8k_aug --prompt_p 0 --eval_sets E1dev,E1test,E2,E4"
args += " --hours 0 --ratio 0.75" if full else " --hours 455 --ratio 0.5"  # 119 전체(230시간)와 같은 양의 방언
args += " --std_p 0.5 --eval_std 1 --std_sets E1dev,E2" if std else ""
print(f"R1 {r1}, R5 {r5}, R1b E1dev {r1b}")
print(f"표준어 병행: {'넣음' if std else '뺌'}, 데이터: {'방언 전체 + 119 전체(약 3:1)' if full else '1:1 (각 약 228시간)'}")
print("F.args:", args)
open(f"{ROOT}/configs/F.args", "w").write(args + "\n")
