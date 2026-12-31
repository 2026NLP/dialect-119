"""방언 Validation 표본으로 Whisper의 지역·발화유형별 CER을 잰다(방언 전사 기준, 미세조정 없음).
오디오는 zip에서 바로 읽는다(압축을 풀지 않는다).
사용: .venv/bin/python eval_dialect.py --model openai/whisper-large-v3 --n 50 --out runs/eval/large-v3
"""
import argparse, glob, io, json, os, random, re, zipfile

import jiwer
import soundfile as sf
import torch
from transformers import pipeline

ROOT = os.path.dirname(os.path.abspath(__file__))
TYPES = {"01": "따라말하기", "02": "질문에답하기", "03": "2인발화"}


def norm(t):
    # 띄어쓰기·문장부호는 CER에서 뺀다. shortcut: 숫자 표기(100 ↔ 백)는 맞추지 않는다, 숫자 오류가 많으면 정규화 추가
    return re.sub(r"[^가-힣0-9a-zA-Z]", "", t)


def groups():
    for lab in sorted(glob.glob(f"{ROOT}/dataset/139-*/01-1*/Validation/02.라벨링데이터/*.zip")):
        m = re.search(r"VL_\d+\._(.+?)_(\d+)\._", os.path.basename(lab))
        src = os.path.join(os.path.dirname(os.path.dirname(lab)), "01.원천데이터",
                           os.path.basename(lab).replace("VL_", "VS_"))
        yield m.group(1), TYPES[m.group(2)], lab, src


def sample(lab, n, seed):
    z = zipfile.ZipFile(lab)
    names = sorted(x for x in z.namelist() if x.endswith(".json"))
    random.Random(seed).shuffle(names)
    out = []
    for x in names:
        d = json.loads(z.read(x))
        ref = " ".join(s["dialect"] or "" for s in d["transcription"]["segments"]).strip()
        if not norm(ref) or "#" in ref:  # 비식별화 마스크(#이름#)는 음성과 맞출 수 없어서 뺀다
            continue
        out.append({"file": os.path.basename(x)[:-5], "ref": ref, "dur": d["audio"]["recordDuration"]})
        if len(out) == n:
            break
    return out


def cer(rows):
    return jiwer.cer([norm(r["ref"]) for r in rows], [norm(r["hyp"]) or "_" for r in rows])  # 빈 출력은 전부 틀린 것으로 센다


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-large-v3")
    ap.add_argument("--n", type=int, default=50, help="지역×발화유형마다 뽑는 파일 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="runs/eval/large-v3")
    ap.add_argument("--regions", nargs="*", help="평가할 지역(예: 전라도 경상도). 없으면 전체")
    a = ap.parse_args()

    cuda = torch.cuda.is_available()
    asr = pipeline("automatic-speech-recognition", model=a.model, device=0 if cuda else -1,
                   dtype=torch.float16 if cuda else torch.float32)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    with open(f"{a.out}/utts.jsonl", "w") as f:
        for region, typ, lab, src in groups():
            if a.regions and region not in a.regions:
                continue
            items = sample(lab, a.n, a.seed)
            zs = zipfile.ZipFile(src)
            wav = {os.path.basename(x): x for x in zs.namelist()}
            audio = []
            for it in items:
                arr, sr = sf.read(io.BytesIO(zs.read(wav[it["file"] + ".wav"])), dtype="float32")
                assert sr == 16000 and arr.ndim == 1, (it["file"], sr, arr.shape)
                audio.append({"raw": arr, "sampling_rate": sr})
            # 30초 넘는 파일(질문 답하기, 2인 발화)은 30초 조각으로 나눠 이어 붙인다
            outs = asr(audio, batch_size=a.batch, chunk_length_s=30,
                       generate_kwargs={"language": "ko", "task": "transcribe"})
            for it, o in zip(items, outs):
                r = {"region": region, "type": typ, **it, "hyp": o["text"].strip()}
                rows.append(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{region} {typ}: n={len(items)} CER={cer([r for r in rows if r['region'] == region and r['type'] == typ]):.3f}", flush=True)

    regions = list(dict.fromkeys(r["region"] for r in rows))
    lines = [f"# {a.model} 방언 CER (Validation, 지역×유형당 {a.n}개, seed {a.seed})", "",
             "| 지역 | " + " | ".join(TYPES.values()) + " | 유형 평균 |", "|---" * (len(TYPES) + 2) + "|"]
    summary = {}
    for g in regions:
        c = {t: cer([r for r in rows if r["region"] == g and r["type"] == t]) for t in TYPES.values()}
        summary[g] = {**c, "mean": sum(c.values()) / len(c)}
    for g in sorted(regions, key=lambda g: -summary[g]["mean"]):
        lines.append(f"| {g} | " + " | ".join(f"{summary[g][t]:.3f}" for t in TYPES.values()) + f" | **{summary[g]['mean']:.3f}** |")
    open(f"{a.out}/summary.md", "w").write("\n".join(lines) + "\n")
    json.dump(summary, open(f"{a.out}/summary.json", "w"), ensure_ascii=False, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
