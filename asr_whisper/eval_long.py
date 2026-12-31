"""긴 음성(통화·파일 전체) 평가: Whisper 순차 긴 음성 디코딩으로 CER과 긴 음성 오류를 잰다.

세트(build_data.py가 만든 data/<세트>.jsonl): E1dev, E1test(광주 119), E2(전라도 방언 + 전화 채널), E4(서울·인천 119)
사용: .venv/bin/python eval_long.py --model runs/R1/model --sets E1dev,E2,E4 --out runs/R1/eval_prompt0 [--prompt 1] [--limit 5]
"""
import argparse, io, json, os, re, zipfile, zlib

import jiwer
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from audio_aug import phone, to16k

ROOT = os.path.dirname(os.path.abspath(__file__))
_zips = {}


def norm(t):
    # 띄어쓰기·문장부호는 CER에서 뺀다. shortcut: 숫자 표기(100 ↔ 백)는 맞추지 않는다, 출력 형식이 정해지면 정규화 추가
    return re.sub(r"[^가-힣0-9a-zA-Z]", "", t)


def load_audio(r):
    z = _zips.setdefault(r["zip"], zipfile.ZipFile(os.path.join(ROOT, r["zip"])))
    name = next(n for n in (r["wav"], "/" + r["wav"]) if n in z.NameToInfo)
    a, sr = sf.read(io.BytesIO(z.read(name)), dtype="float32")
    for m0, m1 in r["mute"]:  # 마스크 구간은 정답에서 빠졌으므로 음성도 지운다
        a[int(m0 * sr):int(m1 * sr)] = 0
    if r["set"] == "E2":  # 방언 Validation은 전화 채널을 거친 음성으로 평가한다(파일마다 고정 seed)
        return phone(a if sr == 16000 else to16k(a, sr), np.random.default_rng(zlib.crc32(r["id"].encode())), channel=True)
    return to16k(a, sr)


def transcribe(model, proc, audios, prompt, dev, dtype, task="transcribe"):
    fe = proc.feature_extractor
    if max(len(x) for x in audios) <= 30 * 16000:
        inp = fe(audios, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    else:
        inp = fe(audios, sampling_rate=16000, return_tensors="pt", truncation=False, padding="longest", return_attention_mask=True)
    inp = {k: (v.to(dev, dtype) if k == "input_features" else v.to(dev)) for k, v in inp.items()}
    out = model.generate(**inp, language="ko", task=task, return_timestamps=True, condition_on_prev_tokens=prompt,
                         temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), compression_ratio_threshold=1.35, logprob_threshold=-1.0,
                         no_speech_threshold=0.6)
    seq = out["sequences"] if isinstance(out, dict) else out
    return [t.strip() for t in proc.batch_decode(seq, skip_special_tokens=True)]


def metrics(rows):
    R = [norm(r["ref"]) for r in rows]
    H = [norm(r["hyp"]) or "_" for r in rows]
    o = jiwer.process_characters(R, H)
    n = o.hits + o.substitutions + o.deletions
    per = [jiwer.cer(r, h) for r, h in zip(R, H)]
    return {"n": len(rows), "cer": (o.substitutions + o.deletions + o.insertions) / n, "sub": o.substitutions / n,
            "del": o.deletions / n, "ins": o.insertions / n, "cer_median": float(np.median(per)),
            "long_output_rate": float(np.mean([len(h) > 1.5 * len(r) for r, h in zip(R, H)])),  # 반복 환각 의심
            "hours": sum(r["dur"] for r in rows) / 3600}


def evaluate(model_dir, sets, out, prompt=False, data=os.path.join(ROOT, "data"), limit=0, batch=8, task="transcribe"):
    """task="translate"면 표준어 출력을 표준어 정답(ref_std, 없으면 ref)과 비교한다."""
    os.makedirs(out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    proc = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir, dtype=dtype).to(dev).eval()
    summary = {}
    for s in sets:
        rows = [json.loads(l) for l in open(f"{data}/{s}.jsonl")]
        rows = rows[:limit] if limit else rows
        done = []
        with open(f"{out}/{s}.jsonl", "w") as f:
            for i in range(0, len(rows), batch):
                b = rows[i:i + batch]
                audios = [load_audio(r) for r in b]
                with torch.no_grad():
                    hyps = transcribe(model, proc, audios, prompt, dev, dtype, task)
                for r, x, h in zip(b, audios, hyps):
                    rec = {"id": r["id"], "type": r["type"], "dur": len(x) / 16000, "ref": r.get("ref_std", r["ref"]) if task == "translate" else r["ref"], "hyp": h}
                    done.append(rec); f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"{s} {len(done)}/{len(rows)}", flush=True)
        summary[s] = metrics(done)
        if s == "E2":
            for t in sorted({r["type"] for r in done}):
                summary[f"E2_{t}"] = metrics([r for r in done if r["type"] == t])
        print(s, json.dumps(summary[s]), flush=True)
    json.dump({"model": model_dir, "prompt": prompt, "task": task, **summary}, open(f"{out}/summary.json", "w"), ensure_ascii=False, indent=1)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-large-v3")
    ap.add_argument("--sets", default="E1dev,E2,E4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", type=int, default=0)
    ap.add_argument("--data", default="data")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    a = ap.parse_args()
    evaluate(a.model, a.sets.split(","), a.out, a.prompt == 1, os.path.join(ROOT, a.data), a.limit, a.batch, a.task)
