"""전라도 방언 Whisper(F 모델) 추론. 평가(eval_long.py) 때와 같은 긴 통화 디코딩 설정을 쓴다.

사용:
  python transcribe.py call.wav                      # 방언 들린 그대로
  python transcribe.py calls/ --std                  # 표준어로
  python transcribe.py calls/ --out result.csv       # 결과를 CSV로 저장
파일 형식: wav, flac, mp3, ogg (모노·스테레오, 아무 샘플레이트). 통화 길이 제한 없음(30초 창을 순서대로 디코딩).
"""
import argparse, csv, os

import numpy as np
import soundfile as sf
import soxr
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

EXT = (".wav", ".flac", ".mp3", ".ogg")


def load(path):
    a, sr = sf.read(path, dtype="float32", always_2d=True)
    a = a.mean(1)
    return a if sr == 16000 else soxr.resample(a, sr, 16000).astype(np.float32)


def transcribe(model, proc, audios, task):
    fe, dev = proc.feature_extractor, model.device
    if max(len(x) for x in audios) <= 30 * 16000:
        inp = fe(audios, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    else:
        inp = fe(audios, sampling_rate=16000, return_tensors="pt", truncation=False, padding="longest", return_attention_mask=True)
    inp = {k: (v.to(dev, model.dtype) if k == "input_features" else v.to(dev)) for k, v in inp.items()}
    out = model.generate(**inp, language="ko", task=task, return_timestamps=True, condition_on_prev_tokens=False,
                         temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), compression_ratio_threshold=1.35, logprob_threshold=-1.0,
                         no_speech_threshold=0.6)
    seq = out["sequences"] if isinstance(out, dict) else out
    return [t.strip() for t in proc.batch_decode(seq, skip_special_tokens=True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="음성 파일 또는 폴더")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
    ap.add_argument("--std", action="store_true", help="표준어로 출력(<|translate|>)")
    ap.add_argument("--out", default="", help="결과 CSV 경로(file, sec, text)")
    ap.add_argument("--batch", type=int, default=4, help="동시에 처리할 파일 수(VRAM이 모자라면 줄인다)")
    a = ap.parse_args()

    files = []
    for p in a.inputs:
        files += sorted(os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs if f.lower().endswith(EXT)) if os.path.isdir(p) else [p]
    if not files:
        raise SystemExit("음성 파일이 없습니다")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32  # T4는 bf16을 제대로 지원하지 않는다
    proc = WhisperProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, dtype=dtype).to(dev).eval()
    task = "translate" if a.std else "transcribe"

    audios = {f: load(f) for f in files}  # shortcut: 음성을 모두 메모리에 올린다(통화 1,000개면 약 3 GB), 더 많으면 나눠서 실행
    order = sorted(files, key=lambda f: len(audios[f]))  # 길이가 비슷한 것끼리 묶어 패딩 낭비를 줄인다
    res = {}
    with torch.inference_mode():
        for i in range(0, len(order), a.batch):
            fs = order[i:i + a.batch]
            for f, t in zip(fs, transcribe(model, proc, [audios[f] for f in fs], task)):
                res[f] = t
                print(f"[{len(res)}/{len(files)}] {f} ({len(audios[f]) / 16000:.1f}초)\n{t}\n", flush=True)
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8-sig") as fp:  # utf-8-sig: 엑셀에서 한글이 깨지지 않게
            w = csv.writer(fp)
            w.writerow(["file", "sec", "text"])
            w.writerows([f, round(len(audios[f]) / 16000, 1), res[f]] for f in files)
        print("저장:", a.out)


if __name__ == "__main__":
    main()
