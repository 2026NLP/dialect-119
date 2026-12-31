"""학습·평가 데이터 만들기(CPU 전용).

학습: 전라도 방언 Training + 광주 119 Training을 30초 이하 창으로 잘라 int16 shard에 저장하고 data/train.jsonl을 만든다.
  - 창은 쉬는 틈에서 끊고, 창마다 구간별 시작·끝 시간(타임스탬프 학습용)과 바로 앞 창의 전사(이전 문맥 프롬프트용)를 남긴다.
  - 마스크(방언 #이름#, 119 [개인정보]) 구간은 음성을 무음으로 바꾸고 텍스트에서 뺀다. 마스크가 다른 발화와 겹치는 창은 버린다.
  - Validation과 겹치는 방언 화자의 파일은 학습에서 뺀다.
평가: 통화·파일 전체 길이 그대로 쓰는 manifest를 만든다(음성은 평가 때 zip에서 읽는다).
  E1dev/E1test 광주 119 Validation(통화 단위 분할), E2 전라도 방언 Validation(유형당 100개), E4 서울·인천 119 Validation(도시당 50개).
사용: .venv/bin/python build_data.py --out data [--limit 30 --workers 4]   (--limit: zip당 파일 수, 시험용)
"""
import argparse, glob, io, json, os, random, re, zipfile
from multiprocessing import Pool

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.abspath(__file__))
DS = f"{ROOT}/dataset"
MAXW, PAD, GAP, MAXP = 29.5, 0.3, 0.5, 12.0  # 창 최대 길이, 앞뒤 여유, 구 끊는 틈, 구 최대 길이(초)
MASK119 = "[개인정보]"
TYPES = {"01": "따라말하기", "02": "질문에답하기", "03": "2인발화"}


def ts(t):
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def dialect_items(d):
    """방언 라벨: 단어 구간을 쉬는 틈(>GAP)에서 끊어 구로 묶는다. 반환: 구 [[시작, 끝, 방언 텍스트, 표준어 텍스트]], 무음 구간 [[시작, 끝]]."""
    ph, mute, cur = [], [], None
    for s in d["transcription"]["segments"]:
        if not s.get("startTime") or not s.get("endTime"):
            return [], []  # 시간이 빠진 구간이 있으면 음성과 정답을 맞출 수 없어서 파일을 통째로 뺀다
        a, b, t = ts(s["startTime"]), ts(s["endTime"]), (s.get("dialect") or "").strip()
        if "#" in t:
            mute.append([a, b]); cur = None; continue
        if not t:
            continue
        st = (s.get("standard") or "").strip() or t  # standard는 방언 단어에만 있다
        if cur and a - cur[1] <= GAP and b - cur[0] <= MAXP:
            cur[1] = b; cur[2] += " " + t; cur[3] += " " + st
        else:
            cur = [a, b, t, st]; ph.append(cur)
    return ph, mute


def call_items(d):
    """119 라벨: 발화를 시간순으로 놓고, 앞 발화와 겹치면 한 구로 합친다."""
    ph, mute = [], []
    for u in sorted(d["utterances"], key=lambda u: u["startAt"]):
        a, b, t = u["startAt"] / 1000, u["endAt"] / 1000, " ".join(u["text"].split())
        if MASK119 in t:
            mute.append([a, b]); continue
        if not t:
            continue
        if ph and a < ph[-1][1]:
            ph[-1][1] = max(b, ph[-1][1]); ph[-1][2] += " " + t
        else:
            ph.append([a, b, t])
    return ph, mute


def make_windows(ph, mute, dur):
    """구를 앞에서부터 MAXW 안에 들어갈 만큼 묶어 창을 만든다. 반환: [(창 시작, 창 끝, 구 목록, 무음 목록, 버릴지)]."""
    out, i, n = [], 0, len(ph)
    while i < n:
        ws = max(ph[i][0] - PAD, ph[i - 1][1] + 0.05 if i else 0.0, 0.0)
        ws = min(ws, ph[i][0])
        if ph[i][1] - ws > MAXW:  # 구 하나가 너무 길다
            i += 1; continue
        j = i
        while j + 1 < n and ph[j + 1][1] - ws <= MAXW - PAD:
            j += 1
        we = min(ph[j][1] + PAD, ph[j + 1][0] - 0.05 if j + 1 < n else dur, dur)
        we = max(we, ph[j][1])
        segs = ph[i:j + 1]
        mw = [m for m in mute if m[1] > ws and m[0] < we]
        bad = any(m[1] > s[0] and m[0] < s[1] for m in mw for s in segs)  # 마스크가 남길 발화와 겹침
        out.append((ws, we, segs, mw, bad))
        i = j + 1
    return out


def _wav(zs, names, member):
    a, sr = sf.read(io.BytesIO(zs.read(names[member])), dtype="int16")
    return a, sr


def build_chunk(task):
    """zip 하나의 파일 묶음을 창으로 잘라 shard 하나에 쓴다."""
    kind, lab, src, members, shard, skip_spk = task
    zl, zs = zipfile.ZipFile(lab), zipfile.ZipFile(src)
    names = {os.path.basename(x)[:-4]: x for x in zs.namelist() if x.endswith(".wav")}
    rows, off, missing = [], 0, 0
    with open(shard, "wb") as f:
        for m in members:
            base = os.path.basename(m)[:-5]
            if kind == "dialect" and set(re.findall(r"speaker[a-z]+\d+", base)) & skip_spk:
                continue
            if base not in names:
                missing += 1; continue
            ph, mute = (dialect_items if kind == "dialect" else call_items)(json.loads(zl.read(m)))
            if not ph:
                missing += 1; continue
            a, sr = _wav(zs, names, base)
            assert a.ndim == 1 and sr in (8000, 16000), (base, sr, a.shape)
            prev = ""
            for k, (ws, we, segs, mw, bad) in enumerate(make_windows(ph, mute, len(a) / sr)):
                text = " ".join(s[2] for s in segs)
                if not bad:
                    x = a[int(ws * sr):int(we * sr)].copy()
                    for m0, m1 in mw:
                        x[max(0, int((m0 - ws) * sr)):max(0, int((m1 - ws) * sr))] = 0
                    f.write(x.tobytes())
                    rows.append({"id": f"{base}#{k}", "src": kind, "type": TYPES.get(re.search(r"도_(\d+)\._", os.path.basename(lab)).group(1)) if kind == "dialect" else "119",
                                 "shard": os.path.basename(shard), "off": off, "n": len(x), "sr": sr, "dur": round(len(x) / sr, 3),
                                 "segs": [[round(max(0.0, s[0] - ws), 2), round(min(s[1], we) - ws, 2), s[2]] for s in segs], "prev": prev,
                                 **({"std": [s[3] for s in segs]} if kind == "dialect" else {})})
                    off += len(x)
                prev = text
    return rows, missing


def train_tasks(out, limit, chunk, skip_spk):
    pairs = [("dialect", lab) for lab in sorted(glob.glob(f"{DS}/139-2*/01-1*/Training/02*/*전라도*.zip"))]
    pairs += [("119", lab) for lab in sorted(glob.glob(f"{DS}/088*/**/Training/2.라벨링데이터/TL_광주_*.zip", recursive=True))]
    tasks = []
    for kind, lab in pairs:
        if kind == "dialect":
            src = os.path.join(os.path.dirname(os.path.dirname(lab)), "01.원천데이터", os.path.basename(lab).replace("TL_", "TS_"))
        else:
            src = lab.replace("2.라벨링데이터", "1.원천데이터").replace("/TL_", "/TS_")
        mem = sorted(x for x in zipfile.ZipFile(lab).namelist() if x.endswith(".json"))
        if limit:
            mem = random.Random(0).sample(mem, min(limit, len(mem)))
        tag = re.sub(r"\W", "", os.path.basename(lab)[:-4])[-24:]
        for c in range(0, len(mem), chunk):
            tasks.append((kind, lab, src, mem[c:c + chunk], f"{out}/shards/{tag}_{c // chunk:04d}.bin", skip_spk))
    return tasks


def eval_rows_dialect(n_per_type):
    rows = []
    for lab in sorted(glob.glob(f"{DS}/139-2*/01-1*/Validation/02*/*전라도*.zip")):
        src = os.path.join(os.path.dirname(os.path.dirname(lab)), "01.원천데이터", os.path.basename(lab).replace("VL_", "VS_"))
        z = zipfile.ZipFile(lab)
        mem = sorted(x for x in z.namelist() if x.endswith(".json"))
        typ = TYPES[re.search(r"도_(\d+)\._", os.path.basename(lab)).group(1)]
        for m in random.Random(0).sample(mem, n_per_type):
            ph, mute = dialect_items(json.loads(z.read(m)))
            if ph:
                rows.append({"id": os.path.basename(m)[:-5], "set": "E2", "type": typ, "zip": os.path.relpath(src, ROOT),
                             "wav": os.path.basename(m)[:-5] + ".wav", "ref": " ".join(p[2] for p in ph),
                             "ref_std": " ".join(p[3] for p in ph), "mute": mute})
    return rows


def eval_rows_119(city, n=None, seed=0):
    rows = []
    for lab in sorted(glob.glob(f"{DS}/088*/**/Validation/2.라벨링데이터/VL_{city}_*.zip", recursive=True)):
        src = lab.replace("2.라벨링데이터", "1.원천데이터").replace("/VL_", "/VS_")
        z = zipfile.ZipFile(lab)
        for m in sorted(x for x in z.namelist() if x.endswith(".json")):
            d = json.loads(z.read(m))
            ph, mute = call_items(d)
            if ph:
                rows.append({"id": os.path.basename(m)[:-5], "type": os.path.basename(lab)[3:-4], "zip": os.path.relpath(src, ROOT),
                             "wav": os.path.basename(m)[:-5] + ".wav", "ref": " ".join(p[2] for p in ph), "mute": mute,
                             "address": d.get("address"), "symptom": d.get("symptom")})
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=400)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--skip_train", action="store_true")
    a = ap.parse_args()
    out = os.path.join(ROOT, a.out)
    os.makedirs(f"{out}/shards", exist_ok=True)

    # 평가 manifest
    lim = 5 if a.limit else None
    e1 = eval_rows_119("광주")
    dev, test = e1[:400], e1[400:]
    sets = {"E1dev": dev[:lim] if lim else dev, "E1test": test[:lim] if lim else test,
            "E2": eval_rows_dialect(2 if a.limit else 100),
            "E4": eval_rows_119("서울", lim or 50, 1) + eval_rows_119("인천", lim or 50, 2)}
    for k, rows in sets.items():
        with open(f"{out}/{k}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({**r, "set": k}, ensure_ascii=False) + "\n")
        print(f"{k}: {len(rows)}개", flush=True)
    if a.skip_train:
        return

    # Validation 화자(학습에서 뺄 화자)
    val_spk = set()
    for lab in glob.glob(f"{DS}/139-2*/01-1*/Validation/02*/*전라도*.zip"):
        for x in zipfile.ZipFile(lab).namelist():
            val_spk |= set(re.findall(r"speaker[a-z]+\d+", x))
    tasks = train_tasks(out, a.limit, a.chunk, val_spk)
    print(f"학습 작업 {len(tasks)}개, 제외 화자 후보 {len(val_spk)}명", flush=True)
    n = miss = 0
    with open(f"{out}/train.jsonl", "w") as f, Pool(a.workers) as pool:
        for k, (rows, m) in enumerate(pool.imap_unordered(build_chunk, tasks)):
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += len(rows); miss += m
            if k % 20 == 0:
                print(f"{k + 1}/{len(tasks)} 작업, 창 {n}개, 건너뛴 라벨(음성·시간·전사 없음) {miss}개", flush=True)
    print(f"끝: 창 {n}개, 건너뛴 라벨(음성·시간·전사 없음) {miss}개")


if __name__ == "__main__":
    main()
