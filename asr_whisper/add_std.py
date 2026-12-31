"""이미 만든 데이터(build_data.py 결과)에 표준어 정답을 덧붙인다. 음성 shard는 그대로 두고 jsonl만 다시 쓴다.

train.jsonl의 방언 창에 "std"(구마다 표준어 텍스트, segs와 같은 순서), E2.jsonl에 "ref_std"를 넣는다.
창 번호(id의 #k)는 build_data.make_windows를 같은 방식으로 다시 돌려 맞추고, 방언 텍스트가 기존 segs와 같은지 확인한다.
사용: .venv/bin/python add_std.py --data data [--workers 24]
"""
import argparse, glob, json, os, re, zipfile
from multiprocessing import Pool

from build_data import DS, ROOT, dialect_items, make_windows


def zip_std(task):
    """라벨 zip 하나에서 필요한 파일들의 창별 표준어를 구한다. 반환 {창 id: [(방언, 표준어) 구마다]}."""
    lab, bases = task
    z, out = zipfile.ZipFile(lab), {}
    for m in z.namelist():
        base = os.path.basename(m)[:-5]
        if not m.endswith(".json") or base not in bases:
            continue
        ph, mute = dialect_items(json.loads(z.read(m)))
        for k, (_, _, segs, _, _) in enumerate(make_windows(ph, mute, 1e9)):  # dur은 창의 구 구성에 영향이 없다
            out[f"{base}#{k}"] = [(s[2], s[3]) for s in segs]
    return out


def write(path, rows):
    with open(path + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)  # 다른 프로세스가 읽는 중이어도 반쯤 쓴 파일을 보지 않게


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    d = os.path.join(ROOT, a.data)

    rows = [json.loads(l) for l in open(f"{d}/train.jsonl")]
    need = {r["id"].rsplit("#", 1)[0] for r in rows if r["src"] == "dialect"}
    labs = sorted(glob.glob(f"{DS}/139-2*/01-1*/Training/02*/*전라도*.zip"))
    std = {}
    with Pool(a.workers) as p:
        for o in p.imap_unordered(zip_std, [(l, need) for l in labs]):
            std.update(o)
    n = 0
    for r in rows:
        if r["src"] != "dialect":
            continue
        pairs = std[r["id"]]
        assert [p[0] for p in pairs] == [s[2] for s in r["segs"]], r["id"]  # 창 구성이 build_data 때와 같아야 한다
        r["std"] = [p[1] for p in pairs]
        n += sum(p[0] != p[1] for p in pairs)
    write(f"{d}/train.jsonl", rows)
    print(f"train.jsonl: 방언 창 {sum(r['src'] == 'dialect' for r in rows)}개에 std 추가, 표준어와 다른 구 {n}개")

    e2 = [json.loads(l) for l in open(f"{d}/E2.jsonl")]
    zs = {}
    for r in e2:
        lab = os.path.join(ROOT, r["zip"].replace("01.원천데이터", "02.라벨링데이터").replace("VS_", "VL_"))
        z = zs.setdefault(lab, zipfile.ZipFile(lab))
        m = next(x for x in z.namelist() if os.path.basename(x) == r["id"] + ".json")
        ph, _ = dialect_items(json.loads(z.read(m)))
        assert " ".join(p[2] for p in ph) == r["ref"], r["id"]
        r["ref_std"] = " ".join(p[3] for p in ph)
    write(f"{d}/E2.jsonl", e2)
    print(f"E2.jsonl: {len(e2)}개에 ref_std 추가, 표준어와 다른 파일 {sum(r['ref'] != r['ref_std'] for r in e2)}개")


if __name__ == "__main__":
    main()
