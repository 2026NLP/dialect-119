"""Whisper 전라도 방언 full fine-tuning (ablation용). 끝나면 eval_long.py로 평가까지 한다.

사용 예(R1 기준 설정):
  .venv/bin/python train.py --out runs/R1 --ratio 0.5 --hours 150 --audio 8k_aug --timestamps 1 --prompt_p 0 --steps 900
  --steps 0 이면 학습 없이 기본 모델만 평가한다(R0).
"""
import argparse, json, math, os, random, re, time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_linear_schedule_with_warmup

from audio_aug import train_audio

ROOT = os.path.dirname(os.path.abspath(__file__))
PUNCT = re.compile(r"[.,?!…~·\"'“”‘’]")


def clean(t, strip_punct):
    t = PUNCT.sub(" ", t) if strip_punct else t
    return " ".join(t.split())


def select(rows, ratio, hours, seed):
    """방언 비율(ratio)과 총 시간(hours)에 맞게 창을 고른다. hours=0이면 방언 전체 + 비율에 맞는 119."""
    rng = random.Random(seed)
    d = [r for r in rows if r["src"] == "dialect"]
    c = [r for r in rows if r["src"] == "119"]
    rng.shuffle(d); rng.shuffle(c)

    def take(pool, h):
        out, s = [], 0.0
        for r in pool:
            if s >= h * 3600:
                break
            out.append(r); s += r["dur"]
        return out

    if hours:
        hd, hc = hours * ratio, hours * (1 - ratio)
    else:  # 전체: 방언을 다 쓰고 비율에 맞춰 119를 더한다
        hd = sum(r["dur"] for r in d) / 3600
        hc = hd * (1 - ratio) / ratio if ratio > 0 else sum(r["dur"] for r in c) / 3600
    out = take(d, hd) + take(c, hc)
    if hours and abs(sum(r["dur"] for r in out) / 3600 - hours) > 0.05 * hours:
        raise SystemExit(f"데이터 부족: {hours}시간 요청, {sum(r['dur'] for r in out) / 3600:.1f}시간 확보")
    return out


class Windows(Dataset):
    def __init__(self, rows, data_dir, proc, a, seed):
        self.rows, self.dir, self.fe, self.tok, self.a, self.seed = rows, data_dir, proc.feature_extractor, proc.tokenizer, a, seed
        t = self.tok.convert_tokens_to_ids
        self.sot, self.ko, self.tr, self.notime, self.prev, self.t0, self.trans = (
            t(x) for x in ["<|startoftranscript|>", "<|ko|>", "<|transcribe|>", "<|notimestamps|>", "<|startofprev|>", "<|0.00|>", "<|translate|>"])
        self.eot = self.tok.eos_token_id
        self.mm = {}

    def __len__(self):
        return len(self.rows)

    def enc(self, text):
        return self.tok.encode(" " + text, add_special_tokens=False)

    def __getitem__(self, i):
        r, a = self.rows[i], self.a
        rng = np.random.default_rng((self.seed, i, int(time.time() * 1e6) % 2**32))
        if r["shard"] not in self.mm:
            self.mm[r["shard"]] = np.memmap(os.path.join(self.dir, "shards", r["shard"]), dtype=np.int16, mode="r")
        x = self.mm[r["shard"]][r["off"]:r["off"] + r["n"]].astype(np.float32) / 32768
        x = train_audio(x, r["sr"], a.audio, rng)
        feat = self.fe(x, sampling_rate=16000, return_tensors="np").input_features[0]

        # 표준어 작업: <|translate|> 토큰이면 표준어를 정답으로 쓴다. 119는 표준어 라벨이 없어 들린 그대로(대부분 표준어)를 쓴다
        to_std = rng.random() < a.std_p
        texts = r["std"] if to_std and "std" in r else [s[2] for s in r["segs"]]
        body = [self.sot, self.ko, self.trans if to_std else self.tr]
        if a.timestamps:
            for (s, e, _), txt in zip(r["segs"], texts):
                body += [self.t0 + min(1500, round(s / 0.02))] + self.enc(clean(txt, a.strip_punct)) + [self.t0 + min(1500, round(e / 0.02))]
        else:
            body += [self.notime] + self.enc(clean(" ".join(texts), a.strip_punct))
        body += [self.eot]
        head = []
        keep = min(223, 447 - len(body))  # Whisper 프롬프트 최대 길이 223, 앞 문맥은 뒤쪽만 남긴다
        if r["prev"] and keep > 0 and rng.random() < a.prompt_p:
            head = [self.prev] + self.enc(clean(r["prev"], a.strip_punct))[-keep:]
        seq = head + body
        if len(seq) > 448:
            seq, head = body, []
        if len(seq) > 448:
            return None  # 전사가 너무 긴 창은 버린다(드묾)
        labels = seq[1:]
        labels = [-100] * len(head) + labels[len(head):]  # 프롬프트 부분은 손실에서 뺀다
        return feat, seq[:-1], labels


def collate(batch, pad):
    batch = [b for b in batch if b is not None]
    n = max(len(b[1]) for b in batch)
    feats = torch.tensor(np.stack([b[0] for b in batch]))
    dec = torch.full((len(batch), n), pad, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    for k, (_, d, l) in enumerate(batch):
        dec[k, :len(d)] = torch.tensor(d)
        lab[k, :len(l)] = torch.tensor(l)
    return feats, dec, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-large-v3")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratio", type=float, default=0.5, help="학습 데이터 중 방언 비율(1.0=방언만)")
    ap.add_argument("--hours", type=float, default=150, help="학습 데이터 총 시간, 0=전체")
    ap.add_argument("--audio", default="8k_aug", choices=["16k", "8k", "8k_aug"])
    ap.add_argument("--timestamps", type=int, default=1)
    ap.add_argument("--prompt_p", type=float, default=0.0, help="이전 문맥 프롬프트를 붙일 확률")
    ap.add_argument("--std_p", type=float, default=0.0, help="표준어 출력(<|translate|>)으로 학습할 확률, 나머지는 방언 그대로")
    ap.add_argument("--eval_std", type=int, default=0, help="1이면 표준어 출력 평가(eval_prompt*_std)도 한다")
    ap.add_argument("--std_sets", default="", help="표준어 출력 평가 세트, 비우면 --eval_sets와 같다")
    ap.add_argument("--strip_punct", type=int, default=1, help="정답에서 문장부호를 지운다(방언 라벨과 119 라벨의 형식 통일)")
    ap.add_argument("--steps", type=int, default=900, help="optimizer step 수, 0=학습 없이 평가만")
    ap.add_argument("--bs", type=int, default=16, help="micro batch")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=float, default=0.1, help="warmup 비율")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--grad_ckpt", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_sets", default="E1dev,E2,E4")
    ap.add_argument("--eval_prompt", default="0", help="평가 때 이전 문맥 사용: 0, 1, 또는 0,1(둘 다)")
    ap.add_argument("--eval_limit", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), ensure_ascii=False, indent=1)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = a.model

    if a.steps > 0:
        proc = WhisperProcessor.from_pretrained(a.model)
        data_dir = os.path.join(ROOT, a.data)
        rows = select([json.loads(l) for l in open(f"{data_dir}/train.jsonl")], a.ratio, a.hours, a.seed)
        h = {k: sum(r["dur"] for r in rows if r["src"] == k) / 3600 for k in ["dialect", "119"]}
        print(f"학습 창 {len(rows)}개: 방언 {h['dialect']:.1f}시간, 119 {h['119']:.1f}시간, "
              f"epoch당 step {len(rows) / (a.bs * a.accum):.0f}, 총 step {a.steps}", flush=True)
        json.dump({"windows": len(rows), "hours": h}, open(f"{a.out}/data.json", "w"))

        # transformers 5는 저장된 정밀도(fp16)로 불러오므로 fp32를 명시한다(학습은 fp32 가중치 + bf16 autocast)
        model = WhisperForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32, apply_spec_augment=True,
                                                                mask_time_prob=0.05).to(dev)
        model.config.forced_decoder_ids = None
        model.generation_config.forced_decoder_ids = None
        if a.grad_ckpt:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
        model.train()

        ds = Windows(rows, data_dir, proc, a, a.seed)
        pad = proc.tokenizer.eos_token_id
        dl = DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0,
                        collate_fn=lambda b: collate(b, pad), prefetch_factor=4 if a.workers else None)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, fused=dev == "cuda")
        sch = get_linear_schedule_with_warmup(opt, int(a.steps * a.warmup), a.steps)
        log = open(f"{a.out}/train_log.jsonl", "w")
        step, micro, seen, t0, run_loss = 0, 0, 0, time.time(), []
        it = iter(dl)
        while step < a.steps:
            try:
                feats, dec, lab = next(it)
            except StopIteration:
                it = iter(dl); continue
            feats, dec, lab = feats.to(dev), dec.to(dev), lab.to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = model(input_features=feats, decoder_input_ids=dec).logits
            loss = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), lab, ignore_index=-100)
            (loss / a.accum).backward()
            run_loss.append(loss.item()); micro += 1; seen += len(feats)
            if micro % a.accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 20 == 0 or step == a.steps:
                el = time.time() - t0
                rec = {"step": step, "loss": float(np.mean(run_loss)), "lr": sch.get_last_lr()[0], "samples_per_s": seen / el,
                       "elapsed_min": el / 60, "eta_min": el / step * (a.steps - step) / 60}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush(); run_loss = []
        model_dir = f"{a.out}/model"
        model.config.use_cache = True
        model.to(torch.bfloat16).save_pretrained(model_dir)
        proc.save_pretrained(model_dir)
        del model, opt
        if dev == "cuda":
            torch.cuda.empty_cache()

    from eval_long import evaluate
    for task in ["transcribe"] + ["translate"] * a.eval_std:
        for p in a.eval_prompt.split(","):
            sets = a.std_sets if task == "translate" and a.std_sets else a.eval_sets
            evaluate(model_dir, sets.split(","), f"{a.out}/eval_prompt{p}" + ("_std" if task == "translate" else ""), prompt=p == "1",
                     data=os.path.join(ROOT, a.data), limit=a.eval_limit, task=task)


if __name__ == "__main__":
    main()
