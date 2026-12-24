"""Обучение BC-модели (CNN + MLP) на LeRobotDataset v3.0.

Запуск:
    python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_1k --epochs 100 --batch_size 64 --lr 1e-4
    python3 train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval --exp_name bc_10k --epochs 100 --batch_size 64 --lr 1e-4
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from model import BCPolicy


def train_step(model, optimizer, obs_batch, action_batch):
    """Минимизируем среднюю ошибку по батчу и восьми компонентам действия."""
    optimizer.zero_grad()
    prediction = model(obs_batch)
    loss = torch.nn.functional.mse_loss(prediction, action_batch)
    loss.backward()
    optimizer.step()
    return loss.item()


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение BC-модели")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--train_dir", type=str, required=True,
                        help="Корень тренировочного LeRobotDataset")
    parser.add_argument("--eval_dir", type=str, required=True,
                        help="Корень eval LeRobotDataset")
    parser.add_argument("--exp_name", type=str, required=True,
                        help="Название эксперимента (bc_1k, bc_10k)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class EpisodeDataset(Dataset):
    def __init__(self, data_dir):
        import cv2, json, pyarrow.parquet as pq
        from pathlib import Path
        root=Path(data_dir)
        meta=json.loads((root/'meta/info.json').read_text())
        n=meta['total_frames']
        assert meta['fps']==20 and meta['total_episodes']=={'eval':200,'train_1k':1000}[root.name]
        video,=(root/'videos/observation.images.front').rglob('*.mp4')
        data,=(root/'data').rglob('*.parquet')
        table=pq.read_table(data,columns=['index','action','episode_index','frame_index'])
        assert len(table)==n and np.array_equal(table['index'].to_numpy(),np.arange(n))
        ep=table['episode_index'].to_numpy()
        frame=table['frame_index'].to_numpy()
        assert ep[0]==0 and frame[0]==0 and ep[-1]+1==meta['total_episodes']
        assert np.isin(np.diff(ep),[0,1]).all()
        assert np.array_equal(frame[1:],np.where(np.diff(ep)==0,frame[:-1]+1,0))
        self.actions=torch.tensor(table['action'].to_pylist(),dtype=torch.float32)
        assert self.actions.shape==(n,8) and torch.isfinite(self.actions).all()
        self.images=np.empty((n,84,84,3),dtype=np.uint8)
        cap=cv2.VideoCapture(str(video))
        try:
            assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-20)<0.01
            for i in range(n):
                ok,img=cap.read()
                if not ok or img.shape!=(84,84,3): raise ValueError(f'Ошибка кадра {i}')
                self.images[i]=img[:,:,::-1]
            assert not cap.read()[0], 'Лишние кадры в видео'
        finally:
            cap.release()
        print(root.name,n,'кадров проверено')
    def __len__(self):
        return len(self.actions)
    def __getitem__(self,i):
        return torch.from_numpy(self.images[i]).permute(2,0,1).float().div_(255),self.actions[i]


def evaluate(model, eval_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for obs, actions in eval_loader:
            obs, actions = obs.to(device), actions.to(device)
            pred = model(obs)
            loss = criterion(pred, actions)
            total_loss += loss.item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_dataset = EpisodeDataset(args.train_dir)
    eval_dataset = EpisodeDataset(args.eval_dir)

    pin = (device == "cuda")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, drop_last=True,
    )
    eval_loader = DataLoader(
        eval_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
    )

    model = BCPolicy(action_dim=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    log_dir = os.path.join("logs", args.exp_name)
    ckpt_dir = os.path.join("logs", args.exp_name, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    def save(name, payload):
        path = os.path.join(ckpt_dir, name)
        torch.save(payload, path + ".tmp")
        os.replace(path + ".tmp", path)

    start, best_eval_loss, best_epoch = 1, float("inf"), 0
    for name in ("last.pt", "best.pt", "progress.pt"):
        path = os.path.join(ckpt_dir, name)
        if not os.path.isfile(path):
            continue
        if not args.resume:
            raise FileExistsError("Для продолжения добавьте --resume")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if name == "best.pt":
            best_eval_loss, best_epoch = ck["eval_loss"], ck["epoch"]
        if ck["epoch"] >= start:
            start = ck["epoch"] + 1
            model.load_state_dict(ck["model_state_dict"])
            optimizer.load_state_dict(ck["optimizer_state_dict"])
            if "rng" in ck:
                torch.set_rng_state(ck["rng"])
        del ck
    if start > args.epochs and os.path.isfile(os.path.join(ckpt_dir, "last.pt")):
        print("Обучение уже завершено")
        return
    if start <= 1: raise RuntimeError("Нет сохранения")
    print("Продолжаю с эпохи",start)
    writer = SummaryWriter(log_dir=log_dir, purge_step=start if start>1 else None)

    print(f"\nОбучение: {args.exp_name}")
    print(f"  Train: {len(train_dataset)} steps | Eval: {len(eval_dataset)} steps")
    print(f"  Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print()

    for epoch in range(start, args.epochs + 1):
        t0 = time.time()

        model.train()
        train_loss_sum = 0.0
        n_batches = 0
        for obs, actions in train_loader:
            obs, actions = obs.to(device), actions.to(device)
            loss_value = train_step(model, optimizer, obs, actions)
            train_loss_sum += loss_value
            n_batches += 1

        train_loss = train_loss_sum / max(n_batches, 1)
        eval_loss = evaluate(model, eval_loader, criterion, device)

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("eval/loss", eval_loss, epoch)

        snapshot = dict(epoch=epoch, model_state_dict=model.state_dict(),
                        optimizer_state_dict=optimizer.state_dict(), rng=torch.get_rng_state(),
                        train_loss=train_loss, eval_loss=eval_loss)
        writer.flush()
        if eval_loss < best_eval_loss:
            best_eval_loss, best_epoch = eval_loss, epoch
            save("best.pt", snapshot)
        elif epoch < args.epochs:
            save("progress.pt", snapshot)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train_loss: {train_loss:.4f} | eval_loss: {eval_loss:.4f} | "
              f"{elapsed:.0f}s")

    if start <= args.epochs:
        save("last.pt", snapshot)
    else:
        save("last.pt", torch.load(os.path.join(ckpt_dir, "best.pt"), map_location="cpu", weights_only=True))

    writer.close()

    print()
    print(f"Checkpoint saved: {ckpt_dir}/last.pt")
    print(f"Best checkpoint: {ckpt_dir}/best.pt (epoch {best_epoch}, eval_loss={best_eval_loss:.4f})")


if __name__ == "__main__":
    main()
