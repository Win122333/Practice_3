from pathlib import Path
import sys
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

for name in sys.argv[1:]:
    root = Path('dataset') / name
    target = {'test_5':5,'eval':200,'train_1k':1000,'train_10k':10000}[name]
    for pattern in ['meta/info.json','meta/stats.json','data/**/*.parquet','videos/**/*.mp4']:
        if not any(root.glob(pattern)):
            raise FileNotFoundError(root / pattern)
    ds = LeRobotDataset(repo_id='local/practice3', root=root, video_backend='torchcodec')
    print(name, ds.meta.total_episodes, 'эпизодов,', len(ds), 'кадров, FPS', ds.meta.fps)
    assert ds.meta.total_episodes == target and len(ds) == ds.meta.total_frames and ds.meta.fps == 20
    for i in [0, len(ds)//2, len(ds)-1]:
        sample = ds[i]
        x = sample['observation.images.front']
        assert x.shape == (3,84,84) and x.dtype == torch.float32 and 0 <= x.min() <= x.max() <= 1
        for key in ['observation.state','action']:
            assert sample[key].shape == (8,) and sample[key].dtype == torch.float32
            assert torch.isfinite(sample[key]).all()
