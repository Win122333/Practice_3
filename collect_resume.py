"""Сбор успешных демонстраций с сохранением состояния RNG между частями."""
from pathlib import Path
import sys, os, shutil, time, tempfile, subprocess
import numpy as np

def gather(name, total, seed, storage):
    from collect_data import collect_episode, load_rl_policy, PandaPickCubeEnv, torch
    cache = storage/'parts_v1'/f'{name}_{seed}'
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)
    env = None
    parts = []
    attempts = 0
    start = time.monotonic()
    new = 0
    try:
        for end in range(100,total+1,100):
            path = cache/f'{end:04}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as saved:
                    rng.set_state(('MT19937',saved['keys'],int(saved['pos']),0,0.0))
                    attempts = int(saved['attempts'])
                print(name, 'восстановлено',end,'из',total)
            else:
                if env is None:
                    device = 'cuda' if torch.cuda.is_available() else 'cpu'
                    policy = load_rl_policy('checkpoints/rl_expert.pt',device)
                    env = PandaPickCubeEnv()
                episodes = []
                while len(episodes)<100:
                    obs,state,act,_,ok = collect_episode(env,policy,device,rng.randint(0,2**31))
                    attempts += 1
                    if not ok:
                        continue
                    episodes.append((obs,state,act))
                    new += 1
                    n = end-100+len(episodes)
                    if n%10==0:
                        left = (time.monotonic()-start)*(total-n)/new/60
                        print(f'{name} {n}/{total} ({n/total:.0%}), до конца симуляции ≈{left:.1f} мин')
                _,keys,pos,_,_ = rng.get_state()
                tmp = path.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.savez_compressed(f,keys=keys,pos=pos,attempts=attempts,
                        lengths=[len(e[0]) for e in episodes],
                        **{k:np.concatenate(v) for k,v in zip(('obs','state','act'),zip(*episodes))})
                tmp.replace(path)
                print('На Диск сохранено',end,'успешных эпизодов из',attempts,'попыток')
                del episodes
            parts.append(path)
    finally:
        if env is not None:
            env.close()
    return parts

def convert(parts,dest):
    from collect_data import LeRobotWriter
    writer = LeRobotWriter(str(dest))
    try:
        for path in parts:
            with np.load(path,allow_pickle=False) as f:
                arrays = [f[k] for k in ('obs','state','act')]
                lens = f['lengths']
                assert len(lens)==100 and all(len(a)==sum(lens) for a in arrays)
                i = 0
                for length in lens:
                    writer.add_episode(*(a[i:i+length] for a in arrays))
                    i += length
            print('LeRobot, записано эпизодов',int(path.stem))
    finally:
        writer.finalize()

def prepare(name,total,seed,storage):
    dest = Path('dataset')/name
    dest.parent.mkdir(exist_ok=True)
    archive = storage/(name+'.zip')
    legacy = storage.parent/'Practice_3'/archive.name
    source = archive if archive.exists() else legacy
    def verify():
        subprocess.run([sys.executable,'check_data.py',name],check=True)
    if dest.exists():
        try:
            verify()
        except subprocess.CalledProcessError:
            backup = dest.with_name(name+'_unchecked_'+str(time.time_ns()))
            dest.rename(backup)
            print('Предыдущая папка сохранена',backup)
    if not dest.exists():
        if source.exists():
            shutil.unpack_archive(str(source),'dataset')
        else:
            parts = gather(name,total,seed,storage)
            with tempfile.TemporaryDirectory(dir='dataset') as tmp:
                stage = Path(tmp)/name
                convert(parts,stage)
                stage.rename(dest)
        verify()
    if not source.exists():
        with tempfile.TemporaryDirectory() as tmp:
            z = shutil.make_archive(str(Path(tmp)/name),'zip','dataset',name)
            pending = archive.with_suffix('.tmp')
            shutil.copyfile(z,pending)
            pending.replace(archive)
    print(name,'готов')

if __name__=='__main__':
    root = Path(sys.argv[1])
    if not root.is_dir():
        raise FileNotFoundError('Сначала подключите Google Диск')
    for args in [('train_1k',1000,42),('eval',200,100)]:
        prepare(*args,root)
