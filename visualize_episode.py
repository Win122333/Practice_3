"""Сохраняет кадры с соответствующими командами суставов и захвата."""
import sys
import numpy as np
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv)>1 else 'dataset/demo/episode_0000.npz'
with np.load(path, allow_pickle=False) as episode:
    obs, actions = episode['obs'], episode['actions']
    dones, success = episode['dones'], episode['success'].item()
n = len(obs)
print('obs', obs.shape, obs.dtype, 'actions', actions.shape, 'success', success)
if not n or obs.shape != (n,84,84,3) or obs.dtype != np.uint8:
    raise ValueError('Ожидаются кадры RGB 84 × 84')
if actions.shape != (n,8) or not np.isfinite(actions).all():
    raise ValueError('Нужны восемь конечных команд на каждый кадр')
if dones.shape != (n,) or dones[:-1].any() or dones[-1] != 1:
    raise ValueError('Неверная разметка конца эпизода')
steps = np.linspace(0,n-1,min(4,n),dtype=int)
fig, axes = plt.subplots(1,len(steps),figsize=(3.5*len(steps),4.3),squeeze=False)
for ax,t in zip(axes[0],steps):
    ax.imshow(obs[t])
    ax.set_title(f'Шаг {t} · {t/20:.2f} с')
    ax.set_xticks([])
    ax.set_yticks([])
    label = '\n'.join(' '.join(f'{x:+.3f}' for x in row) for row in actions[t].reshape(2,4))
    ax.set_xlabel(label, family='monospace', fontsize=9)
    print(t, actions[t])
fig.tight_layout()
fig.savefig('episode_frames.png',dpi=160,bbox_inches='tight')
