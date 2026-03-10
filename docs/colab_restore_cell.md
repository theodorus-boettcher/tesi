# Restore Checkpoints from Drive

Paste this cell in Colab before the training loop (section 9) after a runtime restart:

```python
import shutil, os
from pathlib import Path

drive_dir = '/content/drive/MyDrive/tesi_experiments'
os.makedirs('experiments', exist_ok=True)

for item in sorted(os.listdir(drive_dir)):
    src = os.path.join(drive_dir, item)
    dst = os.path.join('experiments', item)
    if os.path.isdir(src) and not os.path.exists(dst):
        shutil.copytree(src, dst)
        print(f"Restored: {item}")
    elif os.path.isdir(src):
        print(f"Already exists: {item}")

print("\nRestored experiments:")
for d in sorted(os.listdir('experiments')):
    ckpt_dir = os.path.join('experiments', d, 'checkpoints')
    if os.path.isdir(ckpt_dir):
        files = os.listdir(ckpt_dir)
        has_best = 'best_model.pth' in files or 'router_best.pth' in files
        print(f"  {d}: {len(files)} checkpoints, best={'YES' if has_best else 'NO'}")
```
