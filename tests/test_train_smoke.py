"""End-to-end check of the training loop on CPU with a tiny model and random data."""
import json

import pytest

torch = pytest.importorskip('torch')

from unet.train import DEFAULTS, train


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 5, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


def fake_loader(n_batches, seed):
    g = torch.Generator().manual_seed(seed)
    return [(torch.rand(2, 3, 32, 32, generator=g), torch.randint(0, 5, (2, 32, 32), generator=g))
            for _ in range(n_batches)]


def test_train_saves_checkpoints_and_resumes(tmp_path):
    cfg = dict(DEFAULTS, run_name='smoke', max_epochs=2, amp=False, loss='ce_dice')
    cpu = torch.device('cpu')
    out = tmp_path / 'smoke'
    train(cfg, fake_loader(3, 0), fake_loader(1, 1), out, device=cpu, model=TinyNet())
    for name in ('config.json', 'history.json', 'last.pt', 'best.pt'):
        assert (out / name).exists(), name
    assert len(json.load(open(out / 'history.json'))) == 2

    cfg['max_epochs'] = 3                       # a rerun continues from the saved epoch
    result = train(cfg, fake_loader(3, 0), fake_loader(1, 1), out, device=cpu, model=TinyNet())
    assert [h['epoch'] for h in result['history']] == [0, 1, 2]
    assert 0.0 <= result['best'] <= 1.0
