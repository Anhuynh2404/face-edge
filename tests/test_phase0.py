import numpy as np
import pytest, torch, yaml
from pathlib import Path
from src.common.preprocess import rgb_to_nchw,l2_normalize,synthetic_inputs
from src.models.backbone import FaceEdge,ExportGraph,model_stats
cfg=yaml.safe_load(Path('configs/phase0.yaml').read_text())
torch.set_num_threads(1)

@pytest.mark.parametrize('name', ['S','M','L'])
def test_architecture(name):
    c=cfg['models'][name]; torch.manual_seed(cfg['seed']); m=FaceEdge(c).eval()
    x=torch.from_numpy(synthetic_inputs(c['input_size'],1,43)[0]); y=m(x)
    assert y.shape==(1,128) and torch.isfinite(y).all()
    torch.testing.assert_close(y.norm(dim=1),torch.ones(1))
    np.testing.assert_allclose(l2_normalize(ExportGraph(m)(x).detach().numpy()),y.detach().numpy()[0],atol=1e-6)
    p,mac=model_stats(m,c['input_size']); assert p<1_000_000 and mac<100_000_000

@pytest.mark.parametrize('name',['S','M','L'])
def test_random_reproducible(name):
    c=cfg['models'][name]; torch.manual_seed(42); a=FaceEdge(c); torch.manual_seed(42); b=FaceEdge(c)
    for x,y in zip(a.parameters(),b.parameters()): assert torch.equal(x,y)

def test_preprocess():
    x=np.array([[[0,127,255]]],dtype=np.uint8); y=rgb_to_nchw(x)
    assert y.shape==(1,3,1,1); np.testing.assert_allclose(y.flatten(),[-1,127/127.5-1,1],atol=1e-7)
    with pytest.raises(ValueError): rgb_to_nchw(x.astype(float))

@pytest.mark.parametrize('bad',[np.zeros(128),np.full(128,np.nan),np.ones(12)])
def test_bad_embedding(bad):
    with pytest.raises(ValueError): l2_normalize(bad)
