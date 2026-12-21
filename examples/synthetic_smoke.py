"""CPU-only engineering smoke test. No real data, checkpoints or model training."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import platform
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from cma import BinaryDescriptorAdapter, FinalD3BinaryAdapter
from lambda_mamba.data.envi_dataset import EnviScene, HyperspectralPatchDataset, compute_band_statistics
from lambda_mamba.data.corruptions import FixedGridSpectralCorruptionDataset
from lambda_mamba.models.ssrn_adapter import SSRN8Adapter

class SyntheticBackbone(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.features=nn.Linear(32,width)
        self.head=nn.Linear(width,4)
    def forward_features(self,x):return self.features(x.mean(dim=(-1,-2)))
    def classify_features(self,z):return self.head(z)
    def forward(self,x):return self.classify_features(self.forward_features(x))

def probe(model,x,wavelength,mask,expected_count):
    assert model.trainable_parameter_count()==expected_count
    assert torch.count_nonzero(model.adapter[-1].weight)==0
    assert torch.count_nonzero(model.adapter[-1].bias)==0
    model.train()
    assert not model.backbone.training
    assert all(not p.requires_grad for p in model.backbone.parameters())
    model.eval()
    with torch.no_grad():
        initial=model(x,mask,wavelength)
        base=model.backbone(x)
        assert torch.equal(initial,base)
        # Give the residual a nonzero output to exercise the binary multiplier.
        # These are disposable synthetic parameters, never stored model weights.
        model.adapter[-1].bias.fill_(0.25)
        logits,diag=model(x,mask,wavelength,return_diagnostics=True)
        assert torch.equal(logits[0],base[0])
        assert diag.gate.tolist()==[0.,1.]
        assert diag.adapter_output_norm[0].item()==0.
        assert diag.adapter_output_norm[1].item()>0.
        calls=[]
        hook=model.adapter.register_forward_pre_hook(lambda module,args:calls.append(len(args[0])))
        clean=torch.ones_like(mask)
        clean_logits=model(x,clean,wavelength)
        hook.remove()
        assert calls==[len(x)], 'Final CMA must calculate the residual even for complete input.'
        assert torch.equal(clean_logits,model.backbone(x))
    return {'status':'PASS','trainable_parameters':expected_count,'logit_shape':list(logits.shape),'clean_adapter_executed_rows':calls[0],'clean_exact_equal':True}

def run():
    torch.set_num_threads(1)
    torch.manual_seed(73)
    x=torch.randn(2,32,3,3)
    wavelength=torch.linspace(400.,900.,32).repeat(2,1)
    mask=torch.ones(2,32,dtype=torch.bool);mask[1,[0,1,5]]=False
    cases={}
    cm=BinaryDescriptorAdapter(SyntheticBackbone(64),'d3')
    assert torch.equal(cm.descriptor(mask,wavelength)[1],torch.tensor([3/32,2/32,2/32]))
    cases['CenterMamba_final_class_synthetic_backbone']=probe(cm,x,wavelength,mask,2176)
    cases['cross_final_F64_synthetic_backbone']=probe(FinalD3BinaryAdapter(SyntheticBackbone(64),64),x,wavelength,mask,2176)
    cases['cross_final_F24_synthetic_backbone']=probe(FinalD3BinaryAdapter(SyntheticBackbone(24),24),x,wavelength,mask,856)
    ssrn=FinalD3BinaryAdapter(SSRN8Adapter(num_bands=19,num_classes=4,patch_size=7),24)
    sx=torch.randn(2,19,7,7);sw=torch.linspace(400.,900.,19).repeat(2,1)
    sm=torch.ones(2,19,dtype=torch.bool);sm[1,[2,3]]=False
    cases['cross_final_real_SSRN_synthetic_input']=probe(ssrn,sx,sw,sm,856)
    rng=np.random.default_rng(73)
    scene=EnviScene(rng.normal(size=(5,5,32)).astype('float32'),np.ones((5,5),dtype='int64'),np.linspace(400,900,32,dtype='float32'),'synthetic','synthetic','generated in memory')
    coordinates=np.array([[1,1],[3,3]])
    mean,std=compute_band_statistics(scene.cube,coordinates)
    dataset=HyperspectralPatchDataset(scene,coordinates,patch_size=3,band_mean=mean,band_std=std,split_id='synthetic-smoke')
    corrupted=FixedGridSpectralCorruptionDataset(dataset,corruption='random_drop',severity=.3,seed=20260911)
    a,b=corrupted[0],corrupted[0]
    assert a['x'].shape==(32,3,3)
    assert torch.equal(a['x'],b['x']) and torch.equal(a['band_valid_mask'],b['band_valid_mask'])
    assert (~a['band_valid_mask']).any() and torch.all(a['x'][~a['band_valid_mask']]==0)
    cases['train_center_normalization_patch_fixed_grid_mask']={'status':'PASS','patch_shape':list(a['x'].shape),'deterministic_repeat':True,'normalized_missing_values_zero':True}
    return {'category':'Newly executed smoke-test results','protocol':'SYNTHETIC_ENGINEERING_SMOKE_V1','status':'PASS','python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','formal_experiments_executed':False,'cases':cases,'full_CenterMamba_and_SpectralFormer_backbones':'BLOCKED: external implementations not bundled; final adapter classes were exercised with synthetic backbones.'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path);a=p.parse_args()
    result=run();text=json.dumps(result,indent=2)+'\n'
    if a.output:
        if a.output.exists():raise FileExistsError(a.output)
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(text,encoding='utf-8')
    print(text,end='')
