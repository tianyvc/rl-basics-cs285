import numpy as np
import torch

def snapshot(module):
    return {name:p.detach().clone() for name,p in module.named_parameters()}

def changed(module,before):
    return any(not torch.equal(p.detach(),before[name])
               for name,p in module.named_parameters())

def check_all_finite(info):
    assert all(np.isfinite(float(value)) for value in info.values()),info

def gae_with_two_masks(reward,value,next_value,terminated,episode_end,gamma=.9,lam=.95):
    # 独立桥接函数：不是直接替换HW2现有接口。
    delta=reward+gamma*(1-terminated.astype(np.float32))*next_value-value
    out=np.zeros_like(reward,dtype=np.float32);carry=0.
    for t in reversed(range(len(reward))):
        carry=delta[t]+gamma*lam*(not episode_end[t])*carry
        out[t]=carry
    return out
# 时间截断：允许末状态bootstrap，但不接上下一episode的adv。
adv=gae_with_two_masks(np.array([1.,100.]),np.zeros(2),np.array([2.,0.]),
                      np.array([False,True]),np.array([True,True]))
np.testing.assert_allclose(adv,[2.8,100.])