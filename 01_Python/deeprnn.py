                                                                                                                                               
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from cmodel import connectivity_mask

class DeepGWRNN(nn.Module):
    def __init__(self,d=8,classes=4,alpha=.3,beta=14,theta=.5):
        super().__init__();self.d=d;self.classes=classes;self.alpha=alpha;self.beta=beta;self.theta=theta
        mask=torch.tensor(connectivity_mask(d),dtype=torch.float32)
        self.register_buffer('mask',mask)
        self.W=nn.Parameter(torch.randn(6*d,6*d)*.1)
        self.input=nn.Linear(d,d,bias=False)
        self.report=nn.Linear(d,classes)
        self.value=nn.Linear(d,1)
        self.self_reader=nn.Linear(d,5)
    def step(self,x,u):
        d=self.d;B=x.shape[0];Wx=self.W*self.mask
        a=x.reshape(B,6,d).norm(dim=2)/d**.5
        gamma=torch.sigmoid(self.beta*(a-self.theta))
                                                               
        inp=x@Wx.T
        GW=sum(gamma[:,j,None]*(x[:,j*d:(j+1)*d]@Wx[2*d:3*d,j*d:(j+1)*d].T) for j in range(6))
        inp=torch.cat([inp[:,:2*d],GW,inp[:,3*d:]],dim=1)
        inp=torch.cat([inp[:,:d]+self.input(u),inp[:,d:]],dim=1)
        z=inp.reshape(B,6,d)
        regular=torch.tanh(z)
        bistable=.5*(torch.tanh(3*z+1.5)+torch.tanh(3*z-1.5))
        phi=torch.cat([regular[:,:1],bistable[:,1:3],regular[:,3:]],dim=1).flatten(start_dim=1)
        return (1-self.alpha)*x+self.alpha*phi
    def forward(self,sequence,ablate_gw=False):
        B,T,D=sequence.shape;x=torch.zeros(B,6*self.d,device=sequence.device)
        trajectories=[]
        for t in range(T):
            x=self.step(x,sequence[:,t,:])
            if ablate_gw:
                x=torch.cat([x[:,:2*self.d],torch.zeros_like(x[:,2*self.d:3*self.d]),x[:,3*self.d:]],dim=1)
            trajectories.append(x.reshape(B,6,self.d))
        zs=torch.stack(trajectories,dim=1)
        a=zs.norm(dim=-1)/self.d**.5
        out={'logits':self.report(zs[:,-1,5,:]),'value':self.value(zs[:,-1,4,:]).squeeze(-1),
             'self_pred':self.self_reader(zs[:,10:,3,:]),
             'self_target':torch.cat([a[:,10:,:3],a[:,10:,4:]],dim=-1).detach(),
             'states':zs}
        return out
    def loss(self,out,y,lambda_v=.5,lambda_s=1):
        reward=y.float()/max(1,self.classes-1)
        return F.cross_entropy(out['logits'],y)+lambda_v*F.mse_loss(out['value'],reward)+\
               lambda_s*F.mse_loss(out['self_pred'],out['self_target'])

def train_rnn(model,patterns,steps=800,batch=64,seed=100,lr=.003):
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    pat=np.asarray(patterns,dtype='float32')
    for _ in range(steps):
        y=rng.integers(0,len(pat),size=batch)
        seq=np.zeros((batch,24,model.d),dtype='float32')
        seq[:,10:15,:]=pat[y,None,:]*rng.uniform(0,1.5,size=(batch,1,1))
        seq+=rng.normal(0,.02,size=seq.shape).astype('float32')
        out=model(torch.from_numpy(seq));loss=model.loss(out,torch.tensor(y,dtype=torch.long))
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    return model
