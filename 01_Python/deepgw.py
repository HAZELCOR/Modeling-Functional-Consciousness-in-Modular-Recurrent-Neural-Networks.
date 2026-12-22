                                                                                                                                                                                                                                                                                 
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class DeepGWNet(nn.Module):
    def __init__(self,input_size:int=16,width:int=16,classes:int=4,beta:float=14.,theta:float=.5):
        super().__init__()
        self.width=width;self.beta=beta;self.theta=theta
        self.p1=nn.Linear(input_size,width);self.p2=nn.Linear(width,width)
        self.memory=nn.Linear(width,width)
        self.gp=nn.Linear(width,width,bias=False);self.gm=nn.Linear(width,width,bias=True)
        self.eval_mod=nn.Linear(width*2,width)
        self.action=nn.Linear(width,width)
        self.report=nn.Linear(width,classes)
        self.self_mod=nn.Linear(width*4,width)
        self.self_reader=nn.Linear(width,5)
        self.reward=nn.Linear(width,1)

    def forward(self,x,ablate_gw:bool=False):
        hP=torch.tanh(self.p2(torch.tanh(self.p1(x))))
        hM=torch.tanh(self.memory(hP))
        aP=hP.norm(dim=1)/self.width**.5;aM=hM.norm(dim=1)/self.width**.5
        gP=torch.sigmoid(self.beta*(aP-self.theta))
        gM=torch.sigmoid(self.beta*(aM-self.theta))
        hG=torch.tanh(gP[:,None]*self.gp(hP)+gM[:,None]*self.gm(hM))
        if ablate_gw:hG=torch.zeros_like(hG)
        hE=torch.tanh(self.eval_mod(torch.cat([hG,hM],dim=1)))
        hA=torch.tanh(self.action(hG))
        logits=self.report(hA)
        hY=torch.tanh(self.self_mod(torch.cat([hP,hM,hG,hE],dim=1)))
        hs=torch.stack([hP,hM,hG,hY,hE,hA],dim=1)
        profiles=torch.stack([z.norm(dim=-1)/(self.width**.5) for z in (hP,hM,hG,hE,hA)],dim=-1)
        return {'logits':logits,'values':self.reward(hE).squeeze(-1),
                'self_preds':self.self_reader(hY),'self_targets':profiles.detach(),
                'states':hs}

    def loss(self,output,y,lambda_v=.5,lambda_s=1.):
        values=y.float()/max(1,self.report.out_features-1)                                     
        return F.cross_entropy(output['logits'],y)+lambda_v*F.mse_loss(output['values'],values)+\
               lambda_s*F.mse_loss(output['self_preds'],output['self_targets'])


def train_static(model:DeepGWNet,X,y,*,steps:int=1500,lr:float=.003,batch:int=128,seed:int=0,log_interval:int=0):
    torch.manual_seed(seed);np.random.seed(seed)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    X=torch.as_tensor(X,dtype=torch.float32)
    y=torch.as_tensor(y,dtype=torch.long)
    N=len(X);gen=torch.Generator().manual_seed(seed+500)
    model.train()
    for step in range(steps):
        inds=torch.randint(0,N,(min(batch,N),),generator=gen)
        batchx=X[inds];label=y[inds]
                                                                                        
        amplitude=torch.rand(len(inds),1,generator=gen)*1.5
        noise=torch.randn(batchx.shape,generator=gen)*.5 if X.shape[1]==64 else torch.randn(batchx.shape,generator=gen)*.05
        output=model(batchx*amplitude+noise)
        loss=model.loss(output,label)
        optimizer.zero_grad();loss.backward();optimizer.step()
        if log_interval and (step+1)%log_interval==0:print(step+1,float(loss.detach()))
    return model


def prepare_task(task='patterns',seed=100):
    if task=='digits':
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split
        digits=load_digits();X=(digits.data.astype('float32')/16.)*2-1;y=digits.target
        a,b=train_test_split(np.arange(len(y)),train_size=.70,random_state=seed,stratify=y)
        return X[a],y[a],X[b],y[b],32,10
    if task=='patterns':
        rng=np.random.default_rng(seed)
        patterns=rng.choice([-1.,1.],size=(4,16)).astype('float32')
        labels=rng.integers(0,4,size=4000);X=patterns[labels]
        return X[:3000],labels[:3000],X[3000:],labels[3000:],16,4
    raise ValueError(task)


def eval_static(model,X,y,noise_sd=.05,seed=0,ablate_gw=False):
    from cmodel import ModelConfig,gaussian_integration,aggregate
    from sklearn.linear_model import Ridge
    rng=np.random.default_rng(seed)
    X=np.asarray(X,dtype='float32'); y=np.asarray(y)
    noise=rng.normal(0,noise_sd,size=X.shape).astype('float32')
    with torch.no_grad():
        out1=model(torch.as_tensor(X+noise),ablate_gw=ablate_gw)
        out2=model(torch.as_tensor(X+rng.normal(0,noise_sd,size=X.shape).astype('float32')),ablate_gw=ablate_gw)
    states=out1['states'].numpy();B,n,d=states.shape
    z=np.stack([states,out2['states'].numpy()],axis=1)            
    integ=gaussian_integration(z,ModelConfig(d=d))
    acts=np.linalg.norm(z,axis=-1)/d**.5
    from scipy.special import expit
    g=expit(14*(acts[:,:,2]-.5))*np.mean(expit(14*(np.delete(acts,2,axis=-1)-.5)),axis=-1)
    c2=float(np.mean(g))
    indices=rng.permutation(B);a=indices[:B//2];b=indices[B//2:]
    sm=z[:,:,3,:];target=np.delete(acts,3,axis=-1)
    reg=Ridge(alpha=1.).fit(sm[a].reshape(-1,d),target[a].reshape(-1,5))
    yh=reg.predict(sm[b].reshape(-1,d));yt=target[b].reshape(-1,5)
    sst=np.sum((yt-yt.mean(axis=0))**2,axis=0)
    c3=float(np.clip(np.mean(1-np.sum((yt-yh)**2,axis=0)/np.maximum(sst,1e-12)),0,1))
    pos=[];neg=[]
                                                                                           
    state_map={model.memory:states[:,0,:],model.gp:states[:,0,:],model.gm:states[:,1,:],
               model.action:states[:,2,:],model.report:states[:,5,:],model.reward:states[:,4,:]}
    for layer,x in state_map.items():
        w=layer.weight.detach().numpy(); pos.append(np.abs(x@np.maximum(w,0).T).mean());neg.append(np.abs(x@np.maximum(-w,0).T).mean())
    aE=float(np.mean(pos));aI=float(np.mean(neg));c4=float(4*aE*aI/(aE+aI)**2) if (aE+aI)>0 else 0.
    gw1=z[:,0,2,:];gw2=z[:,1,2,:];weight=np.linalg.norm(gw2,axis=1)/np.sqrt(d)
    sims=np.maximum(0,np.sum(gw1*gw2,axis=1)/(np.linalg.norm(gw1,axis=1)*np.linalg.norm(gw2,axis=1)+1e-12))
    c5=float(np.dot(weight,sims)/max(weight.sum(),1e-12))
    ck=np.array([integ['c1'],c2,c3,c4,c5])
    acc=float(np.mean(out1['logits'].argmax(dim=-1).numpy()==y))
    return {'accuracy':acc,'phi':integ['phi'],'c1':ck[0],'c2':ck[1],
            'c3':ck[2],'c4':ck[3],'c5':ck[4],'C':aggregate(ck),
            'Cg':aggregate(ck,'geometric')}


def prune_model(model,fraction):
    import torch.nn.utils.prune as prune
    for m in model.modules():
        if isinstance(m,nn.Linear):prune.l1_unstructured(m,'weight',amount=fraction)
    return model


def quantize_model_weights(model,bits):
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m,nn.Linear):
                w=m.weight
                mx=w.abs().max().item()
                if mx:
                    step=mx/(2**(bits-1)-1)
                    w.copy_(torch.round(w/step)*step)
    return model
