"""Training stopped half way and continued must give exactly the same weights as training without a stop (same device)."""
import os,tempfile,torch,net as N
if __name__=='__main__':
    a=(64,1,2); out=[]
    for cuts in((6,),(3,6)):
        d=tempfile.mkdtemp(); torch.manual_seed(5); net,ema=N.Net(*a).to(N.dev),N.Net(*a).to(N.dev); ema.load_state_dict(net.state_dict())
        sd={k:v.clone() for k,v in net.state_dict().items()}
        real=N.os.replace
        if len(cuts)==2:                                             # stop right after the save at step 3
            class Stop(Exception): pass
            def rep(x,y): real(x,y); raise Stop
            N.os.replace=rep
            try: N.train(net,ema,6,'B',8,2e-4,'t',d,5,3)
            except Stop: pass
            N.os.replace=real; net,ema=N.Net(*a).to(N.dev),N.Net(*a).to(N.dev)
        N.train(net,ema,6,'B',8,2e-4,'t',d,5,3); out.append(net.state_dict())
    m=max(float((out[0][k]-out[1][k]).abs().max()) for k in out[0]); print('device',N.dev,'largest weight difference after resume:',m); assert m<1e-6
