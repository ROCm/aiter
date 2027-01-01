"""TP4 BF16 projections. GPU mode needs the GPU lock."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
from proj_gate import ARMS, HERE, OUT, ROOT, SHAPES, build, cases, flyc, fx, layout

def protect():
    assert not any((ROOT/p).exists() for p in ("HALT","../HALT","locks/hold2"))
    assert os.environ.get("ROCR_VISIBLE_DEVICES")=="2" and os.environ.get("HIP_VISIBLE_DEVICES")=="0"
    with (ROOT/'locks/gpu2').open() as fd:
        try:
            fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        raise RuntimeError("GPU lock required")

def benchmark(shape,rows,a):
    import torch
    assert torch.cuda.device_count()==1
    props=torch.cuda.get_device_properties(0)
    assert props.gcnArchName.split(':')[0]=='gfx1250' and props.multi_processor_count==256
    n,k=SHAPES[shape]
    slots=max(6,1+math.ceil((512<<20)/(n*k*2)))
    assert (slots-1)*n*k*2>=512<<20
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.inference_mode():
        funs={hi:build(shape,hi,HERE/'proj_runtime'/str(os.getpid()),release=a.release)
              for hi in sorted({layout(shape,m)[0] for m in rows})}
        fx_stream=fx.Stream(stream.cuda_stream)
        torch.manual_seed(a.seed)
        w=torch.empty((slots,n,k),dtype=torch.bfloat16,device="cuda").normal_(std=.012)
        print("BF16",shape,n,k,"slots",slots,"intervening bytes",(slots-1)*n*k*2)
        for m in rows:
            hi,tile,grid=layout(shape,m)
            print("BEGIN",shape,m,hi,tile,grid,flush=True)
            fun= funs[hi]
            x=torch.empty((slots,m,k),dtype=torch.bfloat16,device="cuda").normal_()
            # Equal weight, input and output addresses for all three arms.
            guard=128
            buffer=torch.full((slots,m*n+2*guard),0x7fc1,dtype=torch.int16,device="cuda")
            out=buffer[:,guard:-guard].view(torch.bfloat16).view(slots,m,n)
            def invoke(arm,j):
                ptrs=[t[j].data_ptr() for t in (x,w,out)]
                assert all(p%16==0 for p in ptrs)
                args=[flyc.from_c_void_p(fx.BFloat16,p) for p in ptrs]
                fun[arm](*args,m,grid,fx_stream)
            def launch(arm):
                for j in range(slots):
                    invoke(arm,j)
            def guard_ok():
                assert (buffer[:,:guard]==0x7fc1).all().item() and (buffer[:,-guard:]==0x7fc1).all().item()
            launch('control')
            guard_ok()
            assert torch.isfinite(out).all().item()
            ref=buffer.clone()
            poison=ref.clone()
            poison[:,guard:-guard].bitwise_not_()
            def compare(arm):
                if torch.equal(buffer,ref):
                    return
                guard_ok()
                j=int((ref!=buffer).nonzero()[0,0].item())
                truth=x[j].double()@w[j].double().T
                for name,value in [('control',ref[j,guard:-guard].view(torch.bfloat16).view(m,n)),(arm,out[j])]:
                    delta=value.double()-truth
                    print('ERROR FP64',name,'slot',j,'max abs',delta.abs().max().item(),
                          'relative L2',(delta.norm()/truth.norm().clamp_min(1e-300)).item(),flush=True)
                raise AssertionError(f"{arm} mismatch at {shape} {m}")
            graphs={}
            for arm in ARMS:
                buffer.copy_(poison)
                launch(arm)
                compare(arm)
                graphs[arm]=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[arm],stream=stream):
                    launch(arm)
                buffer.copy_(poison)
                graphs[arm].replay()
                compare(arm)
            print("BITWISE",shape,m,"all arms",slots,"banks, guards",guard,"int16",flush=True)
            if a.stress:
                sticky=torch.zeros((),dtype=torch.bool,device="cuda")
                def step():
                    buffer[0].copy_(poison[0])
                    invoke('group',0)
                    sticky.logical_or_((buffer[0]!=ref[0]).any())
                step()
                assert not sticky.item()
                verify=torch.cuda.CUDAGraph()
                with torch.cuda.graph(verify,stream=stream): step()
                for _ in range(a.stress): verify.replay()
                assert not sticky.item()
                compare("group")
                print("STRESS",shape,m,a.stress,"every replay exact, group bank 0",flush=True)
            for arm in ARMS: graphs[arm].replay()
            stream.synchronize()
            values={arm:[] for arm in ARMS}
            for rep in range(a.rounds):
                for order in (ARMS,tuple(reversed(ARMS))):
                    for arm in order:
                        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        begin.record()
                        for _ in range(a.repeat): graphs[arm].replay()
                        end.record()
                        end.synchronize()
                        values[arm].append(begin.elapsed_time(end)*1000/(a.repeat*slots))
                        compare(arm)
            roof=max(2.,2*(n*k+m*(n+k))/17e6,2*m*n*k/3506e6)
            ordered={arm:[round(statistics.median(v[t::2]),4) for t in range(2)] for arm,v in values.items()}
            times={arm:round(statistics.mean(v),4) for arm,v in ordered.items()}
            print("MEASURED",json.dumps(dict(shape=shape,rows=m,n=n,k=k,tile=tile,workgroups=grid,
                    us=times,orders=ordered,roof_us=round(roof,4),eff_pct={arm:round(100*roof/t,2)
                    for arm,t in times.items()},samples_us=values)),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("shape",choices=SHAPES)
    parser.add_argument("rows",nargs="+",type=int)
    parser.add_argument("--cpu-test",action="store_true")
    parser.add_argument("--release",choices=["standalone","joint"])
    parser.add_argument("--rounds",type=int,default=7)
    parser.add_argument("--repeat",type=int,default=12)
    parser.add_argument("--seed",type=int,default=1310)
    parser.add_argument("--stress",type=int,default=0)
    a=parser.parse_args()
    assert a.rounds>0 and a.repeat>0 and a.stress>=0
    print("SOURCE",a.release or "probe",flush=True)
    if a.cpu_test:
        assert not any(Path(p).exists() for p in ("/dev/kfd","/dev/dri"))
        for hi in sorted({layout(a.shape,m)[0] for m in a.rows}):
            build(a.shape,hi,Path('/work/proj_dry') if Path('/work/proj').exists() else HERE/'proj_dry',release=a.release)
    else:
        protect()
        benchmark(a.shape,a.rows,a)
