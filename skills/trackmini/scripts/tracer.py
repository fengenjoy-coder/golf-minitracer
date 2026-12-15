import argparse
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from delivery import can_flatten, deliver, probe
from landing import marked_segments, through_guides
cv.setNumThreads(4)

def features(g):
    h,w=g.shape
    s=min(1,960/max(h,w))
    small=cv.resize(g,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
    mask=np.zeros_like(small)
    mask[:int(.68*h*s)]=255
    k,d=cv.SIFT_create(1300,contrastThreshold=.018).detectAndCompute(small,mask)
    if d is None: raise ValueError('缺少背景纹理')
    return np.float32([p.pt for p in k])/s,d

def camera(ref,g):
    a,b=ref
    c,d=features(g)
    pairs=[(m.queryIdx,m.trainIdx) for pair in cv.BFMatcher().knnMatch(b,d,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.74*n.distance]
    if len(pairs)<8: raise ValueError('背景匹配不足')
    i,j=np.array(pairs).T
    M,inliers=cv.estimateAffinePartial2D(a[i],c[j],ransacReprojThreshold=max(g.shape)*.002)
    if M is None or inliers.sum()<8: raise ValueError('无法锁定背景')
    return M

def motion(prev,current,pin):
    # Both images have already been de-zoomed. Estimate only residual motion.
    h,w=current.shape
    mask=np.zeros_like(current)
    x,y=np.rint(pin).astype(int)
    r=round(min(h,w)*.38)
    cv.rectangle(mask,(x-r,y-r),(x+r,y+round(.09*h)),255,-1)
    cv.rectangle(mask,(x-30,y-round(.10*h)),(x+30,y),0,-1)
    p=cv.goodFeaturesToTrack(prev,420,.009,14,mask=mask,blockSize=5)
    if p is None or len(p)<16:return None
    opt=dict(winSize=(25,25),maxLevel=2)
    q,ok,_=cv.calcOpticalFlowPyrLK(prev,current,p,None,**opt)
    back,good,_=cv.calcOpticalFlowPyrLK(current,prev,q,None,**opt)
    keep=((ok*good).ravel()>0)&(np.linalg.norm((back-p)[:,0],axis=1)<.55)
    if keep.sum()<16:return None
    m,inliers=cv.estimateAffinePartial2D(p[keep],q[keep],ransacReprojThreshold=1.25,refineIters=15)
    if m is None or inliers.sum()<15:return None
    return np.vstack([m,[0.,0.,1.]])

def stabilize(matrices,residuals,fps):
    # Reconcile incremental LK with absolute SIFT. Filter only the drift,
    # leaving genuine camera shake and fast zoom synchronized with the scene.
    track=np.eye(3)
    history=[]
    for step in residuals:
        if step is not None:track=step@track
        history.append(track)
    history=np.array(history)
    t=np.arange(len(history))
    weights=np.exp(-.5*((t[:,None]-t)/max(2,fps*.16))**2)
    weights/=weights.sum(axis=1,keepdims=True)
    baseline=np.einsum('ij,jkl->ikl',weights,history)
    return np.array(matrices)@history@np.linalg.inv(baseline)

def warp(g,M):
    return cv.warpAffine(g,M,g.shape[::-1],flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REPLICATE)

def transform(m,p):
    return np.asarray(p)@m[:,:2].T+m[:,2]

def snap(g,b,p,r):
    x,y=np.rint(p).astype(int)
    X,Y=max(0,x-r),max(0,y-r)
    if X>=g.shape[1] or Y>=g.shape[0] or x+r<0 or y+r<0:return p,0
    roi=np.s_[Y:y+r+1,X:x+r+1]
    a=g[roi]
    delta=cv.GaussianBlur(cv.subtract(a,b[roi]),(3,3),0)
    yy,xx=np.indices(a.shape)
    dist=((xx+X-x)**2+(yy+Y-y)**2)/r**2
    score=delta.astype(float)*np.minimum(1,a/170.)-85*dist
    j,i=np.unravel_index(score.argmax(),score.shape)
    if score[j,i]<36:return p,0
    weights=np.maximum(delta.astype(float)-delta[j,i]*.48,0)*(((xx-i)**2+(yy-j)**2)<16)
    return np.array([X+np.average(xx,weights=weights),Y+np.average(yy,weights=weights)]),1

def smooth(t,ts,pts,weights,r):
    u=(ts-t)/r
    w=np.exp(-u*u)*weights
    A=np.stack([np.ones_like(u),u,u*u,u**3],axis=1)
    return np.linalg.lstsq(A*w[:,None],pts*w[:,None],rcond=None)[0][0]

def style(path,hand,thresholds):
    span=np.ptp(path[:,1])
    bend=(path[-1,0]-path[len(path)//3,0])/max(span,1)
    if hand=='L':bend=-bend
    a,b=thresholds
    return ('STRAIGHT' if abs(bend)<a else ('FADE' if bend>0 else 'DRAW') if abs(bend)<b else ('SLICE' if bend>0 else 'HOOK')),float(bend)

def curves(path,k):
    # Fit one perspective arc. Keep both endpoints exact, project time samples
    # onto it so screen speed follows the observed ball.
    t=np.linspace(0,1,len(path))
    grid=np.linspace(0,1,4097)
    def arc(u,d,amp):
        return path[0]+u[:,None]*(path[-1]-path[0])+(u*(1-u)/(1+d*u))[:,None]*amp
    best=np.inf
    for d in np.linspace(0,40,81):
        q=t*(1-t)/(1+d*t)
        amp=q@(path-arc(t,d,0))/(q@q)
        error=np.linalg.norm(path-arc(t,d,amp),axis=1)
        if np.mean(error)<best:
            best=np.mean(error)
            model=arc(grid,d,amp)
    # Monotone closest points along the fitted arc
    ix=np.array([np.argmin(np.sum((model-p)**2,axis=1)) for p in path])
    # Correct broad lateral bias without introducing local bends.
    def basis(t):
        return (t*(1-t))[:,None]*np.stack([np.ones_like(t),t,t*t],axis=1)
    u=np.log1p(12*grid)/np.log(13)
    B=basis(u)
    coeff=np.linalg.lstsq(B[ix],path[:,0]-model[ix,0],rcond=None)[0]
    trial=model.copy()
    trial[:,0]+=np.sum(B*coeff,axis=1)
    v=np.diff(trial,axis=0)
    cross=v[:-1,0]*v[1:,1]-v[:-1,1]*v[1:,0]
    if np.all(cross>=0) or np.all(cross<=0):
        model=trial
        ix=np.array([np.argmin(np.sum((model-p)**2,axis=1)) for p in path])
    # Align the fitted apex before projecting samples. Otherwise a point
    # below the summit can switch branches and skip the whole crown.
    peak=int(np.argmin(path[:,1]))
    top=int(np.argmin(model[:,1]))
    if 0<peak<len(t)-1 and 0<top<len(grid)-1:
        width=min(grid[top],1-grid[top])*.84
        d=np.minimum(1,np.abs(grid-grid[top])/width)
        envelope=(1-d*d)**3
        model+=envelope[:,None]*(path[peak]-model[top])
        ix=np.array([np.argmin(np.sum((model-p)**2,axis=1)) for p in path])
        # Smooth the time parameter across the turn, with a continuously
        # tapered transition back to observed speed on both sides.
        span=max(3,round(.095*len(t)))
        offset=(np.arange(len(t))-peak)/span
        local=np.abs(offset)<=1
        timing=np.polyfit(offset[local],ix[local],2)
        rate=np.polyval(timing,offset)
        mix=np.clip(2-2*np.abs(offset),0,1)
        mix=mix*mix*(3-2*mix)
        if np.all(np.diff(rate[local])>0):
            ix=np.rint((1-mix)*ix+mix*rate).clip(0,len(grid)-1).astype(int)
    ix[0],ix[-1]=0,len(grid)-1
    ix=np.maximum.accumulate(ix)
    g=grid*(1+k)/(1+k*grid)
    mid=(path[0]+path[-1])/2
    control=mid.copy()
    control[0]+=2*(model[len(grid)//3,0]-mid[0])
    control[1]=path[-1,1]+.16*(path[0,1]-path[-1,1])
    ground=(1-g[:,None])**2*path[0]+2*(g*(1-g))[:,None]*control+g[:,None]**2*path[-1]
    return model,ground,ix

def ribbon(f,m,points,end,z,widths,opacity,color):
    if end<=0:return
    # Subpixel edges and a continuous taper, independent of reveal time.
    stride = 1 if len(points)<500 else 6
    ids=np.unique(np.r_[np.arange(0,end,stride),end])
    p=transform(m,points[ids])
    tangent=np.gradient(p,axis=0)
    normal=tangent[:,::-1]*[-1,1]/np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-8)
    u=ids/(len(points)-1)
    u=np.log1p(12*u)/np.log(13)
    radius=z*.5*(widths[0]+(widths[1]-widths[0])*u)
    a=np.rint(255*(opacity[0]+(opacity[1]-opacity[0])*u))
    offset=normal*radius[:,None]
    h,w=f.shape[:2]
    x,y=np.maximum(0,np.floor(p.min(0)-radius.max()-3)).astype(int)
    X,Y=np.minimum([w,h],np.ceil(p.max(0)+radius.max()+3)).astype(int)
    if X<=x or Y<=y:return
    mask=np.zeros(((Y-y)*3,(X-x)*3),np.uint8)
    sides=np.rint((np.stack([p-offset,p+offset],axis=1)-[x,y])*3).astype(np.int32)
    quads=np.concatenate([sides[:-1],sides[1:,::-1]],axis=1)
    for poly,v in zip(quads,a):
        cv.fillConvexPoly(mask,poly,int(v))
    alpha=cv.resize(mask,(X-x,Y-y),interpolation=cv.INTER_AREA)
    roi=f[y:Y,x:X]
    yy,xx=np.nonzero(alpha)
    v=alpha[yy,xx,None].astype(np.float32)/255
    roi[yy,xx]=roi[yy,xx]*(1-v)+np.float32(color)*v

def bounce_arc(path,options,fps):
    # Screen-space simulation in the same reference frame as the carry.
    scale=max(1,np.ptp(path[:,1]))
    dx=path[-1,0]-path[round(.84*(len(path)-1)),0]
    delta=np.array([options.get('dx',dx),options.get('dy',-.004*scale)])
    height=options.get('height',.011*scale)
    n=max(0,round(fps*options.get('seconds',.67)))
    if not n:return []
    t=np.linspace(0,1,241)
    segments=[]
    point=path[-1]
    for name,count,ratio,h in [
        ('bounce_1',n,1,height),
        ('bounce_2',round(fps*options.get('second_seconds',.37)),options.get('second_ratio',.5),options.get('second_height',height*.37)),
        ('roll',round(fps*options.get('roll_seconds',1.4)),options.get('roll_ratio',.79),0)]:
        if count<=0:continue
        distance=t*(2-t) if name=='roll' else t
        arc=point+distance[:,None]*delta*ratio
        arc[:,1]-=4*h*t*(1-t)
        segments.append((name,count,arc))
        point=arc[-1]
    return segments

def steps(segments,elapsed):
    for name,count,arc in segments:
        if elapsed<0:break
        yield name,arc,round(min(1,elapsed/count)*(len(arc)-1))
        elapsed-=count

def draw(f,m,air,ground,pin,end,fade,segments,elapsed,opacity,fps,ball_only=False):
    h,w=f.shape[:2]
    z=min(h,w)/1286*np.linalg.norm(m[0,:2])
    if not ball_only:
        ribbon(f,m,ground,end,z,(13,4.5),(.24,.71),(10,19,17))
        before=f.copy() if fade<1 else None
        x,y=np.rint(transform(m,pin)).astype(int)
        for width,color in [(4,(65,36,9)),(2,(255,242,185))]:
            cv.ellipse(f,(x,y),(round(23*z),round(6*z)),0,0,360,color,max(1,round(width*z)),cv.LINE_AA)
        u,v=x-round(65*z),y-round(108*z)
        cv.polylines(f,[np.int32([[x-9*z,y-10*z],[u,v],[u-24*z,v]])],False,(255,234,157),max(1,round(2*z)),cv.LINE_AA)
        cv.rectangle(f,(u-round(98*z),v-round(21*z)),(u-round(23*z),v+round(21*z)),(66,33,4),-1)
        cv.putText(f,'PIN',(u-round(85*z),v+round(9*z)),cv.FONT_HERSHEY_DUPLEX,.77*z,(255,255,255),max(1,round(z*1.6)),cv.LINE_AA)
        if before is not None:cv.addWeighted(f,fade,before,1-fade,0,f)
    if end<=0:return
    if ball_only:
        ribbon(f,m,air,end,z,(17,4),(.97,.88),(190,99,23))
    else:
        ribbon(f,m,air,end,z,(25,9),(.46,.99),(101,0,247))
    point=air[end]
    radius=6
    alpha=1.
    if segments and elapsed>0:
        # Blend the finished stroke and outline together at half opacity.
        under=f.copy()
        for name,arc,j in steps(segments,elapsed):
            if ball_only:
                widths = (3.9, 2.6) if name=='bounce_1' else (2.6, 1.9)
                if name=='roll':
                    widths = (1.9, 1.2)
                ribbon(f,m,arc,j,z,widths,(.97,.91),(190,99,23))
            elif name=='roll':
                ribbon(f,m,arc,j,z,(2.7,1.6),(.36,.22),(49,60,27))
            else:
                factor=1 if name=='bounce_1' else .77
                ribbon(f,m,arc,j,z*factor,(6.5,4.8),(.53,.58),(76,54,10))
                ribbon(f,m,arc,j,z*factor,(4.7,3.2),(.96,.88),(255,239,76))
            point=arc[j]
        cv.addWeighted(f,opacity,under,1-opacity,0,f)
        radius=6-3.9*min(1,elapsed/segments[0][1])
        remaining=sum(seg[1] for seg in segments)-elapsed
        alpha=min(1.,max(0.,remaining/(.28*fps)))
    if alpha and not ball_only:
        tip=tuple(np.rint(transform(m,point)*16).astype(int))
        under=f.copy() if alpha<1 else None
        cv.circle(f,tip,max(16,round(radius*z*16)),(255,255,255),-1,cv.LINE_AA,4)
        if under is not None:cv.addWeighted(f,alpha,under,1-alpha,0,f)

def get(cap,i):
    cap.set(1,i)
    ok,f=cap.read()
    if not ok:raise ValueError('无法读取帧 '+str(i))
    return f

def pick(cap):
    print('鼠标左键选点，A/D 前后单帧，J/L 前后一秒，Esc 取消。先选静止球，再选同帧旗杆根部，之后按顺序选飞行点和首次落地，回车结束。')
    i=0
    cfg={'anchors':[],'hand':'R'}
    while True:
        f=get(cap,i)
        s=min(1,920/f.shape[0],1360/f.shape[1])
        view=cv.resize(f,None,fx=s,fy=s)
        stage='TEE' if 'tee' not in cfg else 'PIN' if 'pin' not in cfg else 'BALL / LAND'
        cv.putText(view,f'{i}  {stage}  ({len(cfg["anchors"])})',(10,28),0,.68,(0,255,255),2)
        clicks=[]
        cv.imshow('Tracer',view)
        cv.setMouseCallback('Tracer',lambda e,x,y,*args: clicks.append([round(x/s),round(y/s)]) if e==1 else None)
        while not clicks:
            k=cv.waitKey(30)
            if k>=0:break
        if clicks:
            if stage=='TEE':cfg.update(start=i,tee=clicks[0])
            elif stage=='PIN':cfg['pin']=clicks[0]
            elif i > (cfg["anchors"][-1][0] if cfg["anchors"] else cfg["start"]):
                cfg['anchors'].append([i]+clicks[0])
            continue
        if k==27:sys.exit()
        if k in (10,13) and len(cfg['anchors'])>=3:break
        if stage!='PIN':
            sec=round(cap.get(5))
            i=int(np.clip(i+{97:-1,100:1,106:-sec,108:sec}.get(k,0),0,cap.get(7)-1))
    cv.destroyAllWindows()
    return cfg

def club_trail(frame, index, fps, cfg):
    """Draw a time-limited tapered trail in original screen coordinates."""
    if not cfg:return
    keys=np.asarray(cfg['frames'],float)
    life=max(1.,fps*cfg.get('duration',.21))
    t=keys[:,0]
    if index<=t[0] or index>=t[-1]+life:return
    if len(t)<2 or np.any(np.diff(t)<=0):raise ValueError('杆头帧号须递增')
    color=cfg.get('color','#FFAD27').lstrip('#')
    tint=np.float32(list(bytes.fromhex(color)[::-1]))
    q=np.linspace(max(t[0],index-life),min(t[-1],index),161)
    k=np.clip(np.searchsorted(t,q)-1,0,len(t)-2)
    dt=(t[k+1]-t[k])[:,None]
    u=(q[:,None]-t[k,None])/dt
    xy=keys[:,1:3]
    slope=np.gradient(xy,t,axis=0)
    pts=xy[k]+(xy[k+1]-xy[k])*u*u*(3-2*u)+dt*u*(1-u)*((1-u)*slope[k]-u*slope[k+1])
    h,w=frame.shape[:2]
    z=min(w,h)/982
    pad=round(38*z)
    x,y=np.maximum(0,np.floor(pts.min(0)-pad)).astype(int)
    X,Y=np.minimum([w,h],np.ceil(pts.max(0)+pad)).astype(int)
    if X<=x or Y<=y:return
    roi=frame[y:Y,x:X]
    pts-=[x,y]
    power=np.clip(1-(index-q)/life,0,1)
    length=np.linalg.norm(np.diff(pts,axis=0),axis=1).sum()
    strength=min(1,length/(42*z))
    if strength<.02:return
    mask=np.zeros(roi.shape[:2],np.uint8)
    points=np.rint(pts*16).astype(int)
    for i in range(1,len(q)):
        v=power[i]
        cv.line(mask,points[i-1],points[i],round(255*v**.85),max(1,round(z*(1+9*v**.78))),cv.LINE_AA,4)
    trail=mask.astype('float32')/255
    def blend(col,v):
        a=np.minimum(1,v*strength)[:,:,None]
        roi[:]=roi*(1-a)+a*col
    blend(tint,cv.GaussianBlur(trail,(0,0),9*z)*1.25)
    blend(tint*.68,cv.GaussianBlur(trail,(0,0),2*z)*.74)
    blend(tint,trail)
    mask.fill(0)
    for i in range(1,len(q)):
        v=power[i]
        cv.line(mask,points[i-1],points[i],round(255*v**1.6),max(1,round(z*3.8*v)),cv.LINE_AA,4)
    cv.circle(mask,points[-1],round(16*4.2*z),round(255*power[-1]**2),-1,cv.LINE_AA,4)
    blend(np.float32([208,249,255]),mask.astype('float32')/255)

def render_completion(args,cap,cfg,feat,path,sources,fps,W,H,original):
    """Only explicit simulation uses these estimates, with a visible label."""
    start=cfg['start']
    report={'reference_frame':start,'shape':'SIMULATION','frames':[
        dict(frame=start+i,xy=p.round(2).tolist(),source=s)
        for i,(p,s) in enumerate(zip(path,sources))]}
    cap.set(1, start)
    mats={}
    for i in range(start,len(original[1])-1):
        ok,frame=cap.read()
        if not ok:raise ValueError('Missing camera frame')
        mats[i]=camera(feat,cv.cvtColor(frame,cv.COLOR_BGR2GRAY))
    cap.release()

    def paint(f,i):
        club_trail(f,i,fps,cfg.get('club'))
        if i>start:
            m=mats[i]
            end=min(i-start,len(path)-1)
            color=(190,99,23) if args.ball_only else (101,0,247)
            ribbon(f,m,path,end,min(H,W)/1286*np.linalg.norm(m[0,:2]),(25,9),(.46,.99),color)
            cv.putText(f,'SIMULATED BALL FLIGHT',(20,50),0,max(.6,min(H,W)/1000),(255,255,255),2,cv.LINE_AA)
    report['delivery']=deliver(args.video,args.output,(H,W),original,paint,0 if cfg.get('club') else start)
    save_report(args,report)


def save_report(args,report):
    report['ball_only']=args.ball_only
    with open(args.output+'.track.json','x',encoding='utf-8') as out:
        json.dump(report,out,indent=2)
    print(json.dumps(dict(shape=report['shape'],flight_frames=len(report['frames']),
                          landing=report.get('bounce',{}).get('source','none'),
                          delivery=report['delivery']),ensure_ascii=False))


def run():
    p=argparse.ArgumentParser(prog='trackmini',description='Draw a local golf tracer. MOV = transparent overlay. MP4 = verified lossless SDR.')
    p.add_argument('video')
    p.add_argument('output')
    p.add_argument('--config')
    p.add_argument('--hand',choices=['L','R'])
    p.add_argument('--ball-only',action='store_true',help='Only the ball, including marked bounces and roll. Suppress club, PIN and ground projection.')
    p.add_argument('--version',action='version',version='trackmini 1.1.0')
    args=p.parse_args()
    suffix=Path(args.output).suffix.lower()
    if suffix not in ('.mov','.mp4'):
        p.error('Use .mov for transparent graphics or .mp4 for a verified SDR master')
    if any(Path(args.output+s).exists() for s in ('','.json','.track.json')):
        p.error('Output or sidecar already exists')
    original=probe(args.video)
    if suffix=='.mp4' and not can_flatten(original[0]):
        p.error('无法保证原片色彩和 HDR 元数据。请改用 .mov 透明层，与原片从第 0 帧对齐。')
    count=len(original[1])-1
    cap=cv.VideoCapture(args.video)
    if not cap.isOpened():raise ValueError('无法打开视频')
    fps=cap.get(5)
    if args.config:
        with open(args.config,encoding='utf-8') as inp:
            cfg=json.load(inp)
    else:
        cfg=pick(cap)
    if args.hand:cfg['hand']=args.hand
    if args.ball_only:cfg.pop('club',None)
    if not args.config:
        with open(args.output+'.json','x') as out:json.dump(cfg,out,indent=2)
    start=cfg['start']
    if type(start) is not int or not 0<=start<count:raise ValueError('Invalid start')
    prev=start
    for t,x,y in cfg.get('anchors',[]):
        if type(t) is not int or not prev<t<count or not np.isfinite([x,y]).all():
            raise ValueError('Invalid or out-of-order flight anchor')
        prev=t
    gray=lambda f:cv.cvtColor(f,cv.COLOR_BGR2GRAY)
    ref=gray(get(cap,start))
    H,W=ref.shape
    feat=features(ref)
    simulation=cfg.get('completion')
    if simulation:
        if type(simulation.get('landing_frame')) is not int or not prev<simulation['landing_frame']<count:
            raise ValueError('Simulated landing frame must follow all guides and be inside video')
        if cfg.get('bounce'):
            raise ValueError('Completion expects an estimated landing. Use anchors for observed bounces.')
        from completion import complete
        observed=[]
        for i,x,y in cfg.get('anchors',[]):
            m=camera(feat,gray(get(cap,i)))
            observed.append([i,*transform(cv.invertAffineTransform(m),[x,y])])
        path,sources=complete(start,cfg['tee'],observed,simulation['landing_frame'],simulation['landing'],simulation['apex_height'])
        render_completion(args,cap,cfg,feat,path,sources,fps,W,H,original)
        return
    times=np.array([start]+[a[0] for a in cfg['anchors']])
    if len(times)<4 or min(np.diff(times))<=0:raise ValueError('至少三个递增帧号的空中及落地点')
    end=times[-1]
    lock = cfg.get('lock_marks') is True
    if lock and not args.ball_only:
        p.error('lock_marks requires --ball-only')
    if not lock:
        guides=[cfg['tee']]
        for i,x,y in cfg['anchors']:
            m=camera(feat,gray(get(cap,i)))
            guides.append(transform(cv.invertAffineTransform(m),[x,y]))
        guides=np.array(guides)
        # Piecewise cubic Hermite interpolation with shape-preserving tangents.
        slopes=np.diff(guides,axis=0)/np.diff(times)[:,None]
        a,b=slopes[:-1],slopes[1:]
        tangents=np.vstack([slopes[0],np.where(a*b>0,2*a*b/np.where(a+b==0,1,a+b),0),slopes[-1]])
    points=[];weights=[];matrices=[];residuals=[];previous=None
    cap.set(1,int(start))
    for i in range(start,count):
        ok,frame=cap.read()
        if not ok:break
        g=gray(frame)
        m=camera(feat,g)
        matrices.append(m)
        aligned=warp(g,m)
        residuals.append(None if previous is None else motion(previous,aligned,cfg['pin']))
        previous=aligned
        if i>end or lock:continue
        j=max(0,np.searchsorted(times,i)-1)
        dt=times[j+1]-times[j]
        u=(i-times[j])/dt
        pred=guides[j]+(guides[j+1]-guides[j])*u*u*(3-2*u)+dt*u*(1-u)*((1-u)*tangents[j]-u*tangents[j+1])
        pt,hit=snap(aligned,ref,pred,max(8,round(min(W,H)*.022)))
        if i in times:pt,hit=pred,4
        points.append(pt);weights.append(hit)
    if len(matrices)!=count-start:
        raise ValueError("Incomplete camera track. Check frame timestamps and source decode.")
    matrices=stabilize(matrices,residuals,fps)
    ts=np.arange(start,end+1)
    if lock:
        xy=np.array([cfg['tee']]+[mark[1:] for mark in cfg['anchors']])
        air,ix=through_guides(times,xy,matrices)
        ground=None
        path=air[ix]
        weights=np.where(np.isin(ts,times),4,0)
        base=weights
    else:
        # Carry the final observed point into the same coordinate space as all bounces.
        land_matrix=matrices[int(end)-start]
        guides[-1]=np.linalg.solve(land_matrix[:2,:2],np.array(cfg['anchors'][-1][1:])-land_matrix[:2,2])
        pts=np.array(points)
        weights=np.array(weights,float)
        base=np.where(weights==0,.19,weights)
        radii=np.clip((ts-start)*.19,2.5,max(4,fps*.34))
        for _ in range(2):
            path=np.array([smooth(t,ts,pts,base,r) for t,r in zip(ts,radii)])
            residual=np.linalg.norm(path-pts,axis=1)
            base=np.where((weights==1)&(residual>min(W,H)*.005),.02,base)
        path[0],path[-1]=guides[0],guides[-1]
        air,ground,ix=curves(path,cfg.get('depth',13))
        path=air[ix]
    kind,bend=style(path,cfg.get('hand','R'),cfg.get('thresholds',[.021,.105]))
    lead=max(0,start-round(fps*cfg.get('pin_lead',2)))
    duration=max(1,min(start-lead,round(fps*cfg.get('pin_fade',.8))))
    report={'shape':kind,'bend':bend,'reference_frame':start,'frames':[dict(frame=int(t),xy=v.round(2).tolist(),source='guide' if w==4 else 'candidate' if q==1 else 'fit') for t,v,w,q in zip(ts,path,weights,base)]}
    report['lock_marks']=lock
    opts=cfg.get('bounce',{})
    marked=bool(opts.get('hops') or opts.get('roll'))
    if marked:
        segments=marked_segments(opts,path[-1],int(end),matrices,start,(W,H))
    elif opts.get('simulate') is True or ('seconds' in opts and opts['seconds']>0):
        segments=bounce_arc(path,opts,fps)
    else:
        segments=[]
    opacity=float(np.clip(opts.get('opacity',.95 if args.ball_only else .5),0,1))
    if segments:
        records=[]
        for j in range(min(sum(seg[1] for seg in segments),len(matrices)-len(path))+1):
            phase,arc,index=list(steps(segments,j))[-1]
            records.append(dict(frame=int(end)+j,phase=phase,xy=arc[index].round(2).tolist()))
        report['bounce']={'source':'marked_interpolation' if marked else 'simulation','frames':records}
    cap.release()
    lead = start if args.ball_only else lead
    before={}
    if lead < start:
        pre=cv.VideoCapture(args.video)
        pre.set(1,lead)
        for i in range(lead,start):
            ok,f=pre.read()
            if not ok:raise ValueError('Missing pre-impact frame')
            before[i]=camera(feat,gray(f))
        pre.release()

    def paint(f,i):
        if i>=lead:
            m=matrices[i-start][:2] if i>=start else before[i]
            u=min(1,(i-lead)/duration)
            draw(f,m,air,ground,cfg['pin'],ix[min(max(0,i-start),end-start)],
                 u*u*(3-2*u),segments,i-end,opacity,fps,args.ball_only)
        club_trail(f,i,fps,cfg.get('club'))
    report['delivery']=deliver(args.video,args.output,(H,W),original,paint,0 if cfg.get('club') else lead)
    save_report(args,report)

if __name__=='__main__':
    run()
