"""Calibrated barriers v2.0.0. H. Hamam. MIT."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
out=Path('results')
out.mkdir(exist_ok=True)
def save(name,fields,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)
def loss(x,p):
    x=np.maximum(x,1e-15)
    return -np.log(x) if p==0 else -np.expm1(p*np.log(x))/p
def score(x,b,p):
    if p=='box': return np.max((1-x)/(1-b),axis=-1)
    return (loss(x,p)/loss(b,p)).sum(axis=-1)
def design(b,p):
    a=1/loss(b,p)
    d=1/a.sum()
    return a*d, np.exp(-d) if p==0 else (1-p*d)**(1/p)
P=[2,1,0,-1,-4,'box']
B=np.array([.30,.35,.25,.40,.30])
rng=np.random.default_rng(281226)
rows=[]
for n in (2,5,10):
    for b in (np.full(n,.3),np.linspace(.15,.65,n)):
        X=rng.uniform(b,1,(100000,n))
        prev=np.zeros(len(X),bool)
        for p in P:
            ok=score(X,b,p)<=1
            assert np.all(~prev|ok)
            prev=ok
            if p!='box':
                w,t=design(b,p)
                assert np.allclose(loss(X,p)@w<=loss(t,p),ok)
                assert np.allclose(score(1-np.diag(1-b),b,p),1)
            rows.append([n,b[0],p,ok.sum(),len(ok)])
save('volume','n first_floor order accepted samples',rows)
print("Verified",len(rows),"volume checks")
# A matched-floor stress test. Each trial reduces a single channel.
x=rng.uniform(.90,1,(300,5))
idx=rng.integers(0,5,300)
x[np.arange(len(x)),idx]=1
stress=[]
for name,p,t in [('A_equal',1,.65),('G_equal',0,.65),('A_matched',1,.8+.2*.65**5)]:
    d=5*loss(t,p)-loss(x,p).sum(1)
    assert d.min()>0
    last=np.maximum(0,1-d) if p==1 else np.exp(-d)
    stress.append(last)
    print(name,(last<.10).sum(),last.min(),last.mean())
save('erosion','trial channel A_equal G_equal A_matched',zip(range(300),idx,*stress))
# Fully actuated planar robot. Units m, s. Obstacles include the body radius.
N=300
r=np.random.default_rng(167)
C=r.uniform(.42,.83,(N,3))*np.array([1,-1,1])
Xc=np.array([3.,6.,9.])
R=r.uniform(.32,.48,(N,3))
wind=r.uniform(-.10,.10,(120,N))
bias=r.uniform(-1,1,(120,N))
dt=.2
def ref(x):return .25*np.sin(np.pi*x/3)
def run(p,err=0,guard=False,scale=1.,noise=1.,fine=False,adaptive=True):
    U,V=(np.linspace(0,1.2,9),np.linspace(-.9,.9,13)) if fine else (np.array([0,.3,.6,.9,1.2]),np.linspace(-.9,.9,7))
    x=np.zeros((N,1)); y=x.copy()
    k=np.ones_like(x)
    peak=np.zeros(N); low=np.ones((N,5)); effort=np.zeros(N)
    finish=np.full(N,121); stops=np.zeros(N)
    path=[]
    b=B*scale
    for j in range(120):
        active=x[:,0]<12-1e-10
        e=ref(x)-y
        if adaptive: k=np.clip(.94*k+.06+dt*abs(e),1,2)
        u=np.minimum(U.repeat(len(V)),np.maximum(0,(12-x)/dt))
        v=np.broadcast_to(np.tile(V,len(U)),u.shape)
        xn=x+dt*u
        yn=y+dt*(v+noise*wind[j,:,None])
        dist=np.full_like(xn,10.)
        for a,c,rad in zip(Xc,C.T,R.T):
            dx,dy=xn-x,yn-y
            t=np.clip(((a-x)*dx+(c[:,None]-y)*dy)/np.maximum(1e-20,dx**2+dy**2),0,1)
            dist=np.minimum(dist,np.hypot(x+t*dx-a,y+t*dy-c[:,None])-rad[:,None])
        speed=np.hypot(u,v)
        h=np.clip(np.stack([dist/.6,1-.24*speed**2,1-speed/2,
                    1-.26*u-.25*abs(v),1-abs(yn-ref(xn))/1.5],-1),0,1)
        z=h.copy()
        z[:,:,0]=np.clip(h[:,:,0]+err*bias[j,:,None]-err*guard,0,1)
        ok=np.ones_like(u,bool) if p=='free' else score(z,b,p)<=1+1e-12
        target=np.clip(k*e+u*np.pi/12*np.cos(np.pi*x/3),-.9,.9)
        cost=(1.2-u)**2+(v-target)**2
        q=np.argmin(np.where(ok,cost,np.inf),axis=1)
        take=active & ok.any(1)
        i=np.where(take)[0]; ix=(i,q[i])
        low[i]=np.minimum(low[i],h[ix])
        peak[i]=np.maximum(peak[i],score(h[ix],b,'box'))
        effort[i]+=dt*speed[ix]**2
        x[i,0]=xn[ix]; y[i,0]=yn[ix]
        stops+=active & ~take
        finish[active & (x[:,0]>=12-1e-10)]=j+1
        path.append([x[0,0],y[0,0],k[0,0]])
    return np.column_stack([x,y,finish,stops,effort,peak>1+1e-10,low]),np.array(path)
cases={'base':(), 'loose':(0,False,.8),'tight':(0,False,1.2),'gust':(0,False,1,2),
       'biased':(.08,False),'guarded':(.08,True),'fixed':(0,False,1,1,False,False),'fine':(0,False,1,1,True)}
paths={}; records=[]; summary=[]
for case,args in cases.items():
    for p in (['free']+P if case=='base' else P):
        a,tr=run(p,*args)
        if case=='base':paths[p]=tr
        records.extend([[case,p,i,*line] for i,line in enumerate(a)])
        finished=a[:,2]<=120
        if p!='free' and case!='biased':assert not a[:,5].any()
        row=[case,p,finished.sum(),a[:,5].sum(),a[:,0].mean(),a[:,4].mean(),a[:,6].min(),(a[:,3]>0).sum(),np.minimum(120,a[:,2]).mean()*dt]
        print(*row,flush=True)
        summary.append(row)
save('missions','case order id x y step holds effort breach clearance energy actuator uncertainty tracking',records)
save('summary','case order complete breach mean_x mean_effort worst_clearance any_hold restricted_time',summary)
# Paired mission inference, no independence assumption across controllers.
by={(c,p):np.array([a[3:] for a in records if a[0]==c and a[1]==p]) for c,p,*_ in summary}
def complete(a):return (a[:,2]<=120).astype(float)
boot=np.random.default_rng(405).integers(0,N,(10000,N))
comparisons=[]
for c,p,q,metric in [('base',0,1,'progress'),('base',-1,0,'finish'),('base',-4,'box','time'),('guarded',-4,'box','finish'),('biased',-4,'box','breach')]:
    m={'progress':lambda a:a[:,0],'time':lambda a:.2*np.minimum(a[:,2],120),'finish':complete,'breach':lambda a:a[:,5]}[metric]
    diff=m(by[c,p])-m(by[c,q])
    row=[c,p,q,metric,diff.mean(),*np.quantile(diff[boot].mean(axis=1),[.025,.975]),(diff>0).sum(),(diff<0).sum()]
    comparisons.append(row)
    print(*row)
save('paired','case p q metric difference lower upper positive negative',comparisons)
save('trace','order step x y gain',([p,j+1,*pt] for p in paths for j,pt in enumerate(paths[p])))
# Plots. Each panel uses exactly the data generated above.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors=['#74438c','#ca501e','#1267a4','#007762','#b87900','#253348']
def export(fig,name):
    fig.tight_layout()
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None})
    fig.savefig(out/(name+'.png'),dpi=240)
    plt.close(fig)
fig,(ax,ay)=plt.subplots(1,2,figsize=(8,3.45))
xx=np.linspace(.3,1,401)
for p,col in zip(P,colors):
    if p=='box':
        ax.plot([.3,.3,1],[1,.3,.3],c=col,label='Box')
    else:
        d=loss(.3,p)-loss(xx,p)
        yy=np.exp(-d) if p==0 else (1-p*d)**(1/p)
        ax.plot(xx,yy,c=col,label=f'p = {p}')
ax.set(xlabel='Channel 1',ylabel='Channel 2',title='A   Accepted above each curve',xlim=(.26,1.02),ylim=(.26,1.02))
ax.legend(ncol=2,fontsize=8,frameon=False)
vals=[a[3]/1000 for a in rows if a[0]==5 and a[1]==.3]
ay.barh(range(6),vals,color=colors)
ay.set(yticks=range(6),yticklabels=['2','1','0','−1','−4','Box'],xlabel='Accepted points (%)',ylabel='Order',title='B   Five channels',xlim=(0,122))
for i,v in enumerate(vals):ay.text(v+1,i,f'{v:g}',va='center',fontsize=9)
export(fig,'geometry')
fig,(ax,ay)=plt.subplots(2,1,figsize=(8,5.3))
for a,c,rad in zip(Xc,C[0],R[0]):
    ax.add_patch(plt.Circle((a,c),rad,color='#bcc4cd'))
    ax.add_patch(plt.Circle((a,c),rad+.18,fill=False,ls=':',color='#35455b'))
grid=np.linspace(0,12)
ax.plot(grid,ref(grid),'--',color='gray',lw=1)
for p,col in zip(P,colors):
    t=np.vstack([[0,0,1],paths[p]])
    label='Box' if p=='box' else f'p = {p}'
    ax.plot(t[:,0],t[:,1],color=col,lw=1.5,label=label)
    ay.plot(np.arange(121)*dt,t[:,0],color=col,lw=1.7)
ax.set(xlim=(-.1,12.1),ylim=(-1.55,1.55),ylabel='Lateral position (m)',xlabel='Distance (m)',title='A   Route 0 and inflated obstacles',aspect='equal')
ay.set(xlabel='Elapsed time (s)',ylabel='Distance (m)',title='B   Progress on the same route',xlim=(0,24))
ay.legend(*ax.get_legend_handles_labels(),ncol=3,loc='upper left',frameon=False,fontsize=8)
export(fig,'route')
fig,axes=plt.subplots(1,2,figsize=(8,3.3))
for ax,field,title in zip(axes,[2,3],['A   Completed missions','B   Missions with a breach']):
    for j,(case,col) in enumerate(zip(['base','biased','guarded'],['#22375b','#cb562a','#148276'])):
        val=[v[field] for v in summary if v[0]==case and v[1]!='free']
        ax.bar(np.arange(6)+(j-1)*.26,val,width=.25,color=col,label=['Exact','Noisy','Guarded'][j])
    ax.set(title=title,xticks=range(6),xticklabels=['2','1','0','−1','−4','Box'],xlabel='Order',ylim=(0,330),ylabel='Count out of 300')
axes[0].legend(fontsize=8,frameon=False)
export(fig,'noise')
