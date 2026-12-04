
import json, math, os, sys
W=[1.0,0.6309297535714575,0.5,0.43067655807339306,0.38685280723454163,0.3562071871080222,0.3333333333333333,0.3154648767857287,0.3010299956639812,0.2890648263178886]
TC={1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,9:2.262,10:2.228,11:2.201,12:2.179,13:2.16,14:2.145,15:2.131}
def med(a):
    a=sorted(a); n=len(a)
    if n==0: return 0.0
    return a[n//2] if n%2 else 0.5*(a[n//2-1]+a[n//2])
def game_feats(g,drift):
    dv=g['daily_visits']; vs=g['visits']; fv=g['favorites']; ss=g['avg_session_min']; age=g['days_since_release']
    nz=[v for v in dv if v>0]; n=len(nz); md=med(nz)
    win=[min(v,3*md) if v>0 else 0 for v in dv] if md>0 else [0]*14
    mx=max(dv); mi=dv.index(mx); pre=dv[max(0,mi-3):mi]; spike=0
    # spike = max day >3x median of the 3 days BEFORE it (v1 rule). The old
    # code used the median of ALL earlier days, which misfires on genuine
    # late ramps (their early days are small) and zeroes their slope.
    if mx>0 and len(pre)>=2 and mx>3*med(pre):
        spike=1; lev=med([v for v in pre if v>0]); sl=0.0; r2=0.0; se=0.0; g7=0.0; g14=0.0
    else:
        wzn=[v for v in win if v>0]
        lev=med(wzn[-3:]) if wzn else 0.0
        rec=med([v for v in win[7:] if v>0]); old=med([v for v in win[:7] if v>0])
        g7=math.log(rec/old) if rec>0 and old>0 else 0.0
        first=med(wzn[:3]) if wzn else 0.0
        g14=math.log(lev/first) if lev>0 and first>0 else 0.0
        ys=[math.log(v) for v in wzn]; m=len(ys)
        if m>=2:
            mt=(m-1)/2.0; my=sum(ys)/m
            sxx=sum((i-mt)**2 for i in range(m))
            sxy=sum((i-mt)*(y-my) for i,y in enumerate(ys))
            sl=sxy/sxx if sxx>0 else 0.0
            tss=sum((y-my)**2 for y in ys)
            rss=sum((y-(my+sl*(i-mt)))**2 for i,y in enumerate(ys))
            r2=1-rss/tss if tss>0 else 0.0
            se=math.sqrt(rss/(m-2)/sxx) if m>=3 and sxx>0 and rss>0 else 0.0
        else:
            sl=0.0; r2=0.0; se=0.0
    need=(100000-vs)/30.0
    lneed=math.log(max(lev,1.0)/max(need,1.0))
    fs=fv/max(vs,1)
    dur=sum(1 for v in dv if lev>0 and v>=0.5*lev)
    cons=(sum(1 for v in dv if md>0 and 0.3*md<=v<=3*md)/14.0) if md>0 else 0.0
    shr=sl*n/(n+8.0) if n>0 else 0.0
    lproj=math.log(max(lev,1.0))+15.0*shr
    s8=sl*r2*n/(n+8.0) if n>0 else 0.0
    lp8=math.log(max(lev,1.0))+15.0*s8
    if n>=3 and se>0:
        lcb=sl-TC.get(n-2,1.96)*se
    elif n>=3:
        lcb=sl
    else:
        lcb=-1.0
    slt=sl/se if se>0 else 0.0
    lp_lcb=math.log(max(lev,1.0))+15.0*max(-0.3,min(0.5,lcb))
    # conservative projected 30-day total vs the 100k bar, using the LCB
    # slope: avg daily = lev * (e^{30*sl}-1)/(30*sl) (exact integral of
    # exponential growth; exp(15*sl) decay approx when sl<=0).
    if lcb>0.005:
        gf=(math.exp(30*lcb)-1)/(30*lcb)
    else:
        gf=math.exp(15*lcb)
    pratio=math.log(max(vs+30*max(lev,1.0)*gf,1.0)/100000.0)
    return [math.log(max(lev,1.0)),lneed,g7,g14,float(spike),fs,ss,math.log(max(age,1)),math.log(max(vs,1)),drift,lneed*g7,fs*g7,float(dur),cons,sl,r2,shr,lproj,float(n),s8,lp8,math.log(fv+1.0),math.log((vs+1.0)/max(lev,1.0)),lcb,lp_lcb,slt,pratio]
def snap_feats(snap):
    gs=snap['games']
    drift=sum(sum(g['daily_visits'][-3:]) for g in gs)/max(1.0,sum(sum(g['daily_visits'][:3]) for g in gs))
    ids=[]; X=[]
    for g in gs:
        if g['visits']<25000:
            ids.append(g['id']); X.append(game_feats(g,drift))
    return ids,X,drift
def pick_list(ids,probs,drift):
    if drift<1.08: return []
    order=sorted(range(len(ids)),key=lambda i:-probs[i])
    dist=[1.0]
    for p in probs:
        nd=[0.0]*(len(dist)+1)
        for t,pr in enumerate(dist):
            nd[t]+=pr*(1-p); nd[t+1]+=pr*p
        dist=nd
    def ei(k):
        s=0.0
        for t,pr in enumerate(dist):
            m=max(k,min(t,10)); s+=pr*sum(W[:m])
        return s
    picks=[]; gain=0.0; cur=0.0
    # cur=0: the drift gate above already decided this is a breakout week, so
    # the empty list is worth 0 here (not P(T=0) -- that made the rule return
    # [] on ex1, a 1-game snapshot where P(T=0)=0.58 despite drift 1.43).
    for i in order:
        p=probs[i]
        if p<0.03 or len(picks)>=10: break
        g2=gain+p*W[len(picks)]
        s1=g2/ei(len(picks)+1)
        if s1>cur:
            picks.append(ids[i]); gain=g2; cur=s1
        else:
            break
    return picks

BASE=-3.50228
TREES=[[26,-0.61631,[18,5.0,[9,1.26317,-0.0766572,0.278347],[17,6.114,-0.205253,-0.0119582]],1.01196],[20,7.1862,[13,0.142857,0.133716,[5,0.0766566,-0.194285,-0.0293399]],0.691865],[17,7.29453,[18,4.0,[9,1.30543,-0.0982919,0.214988],[17,6.114,-0.186187,-0.0270697]],[14,0.0967079,-0.0465018,[5,0.0420592,0.0594351,0.677132]]],[17,6.114,[13,0.214286,0.0394903,-0.176716],[9,1.26317,-0.0304282,[5,0.0470588,0.0733714,0.374453]]],[17,7.29453,[9,1.47671,-0.160396,[23,-0.00734849,0.239135,-0.110103]],[14,0.0967079,-0.0531969,[5,0.0420592,0.0427719,0.358156]]],[17,6.114,[5,0.0766566,[22,5.77854,-0.180264,-0.0197068],0.0538605],[5,0.0296443,-0.0517378,[14,0.0967079,-0.00126096,0.257999]]],[9,1.47671,[14,0.0967079,-0.148375,0.0777434],[6,16.8,[17,7.29453,-0.115664,0.148806],0.272158]],[1,-2.63019,[13,0.214286,0.0534777,-0.141726],[14,0.153548,[21,6.31716,-0.0770454,0.129455],0.20016]],[9,1.26317,[0,6.33683,-0.157588,-0.0110272],[5,0.0470588,[1,-1.89185,-0.136426,0.0973313],[23,-0.00734849,0.2363,0.062063]]],[9,1.47671,[14,0.0545504,-0.1324,[21,5.33754,-0.0772316,0.120505]],[13,0.785714,[5,0.0420592,0.00298986,0.235715],[8,8.73874,-0.0850691,0.0867866]]],[9,1.26317,-0.103873,[6,16.8,[16,0.0874015,-0.0883035,0.0942324],[23,-0.00734849,0.241087,0.0132919]]],[7,4.40672,[9,1.0447,-0.124585,[5,0.0255412,-0.0878678,0.109036]],-0.137116],[2,-0.0675794,-0.133904,[23,-0.00734849,[21,3.95124,-0.0287948,0.197852],[11,0.0181977,-0.142534,0.0536647]]],[7,4.40672,[8,6.55251,-0.111115,[26,-2.92642,0.174538,0.005567]],-0.128134],[6,16.8,[11,0.0479682,[0,6.1591,-0.131819,-0.014984],0.0726529],[9,1.47671,[12,8.0,0.0444634,-0.0884884],[15,0.237916,0.223671,-0.0128725]]],[14,-0.0115461,-0.122785,[23,-0.00734849,[9,1.30543,-0.0416244,0.151248],[2,1.11696,-0.0827854,0.0913222]]],[1,-2.63019,[12,0.0,0.0452037,-0.107436],[25,0.499381,-0.0556936,[21,5.77144,-0.00811999,0.138244]]],[9,1.0447,-0.117464,[8,6.55251,-0.101813,[13,0.785714,0.108998,-0.0146198]]],[6,16.8,[21,5.56834,[2,1.11696,-0.130552,0.0195789],0.0433349],[9,1.47671,-0.0186483,[15,0.237916,0.162531,-0.0160984]]],[8,6.55251,-0.0983814,[12,5.0,[13,0.714286,0.11332,-0.0218255],[21,5.56834,-0.0906736,0.0250559]]],[3,1.60944,[23,-0.00734849,[23,-0.0374805,-0.0415336,0.126282],[1,-1.43817,-0.1225,0.0191454]],[21,5.04986,-0.0648847,0.153873]],[9,1.13806,-0.0822535,[5,0.0766566,[1,-1.89185,-0.0616961,0.0353867],[21,5.95584,0.146701,-0.0275662]]],[6,6.0,-0.0822722,[14,0.153548,[13,0.214286,0.0709021,-0.0495362],[21,5.04986,-0.00909523,0.122207]]],[6,16.8,[16,0.0874015,-0.0694464,0.0356158],0.0384507]]

def ev(t,r):
    while isinstance(t,list):
        t=t[2] if r[t[0]]<=t[1] else t[3]
    return t
def main():
    if len(sys.argv)>1:
        inp=sys.argv[1]
        outp=sys.argv[2] if len(sys.argv)>2 else (inp[:-3]+'.out' if inp.endswith('.in') else inp+'.out')
    else:
        ins=sorted(f for f in os.listdir('/input') if f.endswith('.in'))
        inp=os.path.join('/input',ins[0]); outp=os.path.join('/output',ins[0][:-3]+'.out')
    snap=json.load(open(inp))
    ids,X,drift=snap_feats(snap)
    pr=[]
    for r in X:
        s=BASE
        for t in TREES: s+=ev(t,r)
        p=1/(1+math.exp(-s))
        pr.append(0.5*p+0.5/(1+math.exp(-4.0*r[26])))
    pk=pick_list(ids,pr,drift)
    d=os.path.dirname(outp)
    if d: os.makedirs(d,exist_ok=True)
    json.dump({"ranked":pk},open(outp,'w'))
if __name__=='__main__':
    main()
