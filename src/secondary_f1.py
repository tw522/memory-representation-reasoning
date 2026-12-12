"""Secondary mechanical F1. Pooled delete-conversation jackknife and equal-cluster sign tests."""
from itertools import combinations,product
import sys
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib.pyplot as plt
from prepare_scoring import ROOT,read,save,digest,new_dir,LABELS,TYPES,check

BASE=ROOT/'evaluation/formal-v1'
DATA=BASE/'evaluation/mechanical.json'
C=['Factual','Temporal','Multi-hop']
M=list(TYPES)
EXCLUDED={'conv-26','conv-30','conv-47','conv-48','conv-50'}
COLORS=['#005F73','#C45018','#6552A0']

def holm(p):
    order=np.argsort(p)
    result=np.zeros(len(p))
    result[order]=np.minimum(1,np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))
    return result

def sign_tests(x):
    # Uncentred RMS denominators remain invariant to any sign flip.
    signs=np.array(list(product([-1,1],repeat=len(x))))
    z=np.abs(signs@x)/np.maximum(np.linalg.norm(x,axis=0),1e-15)
    return (z>=z[-1]-1e-12).mean(axis=0),float((z.max(axis=1)>=z[-1].max()-1e-12).mean())

def analyze(d,scope):
    ids=sorted(d.cid.unique())
    n=len(ids)
    def matrix(frame):
        return frame.groupby(['reason','memory_type']).f1.mean().unstack().loc[C,M].to_numpy()
    means=matrix(d)
    loo=np.stack([matrix(d[d.cid!=i]) for i in ids])
    clusters=np.stack([matrix(d[d.cid==i]) for i in ids])
    def estimate(w):
        diff=(loo*w).sum((1,2))
        point=float((means*w).sum())
        half=float(t.ppf(.975,n-1)*diff.std()*np.sqrt(n-1))
        return dict(scope=scope,G=n,pooled=point,low=point-half,high=point+half,
                    loo_min=diff.min(),loo_max=diff.max(),equal_cluster=(clusters*w).sum((1,2)).mean())
    cells=[];pairs=[];inter=[]
    eye=np.eye(3)
    for i,c in enumerate(C):
        for j,m in enumerate(M):
            g=d[(d.reason==c)&(d.memory_type==m)]
            cells.append(dict(category=c,memory=m,n=len(g),sd=g.f1.std(),median=g.f1.median(),
                valid=g.stored_id.count(),stored=g.stored_id.mean(),recall=g.recall.mean(),
                utilization=g.util.mean(),entries=g.entries.mean(),**estimate(np.outer(eye[i],eye[j]))))
    for dest,contrasts in [(pairs,[(i,None) for i in range(3)]),(inter,list(combinations(range(3),2)))]:
        x=[]
        for i,k in contrasts:
            for j,l in combinations(range(3),2):
                w=np.outer(eye[i] if k is None else eye[i]-eye[k],eye[j]-eye[l])
                x.append((clusters*w).sum((1,2)))
                dest.append(dict(reason=C[i] if k is None else C[i]+' minus '+C[k],
                    contrast=M[j]+' minus '+M[l],**estimate(w)))
        p,global_p=sign_tests(np.array(x).T)
        for item,a,b in zip(dest,p,holm(p)):
            item.update(equal_cluster_p=a,holm=b)
    return cells,pairs,inter,dict(scope=scope,G=n,questions=len(d)//3,interaction_max_p=global_p)

def figures(cells,storage,out):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'svg.fonttype':'none','axes.titleweight':'bold'})
    def export(fig,name):
        for ext in ['pdf','png']:fig.savefig(out/(name+'.'+ext),dpi=320,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
    for i,m in enumerate(M):
        s=cells[cells.memory==m]
        ax.errorbar(np.arange(3)+(i-1)*.16,s.pooled,yerr=s.high-s.pooled,fmt=['o','s','^'][i],
                    color=COLORS[i],label=m.title(),capsize=4,markersize=7)
    ax.set(xticks=range(3),xticklabels=C,ylabel='Mean mechanical F1',xlim=(-.45,2.45))
    ax.grid(axis='y',alpha=.2);ax.legend(frameon=False)
    ax.set_title('Secondary F1  |  95% delete-conversation jackknife t intervals',loc='left')
    export(fig,'secondary_f1')
    fig,axes=plt.subplots(2,2,figsize=(10,6.4),layout='constrained')
    for ax,field,title in zip(axes.flat,['tokens','stored','recall','utilization'],
        ['A    Stored content tokens','B    Stored evidence ID coverage','C    Retrieved evidence ID recall','D    Serialized budget utilization']):
        for i,m in enumerate(M):
            if field=='tokens':
                v=storage[m]['tokens']['total']
                ax.bar(i,v,color=COLORS[i]);ax.text(i,v+500,f'{v:,}',ha='center')
            else:ax.bar(np.arange(3)+(i-1)*.26,100*cells[cells.memory==m][field],.25,color=COLORS[i],label=m.title())
        if field=='tokens':ax.set(xticks=range(3),xticklabels=[m.title() for m in M],ylim=(0,39000))
        else:ax.set(xticks=range(3),xticklabels=C,ylim=(0,105),ylabel='Percent')
        ax.set_title(title,loc='left');ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
    fig.legend(*axes[0,1].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    export(fig,'memory_and_retrieval')

def main(dest):
    audit=read(BASE/'audit.json');doc=read(DATA)
    check(doc['answers']==audit['answers'],'checksum mismatch')
    d=pd.DataFrame(doc['records'])
    check(len(d)==4284 and set(d.memory_type)==set(M) and d.groupby('question_id').size().eq(3).all()
        and not d.duplicated(['question_id','memory_type']).any() and d.groupby('question_id').category.nunique().eq(1).all()
        and d.f1.between(0,1).all(),'pairing')
    d['cid']=d.question_id.str.split(':').str[0];d['reason']=d.category.map(LABELS)
    d['stored_id']=(d.stored/d.gold).where(d.valid);d['recall']=(d.retrieved/d.gold).where(d.valid)
    d['util']=d.tokens/256
    out=new_dir(dest)
    res=[analyze(d,'full'),analyze(d[~d.cid.isin(EXCLUDED)],'sensitivity')]
    for j,name in enumerate(['cells','paired','interaction']):
        df=pd.DataFrame(res[0][j]+res[1][j])
        df.to_csv(out/(name+'.csv'),index=False)
        if j==0:
            figures(df.iloc[:9],audit['storage'],out)
            tab=df.copy()
            tab['Mean [95% CI]']=[f'{r.pooled:.4f} [{r.low:.4f}, {r.high:.4f}]' for r in df.itertuples()]
            tab[['scope','category','memory','n','Mean [95% CI]','valid','stored','recall','utilization']].to_latex(
                out/'secondary.tex',index=False,float_format='%.4f',caption='Secondary mechanical F1 and ID-based diagnostics. Valid counts apply to ID metrics.')
    pd.json_normalize([dict(memory=m,**audit['storage'][m]) for m in M]).to_csv(out/'storage.csv',index=False)
    save(out/'tests.json',dict(source=digest(DATA),secondary=True,tests=[r[-1] for r in res]))
    print([r[-1] for r in res])
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else ROOT/'evaluation/verification-v1/secondary')
