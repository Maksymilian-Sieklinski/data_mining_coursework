"""flat.py <name part> [filter] : fold means of explain / findings, compact"""
import json,sys,glob,numpy as np
p=[f for f in glob.glob('results/*.json') if sys.argv[1] in f]; f=[x for x in p if x.endswith('/'+sys.argv[1]+'.json')] or p
d=json.load(open(f[0])); q=sys.argv[2:] 
def walk(o,p,a):
    if isinstance(o,dict):
        for k,v in o.items(): walk(v,p+(str(k),),a)
    elif isinstance(o,(int,float)) and not isinstance(o,bool): a.setdefault(p,[]).append(o)
    elif isinstance(o,list) and len(o)<=6: a.setdefault(p,[]).append(o)
a={}
for k,v in d.get('explain',d.get('findings')).items(): walk(v,() if k.startswith('fold') else (k,),a)
for p,v in a.items():
    n=' / '.join(p)
    if q and not any(w in n for w in q): continue
    try: print(n[:140],np.round(np.mean(np.array(v,float),0),4),np.round(v,4).tolist() if np.ndim(v)==1 and len(v)==5 else '')
    except Exception: print(n[:140],str(v)[:200])
