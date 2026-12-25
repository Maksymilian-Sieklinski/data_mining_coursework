"""small helpers: learned(prefix, new) replaces a bullet; state(prefix, closing text) closes a direction"""
def learned(p,new):
    l=open('LEARNED.md').read().split('\n'); i=[i for i,x in enumerate(l) if x.startswith(p)]; assert len(i)==1,(p,i)
    if new is None: l.pop(i[0])
    else: l[i[0]]=new
    open('LEARNED.md','w').write('\n'.join(l))
def state(p,txt):
    s=open('STATE.md').read(); a=[x for x in s.split('\n') if x.startswith(p)]; assert len(a)==1; a=a[0]
    k=a.index('**Active**'); open('STATE.md','w').write(s.replace(a,a[:k]+txt))
