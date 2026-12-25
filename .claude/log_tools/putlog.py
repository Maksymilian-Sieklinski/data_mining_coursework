"""putlog.py <report.md> name=score ... : appends the report's '## <name>' entries with their tables to the right log."""
import sys,re,subprocess,json
rep=open(sys.argv[1]).read(); names=[a.split('=',1) if '=' in a else [a,None] for a in sys.argv[2:]]
for name,score in names:
    i=rep.index(f'## {name}\n'); j=re.search(r'\n(---|## |# )',rep[i+5:]); e=rep[i:i+5+j.start()] if j else rep[i:]
    e=e.strip()+'\n'; d=json.load(open(f'results/{name}.json'))
    if d['kind']=='exploration' or 'scores' not in d: log='EXPLORATION.md'
    else:
        log='EXPERIMENTS.md'
        t=subprocess.run(['python','-m','common.table',name]+(['--score',score] if score else []),capture_output=True,text=True,check=True).stdout.replace('### Results','').strip()
        a=e.index('### Results\n')+12; b=e.index('### Status'); e=e[:a]+t+'\n\n'+e[b:]
        for l in e[e.index('### Status'):e.index('### Explanation')].split('\n'):
            if '** ' in l and len(l.split('** ',1)[1].split())>25: print('LONG',l)
    old=open(log).read(); assert f'## {name}\n' not in old
    open(log,'w').write(old.rstrip('\n')+'\n\n'+e); print(log,name[:80],len(e))
