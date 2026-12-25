import json,glob,sys,os
# usage: getrep.py <agent id> <out>
aid,out=sys.argv[1:3]; best=None
for f in sorted(glob.glob('/home/maks/.claude/projects/-home-maks-Uni-thridYear-data-mining-coursework/*.jsonl'),key=os.path.getmtime)[-3:]:
    for l in open(f):
        if 'Subagent hand-back' in l and f'from=\\"{aid}\\"' in l:
            def walk(o):
                global best
                if isinstance(o,str):
                    if 'Subagent hand-back' in o and f'from="{aid}"' in o: best=o
                elif isinstance(o,dict): [walk(v) for v in o.values()]
                elif isinstance(o,list): [walk(v) for v in o]
            walk(json.loads(l))
t=best[best.index(f'from="{aid}"'):]; t=t[t.index('The report follows:')+19:t.index('</agent-message>')]
open(out,'w').write('\n'.join(x[2:] if x.startswith('  ') else x for x in t.split('\n'))); print(len(t))
