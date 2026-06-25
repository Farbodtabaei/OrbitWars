import os, json
from kaggle_environments import make
NET=os.path.abspath('submission/main.py'); PRECISE=os.path.abspath('submission-simple-agent/main.py')
wins=0; results=[]
for seed in [111,222,333,444,555]:
    env=make('orbit_wars', configuration={'episodeSteps':500,'seed':seed}, debug=False)
    env.run([NET, PRECISE])
    last=env.steps[-1]
    obs=last[0]['observation']; planets=obs.get('planets',[])
    p0=sum(1 for p in planets if p[1]==0); p1=sum(1 for p in planets if p[1]==1)
    st0=last[0]['status']; st1=last[1]['status']
    won = last[0]['reward'] is not None and last[1]['reward'] is not None and last[0]['reward']>last[1]['reward']
    wins+=won
    results.append((seed,p0,p1,st0,st1,'W' if won else 'L'))
for r in results: print(f"seed {r[0]}: net={r[1]}pl precise={r[2]}pl  status={r[3]}/{r[4]}  {r[5]}")
print(f"net wins: {wins}/5")
