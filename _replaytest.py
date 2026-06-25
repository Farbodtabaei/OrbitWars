import json
from kaggle_environments import make
NET='/mnt/f/OrbitWars/submission/main.py' if __import__('os').path.exists('/mnt/f/OrbitWars/submission/main.py') else 'F:/OrbitWars/submission/main.py'
PRECISE='F:/OrbitWars/submission-simple-agent/main.py'
import os
NET=os.path.abspath('submission/main.py')
PRECISE=os.path.abspath('submission-simple-agent/main.py')
env=make('orbit_wars', configuration={'episodeSteps':500,'seed':12345}, debug=True)
env.run([NET, PRECISE])
# results
def ships(obs, pid):
    return None
js=env.toJSON()
import json
open('_replay_net_vs_precise.json','w').write(json.dumps(js))
# final reward/status
last=env.steps[-1]
print('P0(net) status:', last[0]['status'], '| P1(precise) status:', last[1]['status'])
print('P0 reward:', last[0]['reward'], '| P1 reward:', last[1]['reward'])
# planet counts from final obs
obs0=last[0]['observation']
planets=obs0.get('planets',[])
p0=sum(1 for p in planets if p[1]==0); p1=sum(1 for p in planets if p[1]==1)
print(f'final planets: net={p0} precise={p1}  steps={len(env.steps)}')
print('replay saved: _replay_net_vs_precise.json')
