"""V3 study source lock enforcement."""
from fetch import *
LOCK=ROOT/'lock'
RFILE=LOCK/'registration.json'
R_SHA='a5145ca5a98aa3042d375e289bedcc7c9e165d38bb790dc5968048e701b98129'
assert sha(RFILE.read_bytes())==R_SHA
REG=json.loads(RFILE.read_text())
CFILE=LOCK/'cohort.json'
assert sha(CFILE.read_bytes())==REG['cohort']
COHORT=json.loads(CFILE.read_text())
assert sha((LOCK/'protocol.md').read_bytes())==REG['geometry_protocol']==COHORT['protocol']
for name,h in COHORT['selector_sources'].items():
    assert sha((ROOT/'baseline'/'rayguard'/name).read_bytes())==h,name
ROWS=COHORT['rows']
def get_mesh(row):
    pins={}
    for name,size in row['objects'].items():
        key=row['mesh']+name
        pins[key]=sha(get(key,size,size=size))
    key=row['volume']+'.zarray'
    meta=get(key)
    assert json.loads(meta)==row['zarray']
    pins[key]=sha(meta)
    return pins
if __name__=='__main__':
    for row in ROWS[:4]:
        print(row['alias'],len(get_mesh(row)),used(),flush=True)
