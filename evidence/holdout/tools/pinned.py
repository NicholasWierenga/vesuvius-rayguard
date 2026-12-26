"""Private replay. Run from this directory with tools and the frozen v1 import root."""
from fetch import *
SOURCE_LOCK='2f0282ef40d69e5067da71d368db2485ed39fe141fc6949f95ebd795ca07a573'
LOCK=ROOT/'lock'
pins=LOCK/'sources.json'
assert sha(pins.read_bytes())==SOURCE_LOCK
sources=json.loads(pins.read_text())
assert sha((LOCK/'protocol.md').read_bytes())==sources['protocol']
for name,h in sources['v1'].items():
    assert sha((ROOT/'frozen'/name).read_bytes())==h, name
rows=sources['selected']
def get_mesh(row):
    result={}
    for key,val in row['objects'].items():
        name=row['mesh']+key
        body=get(name,val,size=val)
        result[name]=sha(body)
    result[row['volume']+'.zarray']=sha(get(row['volume']+'.zarray'))
    return result
def getall():
    out={}
    for row in rows:
        out.update(get_mesh(row))
    return out
if __name__=='__main__':
    pins=getall()
    print(len(pins),used())
