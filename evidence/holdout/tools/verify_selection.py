"""Optional expensive re-selection. Compare every patch and every excluded proposal."""
from choose import select
from pinned import rows,LOCK,json

def main():
    saved=json.loads((LOCK/'selection.json').read_text())
    fresh={row['id']:select(row) for row in rows}
    chunk_keys=[]
    for label in ('max','control','90','75','50'):
        for row in rows:
            result=fresh[row['id']]
            if label not in result['kept']:
                continue
            patch=result['kept'][label]
            chunk_list=[row['volume']+'/'.join(map(str,c)) for c in patch['chunks']]
            patch['ct']=len(chunk_keys)+len(chunk_list)<=176
            if patch['ct']:
                chunk_keys.extend(chunk_list)
            else:
                result['dropped'].append(dict(request=label,box=patch['box'],reason='CT_budget_only'))
    if chunk_keys!=saved['chunks'] or json.loads(json.dumps(fresh))!=saved['selections']:
        raise ValueError('Selection differs. Inspect compiler, dependencies, and source pins.')
    print('The recomputed selection matches all locked geometry and CT addresses.')

if __name__=='__main__':
    main()
