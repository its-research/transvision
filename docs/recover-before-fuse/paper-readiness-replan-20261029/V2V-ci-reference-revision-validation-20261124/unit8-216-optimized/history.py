from functools import lru_cache
import json

def indexed_history(db,c,original):
    prefix=f'pc{c}_'
    links={h:(p,d,r) for h,p,d,r in db.execute(f'SELECT h,previous_root,depth,root FROM {prefix}prefixes')}
    rows={i:((t,s,name),raw) for i,t,s,name,raw in db.execute(f'SELECT i,state_us,source,node_id,raw FROM {prefix}observations')}
    first=True
    @lru_cache(maxsize=512)
    def observed(i):
        order,raw=rows[i]
        v=json.loads(raw)
        assert order==(v['state_us'],v['node']['source_id'],v['node']['node_id'])
        return v
    def read(conn,component,handle):
        nonlocal first
        assert component==c
        h=handle
        ids=[]
        while True:
            parent,depth,root=links[h]
            ids.append(depth-1)
            if parent is None:break
            assert links[parent][1]<depth and links[parent][2]==root
            h=parent
        ids.sort(key=lambda i:rows[i][0])
        assert len(ids)>1 and all(rows[a][0]<rows[b][0] for a,b in zip(ids,ids[1:]))
        result=[observed(i) for i in ids]
        if first:
            assert result==original(conn,c,handle)
            first=False
        return result
    return read
