"""Offline cgroup CPU routing candidate. No remote calls or resource mutations."""
import re
from pathlib import PurePosixPath as P

def absolute(value):
    p=P(value)
    if not p.is_absolute() or '..' in p.parts: raise ValueError('unsafe absolute path')
    return p

def unescape(value):
    return re.sub(r'\\([0-7]{3})',lambda m:chr(int(m[1],8)),value)

def parse_groups(text):
    rows=[]
    for line in text.splitlines():
        parts=line.split(':',2)
        if len(parts)!=3: raise ValueError('malformed cgroup row')
        rows.append(dict(hierarchy=parts[0],controllers=parts[1].split(',') if parts[1] else [],group=absolute(parts[2])))
    return rows

def parse_mounts(text):
    rows=[]
    for line in text.splitlines():
        fields=line.split(); split=fields.index('-')
        if split<6 or len(fields)<split+4: raise ValueError('malformed mountinfo')
        fs=fields[split+1]
        if fs not in ('cgroup','cgroup2'):continue
        rows.append(dict(fs=fs,root=absolute(unescape(fields[3])),mount=absolute(unescape(fields[4])),controllers=fields[split+3].split(',')))
    return rows

def cpu_route(cgroups,mountinfo):
    """Prefer explicit v1 CPU controller in hybrid layouts; preserve ambiguity."""
    groups=parse_groups(cgroups); mounts=parse_mounts(mountinfo)
    legacy=[g for g in groups if 'cpu' in g['controllers']]
    if legacy:
        selected=legacy; candidates=[m for m in mounts if m['fs']=='cgroup' and 'cpu' in m['controllers']];version=1
    else:
        selected=[g for g in groups if g['hierarchy']=='0' and not g['controllers']]
        candidates=[m for m in mounts if m['fs']=='cgroup2'];version=2
    if len(selected)!=1:return dict(available=False,reason='missing_or_ambiguous_CPU_group')
    group=selected[0]['group']
    candidates=[m for m in candidates if group.is_relative_to(m['root'])]
    if len(candidates)!=1:return dict(available=False,reason='missing_or_ambiguous_CPU_mount',group=str(group))
    mount=candidates[0]; entries=[];current=group
    while True:
        entries.append(dict(group=str(current),folder=str(mount['mount']/current.relative_to(mount['root']))))
        if current==mount['root']:break
        current=current.parent
    return dict(available=True,version=version,group=str(group),mount_root=str(mount['root']),mount_point=str(mount['mount']),host_root_exposed=mount['root']==P('/'),entries=entries)

def observe_cpu(route,read_text,namespace_same):
    """Use an injected bounded reader; absent/denied/malformed values stay unknown."""
    result=dict(route=route,entries=[],effective_quota_cores=None,quota_chain_proven=False,namespace_same=namespace_same)
    if not route['available']:return result
    values=[];known=True
    for entry in route['entries']:
        row=dict(entry,files={});folder=P(entry['folder'])
        names=['cpu.max'] if route['version']==2 else ['cpu.cfs_quota_us','cpu.cfs_period_us']
        for name in names:
            try:row['files'][name]=read_text(str(folder/name))
            except OSError as exc:row['files'][name]=dict(unavailable=type(exc).__name__);known=False
        try:
            if route['version']==2:
                q,period=row['files']['cpu.max'].split();period=int(period)
                if period<=0:raise ValueError('invalid period')
                quota=None if q=='max' else int(q)
                if quota is not None and quota<=0:raise ValueError('invalid quota')
            else:
                quota=int(row['files']['cpu.cfs_quota_us']);period=int(row['files']['cpu.cfs_period_us'])
                if quota < -1 or quota==0 or period<=0:raise ValueError('invalid quota')
                if quota==-1:quota=None
            row['quota_cores']=None if quota is None else quota/period
            if quota is not None:values.append(quota/period)
        except (ValueError,TypeError,AttributeError):known=False;row['parsed_quota_unknown']=True
        result['entries'].append(row)
    result['quota_chain_proven']=known and route['host_root_exposed'] and namespace_same is True
    if result['quota_chain_proven']:
        result['effective_quota_cores']=min(values) if values else None
        result['explicitly_unlimited_complete_chain']=not values
    return result
