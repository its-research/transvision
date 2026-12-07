"""Read visible CPU quotas from either Linux cgroup generation."""
from pathlib import Path


def visible_cpu_quotas(cgroup_text=None, mountinfo_text=None):
    if cgroup_text is None:
        cgroup_text = Path('/proc/self/cgroup').read_text()
    if mountinfo_text is None:
        mountinfo_text = Path('/proc/self/mountinfo').read_text()
    groups = [line.split(':', 2) for line in cgroup_text.splitlines()]
    for line in mountinfo_text.splitlines():
        before, after = line.split(' - ', 1)
        fields, filesystem = before.split(), after.split()
        version = filesystem[0]
        if version == 'cgroup2':
            memberships = [g[2] for g in groups if g[0] == '0' and not g[1]]
        elif version == 'cgroup' and 'cpu' in filesystem[2].split(','):
            memberships = [g[2] for g in groups if 'cpu' in g[1].split(',')]
        else:
            continue
        if len(memberships) != 1:
            continue
        root, mount, group = Path(fields[3]), Path(fields[4]), Path(memberships[0])
        if group == Path('/'):
            leaf = mount
        elif group.is_relative_to(root):
            leaf = mount/group.relative_to(root)
        else:
            raise ValueError(f'CPU cgroup membership {group} outside mounted root {root}')
        if '..' in leaf.parts or not leaf.is_dir():
            raise ValueError('CPU cgroup directory unavailable')
        quotas = []
        for parent in (leaf, *leaf.parents):
            if not parent.is_relative_to(mount):
                break
            if version == 'cgroup2':
                path = parent/'cpu.max'
                if path.is_file():
                    quotas.append(path.read_text().strip())
            else:
                quota, period = parent/'cpu.cfs_quota_us', parent/'cpu.cfs_period_us'
                if quota.is_file() and period.is_file():
                    value, interval = int(quota.read_text()), int(period.read_text())
                    if value < -1 or value == 0 or interval <= 0:
                        raise ValueError('invalid cgroup v1 CPU quota')
                    quotas.append(f'{"max" if value == -1 else value} {interval}')
        if quotas:
            return quotas
    raise ValueError('visible CPU quota mount unavailable')
