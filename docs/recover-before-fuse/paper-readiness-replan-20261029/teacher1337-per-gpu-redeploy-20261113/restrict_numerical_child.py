"""Candidate Linux child restrictions; not yet admitted for real teacher data.

The child drops root identity/capabilities and adds Landlock write restrictions
and a seccomp socket-family filter. No host policy or container privilege is
relaxed. The launcher must use close_fds=True and provide an independently
reviewed input namespace, readable libraries, and dedicated writable output.

References:
https://docs.kernel.org/userspace-api/landlock.html
https://docs.kernel.org/userspace-api/seccomp_filter.html
"""
from pathlib import Path
import argparse
import ctypes
import ctypes.util
import errno
import json
import os
import platform
import socket
import sys


class Ruleset(ctypes.Structure):
    _fields_ = [('handled_access_fs', ctypes.c_uint64)]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int32)]


class ArgComparison(ctypes.Structure):
    _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_uint),
                ('datum_a', ctypes.c_uint64), ('datum_b', ctypes.c_uint64)]


def status():
    wanted = {'Uid', 'Gid', 'CapInh', 'CapPrm', 'CapEff', 'CapAmb', 'NoNewPrivs', 'Seccomp', 'Seccomp_filters'}
    return {k: v.strip() for k, v in (line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines()) if k in wanted}


def checked(result, operation):
    if result < 0:
        e = ctypes.get_errno()
        raise OSError(e, operation + ': ' + os.strerror(e))
    return result


def apply(writable, uid, gid):
    assert sys.platform == 'linux' and platform.machine() == 'x86_64'
    assert os.geteuid() == 0, 'This candidate requires a root launcher solely to drop the numerical child identity'
    assert uid != 0 and gid != 0
    assert len(os.listdir('/proc/self/task')) == 1, 'Apply before starting threads'
    for item in Path('/proc/self/fd').iterdir():
        try:
            target = os.readlink(item)
        except FileNotFoundError:
            continue
        assert not target.startswith('socket:'), 'Inherited sockets are forbidden'
    paths = [Path(p).absolute() for p in writable]
    assert paths and len(paths) == len(set(paths))
    for p in paths:
        assert p.exists() and not any(q.is_symlink() for q in (p, *p.parents))
        assert str(p) not in ('/', '/home', '/root', '/usr', '/etc', '/Volumes', '/clearml_agent_cache')
    before = status()
    library = ctypes.util.find_library('seccomp')
    assert library, 'libseccomp is required; never silently omit the socket filter'
    sec = ctypes.CDLL(library, use_errno=True)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.prctl.restype = ctypes.c_int
    # These syscall numbers are the Linux x86_64 UAPI; other architectures fail.
    create, add, restrict = 444, 445, 446
    abi = checked(libc.syscall(ctypes.c_long(create), ctypes.c_void_p(), ctypes.c_size_t(0), ctypes.c_uint(1)), 'Landlock ABI query')
    assert abi >= 3, 'Do not weaken truncate or cross-directory protection on an older ABI'
    mutation_bits = [1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    handled = sum(1 << bit for bit in mutation_bits)
    rule = Ruleset(handled)
    fd = checked(libc.syscall(ctypes.c_long(create), ctypes.byref(rule), ctypes.c_size_t(ctypes.sizeof(rule)), ctypes.c_uint(0)), 'create Landlock ruleset')
    try:
        for path in paths:
            parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                allowed = handled if path.is_dir() else ((1 << 1) | (1 << 14))
                beneath = PathRule(allowed, parent)
                checked(libc.syscall(ctypes.c_long(add), ctypes.c_int(fd), ctypes.c_int(1), ctypes.byref(beneath), ctypes.c_uint(0)), 'add writable path')
            finally:
                os.close(parent)
        checked(libc.prctl(ctypes.c_int(38), ctypes.c_ulong(1), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0)), 'set no_new_privs')
        os.setgroups([])
        os.setresgid(gid, gid, gid)
        os.setresuid(uid, uid, uid)
        dropped = status()
        assert os.getresuid() == (uid, uid, uid) and os.getresgid() == (gid, gid, gid)
        assert all(int(dropped[key], 16) == 0 for key in ('CapInh', 'CapPrm', 'CapEff', 'CapAmb'))
        assert dropped['NoNewPrivs'] == '1'
        checked(libc.syscall(ctypes.c_long(restrict), ctypes.c_int(fd), ctypes.c_uint(0)), 'restrict child filesystem mutations')
    finally:
        os.close(fd)
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_release.argtypes = [ctypes.c_void_p]
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sec.seccomp_syscall_resolve_name.restype = ctypes.c_int
    sec.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint, ctypes.POINTER(ArgComparison)]
    sec.seccomp_rule_add_array.restype = ctypes.c_int
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_load.restype = ctypes.c_int
    context = sec.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW; native architecture only.
    assert context
    denied = 0x00050000 | errno.EPERM
    try:
        for name in ('socket', 'socketpair'):
            nr = sec.seccomp_syscall_resolve_name(name.encode())
            assert nr >= 0
            comparison = ArgComparison(0, 1, socket.AF_UNIX, 0)  # SCMP_CMP_NE.
            assert sec.seccomp_rule_add_array(context, denied, nr, 1, ctypes.byref(comparison)) == 0
        for name in ('io_uring_setup', 'io_uring_enter', 'io_uring_register', 'pidfd_getfd',
                     'ptrace', 'process_vm_readv', 'process_vm_writev', 'bpf', 'setns', 'unshare'):
            nr = sec.seccomp_syscall_resolve_name(name.encode())
            assert nr >= 0, name
            assert sec.seccomp_rule_add_array(context, denied, nr, 0, None) == 0, name
        assert sec.seccomp_load(context) == 0
    finally:
        sec.seccomp_release(context)
    after = status()
    assert after['NoNewPrivs'] == '1' and after['Seccomp'] == '2'
    assert all(int(after[key], 16) == 0 for key in ('CapInh', 'CapPrm', 'CapEff', 'CapAmb'))
    return dict(landlock_abi=abi, uid=uid, gid=gid, before=before, after=after,
                writable_paths=[str(p) for p in paths], non_UNIX_socket_creation_denied=True,
                host_security_policy_modified=False, privileges_added=False,
                actual_input_namespace_qualified=False, numerical_execution=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--writable', action='append', required=True)
    parser.add_argument('--uid', type=int, default=65534)
    parser.add_argument('--gid', type=int, default=65534)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    assert command and Path(command[0]).is_absolute()
    proof = apply(args.writable, args.uid, args.gid)
    print(json.dumps(dict(child_restrictions=proof)), file=sys.stderr, flush=True)
    env = dict(os.environ)
    for key in list(env):
        if key in ('CLEARML_API_ACCESS_KEY', 'CLEARML_API_SECRET_KEY', 'CLEARML_CONFIG_FILE'):
            env.pop(key)
    os.execve(command[0], command, env)


if __name__ == '__main__':
    main()

