"""Prepare unit9 entry points on Linux; never publish, dispatch or run science."""
from pathlib import Path
import ast
import copy
import datetime
import hashlib
import json
import sys
from types import SimpleNamespace

assert sys.platform == "linux", "Execute preparation and controls on SSH112 only"
R = Path("/home/lbin/rbf-V2V-unit9-static-candidate-preparation-20261109")
P = Path("/home/lbin/rbf-V2V-unit8-static-candidate-preparation-20261107")
PRODUCTION_SHA = "301ba9b11546f92eadcda9cfed4670a204789c3b305a32f0ecdd1a4c6abaa9dd"
PACKAGE_SHA = "8bcf47657718e3d323146e8694acef6724e7c215c46bd86b4696caec2e1ae60d"
PIPELINE_SHA = "2ad0d2fd7d04f1304cf2ff5d993c6b5af328dc52f55ddd3c814b67fa4a67f7e4"
PREFLIGHT = "12e5a29665434234883c957f6e2b4a46"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(path, expected):
    raw = path.read_bytes()
    assert sha(raw) == expected, path.name
    return raw.decode()


def save_new(path, raw):
    if path.exists():
        assert path.read_bytes() == raw, "Existing preparation differs: " + path.name
    else:
        with path.open("xb") as stream:
            stream.write(raw)


assert not (R / "unit9-production-dispatch.once.json").exists()
assert not (R / "unit9-independent-dispatch.once.json").exists()
producer = pinned(R / "unit9-native-production-root-unsubmitted-candidate.py", PRODUCTION_SHA)
parent_independent = pinned(
    P / "unit8_complete_independent_task_unsubmitted_prepared.py",
    "5369286c729bed49fe9e0b67442938153082798f4010084067d437929a604c5f",
)
parent_dispatch = pinned(
    P / "dispatch_unit8_scientific_stages_pinned_once.py",
    "42efc118af13b4d8143cddc262033809373638479e0948ad312ee95362d7861c",
)
preflight_dispatch = pinned(
    R / "dispatch_unit9_namespace_preflight_once_prepared.py",
    "a422adfab9d9e7753f1efebc7f721971b27d5292eae44d686f1c33088a1ce57f",
)
report = R / "unit9-namespace-service-identity-fix-readback-once/namespace-preflight-report.json"
assert sha(report.read_bytes()) == "891f1143cabc62ea546aa1b3ffcfaf7d93ccc28bca6f26ff66eddf7a5463c28b"
observed = json.loads(report.read_bytes())
assert observed["task_id"] == PREFLIGHT
assert observed["complete_original_namespace_and_candidate_source_gate_passed"] is True
assert (observed["unit_index"], observed["events"], observed["factor_rows"]) == (9, 147, 12189)
assert sha((R / "unit9-derived-full-pipeline-unsubmitted-candidate.tar").read_bytes()) == PACKAGE_SHA
contract = json.loads((R / "bound-helper-candidate/unit9-source-bound-execution-contract-prepared.json").read_bytes())
assert contract["bootstrap_sha256"] == PRODUCTION_SHA
assert contract["original_work_cap"] == 65536
assert contract["semantic_ATOL_RTOL"] == [1e-8, 1e-8]
assert contract["factor_ATOL_RTOL"] == [1e-4, 1e-4]


class Constants(ast.NodeTransformer):
    def __init__(self, mapping, string_replacements):
        self.mapping = mapping
        self.string_replacements = string_replacements
        self.changes = []

    def visit_Constant(self, node):
        before = node.value
        after = self.mapping.get((type(before), before), before)
        if isinstance(after, str):
            for old, new in self.string_replacements:
                after = after.replace(old, new)
        if after != before:
            self.changes.append((before, after))
            return ast.copy_location(ast.Constant(value=after), node)
        return node


ind_tree = ast.parse(parent_independent)
ind_transform = Constants(
    {(int, 11376640): 11386880},
    [
        (str(P / "bound-helper-candidate-v2"), str(R / "bound-helper-candidate")),
        ("3e9bcb680af0139cb25448ea3637f357beddeca38a184dfcdb187741048f7b55", PACKAGE_SHA),
        ("e9951861abbfb2ea5883949d0f910ef482cadbca01cdc76962822ef5355ba0aa", PIPELINE_SHA),
        ("unit8", "unit9"),
    ],
)
ind_tree = ast.fix_missing_locations(ind_transform.visit(ind_tree))
ind_raw = (ast.unparse(ind_tree) + "\n").encode()
compile(ind_raw, "unit9-independent", "exec")
before_constants = [n.value for n in ast.walk(ast.parse(parent_independent)) if isinstance(n, ast.Constant)]
restored = copy.deepcopy(ind_tree)
after_nodes = [n for n in ast.walk(restored) if isinstance(n, ast.Constant)]
assert len(before_constants) == len(after_nodes)
for node, value in zip(after_nodes, before_constants):
    node.value = value
assert ast.dump(restored) == ast.dump(ast.parse(parent_independent))
ind_name = "unit9_complete_independent_task_prepared_20261110.py"
ind_sha = sha(ind_raw)

dispatch_transform = Constants(
    {(int, 8): 9, (int, 375): 147, (int, 48000): 12189},
    [
        ("unit8_complete_independent_task_unsubmitted_prepared.py", ind_name),
        ("unit8-native-production-root-candidate.py", "unit9-native-production-root-unsubmitted-candidate.py"),
        ("fc4eaff7cd9aaaad2760cb3b3dc89caf5ce721a0946fc5da397a6d88d6a2fa87", PRODUCTION_SHA),
        ("5369286c729bed49fe9e0b67442938153082798f4010084067d437929a604c5f", ind_sha),
        ("3e9bcb680af0139cb25448ea3637f357beddeca38a184dfcdb187741048f7b55", PACKAGE_SHA),
        ("e67c08e122184464a426e98671c1a229", PREFLIGHT),
        ("b750189becdc3bd38f0169837fa4210321523892a9d290d866b1badb14d7c155", "e214040243d1ffce1b90453895aa99de2adc661a0e427809dc2e281c6847cd69"),
        ("5f82d65db8b4b0db23f5bfd33fbcb9c4f7e09dde6898f5f5b7287cbcba861d1c", "891f1143cabc62ea546aa1b3ffcfaf7d93ccc28bca6f26ff66eddf7a5463c28b"),
        ("e9951861abbfb2ea5883949d0f910ef482cadbca01cdc76962822ef5355ba0aa", PIPELINE_SHA),
        ("bound-helper-candidate-v2", "bound-helper-candidate"),
        ("original375events approved once 20261107", "original147events approved once 20261110"),
        ("unit8", "unit9"),
    ],
)
dispatch_tree = dispatch_transform.visit(ast.parse(parent_dispatch))
resource_node = next(n for n in ast.walk(ast.parse(preflight_dispatch)) if isinstance(n, ast.FunctionDef) and n.name == "resources")


class Resources(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        if node.name == "resources":
            return copy.deepcopy(resource_node)
        return self.generic_visit(node)


dispatch_tree = Resources().visit(dispatch_tree)
# The completed preflight actually ran on the rear group; runtime selection is
# independently checked by the unchanged production entry for either group.
for node in ast.walk(dispatch_tree):
    if isinstance(node, ast.Assert):
        source = ast.unparse(node)
        if "pre.data.to_dict()" in source and "last_worker" in source:
            for child in ast.walk(node):
                if isinstance(child, ast.Constant) and child.value == "ubuntu26-2:gpu0,1,2,3":
                    child.value = "ubuntu26-2:gpu4,5,6,7"
dispatch_tree = ast.fix_missing_locations(dispatch_tree)
dispatch_raw = (ast.unparse(dispatch_tree) + "\n").encode()
dispatch_name = "dispatch_unit9_scientific_stages_prepared_20261110.py"
scope = {"__name__": "unit9_preparation_fixture_only", "__file__": str(R / dispatch_name)}
exec(compile(dispatch_raw, dispatch_name, "exec"), scope)
fixture = dict(approved=True, explicit_user_reply="fixture only, not authorization", scope="V2V-unit9-first-production-and-six-checks-once", unit_index=9, events=147, factor_rows=12189, production_entry_SHA256=PRODUCTION_SHA, independent_entry_SHA256=ind_sha, package_SHA256=PACKAGE_SHA, semantic_ATOL_RTOL=[1e-8, 1e-8], factor_ATOL_RTOL=[1e-4, 1e-4], production_attempts=1, independent_attempts=1, automatic_retry=False)
scope["check_grant"](fixture)
negative_grants = dict(approved=False, explicit_user_reply="", scope="old-unit8", unit_index=8, events=148, factor_rows=12190, production_entry_SHA256="bad", independent_entry_SHA256="bad", package_SHA256="bad", semantic_ATOL_RTOL=[1e-4, 1e-4], factor_ATOL_RTOL=[1e-2, 1e-2], production_attempts=2, independent_attempts=True, automatic_retry=True)
for key, value in negative_grants.items():
    changed = dict(fixture, **{key: value})
    try:
        scope["check_grant"](changed)
    except AssertionError:
        pass
    else:
        raise AssertionError("Missing grant rejection: " + key)

front = "ubuntu26-2:gpu0,1,2,3"
rear = "ubuntu26-2:gpu4,5,6,7"
whole = "ubuntu26-2:gpu0,1,2,3,4,5,6,7"
stamp = datetime.datetime.now(datetime.timezone.utc)
workers = {key: dict(id=key, task=None, last_activity_time=stamp, queues=[dict(name="GPU4-2080ti" if key != whole else "GPU8-2080ti", num_tasks=0)]) for key in [front, rear, whole]}


def route(sample):
    rows = [SimpleNamespace(id=k, to_dict=lambda value=v: value) for k, v in sample.items()]
    client = SimpleNamespace(workers=SimpleNamespace(get_all=lambda: SimpleNamespace(response=rows)))
    ns = dict(datetime=datetime, client=client)
    module = ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(resource_node)], type_ignores=[]))
    exec(compile(module, "original-unit9-resource-gate", "exec"), ns)
    return ns["resources"]()


assert len(route(workers)) == 2
for busy in [front, rear]:
    sample = copy.deepcopy(workers)
    sample[busy]["task"] = {"id": "unrelated-existing-task"}
    assert len(route(sample)) == 1
negative_routes = []
sample = copy.deepcopy(workers)
sample[front]["task"] = sample[rear]["task"] = {"id": "busy"}
negative_routes.append(sample)
sample = copy.deepcopy(workers)
sample[whole]["task"] = {"id": "overlap"}
negative_routes.append(sample)
for key in [front, rear, whole]:
    sample = copy.deepcopy(workers)
    sample[key]["last_activity_time"] = stamp - datetime.timedelta(seconds=150)
    negative_routes.append(sample)
for key in [front, rear]:
    sample = copy.deepcopy(workers)
    sample[key]["queues"][0]["num_tasks"] = 1
    negative_routes.append(sample)
sample = copy.deepcopy(workers)
sample["unapproved-host"] = copy.deepcopy(workers[front])
negative_routes.append(sample)
for sample in negative_routes:
    try:
        route(sample)
    except AssertionError:
        pass
    else:
        raise AssertionError("Missing physical-route rejection")

save_new(R / ind_name, ind_raw)
save_new(R / dispatch_name, dispatch_raw)
result = dict(at=datetime.datetime.now().astimezone().isoformat(), kind="unit9_scientific_entry_preparation_only", unit_index=9, events=147, factor_rows=12189, package_SHA256=PACKAGE_SHA, production_entry_SHA256=PRODUCTION_SHA, independent_entry=dict(file=ind_name, bytes=len(ind_raw), sha256=ind_sha), dispatcher=dict(file=dispatch_name, bytes=len(dispatch_raw), sha256=sha(dispatch_raw)), parent_independent_SHA256=sha(parent_independent.encode()), parent_dispatcher_SHA256=sha(parent_dispatch.encode()), independent_reverse_AST_identical=True, independent_scope_binding_constant_changes=len(ind_transform.changes), dispatcher_changes="unit9 scope and source pins; exact existing unit9 preflight resource function; actual rear preflight identity", grant_positive=1, grant_rejections=len(negative_grants), routing_positive=3, routing_rejections=len(negative_routes), production_source_and_package_unchanged=True, scientific_grant_created=False, Task_created=False, numerical_execution=False, original_work_cap=65536, semantic_ATOL_RTOL=[1e-8, 1e-8], factor_ATOL_RTOL=[1e-4, 1e-4], automatic_retry=False, Mac_computation=False)
out = R / "unit9-scientific-entry-preparation-20261110.json"
with out.open("x") as stream:
    json.dump(result, stream, indent=2)
    stream.write("\n")
print(json.dumps(result))
