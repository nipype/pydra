"""No new ``getattr``/``hasattr`` probes for a literal attribute in pydra/engine and pydra/workers.

A member that code needs from a pydra type is declared on that type (or its protocol) and read
directly. A probe stays only where the object is foreign or the attribute is optional by design,
listed in ``ALLOWED`` with its reason.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).parents[2]  # pydra/
PACKAGES = ("engine", "workers")

# (path under pydra/, object expression, attribute): why a probe is right there
ALLOWED: dict[tuple[str, str, str], str] = {
    (
        "engine/absent.py",
        "f",
        "container_path",
    ): "only shell fields carry a container path",
    ("engine/absent.py", "task", "__checksum__"): "a task may define this hook",
    (
        "engine/audit.py",
        "job.task",
        "executable",
    ): "only shell tasks define an executable",
    ("engine/context.py", "module", "__file__"): "a module may have no file",
    (
        "engine/context.py",
        "module",
        "__engine_identity__",
    ): "a generated module that may lack it; its absence is refused as malformed",
    ("engine/context.py", "task", "__checksum__"): "in the base branch, unchanged here",
    ("engine/graph.py", "nd", "_task"): "in the base branch, unchanged here",
    ("engine/graph.py", "self", "sorted_nodes"): "in the base branch, unchanged here",
    (
        "engine/job.py",
        "self.task",
        "__checksum__",
    ): "in the base branch, unchanged here",
    (
        "engine/lazy.py",
        "job.store",
        "readonly_caches",
    ): "in the base branch, unchanged here",
    ("engine/lease.py", "errno", "ESTALE"): "not defined on every platform",
    ("engine/lease.py", "fn", "__module__"): "a callable may have no module",
    ("engine/lease.py", "fn", "__qualname__"): "a callable may have no qualified name",
    (
        "engine/resident.py",
        "measure",
        "__qualname__",
    ): "a callable may have no qualified name",
    ("engine/lease.py", "os", "getuid"): "POSIX only",
    ("engine/lease.py", "os", "register_at_fork"): "POSIX only",
    ("engine/lease.py", "signal", "SIGKILL"): "POSIX only",
    (
        "engine/portable/errors.py",
        "type",
        "__module__",
    ): "a type annotation may not have it",
    (
        "engine/portable/errors.py",
        "type",
        "__qualname__",
    ): "a type annotation may not have it",
    ("engine/portable/store.py", "errno", "ESTALE"): "not defined on every platform",
    (
        "engine/portable/store.py",
        "hook",
        "__qualname__",
    ): "a callable may have no qualified name",
    ("engine/portable/store.py", "os", "sync"): "POSIX only",
    ("engine/procgroup.py", "os", "waitid"): "POSIX only",
    ("engine/procgroup.py", "subprocess", "CREATE_NEW_PROCESS_GROUP"): "Windows only",
    (
        "engine/runner.py",
        "exc",
        "recorded_traceback",
    ): "set by result_error on an exception of any class",
    ("engine/runner.py", "value", "__getitem__"): "an upstream value of any type",
    ("engine/runner.py", "value", "__len__"): "an upstream value of any type",
    (
        "engine/state.py",
        "self",
        "_current_combiner_all",
    ): "in the base branch, unchanged here",
    (
        "engine/state.py",
        "self",
        "_current_splitter",
    ): "in the base branch, unchanged here",
    (
        "engine/state.py",
        "self",
        "_current_splitter_rpn",
    ): "in the base branch, unchanged here",
    (
        "engine/state.py",
        "self",
        "_prev_state_combiner",
    ): "in the base branch, unchanged here",
    (
        "engine/state.py",
        "self",
        "_prev_state_combiner_all",
    ): "in the base branch, unchanged here",
    (
        "engine/state.py",
        "self",
        "_prev_state_splitter",
    ): "in the base branch, unchanged here",
    (
        "engine/state.py",
        "st",
        "group_for_inputs_final",
    ): "in the base branch, unchanged here",
    ("engine/state.py", "st", "keys_final"): "in the base branch, unchanged here",
    ("engine/store.py", "error", "winerror"): "Windows only",
    ("engine/store.py", "lease", "lost"): "in the base branch, unchanged here",
    ("engine/store.py", "lease", "prove"): "in the base branch, unchanged here",
    ("engine/store.py", "raised", "winerror"): "Windows only",
    (
        "engine/submitter.py",
        "store",
        "cache_root",
    ): "in the base branch, unchanged here",
    (
        "engine/workflow.py",
        "node",
        "fut_combiner",
    ): "in the base branch, unchanged here",
    ("workers/cf.py", "os", "sched_getaffinity"): "Linux only",
    ("workers/pool/calibration.py", "os", "O_NOFOLLOW"): "POSIX only",
    ("workers/pool/pool.py", "obj", "__module__"): "an object of any type",
    ("workers/pool/pool.py", "obj", "__qualname__"): "an object of any type",
    (
        "workers/pool/pool.py",
        "store",
        "committed",
    ): "a ResultStore need not read committed records; by_reference requires it",
    (
        "workers/pool/samples.py",
        "info",
        "peak_wset",
    ): "psutil reports it on Windows only",
    ("workers/pool/samples.py", "os", "sched_getaffinity"): "Linux only",
    ("workers/pool/storage.py", "errno", "ESTALE"): "not defined on every platform",
    (
        "workers/pool/worker.py",
        "batched",
        "__module__",
    ): "a callable may have no module",
    (
        "workers/pool/worker.py",
        "batched",
        "__qualname__",
    ): "a callable may have no qualified name",
    ("workers/pool/worker.py", "group", "members"): "a resident object of any provider",
    ("workers/pool/worker.py", "obj", "group"): "a resident object of any provider",
    ("workers/pool/worker.py", "os", "O_NOFOLLOW"): "POSIX only",
    ("workers/slurm.py", "os", "getuid"): "POSIX only",
}


def probes() -> dict[tuple[str, str, str], list[int]]:
    found: dict[tuple[str, str, str], list[int]] = {}
    for package in PACKAGES:
        for path in sorted((ROOT / package).rglob("*.py")):
            if "tests" in path.relative_to(ROOT).parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id in ("getattr", "hasattr")
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                ):
                    key = (
                        path.relative_to(ROOT).as_posix(),
                        ast.unparse(node.args[0]),
                        node.args[1].value,
                    )
                    found.setdefault(key, []).append(node.lineno)
    return found


def test_no_new_capability_probes():
    new = {k: v for k, v in probes().items() if k not in ALLOWED}
    assert (
        not new
    ), "declare the member and read it directly, or allow it with a reason: " + (
        "; ".join(
            f"{p}:{lines} {obj}.{attr}" for (p, obj, attr), lines in sorted(new.items())
        )
    )


def test_every_allowed_probe_exists():
    stale = sorted(set(ALLOWED) - set(probes()))
    assert not stale, f"remove from ALLOWED: {stale}"
