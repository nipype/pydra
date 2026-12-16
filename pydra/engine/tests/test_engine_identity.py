"""The engine identity a vendored copy of pydra declares for its execution context."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import pydra.utils
from pydra.engine import context

COMMIT = "0123456789abcdef0123456789abcdef01234567"
PACKAGE = "vendored_x"
# every reference to pydra's package outside a string, as a vendoring rewrite makes it
REWRITE = re.compile(r"(?<![\w.\"'/-])pydra(?=[.\s])")


@pytest.fixture
def declared(monkeypatch):
    """Declare an engine identity, as a vendoring refresh's ``_engine.py`` does"""

    def declare(requires):
        identity = {"version": "1.0", "commit": COMMIT, "requires": requires}
        monkeypatch.setattr(context, "engine_identity", lambda: identity)
        context._engine_closure.cache_clear()
        return identity

    yield declare
    context._engine_closure.cache_clear()


def test_no_declaration_without_the_generated_module():
    """pydra itself declares nothing: the engine is recorded by the distribution that
    owns it, as before"""
    assert context.engine_identity() is None


def test_engine_without_a_declaration_is_recorded_by_its_owner(monkeypatch):
    """With no declaration the engine's modules go through the owner lookup, unchanged"""
    looked_up = []
    real = context._owners

    def recording(module):
        looked_up.append(module)
        return real(module)

    monkeypatch.setattr(context, "_owners", recording)
    context.package_versions({"pydra.engine.job", "attrs"})
    assert looked_up == ["attrs", "pydra.engine.job"]


def test_declared_engine_is_recorded_as_pydra_at_its_commit(declared, monkeypatch):
    """A declared engine is recorded as ``pydra: <version>@<commit>`` with its declared
    requirements' installed closure, and its modules are not looked up"""
    declared(["attrs>=20", "not-installed-anywhere>=1", "pywin32; sys_platform=='x'"])
    looked_up = []
    real = context._owners
    monkeypatch.setattr(context, "_owners", lambda m: looked_up.append(m) or real(m))
    versions = context.package_versions({"pydra.engine.job", "pydra.utils.hash"})
    attrs_dist = context._distributions()["attrs"]
    expected = {"pydra": f"1.0@{COMMIT}", "attrs": attrs_dist.identity}
    for dep in context._requirements("attrs"):
        expected[dep] = context._distributions()[dep].identity
    assert versions == dict(sorted(expected.items()))
    assert looked_up == []


def test_a_malformed_declaration_is_refused():
    """A declaration that is not exactly a version, a 40-hex commit and a list of valid
    requirements is refused, naming what is wrong"""
    for bad in (
        {"version": "1.0", "commit": "abc", "requires": []},
        {"version": "1.0", "commit": COMMIT, "requires": "attrs"},
        {"commit": COMMIT, "requires": []},
        {"version": "", "commit": COMMIT, "requires": []},
        {"version": "1.0@x", "commit": COMMIT, "requires": []},
        {"version": "1.0", "commit": COMMIT, "requires": [], "extra": 1},
    ):
        with pytest.raises(ValueError, match="__engine_identity__"):
            context._checked_identity(bad)
    for spec in ("attrs >=", "click!!"):
        with pytest.raises(ValueError, match=re.escape(repr(spec))):
            context._checked_identity(
                {"version": "1.0", "commit": COMMIT, "requires": ["attrs>=20", spec]}
            )


def test_a_generated_module_without_a_declaration_is_refused(monkeypatch):
    """A generated ``_engine.py`` that declares nothing is refused; an import error of
    something else in it is raised as it is"""
    import types

    def generated(name):
        if name.endswith(".utils._engine"):
            return types.ModuleType(name)
        raise AssertionError(name)

    monkeypatch.setattr(context.importlib, "import_module", generated)
    context.engine_identity.cache_clear()
    try:
        with pytest.raises(ValueError, match="__engine_identity__"):
            context.engine_identity()

        def broken(name):
            raise ModuleNotFoundError("No module named 'missing'", name="missing")

        monkeypatch.setattr(context.importlib, "import_module", broken)
        context.engine_identity.cache_clear()
        with pytest.raises(ModuleNotFoundError, match="missing"):
            context.engine_identity()
    finally:
        monkeypatch.undo()
        context.engine_identity.cache_clear()


def test_an_installed_pydra_beside_the_declared_engine_is_unknown(
    declared, monkeypatch
):
    """An installed pydra reached beside a declared engine, by one of its modules or
    through the declared requirements, never overwrites the declared entry: ``pydra`` is
    None, so the context is unknown and reused by no other process"""
    monkeypatch.setattr(context, "_ROOT", "vx_fake.pydra")
    declared(["attrs>=20"])
    alone = context.package_versions({"vx_fake.pydra.engine.job"})
    assert alone["pydra"] == f"1.0@{COMMIT}"
    beside = context.package_versions({"vx_fake.pydra.engine.job", "pydra.engine.job"})
    assert beside["pydra"] is None
    declared(["attrs>=20", "pydra"])
    pulled = context.package_versions({"vx_fake.pydra.engine.job"})
    assert pulled["pydra"] is None
    # a reached module named pydra that no distribution owns
    monkeypatch.setattr(context, "_owners", lambda module: None)
    declared(["attrs>=20"])
    unowned = context.package_versions({"vx_fake.pydra.engine.job", "pydra"})
    assert unowned["pydra"] is None


def test_requirement_closure_leaves_out_a_cycle(monkeypatch):
    """A distribution that its own requirements require again is not in its closure"""
    from types import SimpleNamespace

    fake = {
        "a": SimpleNamespace(requires=["b"]),
        "b": SimpleNamespace(requires=["a", "c"]),
        "c": SimpleNamespace(requires=[]),
    }
    monkeypatch.setattr(context, "_distributions", lambda: fake)
    assert context._closure(("b",), "a") == {"b", "c"}
    assert context._closure(("b",)) == {"a", "b", "c"}


def _vendor(dest: Path) -> Path:
    tree = dest / PACKAGE / "pydra"
    shutil.copytree(
        Path(pydra.utils.__file__).parent.parent,
        tree,
        ignore=shutil.ignore_patterns("tests", "__pycache__", "conftest.py"),
    )
    (dest / PACKAGE / "__init__.py").write_text("")
    for path in tree.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        path.write_text(REWRITE.sub(f"{PACKAGE}.pydra", source), encoding="utf-8")
    return tree


PROBE = """
import importlib
import json
from {root}.compose import python
from {root}.engine import context


@python.define
def Add(a: int) -> int:
    return a + 1


for module in {extra!r}:  # an installed pydra beside the copy
    importlib.import_module(module)
modules = context.reached_modules(Add(a=1)) | set({extra!r})
print(json.dumps(context.package_versions(modules)))
"""


def test_vendored_copy_records_pydra_at_its_commit(tmp_path):
    """A copy under another root, with the declaration a refresh writes, records pydra at
    its commit and pydra's requirements, and no module or distribution of the copy; without
    the declaration its engine is recorded by its (absent) owner"""
    tree = _vendor(tmp_path)
    root = f"{PACKAGE}.pydra"
    env = dict(os.environ, PYTHONPATH=str(tmp_path), PYDRA_USER_PACKAGES=f"-{PACKAGE}")
    env.pop("PYDRA_CODE_HASH", None)

    def run(*extra: str) -> dict:
        done = subprocess.run(
            [sys.executable, "-c", PROBE.format(root=root, extra=list(extra))],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    undeclared = run()
    assert any(k.startswith(f"{root}.") for k in undeclared)
    assert "pydra" not in undeclared
    (tree / "utils" / "_engine.py").write_text(
        f"__engine_identity__ = {{'version': '1.0', 'commit': {COMMIT!r}, "
        "'requires': ['attrs>=24']}\n"
    )
    versions = run()
    assert versions["pydra"] == f"1.0@{COMMIT}"
    assert "attrs" in versions
    assert not any(PACKAGE in k for k in versions)
    assert None not in versions.values()
    # an installed pydra reached beside the copy makes the context unknown
    assert run("pydra.engine.job")["pydra"] is None


def _old_requirements(name: str) -> frozenset[str]:
    """The requirement closure as pydra computed it before the declaration existed"""
    from packaging.requirements import InvalidRequirement, Requirement

    distributions = context._distributions()
    closure, stack = set(), [name]
    while stack:
        for spec in distributions[stack.pop()].requires:
            try:
                requirement = Requirement(spec)
            except InvalidRequirement:
                continue
            if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                continue
            dep = context._normalise(requirement.name)
            if dep in distributions and dep not in closure and dep != name:
                closure.add(dep)
                stack.append(dep)
    return frozenset(closure)


def test_requirement_closures_unchanged():
    """Every installed distribution's closure is what it was, so no recorded
    ``packages`` moves"""
    for name in context._distributions():
        assert context._requirements(name) == _old_requirements(name), name
