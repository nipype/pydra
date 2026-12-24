"""A reference for the elements and values of a reader node, computed from the DAG by hand,
without ``State``: every node's elements carry their coordinates on the splits they hold,
and a reader without a splitter joins its inputs on the splits they share and crosses the
rest. An explicit outer splitter crosses the inputs it names, a zip pairs them by position,
and an inner split expands each element of its source by the source's items.
"""

import itertools
import typing as ty

from pydra.compose import python, workflow

# -- tasks ---------------------------------------------------------------------------------


@python.define
def Ident(x: int) -> int:
    return x


@python.define
def Inc(x: int) -> int:
    return x + 1


@python.define
def Dbl(x: int) -> int:
    return 2 * x


@python.define
def Mul(x: int, y: int) -> int:
    return x * y


@python.define
def Add(x: int, d: int) -> int:
    return x + d


@python.define
def Items(r: int) -> list[int]:
    return [10 * r + i for i in range(r % 10)]


@python.define
def Small(x: int) -> bool:
    return x < 10


@python.define
def Len(x: list[int]) -> int:
    return len(x)


@python.define
def Collect(a: ty.Any, b: ty.Any = None, c: ty.Any = None, x: ty.Any = None) -> str:
    return f"{a}|{b}|{c}|{x}"


def items(r):
    return [10 * r + i for i in range(r % 10)]


DATA = {"rect": [3, 13], "ragged": [2, 3]}
QS = [7, 8]
YS = [2, 5]

# -- the upstream nodes: how each is added, and its elements (coordinates, value) ----------

# name: (dependencies, builder(nodes, rs) -> node outputs, elements(nodes, rs))
UPSTREAMS: dict[str, tuple] = {}


def _same(parent, f):
    return lambda el, rs: [(c, f(v)) for c, v in el[parent]]


UPSTREAMS.update(
    {
        "R": (
            (),
            lambda n, rs: workflow.add(Ident().split("x", x=rs), name="R"),
            lambda el, rs: [({"R": i}, r) for i, r in enumerate(rs)],
        ),
        "Q": (
            (),
            lambda n, rs: workflow.add(Ident().split("x", x=QS), name="Q"),
            lambda el, rs: [({"Q": j}, q) for j, q in enumerate(QS)],
        ),
        "S": (
            ("R",),
            lambda n, rs: workflow.add(Inc(x=n["R"].out), name="S"),
            _same("R", lambda v: v + 1),
        ),
        "T": (
            ("R",),
            lambda n, rs: workflow.add(Dbl(x=n["R"].out), name="T"),
            _same("R", lambda v: 2 * v),
        ),
        "S2": (
            ("S",),
            lambda n, rs: workflow.add(Inc(x=n["S"].out), name="S2"),
            _same("S", lambda v: v + 1),
        ),
        "S3": (
            ("S2",),
            lambda n, rs: workflow.add(Inc(x=n["S2"].out), name="S3"),
            _same("S2", lambda v: v + 1),
        ),
        "G": (
            ("R",),
            lambda n, rs: workflow.add(
                Mul(x=n["R"].out).split(["_R", "y"], y=YS), name="G"
            ),
            lambda el, rs: [
                ({**c, "G": k}, v * y) for c, v in el["R"] for k, y in enumerate(YS)
            ],
        ),
        "GC": (
            ("R",),
            lambda n, rs: workflow.add(
                Mul(x=n["R"].out).split(["_R", "y"], y=YS).combine("y"), name="GC"
            ),
            lambda el, rs: [(c, [v * y for y in YS]) for c, v in el["R"]],
        ),
        "GS": (
            ("G",),
            lambda n, rs: workflow.add(Inc(x=n["G"].out), name="GS"),
            _same("G", lambda v: v + 1),
        ),
        "A": (
            ("R",),
            lambda n, rs: workflow.add(Items(r=n["R"].out), name="A"),
            _same("R", items),
        ),
        "B": (
            ("A",),
            lambda n, rs: workflow.add(Inc().split("x", x=n["A"].out), name="B"),
            lambda el, rs: [
                ({**c, "A[]": k}, it + 1) for c, v in el["A"] for k, it in enumerate(v)
            ],
        ),
        "BK": (
            ("A", "S"),
            lambda n, rs: workflow.add(
                Add(d=n["S"].out).split(("_S", "x"), x=n["A"].out), name="BK"
            ),
            lambda el, rs: [
                ({**c, "A[]": k}, it + s)
                for (c, v), (_, s) in zip(el["A"], el["S"])
                for k, it in enumerate(v)
            ],
        ),
        "E": (
            ("B",),
            lambda n, rs: workflow.add(Dbl(x=n["B"].out), name="E"),
            _same("B", lambda v: 2 * v),
        ),
        "AD": (
            ("A",),
            lambda n, rs: workflow.add(Len(x=n["A"].out), name="AD"),
            _same("A", len),
        ),
        "AL": (
            (),
            lambda n, rs: workflow.add(Items().split("r", r=rs), name="AL"),
            lambda el, rs: [({"AL": i}, items(r)) for i, r in enumerate(rs)],
        ),
        "ALD": (
            ("AL",),
            lambda n, rs: workflow.add(Len(x=n["AL"].out), name="ALD"),
            _same("AL", len),
        ),
        "ZRQ": (
            ("R", "Q"),
            lambda n, rs: workflow.add(
                Add(x=n["R"].out, d=n["Q"].out).split(("_R", "_Q")), name="ZRQ"
            ),
            lambda el, rs: [
                ({**c, **c2}, v + w) for (c, v), (c2, w) in zip(el["R"], el["Q"])
            ],
        ),
        "PRQ": (
            ("R", "Q"),
            lambda n, rs: workflow.add(Add(x=n["R"].out, d=n["Q"].out), name="PRQ"),
            lambda el, rs: [
                ({**c, **c2}, v + w) for c, v in el["R"] for c2, w in el["Q"]
            ],
        ),
        "GT": (
            ("R",),
            lambda n, rs: workflow.add(Small(x=n["R"].out), name="GT"),
            _same("R", lambda v: v < 10),
        ),
    }
)

# an outcome the oracle requires to be refused
REFUSE = "refuse"

# the inner-split modes, by the source whose items the reader splits
SOURCES = {"inner": "A", "innerkey": "A", "innerL": "AL", "innerLkey": "AL"}
MODES = ("plain", "outer", "zip", "zipsub", "gate", "gatezip", *SOURCES)
# the modes of three inputs (two-input shapes take every mode)
MODES_OF_THREE = ("plain", "zipsub", "gate", "gatezip", "inner")


def _closure(names):
    order, seen = [], set()

    def visit(n):
        if n in seen:
            return
        for d in UPSTREAMS[n][0]:
            visit(d)
        seen.add(n)
        order.append(n)

    for n in names:
        visit(n)
    return order


def elements(names, rs):
    """Every listed node's elements, with its dependencies'"""
    el = {}
    for n in _closure(names):
        el[n] = UPSTREAMS[n][2](el, rs)
    return el


def _join(base, inputs):
    """Join each input on the coordinates it shares with what is joined so far"""
    rows = base
    for elems in inputs:
        rows = [
            ({**c, **c2}, vals + (v2,))
            for c, vals in rows
            for c2, v2 in elems
            if all(c[k] == c2[k] for k in c.keys() & c2.keys())
        ]
    return rows


def _zip(inputs):
    """Position pairs of equal-length inputs, their coordinates merged; None if the
    lengths differ"""
    if len({len(e) for e in inputs}) != 1:
        return None
    rows = []
    for combo in zip(*inputs):
        coords = {}
        for c, _ in combo:
            coords.update(c)
        rows.append((coords, tuple(v for _, v in combo)))
    return rows


def expected(chosen: tuple, mode: str, rs: list) -> list[str] | str | None:
    """The reader's values, as ``Collect`` formats them (a gated-off element as
    ``ABSENT``), sorted; `REFUSE` if the request has no meaning to give (a key whose
    operand does not share the inner-split source's split); None if the shape is not a
    valid request (a zip of inputs of different lengths)"""
    source = SOURCES.get(mode)
    gate = mode.startswith("gate")
    el = elements(
        list(chosen) + ([source] if source else []) + (["GT"] if gate else []), rs
    )
    inputs = [el[n] for n in chosen]
    if mode in ("zipsub", "gatezip"):
        named = 2 if mode == "zipsub" else len(chosen)
        zipped = _zip(inputs[:named])
        if zipped is None:
            return None
        rows = _join(zipped, inputs[named:])
    elif mode in ("plain", "gate"):
        rows = _join([({}, ())], inputs)
    if mode in ("zipsub", "gatezip", "plain", "gate"):
        if gate:
            rows = [
                (vals if on else None, None)
                for c, vals in rows
                for c2, on in el["GT"]
                if all(c[k] == c2[k] for k in c.keys() & c2.keys())
            ]
        else:
            rows = [(vals, None) for _, vals in rows]
    elif mode == "outer":
        rows = [
            (tuple(v for _, v in combo), None) for combo in itertools.product(*inputs)
        ]
    elif mode == "zip":
        zipped = _zip(inputs)
        if zipped is None:
            return None
        rows = [(vals, None) for _, vals in zipped]
    elif mode in SOURCES:
        held = set(el[source][0][0]) | {f"{source}[]"}
        if mode.endswith("key") and not set(el[chosen[0]][0][0]) <= held:
            return REFUSE
        base = [
            ({**c, f"{source}[]": k}, (), it)
            for c, v in el[source]
            for k, it in enumerate(v)
        ]
        joined = []
        for c, vals, it in base:
            for c2, vals2 in _join([(c, ())], inputs):
                joined.append((vals2, it))
        rows = joined
    out = []
    for vals, x in rows:
        if vals is None:
            out.append("ABSENT")
            continue
        padded = list(vals) + [None] * (3 - len(vals))
        out.append(f"{padded[0]}|{padded[1]}|{padded[2]}|{x}")
    return sorted(out)


def valid(chosen: tuple, mode: str) -> bool:
    """Whether a shape is a request the sweep makes"""
    if len(set(chosen)) != len(chosen):
        return False
    if mode in ("outer", "zip", "gatezip") and len(chosen) < 2:
        return False
    if mode == "zipsub" and len(chosen) != 3:
        return False
    if mode.startswith("gate") and "GT" in chosen:
        return False
    if len(chosen) == 3 and mode not in MODES_OF_THREE:
        return False
    return True


def build(chosen: tuple, mode: str, name: str):
    """A workflow adding the chosen upstreams and the reader ``M``"""

    def construct(r: list[int]) -> ty.Any:
        nodes = {}
        source = SOURCES.get(mode)
        gate = mode.startswith("gate")
        extra = ([source] if source else []) + (["GT"] if gate else [])
        for n in _closure(list(chosen) + extra):
            nodes[n] = UPSTREAMS[n][1](nodes, r)
        kwargs = dict(zip("abc", (nodes[n].out for n in chosen)))
        reader = Collect(**kwargs)
        if mode == "outer":
            reader = reader.split([f"_{n}" for n in chosen])
        elif mode in ("zip", "gatezip"):
            reader = reader.split(tuple(f"_{n}" for n in chosen))
        elif mode == "zipsub":
            reader = reader.split(tuple(f"_{n}" for n in chosen[:2]))
        elif mode.endswith("key"):
            reader = reader.split((f"_{chosen[0]}", "x"), x=nodes[source].out)
        elif source:
            reader = reader.split("x", x=nodes[source].out)
        m = workflow.add(reader, name="M", when=nodes["GT"].out if gate else None)
        return m.out

    return workflow.define(construct, name=name, outputs=["out"])


def shapes(max_inputs: int = 3):
    """Every valid (chosen upstreams, mode) of the sweep"""
    pool = list(UPSTREAMS)
    for k in range(1, max_inputs + 1):
        for chosen in itertools.combinations(pool, k):
            for mode in MODES:
                if valid(chosen, mode):
                    yield chosen, mode
