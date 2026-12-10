import pytest
from pydra.engine.state import State
from pydra.compose import python
from pydra.engine.state import (
    PydraStateError,
    splitter2rpn,
    splits_groups,
    rpn2splitter,
    add_name_splitter,
    remove_inp_from_splitter_rpn,
    converter_groups_to_input,
    group_axis,
)
from pydra.utils.typing import StateArray


# TODO: feature?
class other_states_to_tests:
    def __init__(
        self,
        splitter,
        splitter_final=None,
        keys_final=None,
        ind_l=None,
        ind_l_final=None,
    ):
        self.splitter = splitter
        if splitter_final:
            self.splitter_final = splitter_final
        else:
            self.splitter_final = splitter
        self.other_states = {}
        self.keys_final = keys_final
        self.name = "NA"
        self.ind_l = ind_l
        if ind_l_final:
            self.ind_l_final = ind_l_final
        else:
            self.ind_l_final = ind_l


@pytest.mark.parametrize(
    "splitter, keys_exp, groups_exp, grstack_exp",
    [
        ("a", ["a"], {"a": 0}, [[0]]),
        (["a"], ["a"], {"a": 0}, [[0]]),
        (("a",), ["a"], {"a": 0}, [[0]]),
        (("a", "b"), ["a", "b"], {"a": 0, "b": 0}, [[0]]),
        (["a", "b"], ["a", "b"], {"a": 0, "b": 1}, [[0, 1]]),
        ([["a", "b"]], ["a", "b"], {"a": 0, "b": 1}, [[0, 1]]),
        ((["a", "b"],), ["a", "b"], {"a": 0, "b": 1}, [[0, 1]]),
        ((["a", "b"], "c"), ["a", "b", "c"], {"a": 0, "b": 1, "c": [0, 1]}, [[0, 1]]),
        ([("a", "b"), "c"], ["a", "b", "c"], {"a": 0, "b": 0, "c": 1}, [[0, 1]]),
        ([["a", "b"], "c"], ["a", "b", "c"], {"a": 0, "b": 1, "c": 2}, [[0, 1, 2]]),
        (
            (["a", "b"], ["c", "d"]),
            ["a", "b", "c", "d"],
            {"a": 0, "b": 1, "c": 0, "d": 1},
            [[0, 1]],
        ),
    ],
)
def test_splits_groups(splitter, keys_exp, groups_exp, grstack_exp):
    splitter_rpn = splitter2rpn(splitter)
    keys_f, groups_f, grstack_f, _ = splits_groups(splitter_rpn)

    assert set(keys_f) == set(keys_exp)
    assert groups_f == groups_exp
    assert grstack_f == grstack_exp


@pytest.mark.parametrize(
    "splitter, combiner, combiner_all_exp,"
    "keys_final_exp, groups_final_exp, grstack_final_exp",
    [
        ("a", ["a"], ["a"], [], {}, []),
        (["a"], ["a"], ["a"], [], {}, []),
        (("a",), ["a"], ["a"], [], {}, []),
        (("a", "b"), ["a"], ["a", "b"], [], {}, [[]]),
        (("a", "b"), ["b"], ["a", "b"], [], {}, [[]]),
        (["a", "b"], ["b"], ["b"], ["a"], {"a": 0}, [[0]]),
        (["a", "b"], ["a"], ["a"], ["b"], {"b": 0}, [[0]]),
        ((["a", "b"], "c"), ["a"], ["a", "c"], ["b"], {"b": 0}, [[0]]),
        ((["a", "b"], "c"), ["b"], ["b", "c"], ["a"], {"a": 0}, [[0]]),
        ((["a", "b"], "c"), ["a"], ["a", "c"], ["b"], {"b": 0}, [[0]]),
        ((["a", "b"], "c"), ["c"], ["a", "b", "c"], [], {}, [[]]),
        ([("a", "b"), "c"], ["a"], ["a", "b"], ["c"], {"c": 0}, [[0]]),
        ([("a", "b"), "c"], ["b"], ["a", "b"], ["c"], {"c": 0}, [[0]]),
        ([("a", "b"), "c"], ["c"], ["c"], ["a", "b"], {"a": 0, "b": 0}, [[0]]),
        ([[("a", "b"), "c"]], ["c"], ["c"], ["a", "b"], {"a": 0, "b": 0}, [[0]]),
        (([("a", "b"), "c"],), ["c"], ["c"], ["a", "b"], {"a": 0, "b": 0}, [[0]]),
    ],
)
def test_splits_groups_comb(
    splitter,
    combiner,
    keys_final_exp,
    groups_final_exp,
    grstack_final_exp,
    combiner_all_exp,
):
    splitter_rpn = splitter2rpn(splitter)
    keys_final, groups_final, grstack_final, combiner_all = splits_groups(
        splitter_rpn, combiner
    )
    assert keys_final == keys_final_exp
    assert groups_final == groups_final_exp
    assert grstack_final == grstack_final_exp

    assert combiner_all == combiner_all_exp


@pytest.mark.parametrize(
    "splitter, rpn",
    [
        ("a", ["a"]),
        (("a", "b"), ["a", "b", "."]),
        (["a", "b"], ["a", "b", "*"]),
        (["a", ("b", "c")], ["a", "b", "c", ".", "*"]),
        ([("a", "b"), "c"], ["a", "b", ".", "c", "*"]),
        (["a", ["b", ["c", "d"]]], ["a", "b", "c", "d", "*", "*", "*"]),
        (["a", ("b", ["c", "d"])], ["a", "b", "c", "d", "*", ".", "*"]),
        ((["a", "b"], "c"), ["a", "b", "*", "c", "."]),
        ((["a", "b"], ["c", "d"]), ["a", "b", "*", "c", "d", "*", "."]),
        (([["a", "b"]], ["c", "d"]), ["a", "b", "*", "c", "d", "*", "."]),
        (((["a", "b"],), ["c", "d"]), ["a", "b", "*", "c", "d", "*", "."]),
        ([("a", "b"), ("c", "d")], ["a", "b", ".", "c", "d", ".", "*"]),
    ],
)
def test_splitter2rpn(splitter, rpn):
    assert splitter2rpn(splitter) == rpn


@pytest.mark.parametrize(
    "splitter, rpn",
    [
        ((("a", "b"), "c"), ["a", "b", ".", "c", "."]),
        (("a", "b", "c"), ["a", "b", ".", "c", "."]),
        ([["a", "b"], "c"], ["a", "b", "*", "c", "*"]),
        (["a", "b", "c"], ["a", "b", "*", "c", "*"]),
    ],
)
def test_splitter2rpn_2(splitter, rpn):
    assert splitter2rpn(splitter) == rpn


@pytest.mark.parametrize(
    "splitter, rpn",
    [
        ("a", ["a"]),
        (("a", "b"), ["a", "b", "."]),
        (["a", "b"], ["a", "b", "*"]),
        (["a", ("b", "c")], ["a", "b", "c", ".", "*"]),
        ([("a", "b"), "c"], ["a", "b", ".", "c", "*"]),
        (["a", ["b", ["c", "d"]]], ["a", "b", "c", "d", "*", "*", "*"]),
        (["a", ("b", ["c", "d"])], ["a", "b", "c", "d", "*", ".", "*"]),
        ((["a", "b"], "c"), ["a", "b", "*", "c", "."]),
        ((["a", "b"], ["c", "d"]), ["a", "b", "*", "c", "d", "*", "."]),
        ([("a", "b"), ("c", "d")], ["a", "b", ".", "c", "d", ".", "*"]),
    ],
)
def test_rpn2splitter(splitter, rpn):
    assert rpn2splitter(rpn) == splitter


@pytest.mark.parametrize(
    "splitter, other_states, rpn",
    [
        (
            ["a", "_NA"],
            {"NA": (other_states_to_tests(("b", "c")), "d")},
            ["a", "NA.b", "NA.c", ".", "*"],
        ),
        (
            ["_NA", "c"],
            {"NA": (other_states_to_tests(("a", "b")), "d")},
            ["NA.a", "NA.b", ".", "c", "*"],
        ),
        (
            ["a", ("b", "_NA")],
            {"NA": (other_states_to_tests(["c", "d"]), "d")},
            ["a", "b", "NA.c", "NA.d", "*", ".", "*"],
        ),
    ],
)
def test_splitter2rpn_wf_splitter_1(splitter, other_states, rpn):
    assert splitter2rpn(splitter, other_states=other_states) == rpn


@pytest.mark.parametrize(
    "splitter, other_states, rpn",
    [
        (
            ["a", "_NA"],
            {"NA": (other_states_to_tests(("b", "c")), "d")},
            ["a", "_NA", "*"],
        ),
        (
            ["_NA", "c"],
            {"NA": (other_states_to_tests(("a", "b")), "d")},
            ["_NA", "c", "*"],
        ),
        (
            ["a", ("b", "_NA")],
            {"NA": (other_states_to_tests(["c", "d"]), "d")},
            ["a", "b", "_NA", ".", "*"],
        ),
    ],
)
def test_splitter2rpn_wf_splitter_3(splitter, other_states, rpn):
    assert splitter2rpn(splitter, other_states=other_states, state_fields=False) == rpn


@pytest.mark.parametrize(
    "splitter, splitter_changed",
    [
        ("a", "Node.a"),
        (["a", ("b", "c")], ["Node.a", ("Node.b", "Node.c")]),
        (("a", ["b", "c"]), ("Node.a", ["Node.b", "Node.c"])),
    ],
)
def test_addname_splitter(splitter, splitter_changed):
    assert add_name_splitter(splitter, "Node") == splitter_changed


@pytest.mark.parametrize(
    "splitter_rpn, input_to_remove, final_splitter_rpn",
    [
        (["a", "b", "."], ["b", "a"], []),
        (["a", "b", "*"], ["b"], ["a"]),
        (["a", "b", "c", ".", "*"], ["b", "c"], ["a"]),
        (["a", "b", "c", ".", "*"], ["a"], ["b", "c", "."]),
        (["a", "b", ".", "c", "*"], ["a", "b"], ["c"]),
        (["a", "b", "c", "d", "*", "*", "*"], ["c"], ["a", "b", "d", "*", "*"]),
        (["a", "b", "c", "d", "*", "*", "*"], ["a"], ["b", "c", "d", "*", "*"]),
        (["a", "b", "c", "d", "*", ".", "*"], ["a"], ["b", "c", "d", "*", "."]),
        (["a", "b", "*", "c", "."], ["a", "c"], ["b"]),
        (["a", "b", "*", "c", "d", "*", "."], ["a", "c"], ["b", "d", "."]),
        (["a", "b", ".", "c", "d", ".", "*"], ["a", "b"], ["c", "d", "."]),
    ],
)
def test_remove_inp_from_splitter_rpn(
    splitter_rpn, input_to_remove, final_splitter_rpn
):
    assert (
        remove_inp_from_splitter_rpn(splitter_rpn, input_to_remove)
        == final_splitter_rpn
    )


@pytest.mark.parametrize(
    "group_for_inputs, input_for_groups, ndim",
    [
        ({"a": 0, "b": 0}, {0: ["a", "b"]}, 1),
        ({"a": 0, "b": 1}, {0: ["a"], 1: ["b"]}, 2),
    ],
)
def test_groups_to_input(group_for_inputs, input_for_groups, ndim):
    res = converter_groups_to_input(group_for_inputs)
    assert res[0] == input_for_groups
    assert res[1] == ndim


@pytest.mark.parametrize(
    "inputs, splitter, ndim, states_ind, states_val, group_for_inputs, " "groups_stack",
    [
        (
            {"NA.a": [3, 5]},
            "a",
            1,
            [{"NA.a": 0}, {"NA.a": 1}],
            [{"NA.a": 3}, {"NA.a": 5}],
            {"NA.a": 0},
            [[0]],
        ),
        (
            {"NA.a": [3, 5], "NA.b": ["str1", "str2"]},
            ("a", "b"),
            1,
            [{"NA.a": 0, "NA.b": 0}, {"NA.a": 1, "NA.b": 1}],
            [{"NA.a": 3, "NA.b": "str1"}, {"NA.a": 5, "NA.b": "str2"}],
            {"NA.a": 0, "NA.b": 0},
            [[0]],
        ),
        (
            {"NA.a": [3, 5], "NA.b": ["str1", "str2"]},
            ["a", "b"],
            2,
            [
                {"NA.a": 0, "NA.b": 0},
                {"NA.a": 0, "NA.b": 1},
                {"NA.a": 1, "NA.b": 0},
                {"NA.a": 1, "NA.b": 1},
            ],
            [
                {"NA.a": 3, "NA.b": "str1"},
                {"NA.a": 3, "NA.b": "str2"},
                {"NA.a": 5, "NA.b": "str1"},
                {"NA.a": 5, "NA.b": "str2"},
            ],
            {"NA.a": 0, "NA.b": 1},
            [[0, 1]],
        ),
        (
            {"NA.a": [3, 5], "NA.b": "str1"},
            "a",
            1,
            [{"NA.a": 0}, {"NA.a": 1}],
            [{"NA.a": 3}, {"NA.a": 5}],
            {"NA.a": 0},
            [[0]],
        ),
        (
            {"NA.a": [3, 5], "NA.b": ["str1", "str2"], "NA.c": [10, 20]},
            [("a", "c"), "b"],
            2,
            [
                {"NA.a": 0, "NA.b": 0, "NA.c": 0},
                {"NA.a": 0, "NA.b": 1, "NA.c": 0},
                {"NA.a": 1, "NA.b": 0, "NA.c": 1},
                {"NA.a": 1, "NA.b": 1, "NA.c": 1},
            ],
            [
                {"NA.a": 3, "NA.b": "str1", "NA.c": 10},
                {"NA.a": 3, "NA.b": "str2", "NA.c": 10},
                {"NA.a": 5, "NA.b": "str1", "NA.c": 20},
                {"NA.a": 5, "NA.b": "str2", "NA.c": 20},
            ],
            {"NA.a": 0, "NA.c": 0, "NA.b": 1},
            [[0, 1]],
        ),
    ],
)
def test_state_1(
    inputs, splitter, ndim, states_ind, states_val, group_for_inputs, groups_stack
):
    """single state: testing groups, prepare_states and prepare_inputs"""
    st = State(name="NA", splitter=splitter)
    assert st.splitter == st.current_splitter
    assert st.splitter_rpn == st.current_splitter_rpn
    assert st.prev_state_splitter is None
    assert st.prev_state_combiner_all == []

    st.prepare_states(inputs)
    assert st.group_for_inputs_final == group_for_inputs
    assert st.groups_stack_final == groups_stack

    assert st.states_ind == states_ind
    assert st.states_val == states_val

    st.prepare_inputs()
    assert st.inputs_ind == states_ind


def test_state_2_err():
    with pytest.raises(PydraStateError) as exinfo:
        State(name="NA", splitter={"a"})
    assert "splitter has to be a string, a tuple or a list" == str(exinfo.value)


def test_state_3_err():
    with pytest.raises(PydraStateError, match="combiner has to be a string or a list"):
        State(name="NA", splitter=["a", "b"], combiner=("a", "b"))


def test_state_4_err():
    st = State(name="NA", splitter="a", combiner=["a", "b"])
    with pytest.raises(PydraStateError, match="are not in the splitter") as exinfo:
        st.combiner_validation()


def test_state_5_err():
    st = State(name="NA", combiner="a")
    with pytest.raises(PydraStateError) as exinfo:
        st.combiner_validation()
    assert "splitter has to be set before" in str(exinfo.value)


## tests moved from test_helper_state after moving split to the State class
## some tests might be very similar to existing ones, but they are pretty fast


@pytest.mark.parametrize(
    "splitter, container_ndim, values, keys, splits",
    [
        ("a", None, [(0,), (1,)], ["a"], [{"a": 1}, {"a": 2}]),
        (["a"], None, [(0,), (1,)], ["a"], [{"a": 1}, {"a": 2}]),
        (("a",), None, [(0,), (1,)], ["a"], [{"a": 1}, {"a": 2}]),
        (
            ("a", "v"),
            None,
            [(0, 0), (1, 1)],
            ["a", "v"],
            [{"a": 1, "v": "a"}, {"a": 2, "v": "b"}],
        ),
        (
            ["a", "v"],
            None,
            [(0, 0), (0, 1), (1, 0), (1, 1)],
            ["a", "v"],
            [
                {"a": 1, "v": "a"},
                {"a": 1, "v": "b"},
                {"a": 2, "v": "a"},
                {"a": 2, "v": "b"},
            ],
        ),
        (
            ("a", "v", "c"),
            None,
            [((0, 0), 0), ((1, 1), 1)],
            ["a", "v", "c"],
            [{"a": 1, "c": 3, "v": "a"}, {"a": 2, "c": 4, "v": "b"}],
        ),
        (
            (("a", "v"), "c"),
            None,
            [((0, 0), 0), ((1, 1), 1)],
            ["a", "v", "c"],
            [{"a": 1, "c": 3, "v": "a"}, {"a": 2, "c": 4, "v": "b"}],
        ),
        (
            ("a", ("v", "c")),
            None,
            [(0, (0, 0)), (1, (1, 1))],
            ["a", "v", "c"],
            [{"a": 1, "c": 3, "v": "a"}, {"a": 2, "c": 4, "v": "b"}],
        ),
        (
            ["a", "v", "c"],
            None,
            [
                ((0, 0), 0),
                ((0, 0), 1),
                ((0, 1), 0),
                ((0, 1), 1),
                ((1, 0), 0),
                ((1, 0), 1),
                ((1, 1), 0),
                ((1, 1), 1),
            ],
            ["a", "v", "c"],
            [
                {"a": 1, "v": "a", "c": 3},
                {"a": 1, "v": "a", "c": 4},
                {"a": 1, "v": "b", "c": 3},
                {"a": 1, "v": "b", "c": 4},
                {"a": 2, "v": "a", "c": 3},
                {"a": 2, "v": "a", "c": 4},
                {"a": 2, "v": "b", "c": 3},
                {"a": 2, "v": "b", "c": 4},
            ],
        ),
        (
            [["a", "v"], "c"],
            None,
            [
                ((0, 0), 0),
                ((0, 0), 1),
                ((0, 1), 0),
                ((0, 1), 1),
                ((1, 0), 0),
                ((1, 0), 1),
                ((1, 1), 0),
                ((1, 1), 1),
            ],
            ["a", "v", "c"],
            [
                {"a": 1, "v": "a", "c": 3},
                {"a": 1, "v": "a", "c": 4},
                {"a": 1, "v": "b", "c": 3},
                {"a": 1, "v": "b", "c": 4},
                {"a": 2, "v": "a", "c": 3},
                {"a": 2, "v": "a", "c": 4},
                {"a": 2, "v": "b", "c": 3},
                {"a": 2, "v": "b", "c": 4},
            ],
        ),
        (
            ["a", ["v", "c"]],
            None,
            [
                (0, (0, 0)),
                (0, (0, 1)),
                (0, (1, 0)),
                (0, (1, 1)),
                (1, (0, 0)),
                (1, (0, 1)),
                (1, (1, 0)),
                (1, (1, 1)),
            ],
            ["a", "v", "c"],
            [
                {"a": 1, "v": "a", "c": 3},
                {"a": 1, "v": "a", "c": 4},
                {"a": 1, "v": "b", "c": 3},
                {"a": 1, "v": "b", "c": 4},
                {"a": 2, "v": "a", "c": 3},
                {"a": 2, "v": "a", "c": 4},
                {"a": 2, "v": "b", "c": 3},
                {"a": 2, "v": "b", "c": 4},
            ],
        ),
        (
            [("a", "v"), "c"],
            None,
            [((0, 0), 0), ((0, 0), 1), ((1, 1), 0), ((1, 1), 1)],
            ["a", "v", "c"],
            [
                {"a": 1, "v": "a", "c": 3},
                {"a": 1, "v": "a", "c": 4},
                {"a": 2, "v": "b", "c": 3},
                {"a": 2, "v": "b", "c": 4},
            ],
        ),
        (
            ["a", ("v", "c")],
            None,
            [(0, (0, 0)), (0, (1, 1)), (1, (0, 0)), (1, (1, 1))],
            ["a", "v", "c"],
            [
                {"a": 1, "v": "a", "c": 3},
                {"a": 1, "v": "b", "c": 4},
                {"a": 2, "v": "a", "c": 3},
                {"a": 2, "v": "b", "c": 4},
            ],
        ),
        # TODO: check if it's ok
        (
            (("a", "v"), ("c", "z")),
            None,
            [((0, 0), (0, 0)), ((1, 1), (1, 1))],
            ["a", "v", "c", "z"],
            [{"a": 1, "v": "a", "c": 3, "z": 7}, {"a": 2, "v": "b", "c": 4, "z": 8}],
        ),
        (
            (["a", "v"], ["c", "z"]),
            None,
            [((0, 0), (0, 0)), ((0, 1), (0, 1)), ((1, 0), (1, 0)), ((1, 1), (1, 1))],
            ["a", "v", "c", "z"],
            [
                {"a": 1, "v": "a", "c": 3, "z": 7},
                {"a": 1, "v": "b", "c": 3, "z": 8},
                {"a": 2, "v": "a", "c": 4, "z": 7},
                {"a": 2, "v": "b", "c": 4, "z": 8},
            ],
        ),
        (
            [("a", "v"), ("c", "z")],
            None,
            [((0, 0), (0, 0)), ((0, 0), (1, 1)), ((1, 1), (0, 0)), ((1, 1), (1, 1))],
            ["a", "v", "c", "z"],
            [
                {"a": 1, "v": "a", "c": 3, "z": 7},
                {"a": 1, "v": "a", "c": 4, "z": 8},
                {"a": 2, "v": "b", "c": 3, "z": 7},
                {"a": 2, "v": "b", "c": 4, "z": 8},
            ],
        ),
        (
            (["a", "v"], "x"),
            {"x": 2},  # input x is treated as 2d container, so x will be flatten
            [((0, 0), 0), ((0, 1), 1), ((1, 0), 2), ((1, 1), 3)],
            ["a", "v", "x"],
            [
                {"a": 1, "v": "a", "x": 10},
                {"a": 1, "v": "b", "x": 100},
                {"a": 2, "v": "a", "x": 20},
                {"a": 2, "v": "b", "x": 200},
            ],
        ),
    ],
)
def test_state_6(splitter, container_ndim, values, keys, splits):
    """checking split method and prepare_state"""
    inputs = {
        "S.a": [1, 2],
        "S.v": ["a", "b"],
        "S.c": [3, 4],
        "S.z": [7, 8],
        "S.x": [[10, 100], [20, 200]],
    }

    # adding st.name to the inputs variables
    splitter = add_name_splitter(splitter, name="S")
    if container_ndim:
        container_ndim = {f"S.{k}": v for k, v in container_ndim.items()}
    keys = [f"S.{k}" for k in keys]
    splits = [{f"S.{k}": v for k, v in el.items()} for el in splits]

    st = State(splitter=splitter, name="S")
    st.prepare_states(inputs=inputs, container_ndim=container_ndim)

    # checking keys and splits
    assert st.keys_final == keys
    assert st.ind_l_final == values
    assert st.states_val == splits


@pytest.mark.parametrize(
    "splitter, container_ndim, inputs, mismatch",
    [
        ((["a", "v"], "c"), None, {"a": [1, 2], "v": ["a", "b"], "c": [3, 4]}, True),
        (
            (["a", "v"], "c"),
            {"c": 2},  # c is treated as 2d container
            {"a": [1, 2], "v": ["a", "b"], "c": [[3, 4], [5, 6]]},
            False,
        ),
        (
            (["a", "v"], "c"),
            None,
            {"a": [1, 2], "v": ["a", "b"], "c": [[3, 4], [5]]},
            True,
        ),
    ],
)
def test_state_7(splitter, container_ndim, inputs, mismatch):
    """checking if the split methods returns errors if shapes doesn't match"""

    # adding st.name to the inputs variables
    splitter = add_name_splitter(splitter, name="S")
    if container_ndim:
        container_ndim = {f"S.{k}": v for k, v in container_ndim.items()}
    inputs = {f"S.{k}": v for k, v in inputs.items()}

    st = State(splitter=splitter, name="S")

    if mismatch:
        with pytest.raises(ValueError):
            st.prepare_states(inputs=inputs, container_ndim=container_ndim)
    else:
        st.prepare_states(inputs=inputs, container_ndim=container_ndim)


@pytest.mark.parametrize(
    "splitter, container_ndim, values, keys, shapes, splits",
    [
        (
            (["a", "v"], "c"),
            {"c": 2},
            [((0, 0), 0), ((0, 1), 1), ((1, 0), 2), ((1, 1), 3)],
            ["a", "v", "c"],
            {"a": (2,), "v": (2,), "c": (2, 2)},
            [
                {"a": 1, "v": "a", "c": 3},
                {"a": 1, "v": "b", "c": 4},
                {"a": 2, "v": "a", "c": 5},
                {"a": 2, "v": "b", "c": 6},
            ],
        ),
        (
            ("c", ["a", "v"]),
            {"c": 2},
            [(0, (0, 0)), (1, (0, 1)), (2, (1, 0)), (3, (1, 1))],
            ["c", "a", "v"],
            {"a": (2,), "v": (2,), "c": (2, 2)},
            [
                {"a": 1, "v": "a", "c": 3},
                {"a": 1, "v": "b", "c": 4},
                {"a": 2, "v": "a", "c": 5},
                {"a": 2, "v": "b", "c": 6},
            ],
        ),
    ],
)
def test_state_8(splitter, container_ndim, values, keys, shapes, splits):
    inputs = {"S.a": [1, 2], "S.v": ["a", "b"], "S.c": [[3, 4], [5, 6]]}

    # adding st.name to the inputs variables
    splitter = add_name_splitter(splitter, name="S")
    if container_ndim:
        container_ndim = {f"S.{k}": v for k, v in container_ndim.items()}
    keys = [f"S.{k}" for k in keys]
    splits = [{f"S.{k}": v for k, v in el.items()} for el in splits]

    st = State(splitter=splitter, name="S")
    st.prepare_states(inputs=inputs, container_ndim=container_ndim)

    # checking keys and splits
    assert st.keys_final == keys
    assert st.ind_l_final == values
    assert st.states_val == splits


@pytest.mark.parametrize(
    "splitter, values, keys, splits",
    [
        (
            (("a", "v"), "c"),
            [((0, 0), 0), ((1, 1), 1)],
            ["a", "v", "c"],
            [{"a": 1, "v": "a", "c": [3, 4]}, {"a": 2, "v": "b", "c": 5}],
        ),
        (
            [("a", "v"), "c"],
            [((0, 0), 0), ((0, 0), 1), ((1, 1), 0), ((1, 1), 1)],
            ["a", "v", "c"],
            [
                {"a": 1, "v": "a", "c": [3, 4]},
                {"a": 1, "v": "a", "c": 5},
                {"a": 2, "v": "b", "c": [3, 4]},
                {"a": 2, "v": "b", "c": 5},
            ],
        ),
    ],
)
def test_state_9(splitter, values, keys, splits):
    # dj?: not sure if I like that this example works
    # c - is like an inner splitter
    inputs = {"S.a": [1, 2], "S.v": ["a", "b"], "S.c": [[3, 4], 5]}

    # adding st.name to the inputs variables
    splitter = add_name_splitter(splitter, name="S")
    keys = [f"S.{k}" for k in keys]
    splits = [{f"S.{k}": v for k, v in el.items()} for el in splits]

    st = State(splitter=splitter, name="S")
    st.prepare_states(inputs=inputs)

    # checking keys and splits
    assert st.keys_final == keys
    assert st.ind_l_final == values
    assert st.states_val == splits


## END: tests moved from test_helper_state after moving split to the State class


def test_state_connect_1():
    """two 'connected' states: testing groups, prepare_states and prepare_inputs
    no explicit splitter for the second state
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(name="NB", other_states={"NA": (st1, "b")})
    assert st2.splitter == "_NA"
    assert st2.splitter_rpn == ["NA.a"]
    assert st2.prev_state_splitter == st2.splitter
    assert st2.prev_state_splitter_rpn == st2.splitter_rpn
    assert st2.current_splitter is None
    assert st2.current_splitter_rpn == []

    st2.prepare_states(inputs={"NA.a": [3, 5]})
    assert st2.group_for_inputs_final == {"NA.a": 0}
    assert st2.groups_stack_final == [[0]]
    assert st2.states_ind == [{"NA.a": 0}, {"NA.a": 1}]
    assert st2.states_val == [{"NA.a": 3}, {"NA.a": 5}]

    st2.prepare_inputs()
    assert st2.inputs_ind == [{"NB.b": 0}, {"NB.b": 1}]


def test_state_connect_1a():
    """two 'connected' states: testing groups, prepare_states and prepare_inputs
    the second state has explicit splitter from the first one (the prev-state part)
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(
        name="NB",
        splitter="_NA",
        other_states={"NA": (st1, "b")},
    )
    assert st2.splitter == "_NA"
    assert st2.splitter_rpn == ["NA.a"]

    st2.prepare_states(inputs={"NA.a": [3, 5]})
    assert st2.group_for_inputs_final == {"NA.a": 0}
    assert st2.groups_stack_final == [[0]]
    assert st2.states_ind == [{"NA.a": 0}, {"NA.a": 1}]
    assert st2.states_val == [{"NA.a": 3}, {"NA.a": 5}]

    st2.prepare_inputs()
    assert st2.inputs_ind == [{"NB.b": 0}, {"NB.b": 1}]


def test_state_connect_1b_exception():
    """can't provide explicitly NA.a (should be _NA)"""
    State(name="NA", splitter="a", other_states={})
    st2 = State(name="NB", splitter="NA.a")
    with pytest.raises(PydraStateError) as excinfo:
        st2.splitter_validation()
    assert "consider using _NA" in str(excinfo.value)


@pytest.mark.parametrize("splitter2, other_states2", [("_NA", {}), ("_N", {"NA": ()})])
def test_state_connect_1c_exception(splitter2, other_states2):
    """can't ask for splitter from node that is not connected"""
    with pytest.raises(PydraStateError):
        st2 = State(
            name="NB",
            splitter=splitter2,
            other_states=other_states2,
        )
        st2.splitter_validation()


def test_state_connect_2():
    """two 'connected' states: testing groups, prepare_states and prepare_inputs
    the second state has explicit splitter that contains
    splitter from the first node and a new field (the prev-state and current part)
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(
        name="NB",
        splitter=["_NA", "a"],
        other_states={"NA": (st1, "b")},
    )

    assert st2.splitter == ["_NA", "NB.a"]
    assert st2.splitter_rpn == ["NA.a", "NB.a", "*"]
    assert st2.prev_state_splitter == "_NA"
    assert st2.prev_state_splitter_rpn == ["NA.a"]
    assert st2.current_splitter == "NB.a"
    assert st2.current_splitter_rpn == ["NB.a"]

    st2.update_connections()
    st2.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [1, 2]})
    assert st2.group_for_inputs_final == {"NA.a": 0, "NB.a": 1}
    assert st2.groups_stack_final == [[0, 1]]
    assert st2.keys_final == ["NA.a", "NB.a"]

    assert st2.states_ind == [
        {"NA.a": 0, "NB.a": 0},
        {"NA.a": 0, "NB.a": 1},
        {"NA.a": 1, "NB.a": 0},
        {"NA.a": 1, "NB.a": 1},
    ]
    assert st2.states_val == [
        {"NA.a": 3, "NB.a": 1},
        {"NA.a": 3, "NB.a": 2},
        {"NA.a": 5, "NB.a": 1},
        {"NA.a": 5, "NB.a": 2},
    ]

    st2.prepare_inputs()
    assert st2.inputs_ind == [
        {"NB.b": 0, "NB.a": 0},
        {"NB.b": 0, "NB.a": 1},
        {"NB.b": 1, "NB.a": 0},
        {"NB.b": 1, "NB.a": 1},
    ]


def test_state_connect_2a():
    """two 'connected' states: testing groups, prepare_states and prepare_inputs
    the second state has explicit splitter that contains
    splitter from the first node and a new field;
    adding an additional scalar field that is not part of the splitter
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(
        name="NB",
        splitter=["_NA", "a"],
        other_states={"NA": (st1, "b")},
    )

    assert st2.splitter == ["_NA", "NB.a"]
    assert st2.splitter_rpn == ["NA.a", "NB.a", "*"]

    st2.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [1, 2], "NB.s": 1})
    assert st2.group_for_inputs_final == {"NA.a": 0, "NB.a": 1}
    assert st2.groups_stack_final == [[0, 1]]
    assert st2.keys_final == ["NA.a", "NB.a"]

    assert st2.states_ind == [
        {"NA.a": 0, "NB.a": 0},
        {"NA.a": 0, "NB.a": 1},
        {"NA.a": 1, "NB.a": 0},
        {"NA.a": 1, "NB.a": 1},
    ]
    assert st2.states_val == [
        {"NA.a": 3, "NB.a": 1},
        {"NA.a": 3, "NB.a": 2},
        {"NA.a": 5, "NB.a": 1},
        {"NA.a": 5, "NB.a": 2},
    ]

    st2.prepare_inputs()
    assert st2.inputs_ind == [
        {"NB.b": 0, "NB.a": 0},
        {"NB.b": 0, "NB.a": 1},
        {"NB.b": 1, "NB.a": 0},
        {"NB.b": 1, "NB.a": 1},
    ]


def test_state_connect_2b():
    """two 'connected' states: testing groups, prepare_states and prepare_inputs
    the second state has explicit splitter with a new field (the current part)
    splitter from the first node (the prev-state part) has to be added
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(name="NB", splitter="a", other_states={"NA": (st1, "b")})

    assert st2.splitter == ["_NA", "NB.a"]
    assert st2.splitter_rpn == ["NA.a", "NB.a", "*"]
    assert st2.current_splitter == "NB.a"
    assert st2.prev_state_splitter == "_NA"

    st2.prepare_states(inputs={"NB.a": [1, 2]})
    assert st2.group_for_inputs_final == {"NA.a": 0, "NB.a": 1}
    assert st2.groups_stack_final == [[0, 1]]
    assert st2.states_ind == [
        {"NA.a": 0, "NB.a": 0},
        {"NA.a": 0, "NB.a": 1},
        {"NA.a": 1, "NB.a": 0},
        {"NA.a": 1, "NB.a": 1},
    ]
    assert st2.states_val == [
        {"NA.a": 3, "NB.a": 1},
        {"NA.a": 3, "NB.a": 2},
        {"NA.a": 5, "NB.a": 1},
        {"NA.a": 5, "NB.a": 2},
    ]

    st2.prepare_inputs()
    assert st2.inputs_ind == [
        {"NB.b": 0, "NB.a": 0},
        {"NB.b": 0, "NB.a": 1},
        {"NB.b": 1, "NB.a": 0},
        {"NB.b": 1, "NB.a": 1},
    ]


def test_state_connect_3():
    """three 'connected' states: testing groups, prepare_states and prepare_inputs
    the third state connected to two previous states;
    splitter from the previous states (the prev-state part) has to be added
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(name="NB", splitter="a")
    st2.prepare_states(inputs={"NB.a": [30, 50]})
    st3 = State(
        name="NC",
        other_states={"NA": (st1, "b"), "NB": (st2, "c")},
    )

    assert st3.splitter == ["_NA", "_NB"]
    assert st3.splitter_rpn == ["NA.a", "NB.a", "*"]
    assert st3.prev_state_splitter == st3.splitter
    assert st3.prev_state_splitter_rpn == st3.splitter_rpn
    assert st3.prev_state_splitter_rpn_compact == ["_NA", "_NB", "*"]
    assert st3.current_splitter is None
    assert st3.current_splitter_rpn == []

    st3.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [30, 50]})
    assert st3.group_for_inputs_final == {"NA.a": 0, "NB.a": 1}
    assert st3.groups_stack_final == [[0, 1]]
    assert st3.states_ind == [
        {"NA.a": 0, "NB.a": 0},
        {"NA.a": 0, "NB.a": 1},
        {"NA.a": 1, "NB.a": 0},
        {"NA.a": 1, "NB.a": 1},
    ]
    assert st3.states_val == [
        {"NA.a": 3, "NB.a": 30},
        {"NA.a": 3, "NB.a": 50},
        {"NA.a": 5, "NB.a": 30},
        {"NA.a": 5, "NB.a": 50},
    ]

    st3.prepare_inputs()
    assert st3.inputs_ind == [
        {"NC.b": 0, "NC.c": 0},
        {"NC.b": 0, "NC.c": 1},
        {"NC.b": 1, "NC.c": 0},
        {"NC.b": 1, "NC.c": 1},
    ]


def test_state_connect_3a():
    """three 'connected' states: testing groups, prepare_states and prepare_inputs
    the third state connected to two previous states;
    the third state has explicit splitter that contains splitters from previous states
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [30, 50]})
    st2 = State(name="NB", splitter="a")
    st2.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [30, 50]})
    st3 = State(
        name="NC",
        splitter=["_NA", "_NB"],
        other_states={"NA": (st1, "b"), "NB": (st2, "c")},
    )

    assert st3.splitter == ["_NA", "_NB"]
    assert st3.splitter_rpn == ["NA.a", "NB.a", "*"]

    st3.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [30, 50]})
    assert st3.group_for_inputs_final == {"NA.a": 0, "NB.a": 1}
    assert st3.groups_stack_final == [[0, 1]]
    assert st3.states_ind == [
        {"NA.a": 0, "NB.a": 0},
        {"NA.a": 0, "NB.a": 1},
        {"NA.a": 1, "NB.a": 0},
        {"NA.a": 1, "NB.a": 1},
    ]
    assert st3.states_val == [
        {"NA.a": 3, "NB.a": 30},
        {"NA.a": 3, "NB.a": 50},
        {"NA.a": 5, "NB.a": 30},
        {"NA.a": 5, "NB.a": 50},
    ]

    st3.prepare_inputs()
    assert st3.inputs_ind == [
        {"NC.b": 0, "NC.c": 0},
        {"NC.b": 0, "NC.c": 1},
        {"NC.b": 1, "NC.c": 0},
        {"NC.b": 1, "NC.c": 1},
    ]


def test_state_connect_3b():
    """three 'connected' states: testing groups, prepare_states and prepare_inputs
    the third state connected to two previous states;
    the third state has explicit splitter that contains splitter only from the first state.
    splitter from the second state has to be added (partial prev-state part)
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [30, 50]})
    st2 = State(name="NB", splitter="a")
    st2.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [30, 50]})
    st3 = State(
        name="NC",
        splitter="_NB",
        other_states={"NA": (st1, "b"), "NB": (st2, "c")},
    )

    assert st3.splitter == ["_NA", "_NB"]
    assert st3.splitter_rpn == ["NA.a", "NB.a", "*"]

    st3.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [30, 50]})
    assert st3.group_for_inputs_final == {"NA.a": 0, "NB.a": 1}
    assert st3.groups_stack_final == [[0, 1]]
    assert st3.states_ind == [
        {"NA.a": 0, "NB.a": 0},
        {"NA.a": 0, "NB.a": 1},
        {"NA.a": 1, "NB.a": 0},
        {"NA.a": 1, "NB.a": 1},
    ]
    assert st3.states_val == [
        {"NA.a": 3, "NB.a": 30},
        {"NA.a": 3, "NB.a": 50},
        {"NA.a": 5, "NB.a": 30},
        {"NA.a": 5, "NB.a": 50},
    ]

    st3.prepare_inputs()
    assert st3.inputs_ind == [
        {"NC.b": 0, "NC.c": 0},
        {"NC.b": 0, "NC.c": 1},
        {"NC.b": 1, "NC.c": 0},
        {"NC.b": 1, "NC.c": 1},
    ]


def test_state_connect_4():
    """three 'connected' states: testing groups, prepare_states and prepare_inputs
    the third state connected to two previous states;
    the third state has explicit scalar(!) splitter that contains two previous states
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [30, 50]})
    st2 = State(name="NB", splitter="a")
    st2.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [30, 50]})
    st3 = State(
        name="NC",
        splitter=("_NA", "_NB"),
        other_states={"NA": (st1, "b"), "NB": (st2, "c")},
    )

    assert st3.splitter == ("_NA", "_NB")
    assert st3.splitter_rpn == ["NA.a", "NB.a", "."]
    assert st3.prev_state_splitter == st3.splitter
    assert st3.prev_state_splitter_rpn == st3.splitter_rpn
    assert st3.prev_state_splitter_rpn_compact == ["_NA", "_NB", "."]
    assert st3.current_splitter is None
    assert st3.current_splitter_rpn == []

    st3.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [30, 50]})
    assert st3.group_for_inputs_final == {"NA.a": 0, "NB.a": 0}
    assert st3.groups_stack_final == [[0]]
    assert st3.states_ind == [{"NA.a": 0, "NB.a": 0}, {"NA.a": 1, "NB.a": 1}]
    assert st3.states_val == [{"NA.a": 3, "NB.a": 30}, {"NA.a": 5, "NB.a": 50}]

    st3.prepare_inputs()
    assert st3.inputs_ind == [{"NC.b": 0, "NC.c": 0}, {"NC.b": 1, "NC.c": 1}]


def test_state_connect_5():
    """two 'connected' states: testing groups, prepare_states and prepare_inputs,
    the first state has outer splitter,
    the second state has no explicit splitter
    """
    st1 = State(name="NA", splitter=["a", "b"])
    st1.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20]})
    st2 = State(name="NB", other_states={"NA": (st1, "a")})
    assert st2.splitter == "_NA"
    assert st2.splitter_rpn == ["NA.a", "NA.b", "*"]

    st2.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20]})
    assert st2.group_for_inputs_final == {"NA.a": 0, "NA.b": 1}
    assert st2.groups_stack_final == [[0, 1]]
    assert st2.states_ind == [
        {"NA.a": 0, "NA.b": 0},
        {"NA.a": 0, "NA.b": 1},
        {"NA.a": 1, "NA.b": 0},
        {"NA.a": 1, "NA.b": 1},
    ]
    assert st2.states_val == [
        {"NA.a": 3, "NA.b": 10},
        {"NA.a": 3, "NA.b": 20},
        {"NA.a": 5, "NA.b": 10},
        {"NA.a": 5, "NA.b": 20},
    ]

    st2.prepare_inputs()
    assert st2.inputs_ind == [{"NB.a": 0}, {"NB.a": 1}, {"NB.a": 2}, {"NB.a": 3}]


def test_state_connect_6():
    """three 'connected' states: testing groups, prepare_states and prepare_inputs,
    the first state has outer splitter,
    the third state has explicit splitter with splitters from previous states
    """
    st1 = State(name="NA", splitter=["a", "b"])
    st1.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20], "NB.a": [600, 700]})
    st2 = State(name="NB", splitter="a")
    st2.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20], "NB.a": [600, 700]})
    st3 = State(
        name="NC",
        splitter=["_NA", "_NB"],
        other_states={"NA": (st1, "a"), "NB": (st2, "b")},
    )
    assert st3.splitter == ["_NA", "_NB"]
    assert st3.splitter_rpn == ["NA.a", "NA.b", "*", "NB.a", "*"]

    st3.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20], "NB.a": [600, 700]})
    assert st3.group_for_inputs_final == {"NA.a": 0, "NA.b": 1, "NB.a": 2}
    assert st3.groups_stack_final == [[0, 1, 2]]

    assert st3.states_ind == [
        {"NA.a": 0, "NA.b": 0, "NB.a": 0},
        {"NA.a": 0, "NA.b": 0, "NB.a": 1},
        {"NA.a": 0, "NA.b": 1, "NB.a": 0},
        {"NA.a": 0, "NA.b": 1, "NB.a": 1},
        {"NA.a": 1, "NA.b": 0, "NB.a": 0},
        {"NA.a": 1, "NA.b": 0, "NB.a": 1},
        {"NA.a": 1, "NA.b": 1, "NB.a": 0},
        {"NA.a": 1, "NA.b": 1, "NB.a": 1},
    ]
    assert st3.states_val == [
        {"NA.a": 3, "NA.b": 10, "NB.a": 600},
        {"NA.a": 3, "NA.b": 10, "NB.a": 700},
        {"NA.a": 3, "NA.b": 20, "NB.a": 600},
        {"NA.a": 3, "NA.b": 20, "NB.a": 700},
        {"NA.a": 5, "NA.b": 10, "NB.a": 600},
        {"NA.a": 5, "NA.b": 10, "NB.a": 700},
        {"NA.a": 5, "NA.b": 20, "NB.a": 600},
        {"NA.a": 5, "NA.b": 20, "NB.a": 700},
    ]

    st3.prepare_inputs()
    assert st3.inputs_ind == [
        {"NC.a": 0, "NC.b": 0},
        {"NC.a": 0, "NC.b": 1},
        {"NC.a": 1, "NC.b": 0},
        {"NC.a": 1, "NC.b": 1},
        {"NC.a": 2, "NC.b": 0},
        {"NC.a": 2, "NC.b": 1},
        {"NC.a": 3, "NC.b": 0},
        {"NC.a": 3, "NC.b": 1},
    ]


def test_state_connect_6a():
    """three 'connected' states: testing groups, prepare_states and prepare_inputs,
    the first state has outer splitter,
    the third state has no explicit splitter
    """
    st1 = State(name="NA", splitter=["a", "b"])
    st1.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20], "NB.a": [600, 700]})
    st2 = State(name="NB", splitter="a")
    st2.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20], "NB.a": [600, 700]})
    st3 = State(
        name="NC",
        other_states={"NA": (st1, "a"), "NB": (st2, "b")},
    )
    assert st3.splitter == ["_NA", "_NB"]
    assert st3.splitter_rpn == ["NA.a", "NA.b", "*", "NB.a", "*"]

    st3.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20], "NB.a": [600, 700]})
    assert st3.group_for_inputs_final == {"NA.a": 0, "NA.b": 1, "NB.a": 2}
    assert st3.groups_stack_final == [[0, 1, 2]]
    assert st3.states_ind == [
        {"NA.a": 0, "NA.b": 0, "NB.a": 0},
        {"NA.a": 0, "NA.b": 0, "NB.a": 1},
        {"NA.a": 0, "NA.b": 1, "NB.a": 0},
        {"NA.a": 0, "NA.b": 1, "NB.a": 1},
        {"NA.a": 1, "NA.b": 0, "NB.a": 0},
        {"NA.a": 1, "NA.b": 0, "NB.a": 1},
        {"NA.a": 1, "NA.b": 1, "NB.a": 0},
        {"NA.a": 1, "NA.b": 1, "NB.a": 1},
    ]
    assert st3.states_val == [
        {"NA.a": 3, "NA.b": 10, "NB.a": 600},
        {"NA.a": 3, "NA.b": 10, "NB.a": 700},
        {"NA.a": 3, "NA.b": 20, "NB.a": 600},
        {"NA.a": 3, "NA.b": 20, "NB.a": 700},
        {"NA.a": 5, "NA.b": 10, "NB.a": 600},
        {"NA.a": 5, "NA.b": 10, "NB.a": 700},
        {"NA.a": 5, "NA.b": 20, "NB.a": 600},
        {"NA.a": 5, "NA.b": 20, "NB.a": 700},
    ]

    st3.prepare_inputs()
    assert st3.inputs_ind == [
        {"NC.a": 0, "NC.b": 0},
        {"NC.a": 0, "NC.b": 1},
        {"NC.a": 1, "NC.b": 0},
        {"NC.a": 1, "NC.b": 1},
        {"NC.a": 2, "NC.b": 0},
        {"NC.a": 2, "NC.b": 1},
        {"NC.a": 3, "NC.b": 0},
        {"NC.a": 3, "NC.b": 1},
    ]


def test_state_connect_7():
    """two 'connected' states with multiple fields that are connected
    no explicit splitter for the second state
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(name="NB", other_states={"NA": (st1, ["x", "y"])})
    # should take into account that x, y come from the same task
    assert st2.splitter == "_NA"
    assert st2.splitter_rpn == ["NA.a"]
    assert st2.prev_state_splitter == st2.splitter
    assert st2.prev_state_splitter_rpn == st2.splitter_rpn
    assert st2.current_splitter is None
    assert st2.current_splitter_rpn == []

    st2.prepare_states(inputs={"NA.a": [3, 5]})
    assert st2.group_for_inputs_final == {"NA.a": 0}
    assert st2.groups_stack_final == [[0]]
    assert st2.states_ind == [{"NA.a": 0}, {"NA.a": 1}]
    assert st2.states_val == [{"NA.a": 3}, {"NA.a": 5}]

    st2.prepare_inputs()
    # since x,y come from the same state, they should have the same index
    assert st2.inputs_ind == [{"NB.x": 0, "NB.y": 0}, {"NB.x": 1, "NB.y": 1}]


def test_state_connect_8():
    """three 'connected' states: NA -> NB -> NC; NA -> NC (only NA has its own splitter)
    pydra should recognize, that there is only one splitter - NA
    and it should give the same as the previous test
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(name="NB", other_states={"NA": (st1, "b")})
    st2.prepare_states(inputs={"NA.a": [3, 5]})
    st3 = State(
        name="NC",
        other_states={"NA": (st1, "x"), "NB": (st2, "y")},
    )
    # x comes from NA and y comes from NB, but NB has only NA's splitter,
    # so it should be treated as both inputs are from NA state
    assert st3.splitter == "_NA"
    assert st3.splitter_rpn == ["NA.a"]
    assert st3.prev_state_splitter == st3.splitter
    assert st3.prev_state_splitter_rpn == st3.splitter_rpn
    assert st3.current_splitter is None
    assert st3.current_splitter_rpn == []

    st3.prepare_states(inputs={"NA.a": [3, 5]})
    assert st3.group_for_inputs_final == {"NA.a": 0}
    assert st3.groups_stack_final == [[0]]
    assert st3.states_ind == [{"NA.a": 0}, {"NA.a": 1}]
    assert st3.states_val == [{"NA.a": 3}, {"NA.a": 5}]

    st3.prepare_inputs()
    # since x,y come from the same state (although y indirectly), they should have the same index
    assert st3.inputs_ind == [{"NC.x": 0, "NC.y": 0}, {"NC.x": 1, "NC.y": 1}]


@pytest.mark.xfail(
    reason="doesn't recognize that NC.y has 4 elements (not independent on NC.x)"
)
def test_state_connect_9():
    """four  'connected' states: NA1 -> NB; NA2 -> NB, NA1 -> NC; NB -> NC
    pydra should recognize, that there is only one splitter - NA_1 and NA_2

    """
    st1 = State(name="NA_1", splitter="a")
    st1.prepare_states(inputs={"NA_1.a": [3, 5], "NA_2.a": [11, 12]})
    st1a = State(name="NA_2", splitter="a")
    st1a.prepare_states(inputs={"NA_1.a": [3, 5], "NA_2.a": [11, 12]})
    st2 = State(
        name="NB",
        other_states={"NA_1": (st1, "b"), "NA_2": (st1a, "c")},
    )
    st2.prepare_states(inputs={"NA_1.a": [3, 5], "NA_2.a": [11, 12]})
    st3 = State(
        name="NC",
        other_states={"NA_1": (st1, "x"), "NB": (st2, "y")},
    )
    # x comes from NA_1 and y comes from NB, but NB has only NA_1/2's splitters,
    assert st3.splitter == ["_NA_1", "_NA_2"]
    assert st3.splitter_rpn == ["NA_1.a", "NA_2.a", "*"]
    assert st3.prev_state_splitter == st3.splitter
    assert st3.prev_state_splitter_rpn == st3.splitter_rpn
    assert st3.current_splitter is None
    assert st3.current_splitter_rpn == []

    st3.prepare_states(inputs={"NA_1.a": [3, 5], "NA_2.a": [11, 12]})
    assert st3.group_for_inputs_final == {"NA_1.a": 0, "NA_2.a": 1}
    assert st3.groups_stack_final == [[0, 1]]
    assert st3.states_ind == [
        {"NA_1.a": 0, "NA_2.a": 0},
        {"NA_1.a": 0, "NA_2.a": 1},
        {"NA_1.a": 1, "NA_2.a": 0},
        {"NA_1.a": 1, "NA_2.a": 1},
    ]

    st3.prepare_inputs()
    assert st3.inputs_ind == [
        {"NC.x": 0, "NC.y": 0},
        {"NC.x": 0, "NC.y": 1},
        {"NC.x": 1, "NC.y": 2},
        {"NC.x": 1, "NC.y": 3},
    ]


def test_state_connect_innerspl_1():
    """two 'connected' states: testing groups, prepare_states and prepare_inputs,
    the second state has an inner splitter, full splitter provided
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(
        name="NB",
        splitter=["_NA", "b"],
        other_states={"NA": (st1, "b")},
    )

    assert st2.splitter == ["_NA", "NB.b"]
    assert st2.splitter_rpn == ["NA.a", "NB.b", "*"]
    assert st2.prev_state_splitter == "_NA"
    assert st2.prev_state_splitter_rpn == ["NA.a"]
    assert st2.prev_state_splitter_rpn_compact == ["_NA"]
    assert st2.current_splitter == "NB.b"
    assert st2.current_splitter_rpn == ["NB.b"]

    st2.prepare_states(
        inputs={"NA.a": [3, 5], "NB.b": [[1, 10, 100], [2, 20, 200]]},
        container_ndim={"NB.b": 2},  # will be treated as 2d container
    )
    assert st2.other_states["NA"][1] == ["b"]
    assert st2.group_for_inputs_final == {"NA.a": 0, "NB.b": 1}
    assert st2.groups_stack_final == [[0], [1]]

    assert st2.states_ind == [
        {"NA.a": 0, "NB.b": 0},
        {"NA.a": 0, "NB.b": 1},
        {"NA.a": 0, "NB.b": 2},
        {"NA.a": 1, "NB.b": 3},
        {"NA.a": 1, "NB.b": 4},
        {"NA.a": 1, "NB.b": 5},
    ]
    assert st2.states_val == [
        {"NA.a": 3, "NB.b": 1},
        {"NA.a": 3, "NB.b": 10},
        {"NA.a": 3, "NB.b": 100},
        {"NA.a": 5, "NB.b": 2},
        {"NA.a": 5, "NB.b": 20},
        {"NA.a": 5, "NB.b": 200},
    ]

    st2.prepare_inputs()
    assert st2.inputs_ind == [
        {"NB.b": 0},
        {"NB.b": 1},
        {"NB.b": 2},
        {"NB.b": 3},
        {"NB.b": 4},
        {"NB.b": 5},
    ]


def test_state_connect_innerspl_1a():
    """two 'connected' states: testing groups, prepare_states and prepare_inputs,
    the second state has an inner splitter,
    splitter from the first state (the prev-state part) has to be added
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(
        inputs={"NA.a": [3, 5]},
    )
    st2 = State(name="NB", splitter="b", other_states={"NA": (st1, "b")})

    assert st2.splitter == ["_NA", "NB.b"]
    assert st2.splitter_rpn == ["NA.a", "NB.b", "*"]
    assert st2.prev_state_splitter == "_NA"
    assert st2.prev_state_splitter_rpn == ["NA.a"]
    assert st2.prev_state_splitter_rpn_compact == ["_NA"]
    assert st2.current_splitter == "NB.b"
    assert st2.current_splitter_rpn == ["NB.b"]

    assert st2.other_states["NA"][1] == ["b"]

    st2.prepare_states(
        inputs={"NA.a": [3, 5], "NB.b": [[1, 10, 100], [2, 20, 200]]},
        container_ndim={"NB.b": 2},  # will be treated as 2d container
    )
    assert st2.group_for_inputs_final == {"NA.a": 0, "NB.b": 1}
    assert st2.groups_stack_final == [[0], [1]]

    assert st2.states_ind == [
        {"NA.a": 0, "NB.b": 0},
        {"NA.a": 0, "NB.b": 1},
        {"NA.a": 0, "NB.b": 2},
        {"NA.a": 1, "NB.b": 3},
        {"NA.a": 1, "NB.b": 4},
        {"NA.a": 1, "NB.b": 5},
    ]
    assert st2.states_val == [
        {"NA.a": 3, "NB.b": 1},
        {"NA.a": 3, "NB.b": 10},
        {"NA.a": 3, "NB.b": 100},
        {"NA.a": 5, "NB.b": 2},
        {"NA.a": 5, "NB.b": 20},
        {"NA.a": 5, "NB.b": 200},
    ]

    st2.prepare_inputs()
    assert st2.inputs_ind == [
        {"NB.b": 0},
        {"NB.b": 1},
        {"NB.b": 2},
        {"NB.b": 3},
        {"NB.b": 4},
        {"NB.b": 5},
    ]


def test_state_connect_innerspl_1b():
    """a scalar splitter pairing an upstream state with one field: the splitter is the
    field, and the upstream node is aligned"""
    st1 = State(name="NA", splitter="a")
    st2 = State(name="NB", splitter=("_NA", "b"), other_states={"NA": (st1, "b")})
    assert st2.aligned == ["NA"]
    assert st2.current_splitter == "NB.b"
    st2.update_connections()  # idempotent
    assert st2.aligned == ["NA"] and st2.current_splitter == "NB.b"


@pytest.mark.parametrize("splitter", [("_NA", "b", "c"), ("_NA", ["b", "c"])])
def test_state_pairing_more_than_one_field_raises(splitter):
    st1 = State(name="NA", splitter="a")
    with pytest.raises(PydraStateError, match="more than one field"):
        State(name="NB", splitter=splitter, other_states={"NA": (st1, "b")})


def test_state_connect_innerspl_2():
    """two 'connected' states: testing groups, prepare_states and prepare_inputs,
    the second state has one inner splitter and one 'normal' splitter
    only the current part of the splitter provided (the prev-state has to be added)
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(
        inputs={"NA.a": [3, 5], "NB.b": [[1, 10, 100], [2, 20, 200]], "NB.c": [13, 17]},
        container_ndim={"NB.b": 2},  # will be treated as 2d container
    )
    st2 = State(
        name="NB",
        splitter=["c", "b"],
        other_states={"NA": (st1, "b")},
    )

    assert st2.splitter == ["_NA", ["NB.c", "NB.b"]]
    assert st2.splitter_rpn == ["NA.a", "NB.c", "NB.b", "*", "*"]
    assert st2.prev_state_splitter == "_NA"
    assert st2.prev_state_splitter_rpn == ["NA.a"]
    assert st2.prev_state_splitter_rpn_compact == ["_NA"]
    assert st2.current_splitter == ["NB.c", "NB.b"]
    assert st2.current_splitter_rpn == ["NB.c", "NB.b", "*"]

    st2.prepare_states(
        inputs={"NA.a": [3, 5], "NB.b": [[1, 10, 100], [2, 20, 200]], "NB.c": [13, 17]},
        container_ndim={"NB.b": 2},  # will be treated as 2d container
    )
    assert st2.other_states["NA"][1] == ["b"]
    assert st2.group_for_inputs_final == {"NA.a": 0, "NB.c": 1, "NB.b": 2}
    assert st2.groups_stack_final == [[0], [1, 2]]

    assert st2.states_ind == [
        {"NB.c": 0, "NA.a": 0, "NB.b": 0},
        {"NB.c": 0, "NA.a": 0, "NB.b": 1},
        {"NB.c": 0, "NA.a": 0, "NB.b": 2},
        {"NB.c": 0, "NA.a": 1, "NB.b": 3},
        {"NB.c": 0, "NA.a": 1, "NB.b": 4},
        {"NB.c": 0, "NA.a": 1, "NB.b": 5},
        {"NB.c": 1, "NA.a": 0, "NB.b": 0},
        {"NB.c": 1, "NA.a": 0, "NB.b": 1},
        {"NB.c": 1, "NA.a": 0, "NB.b": 2},
        {"NB.c": 1, "NA.a": 1, "NB.b": 3},
        {"NB.c": 1, "NA.a": 1, "NB.b": 4},
        {"NB.c": 1, "NA.a": 1, "NB.b": 5},
    ]
    assert st2.states_val == [
        {"NB.c": 13, "NA.a": 3, "NB.b": 1},
        {"NB.c": 13, "NA.a": 3, "NB.b": 10},
        {"NB.c": 13, "NA.a": 3, "NB.b": 100},
        {"NB.c": 13, "NA.a": 5, "NB.b": 2},
        {"NB.c": 13, "NA.a": 5, "NB.b": 20},
        {"NB.c": 13, "NA.a": 5, "NB.b": 200},
        {"NB.c": 17, "NA.a": 3, "NB.b": 1},
        {"NB.c": 17, "NA.a": 3, "NB.b": 10},
        {"NB.c": 17, "NA.a": 3, "NB.b": 100},
        {"NB.c": 17, "NA.a": 5, "NB.b": 2},
        {"NB.c": 17, "NA.a": 5, "NB.b": 20},
        {"NB.c": 17, "NA.a": 5, "NB.b": 200},
    ]

    st2.prepare_inputs()
    assert st2.inputs_ind == [
        {"NB.c": 0, "NB.b": 0},
        {"NB.c": 0, "NB.b": 1},
        {"NB.c": 0, "NB.b": 2},
        {"NB.c": 0, "NB.b": 3},
        {"NB.c": 0, "NB.b": 4},
        {"NB.c": 0, "NB.b": 5},
        {"NB.c": 1, "NB.b": 0},
        {"NB.c": 1, "NB.b": 1},
        {"NB.c": 1, "NB.b": 2},
        {"NB.c": 1, "NB.b": 3},
        {"NB.c": 1, "NB.b": 4},
        {"NB.c": 1, "NB.b": 5},
    ]


def test_state_connect_innerspl_2a():
    """two 'connected' states: testing groups, prepare_states and prepare_inputs,
    the second state has one inner splitter and one 'normal' splitter
    only the current part of the splitter provided (different order!),

    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(
        inputs={"NA.a": [3, 5], "NB.b": [[1, 10, 100], [2, 20, 200]], "NB.c": [13, 17]},
        container_ndim={"NB.b": 2},  # will be treated as 2d container
    )
    st2 = State(
        name="NB",
        splitter=["b", "c"],
        other_states={"NA": (st1, "b")},
    )

    assert st2.splitter == ["_NA", ["NB.b", "NB.c"]]
    assert st2.splitter_rpn == ["NA.a", "NB.b", "NB.c", "*", "*"]
    assert st2.other_states["NA"][1] == ["b"]

    st2.prepare_states(
        inputs={"NA.a": [3, 5], "NB.b": [[1, 10, 100], [2, 20, 200]], "NB.c": [13, 17]},
        container_ndim={"NB.b": 2},  # will be treated as 2d container
    )
    assert st2.group_for_inputs_final == {"NA.a": 0, "NB.c": 2, "NB.b": 1}
    assert st2.groups_stack_final == [[0], [1, 2]]

    assert st2.states_ind == [
        {"NB.c": 0, "NA.a": 0, "NB.b": 0},
        {"NB.c": 1, "NA.a": 0, "NB.b": 0},
        {"NB.c": 0, "NA.a": 0, "NB.b": 1},
        {"NB.c": 1, "NA.a": 0, "NB.b": 1},
        {"NB.c": 0, "NA.a": 0, "NB.b": 2},
        {"NB.c": 1, "NA.a": 0, "NB.b": 2},
        {"NB.c": 0, "NA.a": 1, "NB.b": 3},
        {"NB.c": 1, "NA.a": 1, "NB.b": 3},
        {"NB.c": 0, "NA.a": 1, "NB.b": 4},
        {"NB.c": 1, "NA.a": 1, "NB.b": 4},
        {"NB.c": 0, "NA.a": 1, "NB.b": 5},
        {"NB.c": 1, "NA.a": 1, "NB.b": 5},
    ]

    assert st2.states_val == [
        {"NB.c": 13, "NA.a": 3, "NB.b": 1},
        {"NB.c": 17, "NA.a": 3, "NB.b": 1},
        {"NB.c": 13, "NA.a": 3, "NB.b": 10},
        {"NB.c": 17, "NA.a": 3, "NB.b": 10},
        {"NB.c": 13, "NA.a": 3, "NB.b": 100},
        {"NB.c": 17, "NA.a": 3, "NB.b": 100},
        {"NB.c": 13, "NA.a": 5, "NB.b": 2},
        {"NB.c": 17, "NA.a": 5, "NB.b": 2},
        {"NB.c": 13, "NA.a": 5, "NB.b": 20},
        {"NB.c": 17, "NA.a": 5, "NB.b": 20},
        {"NB.c": 13, "NA.a": 5, "NB.b": 200},
        {"NB.c": 17, "NA.a": 5, "NB.b": 200},
    ]

    st2.prepare_inputs()
    assert st2.inputs_ind == [
        {"NB.c": 0, "NB.b": 0},
        {"NB.c": 1, "NB.b": 0},
        {"NB.c": 0, "NB.b": 1},
        {"NB.c": 1, "NB.b": 1},
        {"NB.c": 0, "NB.b": 2},
        {"NB.c": 1, "NB.b": 2},
        {"NB.c": 0, "NB.b": 3},
        {"NB.c": 1, "NB.b": 3},
        {"NB.c": 0, "NB.b": 4},
        {"NB.c": 1, "NB.b": 4},
        {"NB.c": 0, "NB.b": 5},
        {"NB.c": 1, "NB.b": 5},
    ]


def test_state_connect_innerspl_3():
    """three serially 'connected' states: testing groups, prepare_states and prepare_inputs,
    the second state has one inner splitter and one 'normal' splitter
    the prev-state parts of the splitter have to be added
    """

    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(
        name="NB",
        splitter=["c", "b"],
        other_states={"NA": (st1, "b")},
    )
    st2.prepare_states(
        inputs={
            "NB.b": [[1, 10, 100], [2, 20, 200]],
            "NB.c": [13, 17],
        },
        container_ndim={"NB.b": 2},  # will be treated as 2d container
    )
    st3 = State(name="NC", splitter="d", other_states={"NB": (st2, "a")})

    assert st3.splitter == ["_NB", "NC.d"]
    assert st3.splitter_rpn == ["NA.a", "NB.c", "NB.b", "*", "*", "NC.d", "*"]
    assert st3.prev_state_splitter == "_NB"
    assert st3.prev_state_splitter_rpn == ["NA.a", "NB.c", "NB.b", "*", "*"]
    assert st3.prev_state_splitter_rpn_compact == ["_NB"]
    assert st3.current_splitter == "NC.d"
    assert st3.current_splitter_rpn == ["NC.d"]

    st3.prepare_states(
        inputs={
            "NA.a": [3, 5],
            "NB.b": [[1, 10, 100], [2, 20, 200]],
            "NB.c": [13, 17],
            "NC.d": [33, 77],
        },
        container_ndim={"NB.b": 2},  # will be treated as 2d container
    )
    assert st3.group_for_inputs_final == {"NA.a": 0, "NB.c": 1, "NB.b": 2, "NC.d": 3}
    assert st3.groups_stack_final == [[0], [1, 2, 3]]

    assert st2.states_ind == [
        {"NB.c": 0, "NA.a": 0, "NB.b": 0},
        {"NB.c": 0, "NA.a": 0, "NB.b": 1},
        {"NB.c": 0, "NA.a": 0, "NB.b": 2},
        {"NB.c": 0, "NA.a": 1, "NB.b": 3},
        {"NB.c": 0, "NA.a": 1, "NB.b": 4},
        {"NB.c": 0, "NA.a": 1, "NB.b": 5},
        {"NB.c": 1, "NA.a": 0, "NB.b": 0},
        {"NB.c": 1, "NA.a": 0, "NB.b": 1},
        {"NB.c": 1, "NA.a": 0, "NB.b": 2},
        {"NB.c": 1, "NA.a": 1, "NB.b": 3},
        {"NB.c": 1, "NA.a": 1, "NB.b": 4},
        {"NB.c": 1, "NA.a": 1, "NB.b": 5},
    ]
    assert st2.states_val == [
        {"NB.c": 13, "NA.a": 3, "NB.b": 1},
        {"NB.c": 13, "NA.a": 3, "NB.b": 10},
        {"NB.c": 13, "NA.a": 3, "NB.b": 100},
        {"NB.c": 13, "NA.a": 5, "NB.b": 2},
        {"NB.c": 13, "NA.a": 5, "NB.b": 20},
        {"NB.c": 13, "NA.a": 5, "NB.b": 200},
        {"NB.c": 17, "NA.a": 3, "NB.b": 1},
        {"NB.c": 17, "NA.a": 3, "NB.b": 10},
        {"NB.c": 17, "NA.a": 3, "NB.b": 100},
        {"NB.c": 17, "NA.a": 5, "NB.b": 2},
        {"NB.c": 17, "NA.a": 5, "NB.b": 20},
        {"NB.c": 17, "NA.a": 5, "NB.b": 200},
    ]

    assert st3.states_ind == [
        {"NB.c": 0, "NA.a": 0, "NB.b": 0, "NC.d": 0},
        {"NB.c": 0, "NA.a": 0, "NB.b": 0, "NC.d": 1},
        {"NB.c": 0, "NA.a": 0, "NB.b": 1, "NC.d": 0},
        {"NB.c": 0, "NA.a": 0, "NB.b": 1, "NC.d": 1},
        {"NB.c": 0, "NA.a": 0, "NB.b": 2, "NC.d": 0},
        {"NB.c": 0, "NA.a": 0, "NB.b": 2, "NC.d": 1},
        {"NB.c": 0, "NA.a": 1, "NB.b": 3, "NC.d": 0},
        {"NB.c": 0, "NA.a": 1, "NB.b": 3, "NC.d": 1},
        {"NB.c": 0, "NA.a": 1, "NB.b": 4, "NC.d": 0},
        {"NB.c": 0, "NA.a": 1, "NB.b": 4, "NC.d": 1},
        {"NB.c": 0, "NA.a": 1, "NB.b": 5, "NC.d": 0},
        {"NB.c": 0, "NA.a": 1, "NB.b": 5, "NC.d": 1},
        {"NB.c": 1, "NA.a": 0, "NB.b": 0, "NC.d": 0},
        {"NB.c": 1, "NA.a": 0, "NB.b": 0, "NC.d": 1},
        {"NB.c": 1, "NA.a": 0, "NB.b": 1, "NC.d": 0},
        {"NB.c": 1, "NA.a": 0, "NB.b": 1, "NC.d": 1},
        {"NB.c": 1, "NA.a": 0, "NB.b": 2, "NC.d": 0},
        {"NB.c": 1, "NA.a": 0, "NB.b": 2, "NC.d": 1},
        {"NB.c": 1, "NA.a": 1, "NB.b": 3, "NC.d": 0},
        {"NB.c": 1, "NA.a": 1, "NB.b": 3, "NC.d": 1},
        {"NB.c": 1, "NA.a": 1, "NB.b": 4, "NC.d": 0},
        {"NB.c": 1, "NA.a": 1, "NB.b": 4, "NC.d": 1},
        {"NB.c": 1, "NA.a": 1, "NB.b": 5, "NC.d": 0},
        {"NB.c": 1, "NA.a": 1, "NB.b": 5, "NC.d": 1},
    ]
    assert st3.states_val == [
        {"NB.c": 13, "NA.a": 3, "NB.b": 1, "NC.d": 33},
        {"NB.c": 13, "NA.a": 3, "NB.b": 1, "NC.d": 77},
        {"NB.c": 13, "NA.a": 3, "NB.b": 10, "NC.d": 33},
        {"NB.c": 13, "NA.a": 3, "NB.b": 10, "NC.d": 77},
        {"NB.c": 13, "NA.a": 3, "NB.b": 100, "NC.d": 33},
        {"NB.c": 13, "NA.a": 3, "NB.b": 100, "NC.d": 77},
        {"NB.c": 13, "NA.a": 5, "NB.b": 2, "NC.d": 33},
        {"NB.c": 13, "NA.a": 5, "NB.b": 2, "NC.d": 77},
        {"NB.c": 13, "NA.a": 5, "NB.b": 20, "NC.d": 33},
        {"NB.c": 13, "NA.a": 5, "NB.b": 20, "NC.d": 77},
        {"NB.c": 13, "NA.a": 5, "NB.b": 200, "NC.d": 33},
        {"NB.c": 13, "NA.a": 5, "NB.b": 200, "NC.d": 77},
        {"NB.c": 17, "NA.a": 3, "NB.b": 1, "NC.d": 33},
        {"NB.c": 17, "NA.a": 3, "NB.b": 1, "NC.d": 77},
        {"NB.c": 17, "NA.a": 3, "NB.b": 10, "NC.d": 33},
        {"NB.c": 17, "NA.a": 3, "NB.b": 10, "NC.d": 77},
        {"NB.c": 17, "NA.a": 3, "NB.b": 100, "NC.d": 33},
        {"NB.c": 17, "NA.a": 3, "NB.b": 100, "NC.d": 77},
        {"NB.c": 17, "NA.a": 5, "NB.b": 2, "NC.d": 33},
        {"NB.c": 17, "NA.a": 5, "NB.b": 2, "NC.d": 77},
        {"NB.c": 17, "NA.a": 5, "NB.b": 20, "NC.d": 33},
        {"NB.c": 17, "NA.a": 5, "NB.b": 20, "NC.d": 77},
        {"NB.c": 17, "NA.a": 5, "NB.b": 200, "NC.d": 33},
        {"NB.c": 17, "NA.a": 5, "NB.b": 200, "NC.d": 77},
    ]

    st3.prepare_inputs()
    assert st3.inputs_ind == [
        {"NC.a": 0, "NC.d": 0},
        {"NC.a": 0, "NC.d": 1},
        {"NC.a": 1, "NC.d": 0},
        {"NC.a": 1, "NC.d": 1},
        {"NC.a": 2, "NC.d": 0},
        {"NC.a": 2, "NC.d": 1},
        {"NC.a": 3, "NC.d": 0},
        {"NC.a": 3, "NC.d": 1},
        {"NC.a": 4, "NC.d": 0},
        {"NC.a": 4, "NC.d": 1},
        {"NC.a": 5, "NC.d": 0},
        {"NC.a": 5, "NC.d": 1},
        {"NC.a": 6, "NC.d": 0},
        {"NC.a": 6, "NC.d": 1},
        {"NC.a": 7, "NC.d": 0},
        {"NC.a": 7, "NC.d": 1},
        {"NC.a": 8, "NC.d": 0},
        {"NC.a": 8, "NC.d": 1},
        {"NC.a": 9, "NC.d": 0},
        {"NC.a": 9, "NC.d": 1},
        {"NC.a": 10, "NC.d": 0},
        {"NC.a": 10, "NC.d": 1},
        {"NC.a": 11, "NC.d": 0},
        {"NC.a": 11, "NC.d": 1},
    ]


def test_state_connect_innerspl_4():
    """three'connected' states: testing groups, prepare_states and prepare_inputs,
    the third one connected to two previous, only the current part of splitter provided
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(
        inputs={
            "NA.a": [3, 5],
        }
    )
    st2 = State(name="NB", splitter=["b", "c"])
    st2.prepare_states(
        inputs={
            "NA.a": [3, 5],
            "NB.b": [10, 20],
            "NB.c": [13, 17],
        }
    )
    st3 = State(
        name="NC",
        splitter="d",
        other_states={"NA": (st1, "e"), "NB": (st2, "f")},
    )

    assert st3.splitter == [["_NA", "_NB"], "NC.d"]
    assert st3.splitter_rpn == ["NA.a", "NB.b", "NB.c", "*", "*", "NC.d", "*"]
    assert st3.other_states["NA"][1] == ["e"]
    assert st3.other_states["NB"][1] == ["f"]

    st3.prepare_states(
        inputs={
            "NA.a": [3, 5],
            "NB.b": [10, 20],
            "NB.c": [13, 17],
            "NC.e": [30, 50],
            "NC.f": [[23, 27], [33, 37]],
            "NC.d": [1, 2],
        },
        container_ndim={"NC.f": 2},  # will be treated as 2d container
    )
    assert st3.group_for_inputs_final == {"NA.a": 0, "NB.c": 2, "NB.b": 1, "NC.d": 3}
    assert st3.groups_stack_final == [[0, 1, 2, 3]]
    assert st3.states_ind == [
        {"NA.a": 0, "NB.b": 0, "NB.c": 0, "NC.d": 0},
        {"NA.a": 0, "NB.b": 0, "NB.c": 0, "NC.d": 1},
        {"NA.a": 0, "NB.b": 0, "NB.c": 1, "NC.d": 0},
        {"NA.a": 0, "NB.b": 0, "NB.c": 1, "NC.d": 1},
        {"NA.a": 0, "NB.b": 1, "NB.c": 0, "NC.d": 0},
        {"NA.a": 0, "NB.b": 1, "NB.c": 0, "NC.d": 1},
        {"NA.a": 0, "NB.b": 1, "NB.c": 1, "NC.d": 0},
        {"NA.a": 0, "NB.b": 1, "NB.c": 1, "NC.d": 1},
        {"NA.a": 1, "NB.b": 0, "NB.c": 0, "NC.d": 0},
        {"NA.a": 1, "NB.b": 0, "NB.c": 0, "NC.d": 1},
        {"NA.a": 1, "NB.b": 0, "NB.c": 1, "NC.d": 0},
        {"NA.a": 1, "NB.b": 0, "NB.c": 1, "NC.d": 1},
        {"NA.a": 1, "NB.b": 1, "NB.c": 0, "NC.d": 0},
        {"NA.a": 1, "NB.b": 1, "NB.c": 0, "NC.d": 1},
        {"NA.a": 1, "NB.b": 1, "NB.c": 1, "NC.d": 0},
        {"NA.a": 1, "NB.b": 1, "NB.c": 1, "NC.d": 1},
    ]

    assert st3.states_val == [
        {"NA.a": 3, "NB.b": 10, "NB.c": 13, "NC.d": 1},
        {"NA.a": 3, "NB.b": 10, "NB.c": 13, "NC.d": 2},
        {"NA.a": 3, "NB.b": 10, "NB.c": 17, "NC.d": 1},
        {"NA.a": 3, "NB.b": 10, "NB.c": 17, "NC.d": 2},
        {"NA.a": 3, "NB.b": 20, "NB.c": 13, "NC.d": 1},
        {"NA.a": 3, "NB.b": 20, "NB.c": 13, "NC.d": 2},
        {"NA.a": 3, "NB.b": 20, "NB.c": 17, "NC.d": 1},
        {"NA.a": 3, "NB.b": 20, "NB.c": 17, "NC.d": 2},
        {"NA.a": 5, "NB.b": 10, "NB.c": 13, "NC.d": 1},
        {"NA.a": 5, "NB.b": 10, "NB.c": 13, "NC.d": 2},
        {"NA.a": 5, "NB.b": 10, "NB.c": 17, "NC.d": 1},
        {"NA.a": 5, "NB.b": 10, "NB.c": 17, "NC.d": 2},
        {"NA.a": 5, "NB.b": 20, "NB.c": 13, "NC.d": 1},
        {"NA.a": 5, "NB.b": 20, "NB.c": 13, "NC.d": 2},
        {"NA.a": 5, "NB.b": 20, "NB.c": 17, "NC.d": 1},
        {"NA.a": 5, "NB.b": 20, "NB.c": 17, "NC.d": 2},
    ]

    st3.prepare_inputs()
    assert st3.inputs_ind == [
        {"NC.e": 0, "NC.f": 0, "NC.d": 0},
        {"NC.e": 0, "NC.f": 0, "NC.d": 1},
        {"NC.e": 0, "NC.f": 1, "NC.d": 0},
        {"NC.e": 0, "NC.f": 1, "NC.d": 1},
        {"NC.e": 0, "NC.f": 2, "NC.d": 0},
        {"NC.e": 0, "NC.f": 2, "NC.d": 1},
        {"NC.e": 0, "NC.f": 3, "NC.d": 0},
        {"NC.e": 0, "NC.f": 3, "NC.d": 1},
        {"NC.e": 1, "NC.f": 0, "NC.d": 0},
        {"NC.e": 1, "NC.f": 0, "NC.d": 1},
        {"NC.e": 1, "NC.f": 1, "NC.d": 0},
        {"NC.e": 1, "NC.f": 1, "NC.d": 1},
        {"NC.e": 1, "NC.f": 2, "NC.d": 0},
        {"NC.e": 1, "NC.f": 2, "NC.d": 1},
        {"NC.e": 1, "NC.f": 3, "NC.d": 0},
        {"NC.e": 1, "NC.f": 3, "NC.d": 1},
    ]


def test_state_combine_1():
    """single state with splitter and combiner"""
    st = State(name="NA", splitter="a", combiner="a")
    assert st.splitter == "NA.a"
    assert st.splitter_rpn == ["NA.a"]
    assert st.current_combiner == st.current_combiner_all == st.combiner == ["NA.a"]
    assert st.prev_state_combiner == st.prev_state_combiner_all == []
    assert st.splitter_final is None
    assert st.splitter_rpn_final == []

    st.prepare_states(inputs={"NA.a": [3, 5]})
    assert st.group_for_inputs_final == {}
    assert st.groups_stack_final == []
    assert st.states_ind == [{"NA.a": 0}, {"NA.a": 1}]
    assert st.states_val == [{"NA.a": 3}, {"NA.a": 5}]

    st.prepare_inputs()
    assert st.inputs_ind == [{"NA.a": 0}, {"NA.a": 1}]


def test_state_connect_combine_1():
    """two connected states; outer splitter and combiner in the first one"""
    st1 = State(name="NA", splitter=["a", "b"], combiner="a")
    st1.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20]})
    st2 = State(name="NB", other_states={"NA": (st1, "c")})

    assert st1.splitter == ["NA.a", "NA.b"]
    assert st1.splitter_rpn == ["NA.a", "NA.b", "*"]
    assert st1.splitter_rpn_final == ["NA.b"]
    assert st1.splitter_final == "NA.b"
    assert st1.combiner == st1.current_combiner == st1.current_combiner_all == ["NA.a"]
    assert st1.prev_state_combiner_all == st1.prev_state_combiner == []
    assert st2.splitter == "_NA"
    assert st2.splitter_rpn == ["NA.b"]

    st2.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20]})
    assert st2.group_for_inputs_final == {"NA.b": 0}
    assert st2.groups_stack_final == [[0]]
    assert st1.states_ind == [
        {"NA.a": 0, "NA.b": 0},
        {"NA.a": 0, "NA.b": 1},
        {"NA.a": 1, "NA.b": 0},
        {"NA.a": 1, "NA.b": 1},
    ]
    assert st1.states_val == [
        {"NA.a": 3, "NA.b": 10},
        {"NA.a": 3, "NA.b": 20},
        {"NA.a": 5, "NA.b": 10},
        {"NA.a": 5, "NA.b": 20},
    ]
    assert st1.states_ind_final == [{"NA.b": 0}, {"NA.b": 1}]
    assert st1.keys_final == ["NA.b"]
    assert st1.final_combined_ind_mapping == {0: [0, 2], 1: [1, 3]}

    assert st2.states_ind == [{"NA.b": 0}, {"NA.b": 1}]
    assert st2.states_val == [{"NA.b": 10}, {"NA.b": 20}]
    assert st2.keys_final == ["NA.b"]
    assert st2.final_combined_ind_mapping == {0: [0], 1: [1]}

    st2.prepare_inputs()
    assert st2.inputs_ind == [{"NB.c": 0}, {"NB.c": 1}]


def test_state_connect_combine_2():
    """
    two connected states; outer splitter and combiner in the first one;
    additional splitter in the second node
    """
    st1 = State(name="NA", splitter=["a", "b"], combiner="a")
    st1.prepare_states(
        inputs={"NA.a": [3, 5], "NA.b": [10, 20], "NB.c": [90, 150], "NB.d": [0, 1]}
    )
    st2 = State(name="NB", splitter="d", other_states={"NA": (st1, "c")})

    assert st1.splitter == ["NA.a", "NA.b"]
    assert st1.splitter_rpn == ["NA.a", "NA.b", "*"]
    assert st1.combiner == ["NA.a"]
    assert st1.splitter_final == "NA.b"
    assert st1.splitter_rpn_final == ["NA.b"]

    assert st2.splitter == ["_NA", "NB.d"]
    assert st2.splitter_rpn == ["NA.b", "NB.d", "*"]

    st2.prepare_states(
        inputs={"NA.a": [3, 5], "NA.b": [10, 20], "NB.c": [90, 150], "NB.d": [0, 1]}
    )
    assert st2.group_for_inputs_final == {"NA.b": 0, "NB.d": 1}
    assert st2.groups_stack_final == [[0, 1]]
    assert st1.states_ind == [
        {"NA.a": 0, "NA.b": 0},
        {"NA.a": 0, "NA.b": 1},
        {"NA.a": 1, "NA.b": 0},
        {"NA.a": 1, "NA.b": 1},
    ]
    assert st1.states_val == [
        {"NA.a": 3, "NA.b": 10},
        {"NA.a": 3, "NA.b": 20},
        {"NA.a": 5, "NA.b": 10},
        {"NA.a": 5, "NA.b": 20},
    ]
    assert st1.states_ind_final == [{"NA.b": 0}, {"NA.b": 1}]
    assert st1.keys_final == ["NA.b"]
    assert st1.final_combined_ind_mapping == {0: [0, 2], 1: [1, 3]}

    assert st2.states_ind == [
        {"NA.b": 0, "NB.d": 0},
        {"NA.b": 0, "NB.d": 1},
        {"NA.b": 1, "NB.d": 0},
        {"NA.b": 1, "NB.d": 1},
    ]
    assert st2.states_val == [
        {"NA.b": 10, "NB.d": 0},
        {"NA.b": 10, "NB.d": 1},
        {"NA.b": 20, "NB.d": 0},
        {"NA.b": 20, "NB.d": 1},
    ]
    assert st2.keys_final == ["NA.b", "NB.d"]
    assert st2.final_combined_ind_mapping == {0: [0], 1: [1], 2: [2], 3: [3]}

    st2.prepare_inputs()
    assert st2.inputs_ind == [
        {"NB.c": 0, "NB.d": 0},
        {"NB.c": 0, "NB.d": 1},
        {"NB.c": 1, "NB.d": 0},
        {"NB.c": 1, "NB.d": 1},
    ]


def test_state_connect_combine_3():
    """
    two connected states; outer splitter and combiner in the first one;
    additional splitter in the second node
    """
    st1 = State(name="NA", splitter=["a", "b"], combiner="a")
    st1.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20]})
    st2 = State(
        name="NB",
        splitter="d",
        combiner="d",
        other_states={"NA": (st1, "c")},
    )

    assert st1.splitter == ["NA.a", "NA.b"]
    assert st1.splitter_rpn == ["NA.a", "NA.b", "*"]
    assert st1.combiner == ["NA.a"]
    assert st1.splitter_final == "NA.b"
    assert st1.splitter_rpn_final == ["NA.b"]

    assert st2.splitter == ["_NA", "NB.d"]
    assert st2.splitter_rpn == ["NA.b", "NB.d", "*"]
    assert st2.splitter_rpn_final == ["NA.b"]
    assert st2.prev_state_combiner_all == st2.prev_state_combiner == []
    assert st2.current_combiner_all == st2.current_combiner == st2.combiner == ["NB.d"]

    st2.prepare_states(
        inputs={"NA.a": [3, 5], "NA.b": [10, 20], "NB.c": [90, 150], "NB.d": [0, 1]}
    )
    assert st2.group_for_inputs_final == {"NA.b": 0}
    assert st2.groups_stack_final == [[0]]

    assert st1.states_ind == [
        {"NA.a": 0, "NA.b": 0},
        {"NA.a": 0, "NA.b": 1},
        {"NA.a": 1, "NA.b": 0},
        {"NA.a": 1, "NA.b": 1},
    ]
    assert st1.states_val == [
        {"NA.a": 3, "NA.b": 10},
        {"NA.a": 3, "NA.b": 20},
        {"NA.a": 5, "NA.b": 10},
        {"NA.a": 5, "NA.b": 20},
    ]
    assert st1.states_ind_final == [{"NA.b": 0}, {"NA.b": 1}]
    assert st1.keys_final == ["NA.b"]
    assert st1.final_combined_ind_mapping == {0: [0, 2], 1: [1, 3]}

    assert st2.states_ind == [
        {"NA.b": 0, "NB.d": 0},
        {"NA.b": 0, "NB.d": 1},
        {"NA.b": 1, "NB.d": 0},
        {"NA.b": 1, "NB.d": 1},
    ]
    assert st2.states_val == [
        {"NA.b": 10, "NB.d": 0},
        {"NA.b": 10, "NB.d": 1},
        {"NA.b": 20, "NB.d": 0},
        {"NA.b": 20, "NB.d": 1},
    ]
    assert st2.states_ind_final == [{"NA.b": 0}, {"NA.b": 1}]
    assert st2.keys_final == ["NA.b"]
    assert st2.final_combined_ind_mapping == {0: [0, 1], 1: [2, 3]}

    st2.prepare_inputs()
    assert st2.inputs_ind == [
        {"NB.c": 0, "NB.d": 0},
        {"NB.c": 0, "NB.d": 1},
        {"NB.c": 1, "NB.d": 0},
        {"NB.c": 1, "NB.d": 1},
    ]


def test_state_connect_innerspl_combine_1():
    """one previous node and one inner splitter (and inner splitter combiner);
    only current part provided - the prev-state part had to be added"""
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(
        name="NB",
        splitter=["c", "b"],
        combiner=["b"],
        other_states={"NA": (st1, "b")},
    )

    assert st2.splitter == ["_NA", ["NB.c", "NB.b"]]
    assert st2.splitter_rpn == ["NA.a", "NB.c", "NB.b", "*", "*"]
    assert st2.splitter_final == ["NA.a", "NB.c"]
    assert st2.splitter_rpn_final == ["NA.a", "NB.c", "*"]
    assert st2.prev_state_combiner_all == st2.prev_state_combiner == []
    assert st2.current_combiner_all == st2.current_combiner == st2.combiner == ["NB.b"]
    # TODO: i think at the end I should merge [0] and [1], because there are no inner splitters anymore
    # TODO: didn't include it in my code...
    # assert st2.groups_stack_final == [[0, 1]]

    st2.prepare_states(
        inputs={"NA.a": [3, 5], "NB.b": [[1, 10, 100], [2, 20, 200]], "NB.c": [13, 17]},
        container_ndim={"NB.b": 2},  # will be treated as 2d container
    )
    assert st2.group_for_inputs_final == {"NA.a": 0, "NB.c": 1}
    assert st2.groups_stack_final == [[0], [1]]

    # NOW TODO: checking st2.states_ind_final!!!
    assert st2.states_ind == [
        {"NB.c": 0, "NA.a": 0, "NB.b": 0},
        {"NB.c": 0, "NA.a": 0, "NB.b": 1},
        {"NB.c": 0, "NA.a": 0, "NB.b": 2},
        {"NB.c": 0, "NA.a": 1, "NB.b": 3},
        {"NB.c": 0, "NA.a": 1, "NB.b": 4},
        {"NB.c": 0, "NA.a": 1, "NB.b": 5},
        {"NB.c": 1, "NA.a": 0, "NB.b": 0},
        {"NB.c": 1, "NA.a": 0, "NB.b": 1},
        {"NB.c": 1, "NA.a": 0, "NB.b": 2},
        {"NB.c": 1, "NA.a": 1, "NB.b": 3},
        {"NB.c": 1, "NA.a": 1, "NB.b": 4},
        {"NB.c": 1, "NA.a": 1, "NB.b": 5},
    ]
    assert st2.states_val == [
        {"NB.c": 13, "NA.a": 3, "NB.b": 1},
        {"NB.c": 13, "NA.a": 3, "NB.b": 10},
        {"NB.c": 13, "NA.a": 3, "NB.b": 100},
        {"NB.c": 13, "NA.a": 5, "NB.b": 2},
        {"NB.c": 13, "NA.a": 5, "NB.b": 20},
        {"NB.c": 13, "NA.a": 5, "NB.b": 200},
        {"NB.c": 17, "NA.a": 3, "NB.b": 1},
        {"NB.c": 17, "NA.a": 3, "NB.b": 10},
        {"NB.c": 17, "NA.a": 3, "NB.b": 100},
        {"NB.c": 17, "NA.a": 5, "NB.b": 2},
        {"NB.c": 17, "NA.a": 5, "NB.b": 20},
        {"NB.c": 17, "NA.a": 5, "NB.b": 200},
    ]
    assert st2.states_ind_final == [
        {"NB.c": 0, "NA.a": 0},
        {"NB.c": 1, "NA.a": 0},
        {"NB.c": 0, "NA.a": 1},
        {"NB.c": 1, "NA.a": 1},
    ]

    st2.prepare_inputs()
    assert st2.inputs_ind == [
        {"NB.c": 0, "NB.b": 0},
        {"NB.c": 0, "NB.b": 1},
        {"NB.c": 0, "NB.b": 2},
        {"NB.c": 0, "NB.b": 3},
        {"NB.c": 0, "NB.b": 4},
        {"NB.c": 0, "NB.b": 5},
        {"NB.c": 1, "NB.b": 0},
        {"NB.c": 1, "NB.b": 1},
        {"NB.c": 1, "NB.b": 2},
        {"NB.c": 1, "NB.b": 3},
        {"NB.c": 1, "NB.b": 4},
        {"NB.c": 1, "NB.b": 5},
    ]


def test_state_connect_innerspl_combine_2():
    """two 'connected' state, the second has inner and normal splitter,
    and 'normal' combiner
    only the current part of the splitter provided,
    the prev-state part has to be added
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(
        name="NB",
        splitter=["c", "b"],
        combiner=["c"],
        other_states={"NA": (st1, "b")},
    )

    assert st2.splitter == ["_NA", ["NB.c", "NB.b"]]
    assert st2.splitter_rpn == ["NA.a", "NB.c", "NB.b", "*", "*"]
    assert st2.splitter_final == ["NA.a", "NB.b"]
    assert st2.splitter_rpn_final == ["NA.a", "NB.b", "*"]

    st2.prepare_states(
        inputs={"NA.a": [3, 5], "NB.b": [[1, 10, 100], [2, 20, 200]], "NB.c": [13, 17]},
        container_ndim={"NB.b": 2},  # will be treated as 2d container
    )
    assert st2.group_for_inputs_final == {"NA.a": 0, "NB.b": 1}
    assert st2.groups_stack_final == [[0], [1]]
    assert st2.states_ind == [
        {"NB.c": 0, "NA.a": 0, "NB.b": 0},
        {"NB.c": 0, "NA.a": 0, "NB.b": 1},
        {"NB.c": 0, "NA.a": 0, "NB.b": 2},
        {"NB.c": 0, "NA.a": 1, "NB.b": 3},
        {"NB.c": 0, "NA.a": 1, "NB.b": 4},
        {"NB.c": 0, "NA.a": 1, "NB.b": 5},
        {"NB.c": 1, "NA.a": 0, "NB.b": 0},
        {"NB.c": 1, "NA.a": 0, "NB.b": 1},
        {"NB.c": 1, "NA.a": 0, "NB.b": 2},
        {"NB.c": 1, "NA.a": 1, "NB.b": 3},
        {"NB.c": 1, "NA.a": 1, "NB.b": 4},
        {"NB.c": 1, "NA.a": 1, "NB.b": 5},
    ]
    assert st2.states_val == [
        {"NB.c": 13, "NA.a": 3, "NB.b": 1},
        {"NB.c": 13, "NA.a": 3, "NB.b": 10},
        {"NB.c": 13, "NA.a": 3, "NB.b": 100},
        {"NB.c": 13, "NA.a": 5, "NB.b": 2},
        {"NB.c": 13, "NA.a": 5, "NB.b": 20},
        {"NB.c": 13, "NA.a": 5, "NB.b": 200},
        {"NB.c": 17, "NA.a": 3, "NB.b": 1},
        {"NB.c": 17, "NA.a": 3, "NB.b": 10},
        {"NB.c": 17, "NA.a": 3, "NB.b": 100},
        {"NB.c": 17, "NA.a": 5, "NB.b": 2},
        {"NB.c": 17, "NA.a": 5, "NB.b": 20},
        {"NB.c": 17, "NA.a": 5, "NB.b": 200},
    ]
    assert st2.states_ind_final == [
        {"NA.a": 0, "NB.b": 0},
        {"NA.a": 0, "NB.b": 1},
        {"NA.a": 0, "NB.b": 2},
        {"NA.a": 1, "NB.b": 3},
        {"NA.a": 1, "NB.b": 4},
        {"NA.a": 1, "NB.b": 5},
    ]

    st2.prepare_inputs()
    assert st2.inputs_ind == [
        {"NB.c": 0, "NB.b": 0},
        {"NB.c": 0, "NB.b": 1},
        {"NB.c": 0, "NB.b": 2},
        {"NB.c": 0, "NB.b": 3},
        {"NB.c": 0, "NB.b": 4},
        {"NB.c": 0, "NB.b": 5},
        {"NB.c": 1, "NB.b": 0},
        {"NB.c": 1, "NB.b": 1},
        {"NB.c": 1, "NB.b": 2},
        {"NB.c": 1, "NB.b": 3},
        {"NB.c": 1, "NB.b": 4},
        {"NB.c": 1, "NB.b": 5},
    ]


def test_state_connect_combine_prevst_1():
    """two 'connected' states,
    the first one has the simplest splitter,
    the second has combiner from the first state
    (i.e. from the prev-state part of the splitter),
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(
        name="NB",
        other_states={"NA": (st1, "b")},
        combiner="NA.a",
    )
    assert st2.splitter == "_NA"
    assert st2.splitter_rpn == ["NA.a"]
    assert (
        st2.combiner
        == st2.prev_state_combiner
        == st2.prev_state_combiner_all
        == ["NA.a"]
    )
    assert st2.current_combiner == st2.current_combiner_all == []
    assert st2.splitter_rpn_final == []

    st2.prepare_states(inputs={"NA.a": [3, 5]})
    assert st2.group_for_inputs_final == {}
    assert st2.groups_stack_final == []
    assert st2.states_ind == [{"NA.a": 0}, {"NA.a": 1}]
    assert st2.states_val == [{"NA.a": 3}, {"NA.a": 5}]
    assert st2.states_ind_final == []

    st2.prepare_inputs()
    assert st2.inputs_ind == [{"NB.b": 0}, {"NB.b": 1}]


def test_state_connect_combine_prevst_2():
    """two 'connected' states,
    the first one has outer splitter,
    the second has combiner from the first state
    (i.e. from the prev-state part of the splitter),
    """
    st1 = State(name="NA", splitter=["a", "b"])
    st1.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20]})
    st2 = State(
        name="NB",
        other_states={"NA": (st1, "b")},
        combiner="NA.a",
    )
    assert st2.splitter == "_NA"
    assert st2.splitter_rpn == ["NA.a", "NA.b", "*"]
    assert st2.combiner == ["NA.a"]
    assert st2.prev_state_combiner_all == st2.prev_state_combiner == ["NA.a"]
    assert st2.current_combiner_all == st2.current_combiner == []
    assert st2.splitter_rpn_final == ["NA.b"]

    st2.prepare_states(inputs={})
    assert st2.group_for_inputs_final == {"NA.b": 0}
    assert st2.groups_stack_final == [[0]]
    assert st2.states_ind == [
        {"NA.a": 0, "NA.b": 0},
        {"NA.a": 0, "NA.b": 1},
        {"NA.a": 1, "NA.b": 0},
        {"NA.a": 1, "NA.b": 1},
    ]
    assert st2.states_val == [
        {"NA.a": 3, "NA.b": 10},
        {"NA.a": 3, "NA.b": 20},
        {"NA.a": 5, "NA.b": 10},
        {"NA.a": 5, "NA.b": 20},
    ]
    assert st2.states_ind_final == [{"NA.b": 0}, {"NA.b": 1}]

    st2.prepare_inputs()
    assert st2.inputs_ind == [{"NB.b": 0}, {"NB.b": 1}, {"NB.b": 2}, {"NB.b": 3}]


def test_state_connect_combine_prevst_3():
    """three serially 'connected' states,
    the first one has outer splitter,
    the third one has combiner from the first state
    (i.e. from the prev-state part of the splitter),
    """
    st1 = State(name="NA", splitter=["a", "b"])
    st1.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20]})
    st2 = State(name="NB", other_states={"NA": (st1, "b")})
    st2.prepare_states(inputs={})
    st3 = State(
        name="NC",
        other_states={"NB": (st2, "c")},
        combiner="NA.a",
    )
    assert st3.splitter == "_NB"
    assert st3.splitter_rpn == ["NA.a", "NA.b", "*"]
    assert st3.combiner == ["NA.a"]
    assert st3.splitter_rpn_final == ["NA.b"]

    st3.prepare_states(inputs={})
    assert st3.group_for_inputs_final == {"NA.b": 0}
    assert st3.groups_stack_final == [[0]]

    assert st3.states_ind == [
        {"NA.a": 0, "NA.b": 0},
        {"NA.a": 0, "NA.b": 1},
        {"NA.a": 1, "NA.b": 0},
        {"NA.a": 1, "NA.b": 1},
    ]
    assert st3.states_val == [
        {"NA.a": 3, "NA.b": 10},
        {"NA.a": 3, "NA.b": 20},
        {"NA.a": 5, "NA.b": 10},
        {"NA.a": 5, "NA.b": 20},
    ]
    assert st3.states_ind_final == [{"NA.b": 0}, {"NA.b": 1}]

    st3.prepare_inputs()
    assert st3.inputs_ind == [{"NC.c": 0}, {"NC.c": 1}, {"NC.c": 2}, {"NC.c": 3}]


def test_state_connect_combine_prevst_4():
    """three 'connected' states: testing groups, prepare_states and prepare_inputs,
    the first two states have the simplest splitters,
    the third state has only the prev-state part of splitter,
    the third state has also combiner from the prev-state part
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(name="NB", splitter="a")
    st2.prepare_states(inputs={"NB.a": [600, 700]})
    st3 = State(
        name="NC",
        splitter=["_NA", "_NB"],
        combiner=["NA.a"],
        other_states={"NA": (st1, "a"), "NB": (st2, "b")},
    )
    assert st3.splitter == ["_NA", "_NB"]
    assert st3.splitter_rpn == ["NA.a", "NB.a", "*"]
    assert st3.splitter_rpn_final == ["NB.a"]
    assert (
        st3.prev_state_combiner_all
        == st3.prev_state_combiner
        == st3.combiner
        == ["NA.a"]
    )
    assert st3.current_combiner_all == st3.current_combiner == []

    st3.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [600, 700]})
    assert st3.group_for_inputs_final == {"NB.a": 0}
    assert st3.groups_stack_final == [[0]]

    assert st3.states_ind == [
        {"NA.a": 0, "NB.a": 0},
        {"NA.a": 0, "NB.a": 1},
        {"NA.a": 1, "NB.a": 0},
        {"NA.a": 1, "NB.a": 1},
    ]
    assert st3.states_val == [
        {"NA.a": 3, "NB.a": 600},
        {"NA.a": 3, "NB.a": 700},
        {"NA.a": 5, "NB.a": 600},
        {"NA.a": 5, "NB.a": 700},
    ]
    assert st3.states_ind_final == [{"NB.a": 0}, {"NB.a": 1}]

    st3.prepare_inputs()
    assert st3.inputs_ind == [
        {"NC.a": 0, "NC.b": 0},
        {"NC.a": 0, "NC.b": 1},
        {"NC.a": 1, "NC.b": 0},
        {"NC.a": 1, "NC.b": 1},
    ]


def test_state_connect_combine_prevst_5():
    """three 'connected' states: testing groups, prepare_states and prepare_inputs,
    the first two states have the simplest splitters,
    the third state has scalar splitter in the prev-state part,
    the third state has also combiner from the prev-state part
    """
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(name="NB", splitter="a")
    st2.prepare_states(inputs={"NB.a": [600, 700]})
    st3 = State(
        name="NC",
        splitter=("_NA", "_NB"),
        combiner=["NA.a"],
        other_states={"NA": (st1, "a"), "NB": (st2, "b")},
    )
    assert st3.splitter == ("_NA", "_NB")
    assert st3.splitter_rpn == ["NA.a", "NB.a", "."]
    st3.set_input_groups()
    assert st3.splitter_rpn_final == []
    assert set(st3.prev_state_combiner_all) == {"NA.a", "NB.a"}
    assert st3.prev_state_combiner == st3.combiner == ["NA.a"]
    assert st3.current_combiner_all == st3.current_combiner == []

    st3.prepare_states(inputs={"NA.a": [3, 5], "NB.a": [600, 700]})
    assert st3.group_for_inputs_final == {}
    assert st3.groups_stack_final == []

    assert st3.states_ind == [{"NA.a": 0, "NB.a": 0}, {"NA.a": 1, "NB.a": 1}]
    assert st3.states_val == [{"NA.a": 3, "NB.a": 600}, {"NA.a": 5, "NB.a": 700}]
    assert st3.states_ind_final == []

    st3.prepare_inputs()
    assert st3.inputs_ind == [{"NC.a": 0, "NC.b": 0}, {"NC.a": 1, "NC.b": 1}]


def test_state_connect_combine_prevst_6():
    """two 'connected' states,
    the first one has outer splitter, the second has an additional current splitter,
    the second also has combiner from the first state
    (i.e. from the prev-state part of the splitter),
    """
    st1 = State(name="NA", splitter=["a", "b"])
    st1.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20]})
    st2 = State(
        name="NB",
        splitter="c",
        other_states={"NA": (st1, "b")},
        combiner="NA.a",
    )
    assert st2.splitter == ["_NA", "NB.c"]
    assert st2.splitter_rpn == ["NA.a", "NA.b", "*", "NB.c", "*"]
    assert st2.combiner == ["NA.a"]
    assert st2.prev_state_combiner_all == st2.prev_state_combiner == ["NA.a"]
    assert st2.current_combiner_all == st2.current_combiner == []
    assert st2.splitter_rpn_final == ["NA.b", "NB.c", "*"]

    st2.prepare_states(inputs={"NA.a": [3, 5], "NA.b": [10, 20], "NB.c": [0, 1]})
    assert st2.group_for_inputs_final == {"NA.b": 0, "NB.c": 1}
    assert st2.groups_stack_final == [[0, 1]]

    assert st2.states_ind == [
        {"NA.a": 0, "NA.b": 0, "NB.c": 0},
        {"NA.a": 0, "NA.b": 0, "NB.c": 1},
        {"NA.a": 0, "NA.b": 1, "NB.c": 0},
        {"NA.a": 0, "NA.b": 1, "NB.c": 1},
        {"NA.a": 1, "NA.b": 0, "NB.c": 0},
        {"NA.a": 1, "NA.b": 0, "NB.c": 1},
        {"NA.a": 1, "NA.b": 1, "NB.c": 0},
        {"NA.a": 1, "NA.b": 1, "NB.c": 1},
    ]
    assert st2.states_val == [
        {"NA.a": 3, "NA.b": 10, "NB.c": 0},
        {"NA.a": 3, "NA.b": 10, "NB.c": 1},
        {"NA.a": 3, "NA.b": 20, "NB.c": 0},
        {"NA.a": 3, "NA.b": 20, "NB.c": 1},
        {"NA.a": 5, "NA.b": 10, "NB.c": 0},
        {"NA.a": 5, "NA.b": 10, "NB.c": 1},
        {"NA.a": 5, "NA.b": 20, "NB.c": 0},
        {"NA.a": 5, "NA.b": 20, "NB.c": 1},
    ]
    assert st2.states_ind_final == [
        {"NA.b": 0, "NB.c": 0},
        {"NA.b": 0, "NB.c": 1},
        {"NA.b": 1, "NB.c": 0},
        {"NA.b": 1, "NB.c": 1},
    ]

    st2.prepare_inputs()
    assert st2.inputs_ind == [
        {"NB.b": 0, "NB.c": 0},
        {"NB.b": 0, "NB.c": 1},
        {"NB.b": 1, "NB.c": 0},
        {"NB.b": 1, "NB.c": 1},
        {"NB.b": 2, "NB.c": 0},
        {"NB.b": 2, "NB.c": 1},
        {"NB.b": 3, "NB.c": 0},
        {"NB.b": 3, "NB.c": 1},
    ]


@python.define
class ExampleDef(python.Task["ExampleDef.Outputs"]):

    a: int
    b: int

    class Outputs(python.Outputs):
        c: int

    def function(self):
        return self.Outputs(c=self.inputs.a + self.inputs.b)


example_def = ExampleDef(a=1, b=2)


@pytest.mark.parametrize(
    "splitter, other_states, expected_splitter, expected_prevst, expected_current",
    [
        (
            None,
            {"NA": (State(name="NA", splitter="a"), "b")},
            "_NA",
            "_NA",
            None,
        ),
        (
            "b",
            {"NA": (State(name="NA", splitter="a"), "b")},
            ["_NA", "CN.b"],
            "_NA",
            "CN.b",
        ),
        (
            ("b", "c"),
            {"NA": (State(name="NA", splitter="a"), "b")},
            ["_NA", ("CN.b", "CN.c")],
            "_NA",
            ("CN.b", "CN.c"),
        ),
        (
            None,
            {
                "NA": (State(name="NA", splitter="a"), "a"),
                "NB": (State(name="NB", splitter="a"), "b"),
            },
            ["_NA", "_NB"],
            ["_NA", "_NB"],
            None,
        ),
        (
            "b",
            {
                "NA": (State(name="NA", splitter="a"), "a"),
                "NB": (State(name="NB", splitter="a"), "b"),
            },
            [["_NA", "_NB"], "CN.b"],
            ["_NA", "_NB"],
            "CN.b",
        ),
        (
            ["_NA", "b"],
            {
                "NA": (State(name="NA", splitter="a"), "a"),
                "NB": (State(name="NB", splitter="a"), "b"),
            },
            [["_NB", "_NA"], "CN.b"],
            ["_NB", "_NA"],
            "CN.b",
        ),
    ],
)
def test_connect_splitters(
    splitter, other_states, expected_splitter, expected_prevst, expected_current
):
    st = State(name="CN", splitter=splitter, other_states=other_states)
    st.set_input_groups()
    assert st.splitter == expected_splitter
    assert st.prev_state_splitter == expected_prevst
    assert st.current_splitter == expected_current


@pytest.mark.parametrize(
    "splitter, other_states",
    [
        (
            ["b", "_NA"],
            {"NA": (State(name="NA", splitter="a"), "b")},
        ),
        (
            ["_NB", ["_NA", "b"]],
            {
                "NA": (State(name="NA", splitter="a"), "a"),
                "NB": (State(name="NB", splitter="a"), "b"),
            },
        ),
    ],
)
def test_connect_splitters_exception_1(splitter, other_states):
    with pytest.raises(PydraStateError) as excinfo:
        State(
            name="CN",
            splitter=splitter,
            other_states=other_states,
        )
    assert "prev-state and current splitters are mixed" in str(excinfo.value)


def test_connect_splitters_exception_2():
    with pytest.raises(PydraStateError) as excinfo:
        st = State(
            name="CN",
            splitter="_NB",
            other_states={"NA": (State(name="NA", splitter="a"), "b")},
        )
        st.set_input_groups()
    assert "can't ask for splitter from NB" in str(excinfo.value)


def test_connect_splitters_exception_3():
    with pytest.raises(PydraStateError) as excinfo:
        State(
            name="CN",
            splitter="_NB",
            other_states=[
                "NA",
                (State(name="NA", splitter="a"), "b"),
            ],
        )
    assert "other states has to be a dictionary" == str(excinfo.value)


@pytest.mark.parametrize("splitter", ["b", ["_NA", "b"]])
def test_state_connect_innerspl_ragged(splitter):
    """an inner input whose upstream elements have different lengths: every item of
    every element is a state, none is dropped"""
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(name="NB", splitter=splitter, other_states={"NA": (st1, "b")})
    st2.prepare_states(
        inputs={"NA.a": [3, 5], "NB.b": [[1, 10], [2, 20, 200]]},
        container_ndim={"NB.b": 2},
    )
    assert st2.states_ind == [
        {"NA.a": 0, "NB.b": 0},
        {"NA.a": 0, "NB.b": 1},
        {"NA.a": 1, "NB.b": 2},
        {"NA.a": 1, "NB.b": 3},
        {"NA.a": 1, "NB.b": 4},
    ]
    assert st2.states_val == [
        {"NA.a": 3, "NB.b": 1},
        {"NA.a": 3, "NB.b": 10},
        {"NA.a": 5, "NB.b": 2},
        {"NA.a": 5, "NB.b": 20},
        {"NA.a": 5, "NB.b": 200},
    ]


def test_state_connect_innerspl_ragged_nested():
    """a ragged inner input of container dimension 2 per upstream element"""
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(name="NB", splitter="b", other_states={"NA": (st1, "b")})
    st2.prepare_states(
        inputs={"NA.a": [3, 5], "NB.b": [[[1], [2, 3]], [[4, 5], [6, 7]]]},
        container_ndim={"NB.b": 3},
    )
    assert [s["NA.a"] for s in st2.states_val] == [3, 3, 3, 5, 5, 5, 5]
    assert [s["NB.b"] for s in st2.states_val] == [1, 2, 3, 4, 5, 6, 7]


def test_state_connect_innerspl_ragged_zip_unequal_raises():
    """two inner inputs zipped whose items differ in number per upstream element"""
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(name="NB", splitter=("b", "c"), other_states={"NA": (st1, ["b", "c"])})
    with pytest.raises(ValueError, match="do not have same shape"):
        st2.prepare_states(
            inputs={
                "NA.a": [3, 5],
                "NB.b": [[1, 10], [2, 20, 200]],
                "NB.c": [[1, 10, 100], [2, 20]],
            },
            container_ndim={"NB.b": 2, "NB.c": 2},
        )


def _inner_and_own(b, d):
    st1 = State(name="NA", splitter="a")
    st1.prepare_states(inputs={"NA.a": [3, 5]})
    st2 = State(name="NB", splitter=("b", "d"), other_states={"NA": (st1, "b")})
    st2.prepare_states(
        inputs={"NA.a": [3, 5], "NB.b": b, "NB.d": d},
        container_ndim={"NB.b": 2, "NB.d": 2},
    )
    return [(s["NA.a"], s["NB.b"], s["NB.d"]) for s in st2.states_val]


def test_state_connect_innerspl_zip_own_rectangular():
    """an inner input zipped with an own field of the same nested shape"""
    assert _inner_and_own([[1, 10], [2, 20]], [[100, 200], [300, 400]]) == [
        (3, 1, 100),
        (3, 10, 200),
        (5, 2, 300),
        (5, 20, 400),
    ]


def test_state_connect_innerspl_ragged_zip_own():
    """a ragged inner input zipped with an own field of the same item counts"""
    assert _inner_and_own([[1, 10], [2, 20, 200]], [[100, 200], [3, 4, 5]]) == [
        (3, 1, 100),
        (3, 10, 200),
        (5, 2, 3),
        (5, 20, 4),
        (5, 200, 5),
    ]


@pytest.mark.parametrize(
    "b, d",
    [
        ([[1, 10], [2, 20, 200]], [[100, 200, 300], [4, 5]]),
        ([[1, 10], [2, 20, 200]], [[100, 200], [4, 5]]),
        ([[1, 10], [2, 20]], [[100, 200], [3, 4, 5]]),
    ],
)
def test_state_connect_innerspl_zip_own_unequal_raises(b, d):
    """an inner input zipped with an own field whose item counts differ"""
    with pytest.raises(ValueError, match="do not have same shape"):
        _inner_and_own(b, d)


def test_state_own_ragged_split():
    """an own field whose elements have different lengths: every item is a state"""
    st = State(name="NB", splitter="d")
    st.prepare_states(inputs={"NB.d": [[1, 2], [3, 4, 5]]}, container_ndim={"NB.d": 2})
    assert [s["NB.d"] for s in st.states_val] == [1, 2, 3, 4, 5]


def test_state_zip_ragged_equal_total_raises():
    """two ragged fields with the same total but different counts per element"""
    st = State(name="NB", splitter=("x", "y"))
    with pytest.raises(ValueError, match="do not have same shape"):
        st.prepare_states(
            inputs={"NB.x": [[1, 2], []], "NB.y": [[], [7, 8]]},
            container_ndim={"NB.x": 2, "NB.y": 2},
        )


# ----------------------------------------------------------------------------------
# A combiner that groups a split field (``combine(..., by=)``)

BY = [1, 0, 1, 0]


def _grouped(splitter, combiner, group_by, inputs):
    st = State(name="NA", splitter=splitter, combiner=combiner, group_by=group_by)
    st.prepare_states(inputs=inputs)
    return st


def test_group_by_replaces_the_axis():
    st = _grouped("x", "x", {"x": BY}, {"NA.x": list("abcd")})
    axis = group_axis("NA.x", BY)
    assert st.keys_final == [axis]
    assert st.states_ind_final == [{axis: 0}, {axis: 1}]
    assert st.final_combined_ind_mapping == {0: [1, 3], 1: [0, 2]}
    assert st.splitter_rpn_final == [axis]
    assert st.depth() == 1
    assert st.nest_output_type(str) == StateArray[list[str]]
    # the node's own elements are untouched
    assert [s["NA.x"] for s in st.states_val] == list("abcd")


def test_group_by_keeps_other_axes():
    st = _grouped(
        ["a", "row"], "row", {"row": [1, 0, 1]}, {"NA.a": [7, 8], "NA.row": [0, 1, 2]}
    )
    axis = group_axis("NA.row", [1, 0, 1])
    assert st.keys_final == ["NA.a", axis]
    assert st.final_combined_ind_mapping == {0: [1], 1: [0, 2], 2: [4], 3: [3, 5]}
    assert st.depth() == 2


def test_group_by_with_a_field_combined_whole():
    st = _grouped(
        ["a", "row"],
        ["a", "row"],
        {"row": [1, 0, 1]},
        {"NA.a": [7, 8], "NA.row": [0, 1, 2]},
    )
    assert st.keys_final == [group_axis("NA.row", [1, 0, 1])]
    assert st.final_combined_ind_mapping == {0: [1, 4], 1: [0, 2, 3, 5]}


def test_group_by_replaces_a_tied_pair():
    st = _grouped(
        ("a", "row"),
        "row",
        {"row": [1, 0, 1]},
        {"NA.a": [7, 8, 9], "NA.row": [0, 1, 2]},
    )
    axis = group_axis("NA.row", [1, 0, 1])
    assert st.keys_final == [axis]
    assert st.splitter_rpn_final == [axis]
    assert st.final_combined_ind_mapping == {0: [1], 1: [0, 2]}
    assert st.depth() == 1


def test_group_by_a_prev_state_field():
    """the copy's spelling: a node reading a per-record upstream groups its field"""
    rec = State(name="rec", splitter="row")
    rec.prepare_states(inputs={"rec.row": list("abcd")})
    g = State(
        name="g",
        other_states={"rec": (rec, "x")},
        combiner="rec.row",
        group_by={"rec.row": BY},
    )
    g.prepare_states(inputs={})
    axis = group_axis("rec.row", BY)
    assert g.keys_final == [axis]
    assert g.final_combined_ind_mapping == {0: [1, 3], 1: [0, 2]}
    assert g.groupings[axis].members(0) == [1, 3]
    # a reader of the copy holds the group axis as a split field
    j = State(name="j", other_states={"g": (g, "values")})
    j.prepare_states(inputs={})
    assert j.keys_final == [axis]
    assert j.states_ind == [{axis: 0}, {axis: 1}]
    assert axis in j.groupings


def _zip_group_with_source(n_records, by):
    rec = State(name="rec", splitter="row")
    rec.prepare_states(inputs={"rec.row": list(range(n_records))})
    g = State(
        name="g",
        other_states={"rec": (rec, "x")},
        combiner="rec.row",
        group_by={"rec.row": by},
    )
    g.prepare_states(inputs={})
    t = State(name="t", other_states={"rec": (rec, "x")})
    t.prepare_states(inputs={})
    z = State(
        name="z", splitter=("_g", "_t"), other_states={"g": (g, "a"), "t": (t, "b")}
    )
    z.prepare_states(inputs={})


def _two_groupings_of_one_field():
    rec = State(name="rec", splitter="row")
    rec.prepare_states(inputs={"rec.row": [0, 1, 2, 3]})
    g1 = State(
        name="g1",
        other_states={"rec": (rec, "x")},
        combiner="rec.row",
        group_by={"rec.row": [0, 1, 0, 1]},
    )
    g1.prepare_states(inputs={})
    g2 = State(
        name="g2",
        other_states={"rec": (rec, "x")},
        combiner="rec.row",
        group_by={"rec.row": [1, 0, 0, 1]},
    )
    g2.prepare_states(inputs={})
    z = State(
        name="z",
        splitter=("_g1", "_g2"),
        other_states={"g1": (g1, "a"), "g2": (g2, "b")},
    )
    z.prepare_states(inputs={})


def _inner_grouped():
    a = State(name="A", splitter="x")
    a.prepare_states(inputs={"A.x": [1, 2]})
    b = State(
        name="B",
        splitter="y",
        other_states={"A": (a, "y")},
        combiner="y",
        group_by={"y": [0, 1, 0, 1]},
    )
    b.prepare_states(inputs={"B.y": [[1, 2], [3, 4]]})


def _two_tied_grouped():
    _grouped(
        ("a", "row"),
        ["a", "row"],
        {"a": [0, 1], "row": [1, 0]},
        {"NA.a": [7, 8], "NA.row": [0, 1]},
    )


def _tied_partner_combined():
    _grouped(
        ("a", "row"), ["a", "row"], {"row": [1, 0]}, {"NA.a": [7, 8], "NA.row": [0, 1]}
    )


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(
            lambda: _grouped("x", "x", {"x": [0, 1]}, {"NA.x": [1, 2, 3]}), id="length"
        ),
        pytest.param(_two_tied_grouped, id="two-tied"),
        pytest.param(_tied_partner_combined, id="tied-partner-combined"),
        pytest.param(lambda: _zip_group_with_source(4, BY), id="lineage"),
        pytest.param(
            lambda: _zip_group_with_source(2, [1, 0]), id="lineage-one-per-group"
        ),
        pytest.param(_two_groupings_of_one_field, id="lineage-two-groupings"),
        pytest.param(_inner_grouped, id="inner"),
    ],
)
def test_group_by_refusals(make):
    with pytest.raises(PydraStateError):
        make()


@pytest.mark.parametrize(
    "positions",
    [[0, 2], [1, 2], [0, "a"], [0.0, 1.0], [True, False], [-1, 0]],
    ids=["sparse", "no-zero", "str", "float", "bool", "negative"],
)
def test_group_by_positions_refused_at_combine(positions):
    with pytest.raises(PydraStateError, match="positions"):
        Pos().split(x=[1, 2]).combine("x", by={"x": positions})


def test_group_by_names_a_combined_field():
    with pytest.raises(ValueError, match="not combined"):
        Pos().split(x=[1, 2]).combine("x", by={"y": [0, 0]})


@python.define
def Pos(x: int) -> int:
    return x


@pytest.mark.parametrize("seed", range(40))
def test_group_by_partitions_the_elements(seed):
    """the groups partition the elements, and group g holds the elements whose position
    is g, in element order, with or without a second outer axis"""
    import random

    rnd = random.Random(seed)
    n = rnd.randint(1, 9)
    count = rnd.randint(1, n)
    positions = list(range(count)) + [rnd.randrange(count) for _ in range(n - count)]
    rnd.shuffle(positions)
    outer = rnd.choice([0, 1, 3])
    if outer:
        st = _grouped(
            ["a", "row"],
            "row",
            {"row": positions},
            {"NA.a": list(range(outer)), "NA.row": list(range(n))},
        )
    else:
        st = _grouped("row", "row", {"row": positions}, {"NA.row": list(range(n))})
    members = [[i for i, p in enumerate(positions) if p == g] for g in range(count)]
    expected = [[a * n + i for i in m] for a in range(max(outer, 1)) for m in members]
    assert list(st.final_combined_ind_mapping.values()) == expected


def test_state_diamond_over_one_split_reconnects():
    """A node reading a split node and two of its readers keeps the one split when its
    connections are updated again, as the execution graph does (G-31)"""
    sg = State(name="G", splitter="x")
    sg.prepare_states(inputs={"G.x": [1, 2, 3]})
    sc0 = State(name="C0", other_states={"G": (sg, "a")})
    sc1 = State(name="C1", other_states={"G": (sg, "a")})
    other = {"G": (sg, "a"), "C0": (sc0, "b"), "C1": (sc1, "c")}
    sm = State(name="M", other_states=dict(other))
    assert sm.splitter == "_G"
    sm.update_connections(new_other_states=dict(other))
    assert sm.splitter == "_G"
    for st in (sc0, sc1, sm):
        st.prepare_states(inputs={"G.x": [1, 2, 3]})
    assert sm.states_val == [{"G.x": 1}, {"G.x": 2}, {"G.x": 3}]
