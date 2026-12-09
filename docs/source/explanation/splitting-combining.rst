Splitting and combining
=======================

One of the main goals of creating Pydra was to support flexible evaluation of a Task or a Workflow
over combinations of input parameters.
This is the key feature that distinguishes it from most other dataflow engines.
This is similar to the concept of the Map-Reduce_, but extends it to work over arbitrary nested graphs.
In complex dataflows, this would typically involve significant overhead for data management
and use of multiple nested loops.
In Pydra, this is controlled by setting specific State related attributes through Task methods.
In order to set input splitting (or mapping), Pydra requires setting up a splitter.
This is done using Task's split method.
The simplest example would be a Task that has one field x in the input, and therefore there
is only one way of splitting its input.
Assuming that the user provides a list as a value of x, Pydra splits the list, so each copy
of the Task will get one element of the list.
This can be represented as follow:

.. math::

   S = x: x=[x_1, x_2, ..., x_n] \longmapsto x=x_1, x=x_2, ..., x=x_n~,

where S represents the splitter, and x is the input field.
This is also represented in the diagram, where :math:`x=[1, 2, 3]` as an example, and the coloured
nodes represent stateless copies of the original Task after splitting the input,
(these are the runnables that are executed).

.. figure:: ../_static/images/nd_spl_1.png
   :figclass: h!
   :scale: 50 %

Types of Splitter
-----------------
Whenever a *Task* has more complicated inputs, for example, multiple fields,
there are two ways of creating the mapping, each one is used for different application.
These *splitters* are called *inner splitter* and *outer splitter*.
They use a special, but Python-based syntax as described next.

Inner Splitter
---------------
A *inner splitter* performs element-wise mapping and requires that the lists of
values for two or more fields to have the same length. The *inner splitter* uses
Python tuples and its operation is therefore represented by a parenthesis, ``()``:

.. math::

  S = (x, y) : x=[x_1, x_2, .., x_n],~y=[y_1, y_2, .., y_n] \mapsto (x, y)=(x_1, y_1),..., (x, y)=(x_n, y_n),

where `S` represents the *splitter*, `x` and `y` are the input fields.
This is also represented as a diagram:

.. figure:: ../_static/images/nd_spl_4.png
   :figclass: h!
   :scale: 80%

Inner splitters can be analogized to the Python builtin function :func:`zip`.


Outer Splitter
--------------

The second option of mapping the input, when there are multiple fields, is
provided by the *outer splitter*. The *outer splitter* creates all combination
of the input values and does not require the lists to have the same lengths.
The *outer splitter* uses Python's list syntax and is represented by square
brackets, ``[]``:

.. math::

   S = [x, y] &:& x=[x_1, x_2, ..., x_n],~~ y=[y_1, y_2, ..., y_m], \\
   &\mapsto& (x, y)=(x_1, y_1), (x, y)=(x_1, y_2)..., (x, y)=(x_n, y_m).


The *outer splitter* for a node with two input fields is schematically represented in the diagram:

.. figure:: ../_static/images/nd_spl_3.png
   :figclass: h!
   :scale: 80%


Different types of splitters can be combined over inputs such as
`[inp1, (inp2, inp3)]`. In this example an *outer splitter* provides all
combinations of values of `inp1` with pairwise combinations of values of `inp2`
and `inp3`. This can be extended to arbitrary complexity.
In additional, the output can be merge at the end if needed.
This will be explained in the next section.

Outer splitters can be analogized to the Python function :func:`itertools.product`.


Grouping combiner
-----------------

A combiner removes the axis of a split field, so that its elements are gathered into
one list. With ``by`` it replaces the axis by a coarser one whose elements are groups:
``positions[i]`` is the group of element ``i``, and every group ``0..n-1`` must occur.

.. code-block:: python

   rows = ["a", "b", "c", "d"]
   task = Title().split(x=rows).combine("x", by={"x": [1, 0, 1, 0]})
   # out == [["t:b", "t:d"], ["t:a", "t:c"]]

Each group lists its members in element order. Downstream, the groups are elements of
an ordinary split field named ``pydra.engine.state.group_axis(field, positions)``, so a
reader of a grouped node runs once per group, as soon as that group's members have
finished. Two nodes grouping one field by equal positions hold the same axis and pair by
key in a scalar splitter; a scalar splitter over a group axis and the field it groups is
refused, as their elements do not correspond.

.. _Map-Reduce: https://en.wikipedia.org/wiki/MapReduce
