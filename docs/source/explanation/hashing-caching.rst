Caches and hashes
=================

In Pydra, each task is run within its own working directory. If a task completes
successfully, their outputs are stored within this working directory. Working directories
are created within a cache directory, which is specified when the task is executed, and
named according to the hash of the task's inputs. This means that if the same task is
executed with the same inputs, the same working directory will be used, and instead of the task
being rerun, the outputs from the previous run will be reused.

In this manner, incomplete workflows can be resumed from where they left off, and completed
workflows can be rerun without having to rerun all of the tasks. This is particularly useful
when working with datasets that are to be analysed in several different ways with
common intermediate steps, or when debugging workflows that have failed part way through.

Upgrading an existing cache
---------------------------

The default store of a ``Submitter`` is now a private ``PortableStore`` under
``<user cache>/store``, in place of the ``PickleStore`` under ``<user cache>/run-cache``.

* A ``cache_root`` or ``readonly_caches`` entry that is an existing ``PickleStore`` cache
  keeps ``store="pickle"`` and raises a ``FutureWarning``. Pass ``store="pickle"`` to keep
  it, or migrate it.
* With no ``cache_root``, results in the old ``run-cache`` are not reused; a
  ``FutureWarning`` names it. Pass ``cache_root=<that path>, store="pickle"`` to use them.
* A ``cache_root`` that others can write is refused. Run ``chmod 700`` on it, or, for a
  cache shared by a group, pass ``store=PortableStore(root, trust="shared",
  work_dir=...)``.


Hash calculations
-----------------

Hashes are calculated for different types of objects in different ways. For example, the
hash of a string is simply the hash of the string itself, whereas the hash of a dictionary
is the hash of all the file names and contents within the directory. Implementations for
most common types are provided in the :mod:`pydra.utils.hash` module, but custom types
can be hashed by providing a custom ``bytes_repr`` function (see
:ref:`Registering custom bytes_repr functions`). A value with no faithful representation,
such as a ``ContextVar``, a database connection or an open file, is hashed by its type and
attribute names only, so different values can share a key; pass its path or URL instead,
or give the task ``checksum=``. A value nested more than
``REDUCE_NESTING_LIMIT`` (100) levels deep is hashed by type and attributes throughout, so
leaves that pickle reduces, such as deques and exceptions, can collide there, as they did
before reductions were hashed.

A cache dictionary, is passed each ``bytes_repr`` call that maps an objects id (i.e.
as returned by the built-in ``id()`` function) to the hash, to avoid infinite recursions
in the case of circular references.

The byte representation of each object is hashed using the BlakeB cryptographic algorithm,
and these hashes are then combined to create a hash of the entire inputs object.


Hashing the code of a task
--------------------------

The function of a Python task, and the constructor of a workflow, are hashed by a
version-neutral encoding of their syntax tree, so comments, formatting, docstrings and
signature annotations do not change the hash. Their ``code_hash`` tier sets how far the
hash follows the code they reach:

* ``"function"``: the function's own code, and the values it reads that are not
  inputs, the variables it closes over and the globals it reads, hashed by value as
  inputs are;
* ``"module"``: as ``"function"``, plus the functions and classes it reaches in its own
  module (their code, defaults and bases, and the values they read);
* ``"user"`` (the default): as ``"module"``, plus all reachable code that is not
  library code.

A function or class outside the tier is identified by its qualified name. Library code,
the standard library, packages installed in ``site-packages`` and pydra itself, is
never identified by its code. The standard library is identified by its qualified name.
A function or class of an installed distribution is identified by its qualified name
and the distribution that owns it and its identity (``lib:numpy==2.1.0:numpy.add``): the
public version of an index install (the local label such as ``+cu121`` names a build for
a platform and is recorded in the context, not keyed), ``version@commit`` of a VCS
install, ``version@hash`` of an archive. An install from a local directory, editable
(library code when named with ``-mypkg``) or not, has no version in its identity: it is
``dir:<digest of its files>``, so the same code has one key whatever git, the install
commit or the install path: every file of the packages of an editable install (data
included), and the hashed ``RECORD`` entries outside ``*.dist-info`` that stay inside a
non-editable one. The engine itself (``pydra.compose``, ``pydra.engine``,
``pydra.environments``, ``pydra.utils``, ``pydra.workers``, ``pydra.scripts``) is
referenced by qualified name with no identity, like the standard library; the context
records pydra's identity. ``pydra.tasks.*`` is keyed by the distribution that owns it. The
identity record lists the references in ``task.refs``. The owner is the distribution whose
``RECORD`` lists the module's file, else the one distribution that
``importlib.metadata.packages_distributions()`` names for its top-level package. An
extension module that no distribution owns is referenced as ``lib:?:`` and its results
are not reused by other processes; a pure-Python module that none owns is hashed as user
code, and does not make the context unknown. Only the distributions that code reaches directly are keyed, not what they
require, and the distributions that own the library types of the input values (a numpy
array, a pandas frame) are keyed too. The ``PYDRA_USER_PACKAGES`` environment variable overrides that boundary with a
comma-separated list of packages, ``mypkg`` to hash an installed package as user code
and ``-mypkg`` to treat one (for instance an editable install) as library code. **Set it
the same way on every site that should share results:** a package installed as a wheel on
a cluster is library code keyed by name and version, and the same package in an editable
checkout on a laptop is user code keyed by its source, so the two sites compute different
checksums for the same code, unless both set ``PYDRA_USER_PACKAGES=mypkg``. The ``walk``
field of the identity record carries the overrides, so a mismatch is named. Set the
tier per task with ``python.define(code_hash=...)`` or ``workflow.define(code_hash=...)``,
or for all tasks with the ``PYDRA_CODE_HASH`` environment variable.

A library function or class is identified by name only when its module holds it at that
name; one that it does not (a closure made by a library factory, a generated function)
is hashed by its definition and the values it captures, as user code is.

The boundary has three consequences to be aware of:

* pydra is library code, including ``pydra.tasks.*`` packages, so authors of such a
  package set ``PYDRA_USER_PACKAGES=pydra.tasks.<theirs>`` for its code to be hashed
  while they develop it;
* code that is not installed in ``site-packages`` (vendored on ``PYTHONPATH``, installed
  with ``pip --target``, or run from a zipapp) counts as user code, so it is walked and
  hashed, which costs time; name it with ``-pkg`` to treat it as library code;
* state owned by a library (``os.environ``, a library's module-level registries) is
  identified by its name, not its value, so changing it does not change the hash;
  pass such values as inputs.

An instance of a user class is hashed with its class's code and the class attributes the
code does not carry. An attribute assigned a literal in the class body (``count = 0``,
``config = {"rate": 16000}``) is carried by the code, so changing its value at run time
does not change the hash. An attribute computed in the class body
(``config = make_config()``) is hashed as it was at the class's first digest in the
process: a mutation made before that digest is hashed, and one made after it is not, so
two processes agree only when neither mutates it before its first digest. Name
attributes to leave out with ``__pydra_unhashed__ = ("name", ...)``; naming one the class
does not define is an error.

The walk of a function is memoised per process: it is reused while the source files it
reached are unchanged and every name it reads still refers to the same object, and the
values it reads are hashed again each time. Globals are read when the job is submitted,
so rebinding a name in a notebook changes the hash. A global that cannot be hashed raises the ordinary hashing error, naming it; pass
it as an input instead. The hash is only computed in the submitting process and carried
with the job, so workers never recompute it.


Declared versions
-----------------

``python.define(version="2")`` replaces the code part of the checksum with the
function's qualified name and that version. Only the code is replaced: the walk still
runs at the task's tier, and the values it reads (closure cells, globals and the
defaults of the functions it calls) are hashed as they are without a version, so two
closures made by one factory with different values still have different checksums. So
are the definitions the walk reaches and the library code it names, without their
code: a refactor that calls another helper or another library function changes the
checksum under the same version, a recompute rather than a reuse. A versioned task's
checksum can never equal a code-hashed one's, because the code part is tagged
``version:`` instead of ``ast@1:``. ``checksum=`` (``__checksum__``) remains the way to
replace the whole checksum.

The ``walk`` field of a versioned task whose walk reached no library code (``task.refs``
is empty) records no ``PYDRA_USER_PACKAGES`` overrides and the default ``"user"`` tier,
whatever ``PYDRA_USER_PACKAGES``, ``PYDRA_CODE_HASH`` or ``code_hash=`` hold. Only
``walk`` loses them: ``task.code`` carries the tier whenever the task's code references any
global other than a builtin (a user helper, a module constant, a standard-library module
such as ``math``), so such a task has a checksum per tier. Only a versioned task whose code
references nothing but its arguments and builtins has one checksum under every setting;
set ``code_hash=`` on a task that must not depend on the variable.

Wherever a versioned task is hashed, it is hashed by its version: as a node class a
workflow's constructor reaches, and as a task passed as an input (as a split task is to
the workflow that runs its elements). Editing a versioned node therefore leaves the
workflow's checksum unchanged, as it leaves the node's.

The code the version stands for is not forgotten. Its digest,
:func:`pydra.utils.hash.code_digest` (the encoded code of every definition the walk
reaches, without the values), is recorded in the record beside each result, under
``code``, by ``module.qualname==version``, for every versioned task the checksum
reached: the task itself, a workflow's versioned nodes and versioned tasks passed as
inputs. When a job's context is built, in the submitting process, a result stored under
the same checksum, so of the same versions and values, recorded with another digest
issues a :class:`~pydra.engine.store.DeclaredVersionWarning` naming the job, each
versioned function whose code moved and both digests, with the remedy: bump
``version=`` or remove it. The result is in another slot, because the digests are part
of the record, so:

=================  ===========================================================
``"exact"``        it is not reused, and the task runs again
``"consistent"``   it is reused, as the version declares, and marked
                   ``cross_context``
``"any"``          it is reused, and marked ``cross_context``
=================  ===========================================================

A :class:`~pydra.engine.store.ReusePolicy` object sees ``code`` in both records and
decides as it compares them; the warning is issued either way. Under ``"exact"`` a
workflow, or a split, whose versioned node moved is rebuilt and the node recomputed.

The same digests serve a check in the defining project's CI, against a committed JSON
table of ``{"module.Task": {"version": ..., "digest": ...}}``:

.. code-block:: bash

    pydracli check-versions versions.json           # exits with 1 on a mismatch
    pydracli check-versions versions.json --update  # record bumped versions

A digest that moved while its version did not fails either way; a bumped version fails
until ``--update`` records it. A function without source is hashed by its byte-code,
whose digest differs between Python minors.


Execution contexts and reuse
----------------------------

The interpreter, the platform, the environment and the identities of installed
packages are not part of the checksum. They are recorded beside each result, as
``Result.context``, and select its slot within the checksum's directory, so results
recorded in different contexts never overwrite each other:

* ``python``: the full interpreter version, and ``implementation``, its name;
* ``platform``: the OS and machine, and the C library and its version where known, so
  updating glibc on a cluster ends ``"consistent"`` reuse of its earlier results;
* ``environment``: the checksum of the environment the job ran in;
* ``packages``: the identity of each distribution that installed a library module the
  task reaches, and of every distribution those require (their ``Requires-Dist``,
  under the markers of the running interpreter). The modules are those of its class,
  of the library code its function reaches (collected by the walk that computes its
  checksum, followed through user code) and of the types of its input values, through
  containers, attrs and dataclass instances. A module belongs to the distribution that
  installed its file, so one module of a namespace package (``google.protobuf``,
  ``pydra.tasks.x``) records only its own distribution;
* ``installed``: a digest of every installed distribution, those in ``packages`` by
  their identities and the others by their versions;
* ``code``: when the checksum reached tasks with declared versions, the digest of the
  code of each (see `Declared versions`_).

A package that vendors pydra (a copy of its tree imported under the package's own name)
would have its own distribution recorded for pydra's modules. Its vendoring step may
generate ``<copy>/utils/_engine.py`` declaring
``__engine_identity__ = {"version": ..., "commit": ..., "requires": [...]}``: pydra's
version, the 40-hex commit the copy was taken from and pydra's declared requirements. The
copy's modules are then recorded as ``pydra: <version>@<commit>``, with the installed
closure of those requirements, as an install of pydra records them. A requirement that
cannot be parsed is refused. When an installed pydra is reached beside the copy (a module of
it, or through those requirements), ``pydra`` is recorded as unknown and the result is
reused by no other process. pydra installed as a distribution has no such file, and its
contexts are unchanged.

A distribution is identified by its version and, when it was not installed from an
index, by what it was installed from, which is read only for the distributions a task
reaches: the commit or archive hash it records; for an install from a local directory,
editable or not, ``dir:`` and a digest of its files, with no version (so the same code
has one identity whatever git, the install commit or the install path). For an editable
install the digest covers every file of its own packages, data included, and notes
beside the packages do not count; it is read up to ``IDENTITY_MAX_FILES`` files and
``IDENTITY_MAX_BYTES`` bytes. For another install from a local directory it covers the
hashed ``RECORD`` entries outside ``*.dist-info`` that stay inside the install. What
still cannot be identified (a module no distribution installed, an editable install
whose source is gone or that is over those limits) is unknown, and is logged with the
reason. A result
whose record holds an unknown is found within the process that computed it (and its
workers) but reused by no other process under ``"consistent"`` or ``"exact"``.

The record is built once in the submitting process and carried with the job, so a
worker records the same context. Whether a result recorded in another context is
reused is set by the reuse policy, ``Submitter(reuse=...)``:

=================  ===========================================================
``"consistent"``   (default) the same Python major.minor and implementation,
                   platform, environment, and identities of the distributions
                   the task reaches; other installed distributions and the Python
                   patch version may differ
``"exact"``        an equal record, including the full Python version and the
                   digest of every installed distribution
``"any"``          any record
=================  ===========================================================

A mismatch is a recompute, never an error: each slot's context is kept in
``_context.json``, written atomically, and compared before its result is loaded. A
reused result recorded in another context has ``cross_context`` set, keeps the context
it was recorded in as ``context`` and the context it was reused in as ``reused_in``.
A :class:`~pydra.engine.store.ReusePolicy` object can be passed instead, to compare
the records in another way.

File hash caching by mtime
--------------------------

To avoid having to recalculate the hash of large files between runs, file hashes themselves
are cached in a platform specific user directory. These hashes are stored within small
files named by yet another hash of the file-system path an mtime of the file. This means that
the contents of a file should only need to be hashed once unless it is modified.

.. note::

    Due to limitations in mtime resolution on different platforms (e.g. 1 second on Linux,
    potentially 2 seconds on Windows), it is conceivable that a file could be modified,
    hashed, and then modified again within resolution period, causing the hash to be
    invalid. Therefore, cached hashes are only used once the mtime resolution period
    has lapsed since it was last modified, and may be recalculated in some rare cases.


Inputs left out of the checksum
-------------------------------

An input of a Python task declared ``python.arg(keyed=False)`` is passed to the function
as any input is, and is carried with the job to the worker that runs it, but it is left out
of the identity record: its digest is not in ``inputs`` and its type adds nothing to
``task.values`` or to the context's ``packages``. Jobs that differ only in it have one
checksum and one slot, so one of them runs and the others take its result. Declaring it is
the author's assertion that the value cannot change the result, such as a placement hint or
a logging setting; a value that can change the result must stay keyed. A task cannot be
split over an unkeyed input: that raises :class:`~pydra.compose.base.UnkeyedInputError`.

Only Python tasks accept unkeyed inputs. Defining a shell or a workflow task with any input
declared ``keyed=False``, whatever field class declares it, raises
:class:`~pydra.compose.base.UnkeyedInputError`: a shell input reaches the command line or an
output template, and a workflow input feeds the keyed inputs of its nodes, so either would
change the result without changing the checksum. A workflow passes such a value to a Python
node that declares it unkeyed, and the workflow's own input stays keyed. The checksum of a
shell or workflow task reads every input whatever its field says, so a field changed after
the task is defined cannot unkey it either.

.. code-block:: python

    @python.define(inputs={"log_level": python.arg(type=str, keyed=False)})
    def Fit(data: list, log_level: str = "info") -> float:
        ...


Registering typed digests
-------------------------

:func:`pydra.utils.digest.register_digest` registers ``fn(value) -> "<tag>@<n>:<hex>"`` as
the digest of exactly one type, at any depth of an input value. The distribution that owns
the type is keyed beside it in the record's ``task.values``, as for any library type. A
type whose digest already identifies its value, whatever package version computed it, is
registered with ``versioned=False``: its distribution is left out of ``task.values`` and of
the context's ``packages``, and the values it holds are not looked at for others, so a
value of it has one checksum and one slot whether its package is installed from an index
or editable from a checkout, and across its upgrades. Bump ``<n>``
when what ``fn`` computes changes.

.. code-block:: python

    from pydra.utils.digest import register_digest

    register_digest(Ref, lambda ref: f"myref@1:{ref.sha256}", versioned=False)


Registering custom bytes_repr functions
---------------------------------------

Work in progress...


Cache misses due to unstable hashes
-----------------------------------

Work in progress...
