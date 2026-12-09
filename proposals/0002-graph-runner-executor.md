# Proposal 0002: a graph runner and an executor in place of one Submitter

Status: proposed, for maintainer discussion. Branch `rfc/graph-runner-executor`, off
`enh/execution-extensions` at `3f734f9a` (after #929). This is the separate RFC that proposal 0001
§3.10 names. Line references are to `3f734f9a`.

Proposal 0001 §3.10 said this RFC would follow once 3.1 and 3.3 land. 3.3 (D1, C) and 3.1 step 1
(E1) have landed; 3.1 step 2 (E2) has not. The RFC is written now so that the interface can be
reviewed before downstream systems build against today's `Submitter`. The parts that need E2 are
marked, and §4.3 orders them after it.

Revision 2 answers the review of the first draft (PR #930). Where this revision disagrees with a
finding, the disagreement is stated in place.

RFC 0003 (PR #931, `PortableStore`) needs six additions here, which its §13 lists. Each is stated
where it belongs and marked "Under a `PortableStore`": `job.attempt` (§3.1), `Result.committed`
(§3.1), what travels with a job (§3.4), `find(job)` in `ready()` (§3.1), result reads through
`_committed.json` (§3.3) and the workflow-job steps (§3.1). With a `PickleStore` none of them
changes anything.

## 1. Motivation

`Submitter` does two jobs. It works out which jobs can run: it constructs workflows, prepares
`State`, resolves lazy fields, tracks per-element readiness and applies `on_error`
(`engine/submitter.py:548-787`, `NodeExecution` at `:926-1299`). It also runs them: it picks a
worker, awaits one coroutine per job and collects the futures (`:383-400`, `:720-747`,
`:856-870`). The two are interleaved in `expand_workflow_async` (`:593-759`), with a second loop
for synchronous workers in `expand_workflow` (`:548-591`). Each nested workflow runs its own
`expand_workflow_async` through `Job.run_async` (`:720-722`, `compose/workflow.py:392-394`).

The interleaving has costs that do not depend on any one user:

| Problem | Evidence |
|---|---|
| A worker sees one job at a time, so a worker that wants the ready set rebuilds it | `Worker.run(job)` is awaited per job (`submitter.py:723-726`). The Slurm worker collects the jobs that reach it before the current event-loop tick ends, keyed by `(name, resources, cache_root, rerun)` (`workers/slurm.py:329-367`). The SGE worker sleeps `collect_jobs_delay` for the same purpose (`workers/sge.py:278`). Both groupings depend on asyncio scheduling, not on the graph |
| Completion is inferred from the store, not reported | `NodeExecution.update_status` re-reads each queued or running job's result through `Job.done` (`submitter.py:1098-1133`, `job.py:558-572`). When nothing is ready and nothing is in flight, the loop re-reads for up to eleven one-second rounds (the comment says a minute) and then raises "Something has gone wrong" (`submitter.py:623-701`) |
| Jobs are handed out repeatedly and deduplicated after the fact | a node returns every queued job on every round (`submitter.py:1271`); the loop filters them through `finished`, `futured` and `sharing` (`:610-616`, `:702-719`) |
| No other loop can drive the graph | readiness lives in `NodeExecution` and is only advanced from inside `expand_workflow_async`. An external orchestrator, a notebook stepping a workflow, or a test of readiness without processes, has no entry point |
| No plan | proposal 0001 §3.9 (`plan()`, J2) needs readiness and cache state without execution; today they cannot be separated |
| Batching (0001 §3.6, H) and the pool (§3.7, I) need whole ready sets | the per-job `run` gives them none |

**What pydra users gain from the split:**
- Slurm and SGE arrays formed from the jobs that the runner released in the same round. The round
  still depends on when upstream completions were reported, so arrays are not deterministic across
  runs; they no longer depend on how asyncio interleaves coroutines within a round.
- A batching worker (H) and a pool worker (I) that receive ready sets, not single jobs.
- `plan()` (J2) as a method of the runner, without running anything.
- Readiness and error propagation testable without workers or processes.
- External drivers (a workflow manager, a service, a notebook) that call `ready()` and
  `complete()` and run jobs their own way, while pydra keeps the graph semantics (§3.5).
- One readiness implementation instead of two expansion loops. It is driven by two small drivers,
  a synchronous one for `debug` and an asynchronous one for every other worker (§3.2).

**One motivating user.** senselab 2.x (sensein/senselab#617) compiles its pipelines to a pydra
workflow, supplies each node's checksum through `checksum=` (0001 §3.12), and runs the jobs on its
own executors, which take fragments of input references under an admitted plan and return result
references (senselab `2.x` at `46608622`,
`packages/senselab-core/src/senselab_core/runtime/execution/executor.py:355-389`). Without a seam
it subclasses `Worker`, rebuilds the ready set by collecting jobs until `loop.call_soon` fires
(`runtime/execution/runner.py:548-574`), recovers which upstream job fed each input from the
resolved values (`:734`), resends jobs that pydra folded into another of the same checksum
(`:404`), and keeps an in-memory store to answer pydra's `lookup` (`:118`). Its design asks the
graph layer to release a job when its inputs exist, to mark descendants complete, typed-absent or
failed, to store route choices and loop rounds as results, and to treat infrastructure faults and
held queues as neither successes nor failures (its `execution.md` §3.1, §3.3; ADR-009). Its
"Route B" plan (`route-b-analysis.md` §3.1) has two parts: driving the graph through `ready()` and
`complete()`, and moving its executors behind a pydra `Executor`. This RFC supports the first part
as a first-class external driver (§3.5). It does not adopt the reference-passing executor protocol
as pydra's `Executor` (§3.2 says why), so the second part would need those executors to take pydra
jobs. The rest of this RFC does not refer to senselab.

## 2. The first question: can `State` and the graph express routing, conditional nodes, loops and typed absent values?

A pipeline system layered on pydra wants, per node: typed ports, nesting, fan-out and gather,
routing on a recorded predicate, loops with distinct ids per round, and a typed absent value
that is not a failure. This section answers from the code which of these pydra has.

### 2.1 What pydra has

- **Fan-out and gather.** `State` holds a scalar or outer splitter, a combiner, the container depth
  per input, and links to upstream states (`engine/state.py:82-117`, `other_states` at `:424-445`,
  `_connect_splitters` at `:478-526`). `prepare_states` builds indices and values once the inputs are
  known (`:849-877`). Split and combine over records map onto this directly.
- **Nesting.** A workflow task is a node. Its job is never routed to a worker
  (`submitter.py:389-390`); `Job.run_async` leases it, checks the store, and if there is no result
  runs a nested `expand_workflow_async` with its own `futured`, `sharing` and `max_concurrent`
  (`job.py:475-538`, `submitter.py:593-759`, `:902-908`).
- **Per-element readiness (E1, landed).** An element is released when the upstream elements it
  reads have succeeded and is marked unrunnable when one has failed (`submitter.py:1260-1271`,
  `_has_failed`/`_has_succeeded` at `:1301-1314`).
- **Data-dependent construction.** A nested workflow is constructed when its job runs
  (`submitter.py:604`). Its inputs are resolved by then, and every input that is not lazy is passed
  to the constructor as a value (`engine/workflow.py:99-103`, called at `:164`). The constructor is
  Python, so it can branch on an upstream output, and it can add a workflow of its own type again.
  The constructed workflow is cached by the hash of its non-lazy inputs
  (`engine/workflow.py:107-131`, `:211-214`).
- **Routing by an empty split.** A predicate task that returns `[x]` or `[]`, a node split over it
  and a combine give a static graph in which the branch not taken has zero elements and its reader
  receives an empty list. A node with no elements yields an empty `StateArray`
  (`engine/lazy.py:222-223`). The review of the first draft ran this on `debug`: `go=True` gives
  `out=[6], n=1`; `go=False` gives `out=[], n=0`. Because the splitter reads an upstream output, the
  split node waits for the whole predicate node (`submitter.py:1214-1221`, `:1244-1256`).
- **Typed ports.** Field types are checked when nodes are wired and coerced at run time by
  `TypeParser` (`utils/typing.py:87`, `check_type` at `:466`).

### 2.2 What is missing

- **No conditional node.** `Workflow.add` takes a task, name, environment, hooks and resources
  (`engine/workflow.py:236-290`); there is no condition. `DiGraph` is fixed once `execution_graph`
  builds it (`engine/workflow.py:309-318`). Routing exists as constructor control flow (§2.1) or as
  an empty split (§2.1). Each has limits:
  - constructor routing is not in the graph before the predicate's node has run, so `plan()` can
    only mark the nested workflow deferred (0001 §3.9); its predicate is whatever the constructor
    computes, not a node with a recorded result;
  - empty-split routing has no cause: "not routed" and "routed, no items" are both `[]`. Every
    branch output is list-wrapped, so a reader that wants a value must unwrap it, and a merge of
    branches is a concatenation. `plan()` cannot tell a route from an empty fan-out. Routing each
    element of an already split node needs a nested split, which waits on the E2 barrier below.
- **No loop construct.** A loop can be written as a constructor that adds a workflow of its own
  type until a condition on its inputs holds. Nothing in the code prevents or supports it: no bound,
  no per-round naming, and each round is visible only after the previous one has run. A search of
  the test names on this branch found no recursive-workflow test; the tests were not read one by one.
  Written that way, round `k` holds `k` open nested workflows, `k` leases and a work-directory path
  `k` levels deep, and nothing is released until the innermost round returns. §2.3(d) adds a loop
  whose rounds the runner instantiates one at a time inside one workflow job.
- **No absent value.** The only "no value" in the engine is `attrs.NOTHING` for workflow outputs
  that the constructor has not yet set (`engine/workflow.py:136-138`, `:165-182`); it never flows
  along an edge. An upstream element either succeeds or fails. A failed element makes every reader
  unrunnable (`submitter.py:1263-1267`). A combine that reads all elements is unrunnable if any one
  failed (`_has_failed` takes the whole-node branch at `:1304-1305`), and a lazy read of an errored
  job raises (`engine/lazy.py:184-188`). A task can return a sentinel object, but then every
  downstream task runs and must test for it, and no type check knows about it.
- **Splitting over an upstream's output waits for the whole upstream node.** `State` can describe a
  nested fan-out, such as segments within each record, through `other_states`. The runner cannot
  release it per element: a node whose splitter reads an upstream output is started only when every
  upstream node is done (`_splits_upstream_output`, `submitter.py:1214-1221`, used at
  `:1244-1256`). 0001 §3.1 step 2 (E2, the partial-`State` refactor) removes this barrier for
  every shape except six, which keep it (below and the E2 row of §4.3).
- **E2 as implemented (pydra #949).** A node whose splitter reads an upstream output is partial:
  each upstream element's sub-state expands as a block when that element succeeds, and its elements
  are released then. Each element carries `state_key`, a flat tuple of field coordinates such as
  `(k, a, j)`, assigned when its block expands and never changed. `state_index` is the flat rank,
  filled only when the node seals; a node with a failed block never seals and its elements keep
  `state_index=None`. Every report on a partial node (error entries, error strings such as
  `Job 'B[1,0]'`, `Unrunnable`, `stuck()`) names the key, so names do not depend on timing. Element
  order and checksums equal today's over every rectangular split. Six shapes keep the barrier:
  (1) `.` between an inner axis and a static axis or an axis from another source; (2) `.` over two
  partial upstream states; (3) a user-supplied `container_ndim > 1` on an inner input; (4) a
  combiner that removes a block coordinate but keeps that block's inner coordinate; (5) an inner
  split beside a non-split input from the same source, or from a stateful upstream not reached
  through an upstream-state term; (6) a combiner name that matches no path, or more than one. A
  barrier node that would mispair ragged or combined inner inputs records a node-level resolution
  error instead of a wrong result. The amendment of 2026-12-09 narrows shapes (1), (2) and (5): a
  scalar splitter over upstream states that share axes, or that pairs them with one inner field,
  pairs elements by state key.
- **Wrong today, corrected by E2 (pydra #945).** Five cases give wrong results or raise now, and are
  the only ones whose outputs and checksums change: a ragged inner split (`n=[1,3]` gives
  `[11, 31]`, not `[11, 31, 32, 33]`); a per-element empty split, which raises `IndexError`; a split
  over a combined upstream, which mispairs elements; a `typing.Any` upstream that mixes scalars and
  lists; and a reader that combines a static field of a partial upstream, which gets six extra
  empty groups.

### 2.3 Proposal

Gates and absent values change readiness and completion, so they belong where `ready()` and
`complete()` live: in the runner. Merges change only what is constructed, so `select(n)` is a
helper in `compose` over the gate. A loop is a workflow job whose graph the runner grows one round
at a time, inside that job's frame only (§2.3(d)). The `State` class itself does not change. The node's
upstream-state collection, its lazy reads and the graph's edges do (§2.3(b)). E2 is a `State`
change and stays as 0001 plans it.

**Why gates and `Absent`, given the empty split.** After E2 the empty split routes per element
with no further change to pydra, and it should stay supported. It cannot give a reader a typed
cause, a merge that returns a value rather than a list, a branch whose readers are not dispatched
at all, or a `plan()` that shows a route as a route. If maintainers judge those not worth the
additions, the smallest acceptable outcome is `Absent` alone (R10a in §4.3) and documenting the
empty split as the routing idiom. §5 asks this.

**(a) `Absent`, a value.**
```python
@attrs.frozen
class Absent:
    cause: str            # free text; a project defines its own vocabulary
    source: str | None    # the node and element that produced it; provenance only
```
- **Producing one.** A task may return `Absent` for any output. That is a successful result,
  committed like any other under the task's checksum, because it is a function of the task's
  inputs.
- **Hashing.** `Absent.__bytes_repr__` hashes `cause` only. `source` is provenance, recorded and
  not keyed, like the execution context (0001 §3.11): renaming an upstream node does not change a
  reader's checksum. Two causes give two checksums, so a reader that behaves differently per cause
  is never served the other's result. A `checksum=` or `__checksum__` hook (K2) receives the
  `Absent` object itself among the resolved inputs, but whether it digests it is not known: the
  hook is an opaque callable (`compose/base/task.py:489-507`), and a hook may key an input on its
  upstream's key rather than on its value. The runner therefore does not rely on it ("Absence the
  checksum may not see", below).
- **What a reader does with one.** An input field declares `absent="propagate" | "accept" |
  "drop"`. It is a field attribute like `hash_eq` (`compose/base/field.py:208-229`). The default
  depends on what the field reads:
  - a single value (no combine): `"propagate"`;
  - a combined value (the field reads a combine): `"accept"`. Propagating here would make one
    absent element erase the whole gather, which is the "combine fails whole" problem of §2.2.
    Dropping would misalign the list with sibling combined inputs of the same node.
- **The check is one level deep.** For a single value, the field holds an `Absent` if its resolved
  value is an `Absent` instance. For a combined value, each element is checked. Lists, dicts and
  `StateArray`s inside a value are not scanned.
- **Propagation.** At release (`_release`, `submitter.py:1273-1287`) the runner resolves the
  element's inputs as today. If a `"propagate"` field holds an `Absent`, or any element of a
  combined `"propagate"` field does, the element completes without being looked up, shared,
  dispatched or committed (the precedence rule of §2.3(b)). Every output is the `Absent` of the first such field
  in declaration order. Its `cause` is unchanged, and `source` keeps the node that produced it. A
  `"drop"` field on a combined value receives the list without its absent elements. `"accept"` passes
  the value as resolved.
- **A propagated job has no task checksum.** Its checksum is the absence record, so no `checksum=`
  hook ever receives an `Absent`: the task type, `-absent-` and the digest of the reader's task
  definition (its executor and `Outputs` class, hashed as the checksum hashes them, without inputs),
  the unsuffixed checksum of the job the `Absent` was read from, and the `(field, element index,
  cause)` triple. Two tasks reading one `Absent` differ; one task reading it at several elements
  has one identity, as its results are equal. Pickling such a job reads no context and no store.
- **Absence the checksum may not see.** A field whose value pydra does not hash (the
  `container_path` exclusion at `compose/base/task.py:561`), and every field of a task with a
  supplied checksum (`__checksum__` or `checksum=`, `:489-507`), could change from a value to an
  `Absent`, or lose an element to `"drop"`, with no checksum change. Neither case can be detected
  at definition time. For such a task, when an `"accept"` field holds an `Absent`, or a combined
  `"accept"` or `"drop"` field has absent elements (kept or dropped), the runner appends a suffix
  to `job.checksum` (`job.py:237-246`) before the store, sharing and commit steps: `-absent-` and
  the hex digest of the sorted `(field, element index, cause)` of every such `Absent`, where the
  index is the element's position before dropping. It stays one path component, as `:496-506`
  requires. A task with no accepted or dropped `Absent` keeps its checksum unchanged, so no
  existing cache slot moves. Example: a gather over records whose key is built from its upstreams'
  keys gets a different checksum in a run where record 7 was routed off than in a run where
  record 7 ran, although the upstream keys are the same in both. An `Absent` a field holds as a
  constant (a node of a nested workflow given one through the workflow's input, or a root job's
  input) counts like a resolved one: a whole value at index -1, a list element at its position.
  `"drop"` is not applied to a constant list: its `Absent` elements reach the task, which holds
  them, and they enter the suffix.
- **An absent-aware supplied checksum gets no suffix.** A task with a supplied checksum may declare
  that its hook sees absence (`define(checksum=..., absent_aware=True)`, or
  `__checksum_absent_aware__ = True` on a class that defines `__checksum__`). The runner then
  passes the sorted `(field, element index, cause)` triples to the hook as the `absent` keyword,
  beside the resolved inputs, and appends no suffix; the hook is responsible for folding them into
  its value. The declaration is optional. A task without it gets the suffix as above.
- **The checksum-change check compares the unsuffixed checksum.** After a job with
  `__checksum__` runs, `Job._check_for_hash_changes` recomputes `task._checksum` and raises if it
  differs from `job.checksum` (`job.py:642-647`, called at `:468` and `:537`). The suffix is the
  runner's, not the task's, so the job keeps its unsuffixed checksum beside the suffixed one, and
  the check compares `task._checksum` with the unsuffixed value. Without that, every
  supplied-checksum job that runs with an absence would fail the check.
- **The suffix is one level deep in pydra; a driver carries it further.** A reader of a suffixed
  job holds no `Absent` and gets no suffix. A reader whose checksum pydra computes from values
  needs none: the suffixed job's output differs between the two runs, and so does the reader's
  hash. Only a supplied checksum built from upstream keys can miss it, and such keys come from the
  system that supplies them. §3.5 therefore requires that a driver's reference for a job carry the
  whole `job.checksum` and that downstream supplied keys be built from it. Carrying the suffix
  forward inside the runner was rejected: pydra cannot see how a hook builds its key, and a
  driver that builds keys from upstream keys can fold absence in itself, through an absent-aware
  hook or by building from the suffixed checksum (§3.5).
- **Splitter inputs.** A splitter input that resolves to an `Absent` gives the node no elements.
  The node is absent as a whole, and a reader of it receives that `Absent` rather than an empty
  `StateArray`, so absence is distinguishable from an empty list. A node whose state inherits that
  node's is absent as a whole too, with the same `Absent`. A combining reader receives the
  `Absent` and applies its mode: `"accept"` passes it, `"drop"` gives an empty list, `"propagate"`
  completes the reader absent. Such nodes have no elements and so no `Settled`; they are reported
  in `Round.absent_nodes` (§3.1). Today a splitter over an upstream
  output is resolved once the whole upstream is done (`start`, `submitter.py:1039-1075`). Per
  element, after E2, each upstream element's `Absent` gives that element's sub-state no elements.
  The node is not absent as a whole, and no element of the sub-state is settled. The details:
  - A reader of an absent sub-state receives the `Absent`, not an empty list. A sub-state is read
    as a group of a combining node, and a group is absent when every upstream element it covers
    gave an `Absent`. A combining reader applies its mode as above. A reader of a group with no
    elements for another reason, such as an empty list, receives an empty list. The group is
    formed wherever the combine sits: a partial node records its absent sub-states, own and
    inherited, by the coordinates they fix, so a partial node downstream that combines the
    inner axis forms the absent group too, through any chain of partial nodes. When the group
    also keeps an axis of the combining node's own static split, one absent group is formed per
    coordinate of that axis. A group that keeps an axis inside the absent sub-state has no
    absent group, as that sub-state has no coordinates there. A group that keeps an axis of
    another upstream output cannot be enumerated, so it raises `AbsentGroupError`, and the node
    never seals.
  - A read of every element holds only the elements that exist: a node split over `[[0, 1],
    Absent]` reads as `[1, 2]`, as if the absent element were not there. A read of every group
    holds the `Absent` in place of each absent group (`[[1, 2], Absent]`). Neither read is ever
    the `Absent` itself, even when every sub-state is absent: only a whole-value splitter input
    makes a node absent as a whole.
  - A propagated reader of an absent group takes, as the producer in its identity, the unsuffixed
    checksum of the upstream job whose `Absent` emptied the group.
  - A gated element is still an element: it completes absent with `Absent("not-routed")` and is
    settled. An element of an absent sub-state never exists, so it is neither gated nor settled.
  - A barrier node (§4.3, E2), and a barrier reader of a partial node, read an upstream element
    that is an `Absent` as an empty sub-state, which today's `State` indexes when every sibling
    is empty too: a reader combining the block axis of an all-absent upstream gets `[]`. Beside a
    present element the empty sub-state is ragged and is refused as other ragged shapes are.
    Today's `State` cannot form an absent group, so a combine that would keep one where a barrier
    node, or any node that is not partial, lies between the absent element and the combine
    raises `AbsentGroupError` (a `PydraStateError`) naming the axis and the upstream node. This
    covers a combining barrier node itself and a combining reader downstream of one. A combine
    that keeps no absent group (one over the block axis only) is not refused.
  - A key written while an absent element opened one propagating element (the behaviour before
    this rule was implemented) carries the `Absent`, hashed by `cause` or in the absence suffix.
    Under this rule no reader holds that `Absent`, so such a key is never looked up: it is
    orphaned, not served. The reader's key is the key of a run in which the element is not there.
  This case is specified with E2 and implemented after it (§4.3).
- **Coercion.** An `Absent` passes `TypeParser` coercion for a field that accepts it, and for the
  elements of a combined value under `"accept"`. Wiring checks are unchanged.
- **Workflow outputs.** `WorkflowOutputs._from_job` (`compose/workflow.py:319`) resolves output
  lazy fields; an `Absent` there passes coercion and is part of the workflow's result. The result is
  committed. That is safe because every gate inside the workflow reads inner results that are
  themselves keyed by the workflow's inputs.
- **A failure stays a failure.** `errored` and `unrunnable` are unchanged, and an `Absent` never
  appears in an error summary.

**(b) A gate on a node: `workflow.add(task, when=lazy_bool)` or `unless=lazy_bool`.**
- **Precedence (the safety rule).** For each released element the runner evaluates, in order:
  1. the gate;
  2. propagation of `Absent` inputs (§2.3(a));
  3. the store, for a job whose result is there;
  4. sharing with a job of the same checksum already handed out;
  5. dispatch.

  An element that stops at step 1 or 2 completes absent and is never looked up, shared or
  committed under its checksum. It does not enter the sharing table. Consequences:
  - A gated-off job is never served a result committed by a gated-on run of the same task and
    inputs. A gated-on twin is never completed absent.
  - Of two same-checksum jobs in one run, the gated-off one completes absent and the gated-on one
    runs.
  - An absent result made by a gate is never committed, so it cannot be served to a later gated-on
    run or to an ungated twin.
  - `plan()` counts gated elements from the predicate's stored result, not from the gated job's
    slot.
- **Why the gate stays out of the checksum** rather than entering identity. A gated-on job
  computes exactly what the ungated job computes, so keying it on the gate would split one result
  across two cache slots and two identities. A gated-off job computes nothing and needs no identity.
  The precedence rule is what makes this safe. An accepting reader sees the gate's effect only
  through an `Absent` input, which is hashed by `cause`, or enters the absence suffix when the
  reader's checksum is supplied or the field is not hashed (§2.3(a)). Either way a gate flip
  changes the reader's checksum.
- **The gate is an input of the node.** The `State` class is unchanged, but three places that list
  a node's inputs must include `when`/`unless`:
  - `Node._get_upstream_states` iterates `self.input_values` (`engine/node.py:210-230`). It must
    include the gate, so a gated node takes the predicate's state as it would a data input's.
  - `NodeExecution._lazy_reads` iterates the task's fields (`submitter.py:1140-1157`). It must yield
    the gate, so the gate is read at the element's state index and the element waits for it.
  - The graph's edges (`engine/workflow.py:309-318`, `_create_graph`) must include an edge from the
    predicate's node.

  `Download(url="x")` gated on a `check` split over three records therefore has three elements, as
  it would with a data input from `check`. All three have one checksum. By the precedence rule, the
  gated-off ones complete absent, and the gated-on ones run once and share the result.
- **Gate and data from different splits** combine as any two inputs from different upstream states
  do: the upstream states are combined outer unless the node's own splitter says otherwise
  (`state.py:478-526`).
- **Values.** `when` true or `unless` false: the element proceeds to step 2. Otherwise it completes
  with every output `Absent(cause="not-routed", source=node)` and is reported as
  `Settled(how="gated")`. A gate that is itself `Absent` propagates (`how="absent"`). The gate is
  read before the element's data inputs are resolved: an element that stops at step 1 waits for its
  data upstreams, as for any input, but its data are never read or coerced. A gate is typed `bool`;
  anything else is a wiring error. A plain `bool` (a workflow input, concrete at construction) is a
  constant gate, and a lazy field typed `Any` is checked when read; a value that is neither a `bool`
  nor an `Absent`, such as a driver's reference, is refused by `ready()` with a `TypeError` naming
  the node and the gate.
- **A gated-off job's identity** is an absence record, as for a propagated job (§2.3(a)): the task
  type, `-absent-` and the digest of the reader's task definition, the unsuffixed checksum of the
  job the gate was read from, and the triple `(_when or _unless, -1, "not-routed")`. Two nodes with
  one task definition gated by one predicate element share it; their results differ only in
  `source`, which is provenance. It is never looked up, shared or committed.

**(c) Merging routes: `Select`, keyed on the gates.**
- A route is gated branches plus a merge. The merge selects on the gates, not on presence: a
  routed branch may itself return a content `Absent`, which must reach the reader with its cause.
- `pydra.compose.select(n)` builds a task class with inputs `when_0 … when_{n-1}` (bool, accept)
  and `value_0 … value_{n-1}` (accept). It returns `value_k` for the first `k` whose `when_k` is
  true, whatever that value is, and `Absent("not-routed")` if none is true.
- It is generated per arity because only top-level lazy fields are resolved
  (`submitter.py:1153-1157`); a variadic or list-of-lazy input is not. Revision 9 resolves lazy
  fields inside list, tuple and dict inputs (see its amendment); `select(n)` is unchanged.

**(d) Loops, instantiated at run time: `workflow.loop(body, until="done", carry=None, index=None, max_rounds=None)`.**
- `loop` returns a task class. Its inputs are `body`'s (without `index`); its outputs are `body`'s, with
  their types, plus `rounds` (int), `converged` (bool) and `stopped` (str). Added to a workflow it is one
  node: it can be split, gated and read like any other, and under a split there is one loop per element.
- **Rounds.** The loop is a workflow job. The runner expands it with one node, `r0`, a copy of `body`
  given the loop's inputs. When round `k` is done and its `until` output is `False`, the runner adds
  `r<k+1>` to that job's graph: each `carry` input reads the named output of round `k`, `index` (if
  named) is given `k+1`, and every other input is the loop's. Nothing is constructed for a round before
  the round before it has returned `False`, so the cost of a loop is the rounds it runs. `until` is read
  by the runner and must resolve to a `bool` or an `Absent`, as a gate must (§2.3(b)); anything else
  fails the loop job with a `GateTypeError` naming the loop, `until` and the round; on a root the
  runner does not own, it becomes an entry of the run, as it would for an owned root. The loop's
  `construct()` builds a new workflow on every call and is never cached, because the runner grows it.
- **`carry`** maps a body input to the body output that feeds it in the next round. Left unset it is
  the inputs and outputs that share a name. A pair whose types do not match, a name that matches
  nothing, and an empty carry without `index` are refused at construction.
- **Identity.** A round is an ordinary job: its checksum is `body`'s over that round's resolved inputs,
  and it passes the precedence rule of §2.3(b) like any element. Two contracts:
  - `index="<field>"`: the round number is an input, so every round has its own checksum. A retry or
    poll body, which carries nothing forward, must use this.
  - `index=None`: the loop iterates a pure body. A round whose inputs equal an earlier round's has its
    checksum and is served its result.

  The loop job has its own checksum, over its inputs, `body`'s definition and the loop's parameters
  (`until`, `carry`, `index`, `max_rounds`, environment). A rerun of a finished loop is served whole
  from that slot; where the slot is missing, each round is served from its own and the next is
  instantiated from it. The runner keeps no loop state between runs.
- **Stopping.** The loop ends after the first round for which one of these holds, tested in order:
  `until` is an `Absent` (`stopped="absent"`); `until` is `True` (`"until"`); under `index=None`, the
  round's checksum equals an earlier round's of this loop (`"cycle"`: the loop's state repeats from
  here, so `until` can never become true; a fixed point is the case of length one, and a poll that
  forgot its `index` stops after two rounds); `max_rounds` is set and reached (`"max-rounds"`).
  `max_rounds` is optional and is only a stop: no graph, plan or store structure is sized by it. A
  round that fails fails the loop job, whose error is the round's. A round reported `NotRun` leaves the
  loop open until `retry`.
- **Outputs.** `body`'s outputs are those of the last round instantiated. `converged` is that round's
  `until` as returned: `True`, `False`, or the `Absent` with its cause. `rounds` is the number of
  rounds instantiated, less a last round that completed absent by propagation. A carried `Absent`
  reaches the next round through an ordinary lazy read, so the reading field's `absent` mode decides
  whether that round runs. A gated-off loop is never entered: every output, `rounds`, `converged` and
  `stopped` included, is `Absent("not-routed")`.
- **What a driver sees.** Each round is in `Round.dispatch` or `Round.settled` under the loop's path as
  `r<k>`. A loop that ends is reported once in `Round.loops` with its rounds and why it stopped
  (`"error"` included), and `done` waits for that report. `plan()` lists a loop not yet entered as
  `deferred` and an entered one as `looping`, with the rounds done, its `max_rounds` if any and no
  element total, followed by its live rounds; `plan()` never adds a round. One `ready()` adds at most
  `MAX_ADVANCES` (`pydra.engine.loop`, 64) rounds to each loop, so a loop replayed from the store
  returns to its driver between them. The cap is per loop: a split of n replayed loops may settle n
  times as many rounds in one call, as a wide stored node settles all its elements in one call.
- **Memory.** Between calls of `ready()` the runner holds the two newest rounds of a loop; older
  rounds are released at the end of the call that superseded them, after its records (a workflow
  round's absent nodes and unrunnable elements included) are collected, with their jobs, their entries
  in its tables and, for a round that is a workflow, its frame. Their results stay in the store. Under a
  store that commits nothing (a test harness), a round repeated by a cycle of length two or more whose
  first occurrence was released in an earlier call is computed again before the cycle stop. `runner.upstream(job)` is therefore valid
  from the job's hand-out until its outcome is reported.
- **Limits.** `body` must be a task class, so it carries no splitter of its own; a body that splits is
  a workflow that combines before `until`. Rounds of different elements' loops are separate dispatch
  groups, so they are not batched together; a loop whose rounds should batch across elements (one GPU
  call over many recordings per round) puts the split inside a workflow `body` with an aggregate
  `until`, and per-element early exit inside it is a gate on the element. One loop holds one workflow
  lease for its whole life; under `PickleStore` a split of n loops holds n heartbeat threads, as n
  nested workflows do.

**Rejected:**
- Routing as a splitter over a predicate inside `State`. The empty split already does this
  (§2.1), behind the same E2 barrier as any split over an upstream output; making it a `State`
  feature adds nothing the idiom lacks except what gates add without a `State` change.
- Unrolling `max_rounds` copies at construction (the first R11). Memory and `plan()` cost grow with
  the bound rather than with the rounds run, a loop over a split needs a merge across n rounds of one
  state, and a while condition without a meaningful bound cannot be written. Since R6 and E2 the
  runner already adds frames and blocks during a run; a loop adds rounds only inside the frame of its
  own job, so no graph that a reader is wired into changes.
- A loop as a nested workflow that contains a gated copy of itself (tail recursion). Round `k` holds
  `k` open frames and leases, the path grows by one level per round, and nothing is released until
  the innermost round returns.

## 3. The interface

### 3.1 `GraphRunner`

```python
class GraphRunner:
    def __init__(self, task: Task, store: ResultStore, *, on_error: OnError,
                 rerun: bool = False, propagate_rerun: bool = True,
                 environment: Environment | None = None, hooks: TaskHooks | None = None,
                 lookup_before_dispatch: bool = False): ...

    def ready(self, limit: int | None = None) -> Round: ...
    def complete(self, job: Job, outcome: Outcome) -> None: ...
    def upstream(self, job: Job) -> dict[str, list[tuple[Job, int | None]]]: ...
    def plan(self, executors: Mapping[str, Executor] | None = None) -> Plan: ...
    def stuck(self) -> str | None: ...        # a diagnosis when nothing can progress
    @property
    def done(self) -> bool: ...
    @property
    def entries(self) -> list[JobErrorEntry]: ...
    @property
    def all_entries(self) -> list[JobErrorEntry]: ...   # every frame's, in the order of failure
    @property
    def not_run(self) -> list[tuple[Job, NotRun]]: ...
    @property
    def failed(self) -> bool: ...             # any Failed or errored Result so far
    @property
    def first_error(self) -> BaseException | None: ...  # as raised, for fail_fast
    def retry(self, job: Job) -> None: ...    # hand a NotRun job out again
    def result(self) -> Result: ...           # the outer job's, read from the store

`plan(executors=None)` mirrors `drive(runner, executors, ...)`: the runner holds no executors, so an
external driver passes them by the names its router returns, and the default is the submitter's
workers. It changes nothing a run depends on: no job is released, handed out or settled, no lease is
taken, no job table of a live node (`_tasks`, `blocked`, `queued`, `successful`, `errored`) and no
static node's `State` is written, no in-flight result is read, and a job is formed only from upstream
elements the runner has accepted (never from one in flight, whose store slot may hold an earlier
attempt). On a partial node (E2) `plan()` may advance derived, monotone bookkeeping that the next
`ready()` would perform the same way: registering blocks for source keys that exist, closing groups,
sealing (which assigns `state_index`), and recording an inherited failed block as unrunnable. A partial
node is probed on a copy that expands the blocks whose upstream elements have been accepted, and
`PlanNode.known_elements` counts their elements while `elements` stays None until every block is
expanded. Where an
element's job cannot be formed yet, the router and `place(jobs)` are shown a stand-in (the node's name,
task with lazy inputs, resources, no state index) and `PlanNode.provisional` is true. A router error
on a real job raises, as the run would; on a stand-in the worker is None. `PlanNode.expected_hits` is 0
under a rerun, as `ready()` skips the store then. The router is called once per node, so a stateful
router sees these calls. Cost: one checksum per formable element, and one `expected_hits(jobs)` call
(`PickleStore`: a single listing of its record directory) or one existence check per element;
under a `PortableStore`, what `expected_hits` counts and costs is the amendment of 2026-12-09's.
Elements that would complete absent (§2.3(a)) are counted in `PlanNode.absent`, and elements a gate
switches off in `PlanNode.gated`, read from the predicate's result (§2.3(b)); neither is routed,
placed or looked up. A node that would be absent as a whole is listed with `state="absent"` and no
elements. An entered loop (§2.3(d)) is listed as one entry with `state="looping"`,
`PlanNode.rounds` (the rounds done so far), `PlanNode.max_rounds` and `elements=None`, followed by
its live rounds; no round is instantiated by `plan()`.

@attrs.frozen
class Round:
    dispatch: list[Job]           # each handed out once; job.rerun and job.attempt already set
    settled: list[Settled]        # completed inside this call, never dispatched
    unrunnable: list[Unrunnable]  # marked unrunnable inside this call
    absent_nodes: list[AbsentNode]  # found absent as a whole inside this call, each once
    loops: list[LoopClosed]       # loops that ended inside this call, each once (§2.3(d))
    retry_after: float | None     # seconds until a waiting workflow lease is tried again

@attrs.frozen
class LoopClosed:
    loop: str                     # the loop job's path, element index or key included
    rounds: int                   # as the loop's `rounds` output
    stopped: Literal["until", "max-rounds", "cycle", "absent", "error"]
    path: ElementPath = ()        # the loop's job last; () for the runner's own task

@attrs.frozen
class AbsentNode:
    node: str                     # the node's workflow path and name
    absent: Absent                # what every read of it receives
    inherits: str | None          # the node whose absence its state inherits; None at the origin
    path: ElementPath = ()        # the workflow jobs that hold the node, outermost first

@attrs.frozen
class Settled:
    job: Job
    how: Literal["stored", "shared", "gated", "absent", "workflow-stored"]
    result: Result

@attrs.frozen
class Unrunnable:
    node: str                     # the node's name; its workflow path after R6
    index: int | None             # flat index; None on a partial node (key set) or whole node
    key: tuple | None             # the element's state_key on a partial node (§2.2, E2)
    block: tuple | None           # a block that failed before expanding (index and key None)
    upstream: list[str]           # the upstream nodes whose failed or unrunnable elements it reads
    path: ElementPath = ()        # the workflow jobs that hold the node, outermost first
    # the whole node <=> index, key and block are all None

Outcome = Result | Failed | NotRun           # Result.committed: Committed | None (RFC 0003 §7.2)
@attrs.frozen
class Failed:  error: BaseException
@attrs.frozen
class NotRun:  reason: str; held: bool    # cancelled, never started, or held by infrastructure
```

**One thread.** `GraphRunner` is not thread-safe. Every call is made from one thread, the driver's;
an executor that reports from another thread has its outcomes marshalled to that thread
(`call_soon_threadsafe` in the asynchronous driver of §3.2, a queue in an external driver of
§3.5).

**`ready()`** applies the precedence of §2.3(b) to every released element. It returns the jobs to
dispatch and, separately, every job it completed itself, with how. Each job is handed out once.
`dispatch` is grouped by node, in node order (workflow path, then name).
- **`limit`** caps the jobs handed out by this call by whole node groups: groups are taken in order
  while they fit, and only the group that crosses the cap is sliced. With `limit=4` and two nodes of
  three released jobs, the first node is handed out whole and one job of the second. It is for an
  external driver (§3.5) that bounds its own work; pydra's drivers pass none.
- **`max_concurrent`** exists to respect the job limits of batch schedulers (Slurm, SGE). It bounds
  the jobs each scheduler executor has submitted or queued at once: a `WorkerExecutor` over a
  batching worker gives its worker at most `max_concurrent` jobs, in node order, and holds the rest
  of a round until jobs end. Each job counts as the scheduler counts it (a job, or one task of an
  array), so a batched call submitted as one scheduler job counts once. It does not limit a warm
  pool, a local worker or in-process batching: a pool's concurrency is governed by
  `workers_per_device` and its batch probe (RFC 0005), a local worker's by its own size. Each
  scheduler executor counts only its own submissions.
- **Sharing is the runner's.** The same-checksum table (today's `futured`, `sharing` and
  `finished`, `submitter.py:610-616`, `:702-719`) is runner state applied in `ready()` after the
  gate and absence steps. A twin of a job in flight is held and settled as `Settled(how="shared")` when
  the first completes; a twin of a finished job settles at once. An external driver therefore sees
  each shared job in `Round.settled` and never receives a twin to dispatch. The drivers of §3.2
  keep no checksum table; they only dispatch.

`job.rerun` is set from
`rerun` and `propagate_rerun`: the outer job gets `rerun`, inner jobs get
`rerun and propagate_rerun` (today's `:575`, `:702`).

- **Under a `PortableStore`: `job.attempt`.** `ready()` gives each job in `Round.dispatch` an
  `attempt` id, a fresh UUID, each time it hands the job out (a job handed out again after
  `retry` gets a new one). A task with `can_resume` gets a UUID too: its work directory does not
  depend on the attempt, it is the stable `work/resume-<hash>` of its address, guarded by the
  resumable lease of the same hash, and the outcome files there (`_committed.json`, `_error.json`)
  carry the attempt, so an earlier attempt's outcome is never read as this one's. A job
  that is settled, propagated or marked unrunnable is never handed out and has none. A workflow
  job is never in `Round.dispatch`, so the runner also gives an attempt to each workflow job when it
  starts to expand it (after the store check, §3.1 "Workflow jobs under the split"), and to the
  outer job when it is created (`submitter.py:476-481`). A workflow job completed as
  `workflow-stored` is not expanded and has none. The store
  derives the job's work directory from `job.checksum`, the lookup context's fingerprint and
  `job.attempt` (RFC 0003 §5.4), so the checksum there is the suffixed one of §2.3(a). A
  `PickleStore` ignores `attempt`.
- **Under a `PortableStore`: `find(job)` in `ready()`.** Where `ready()` reads a store, through
  `read_succeeded` or for every job under `lookup_before_dispatch`, a runner over a store that has
  `find` (found with `getattr`, as `read_succeeded` is at `submitter.py:774`) calls `find(job)`
  instead. A `Hit` settles the job as `stored`; a `Miss` dispatches it; a `Verify` dispatches it
  with `job.verify` set to the candidate, so the executing process compares its fresh outputs with the
  stored entry before publishing (RFC 0003 §5.2, §7.1). `read_succeeded` returns `Result | None`
  and cannot carry the verify mark, which is why `find` replaces it there. The lookup comes after
  the gate and absence steps of §2.3(b), as every store read does.

**`complete(job, outcome)`:**
- A `Result` (errored or not) is the job's result. It is held on the job, so lazy reads by readers
  use it without a store read. Under a `PortableStore` the `Result` carries `committed`, the
  `Committed` that `publish` returned (RFC 0003 §7.2), and `complete()` keeps it with the `Result`.
  `Outcome` is unchanged. A `Result` with `stored=False` (outputs computed but not committed, RFC
  0003 §7.3) is a success: its readers run, and it is not reported in `Round.unrunnable`.
- `Failed` is a job that could not be run, recorded as `record_job_error` does now
  (`submitter.py:1327-1333`). Readers become unrunnable.
- **Unrunnable elements are reported.** An element that reads a failed or unrunnable upstream
  element has no `Job`, no `Settled` and no error entry: entries have `phase="run"` or
  `"resolution"` only (`submitter.py:1286`, `:1336-1348`). After E2 there is a third phase,
  `"expansion"`, for a block that could not be expanded: its entry has `state_index` and
  `state_key` `None` and `block` set, and its label is `B[block 1]`. `JobErrorEntry` gains
  `state_key` and `block`, both defaulting to `None`. A fourth phase, `"stopped"`, is recorded
  for an element that was handed out and had no outcome when the driver closed its executors
  (`fail_fast`, interruption, `close()`). A job reported `NotRun` already has its outcome and gets
  no `"stopped"` entry. `NodeExecution` already records, per
  index, the upstream nodes that made it unrunnable (`unrunnable` at `:942`, set at `:1251` for a
  whole node and `:1267` per element). `ready()` reports each newly marked entry once, in
  `Round.unrunnable`, so a driver can record a descendant of a failure as blocked by it.
- `NotRun` is neither. The job stays pending: its readers stay blocked, no error is recorded, and
  `held=True` says the cause was infrastructure. A later `ready()` hands the job out again only after
  `runner.retry(job)`. A run that ends with `NotRun` jobs is incomplete, not failed: `done` is true
  once nothing else can progress, `not_run` lists them, and `Submitter` raises `RunIncomplete`, a
  `WorkflowError` subclass, so callers that catch `WorkflowError` keep working.

**`upstream(job)`** returns, for each lazy input, the upstream jobs and state indices it was
resolved from (`NodeExecution._upstream`, `submitter.py:1179-1196`), so a driver need not recover
them from values. It lists data inputs only: a gate (§2.3(b)) is not an input of the task a driver
sends, so it is not listed. It stays a 2-tuple after E2: the index is `None` when the upstream is unsealed
or read whole, and the element's key is `job.state_key`. `Round.settled` is unchanged too;
`Settled.job` carries `state_key`. It is valid from the job's hand-out until its outcome is reported:
a loop releases its older rounds (§2.3(d)), and `upstream()` of a job the runner no longer holds
raises a `LookupError` naming it.

**`stuck()`.** When `ready()` returns nothing, nothing is in flight, `retry_after` is `None` and
`done` is false, the driver calls `stuck()`. It returns today's diagnosis (`submitter.py:634-701`)
for the driver to raise. A workflow job waiting for its lease is not stuck: while one waits,
`retry_after` is set and `stuck()` returns `None`. The store-visibility retry that today precedes
that diagnosis moves into the executor adapter (§3.3), because only an adapter that reads results
from the store needs it.

**What moves into it, unchanged in behaviour:**
- workflow construction and the execution graph (`submitter.py:604-607`);
- `NodeExecution`: `State` preparation, lazy resolution, per-element release and unrunnable
  marking (`:926-1299`);
- `on_error` (`:376-381`, `:745-750`), and error records (`:1316-1363`);
- deduplication by checksum (`:610-616`, `:702-719`), now after the gate (§2.3(b));
- the success-record read before dispatch (#929, `submitter.py:761-787`).

**Nested workflows and flattening.** The end state is one runner per `Submitter` call that expands
nested workflows itself, so `ready()` returns leaf jobs across every level. This flattening changes
two behaviours, which §4.3 delivers in their own PR (R6):
- `max_concurrent` counts across nested workflows. Today each nested workflow applies its own cut
  (`submitter.py:902-908`), so with `max_concurrent=4` and eight nested workflows of four ready
  leaves each, up to 4 run per workflow. After flattening, 4 in all; from R7 the cap bounds only a
  scheduler worker's submissions (§3.1).
- Equal-checksum jobs in two nested workflows are folded into one. Today each nested loop has its
  own `sharing` table (`:610-616`), so both run, and the second waits on the first's lease.

Until R6, the runner of R1 keeps today's structure: one runner per workflow job, driven by
`Job.run_async` as now.

**Workflow jobs under the split (after R6).** Leaf jobs are written by executors; workflow jobs
are written by the runner. For each workflow job the runner does what `Job.run_async` does now
(`job.py:475-538`):
- **Lease.** It takes the workflow job's lease and keeps its heartbeat (one thread per lease,
  `engine/lease.py:251`) until the commit. An external driver's `ready()` must not block, so the
  runner takes the lease one attempt at a time. `Lease.try_take() -> float | None` makes public
  one pass of the loop in `DirectoryLease.__aenter__` (`lease.py:773-781`). The first call runs
  `_prepare()` (`:392-400`), which sets the wait's bounds; every call runs `_step()`
  (`:715-728`), which keeps `_deadline` and `_newest_seen` between attempts (`:669-676`), takes
  over a stale lease (`_judge`, `:521`), and returns `None` once the lease is held or the delay
  before the next attempt. A workflow job whose lease another process holds is neither dispatched
  nor settled. The runner keeps its `Lease` object and tries again on the first `ready()` after the
  delay, and `Round.retry_after` is the smallest delay over every waiting lease. A driver waits for
  the next outcome or for `retry_after`, whichever comes first, then calls `ready()` again (§3.2,
  §3.5). The job appears as `waiting` in `plan()`, and `stuck()` returns `None` while it waits.
  Two cases this covers: a run resubmitted after its coordinator was killed while expanding finds
  the old lease, waits, and takes it over once it is `STALE_AFTER` old (`:27`), as today; a second
  submitter of the same workflow on a shared cache waits, takes the lease when the first releases
  it, and finds `workflow-stored` under it.
- **`LeaseTimeout`.** If a bound passes (`LeaseSettings.timeout` without a renewal seen, or
  `max_wait`), `_step` raises `LeaseTimeout` (`:721-724`). The runner records it as an error
  entry of the workflow job with `phase="lease"`, the job's readers become unrunnable, and
  `ready()` does not raise it.
- **Store check.** Under the lease it checks the store first. A stored, non-errored, acceptable
  result completes the workflow job as `workflow-stored`, and its nodes are not expanded. This is
  today's behaviour (`job.py:489-497`), not a resume regression.
- **Expansion.** Otherwise the runner withdraws the success record (`job.py:499`), runs
  `pre_run_task` hooks and starts the audit, then expands the workflow.
- **Commit.** When the workflow's nodes are done, it builds the outputs with
  `WorkflowOutputs._from_job`, runs `post_run_task` and finalises the audit. It then commits through
  `store.commit`, which writes the result and the success record (`store.py:587-620`), and releases
  the lease. An error in a node commits an errored workflow result and records the error, as
  `job.py:516-528` does.
- **`LeaseLost`.** If the lease was taken over, `commit` raises `LeaseLost` (`store.py:591`). The
  runner records it as an error entry of the workflow job with `phase="commit"`, visible in
  `entries` and in the raised `WorkflowError`. `ready()` and `complete()` do not raise it.
- **Under a `PortableStore`** the four steps take this form (RFC 0003 §13 item 6):
  - *Lease:* `try_take` on what `store.acquire` returns (`store.py:579-585` for `PickleStore`).
    That lease is always held, so `try_take` returns `None` at once, unless `dedupe` is on, the task
    is resumable or the job is a rerun (RFC 0003 §5.3, §10).
  - *Store check:* `find(job)`, before or under the lease. A `Hit` completes the job as
    `workflow-stored` and its nodes are not expanded; a `Verify` sets `job.verify` and the workflow
    is expanded.
  - *Expansion:* no success record is withdrawn, because there is none (RFC 0003 §5.2).
  - *Commit:* `publish` of the `WorkflowOutputs` under the workflow job's `job.checksum`, suffix
    included, and its execute context, returning `Committed`. `publish` never raises `LeaseLost`, so
    the `phase="commit"` entry does not arise; a `LeaseTimeout` from a `dedupe` lease is still
    recorded with `phase="lease"`. An error in a node publishes nothing, writes `_error.json` to the
    workflow job's work directory and records the error entry as today (RFC 0003 §11).

The outer job of a `Submitter` call is a workflow job whenever the task is a workflow or is split
(`submitter.py:443-465`), so its result is committed by the runner, and `runner.result()` and
`Submitter.__call__`'s check (`:503-513`) read it from the store as today. An outer leaf job is
handed out by `ready()` and committed by its executor. Both reads go through `Job.result()`, so
under a `PortableStore` they read as §3.3 describes for the Slurm adapter.

**Resume.** The runner has no durable state of its own; the store is the durable state. A resumed
run is a new `GraphRunner` over the same task and store. What it skips, precisely:
- A workflow job whose result is stored and acceptable is not expanded.
- A leaf job with a success record is completed in `ready()` through `read_succeeded`, which reads
  through `lookup` (`store.py:547-568`). `read_succeeded` is not part of the `ResultStore`
  protocol (`store.py:379-425`); `Submitter` finds it with `getattr` (`submitter.py:774`). This RFC
  adds it to the protocol as an optional method.
- A leaf job without a record is dispatched. This covers a read-only cache, a cache written before
  #929, and a slot whose record write failed. So does a job whose stored result is errored, or is
  from another context: `read_succeeded` returns `None` for errored and cross-context results.
  `Job.run` then checks the store under the lease (`job.py:415-424`), returns an acceptable result
  without running, and reruns an errored one.
- An executor that does not call `Job.run` gets no lease-time check. A runner built with
  `lookup_before_dispatch=True` calls `store.lookup` for every job without a record before handing
  it out, so such an executor is given only jobs with no acceptable result. `plan()` counts hits
  from records, and from lookups when that option is set.
- A gate reads its predicate's stored result and takes the same branch.
- Under a `PortableStore`, `read_succeeded` and `lookup` give way to `find(job)` (above), and a
  `Verify` is dispatched, not skipped.

### 3.2 The `Executor` protocol

```python
class Executor(Protocol):
    batches: ClassVar[bool]       # wants the jobs of a round together (arrays, batching, pool)
    checks_store: ClassVar[bool]  # runs jobs through Job.run, which checks the store under the lease
    inline: ClassVar[bool]        # runs each job to completion inside submit, in the caller's thread

    def bind(self, report: Callable[[Job, Outcome], None]) -> None:
        """Called once by the driver; `report` may be called from any thread."""
    def submit(self, jobs: Sequence[Job]) -> Handle: ...
    def cancel(self, handle: Handle) -> None:
        """Stop the jobs of `handle` not yet finished, as the run ends; they are not reported."""
    def close(self) -> None: ...
```

- **Outcomes are pushed.** Every job submitted is reported exactly once, through `report`, as a
  `Result`, `Failed` or `NotRun` (a job the worker itself cancelled is `NotRun`), unless its handle
  is cancelled as the run ends (below). The asynchronous driver turns each report into
  `runner.complete()` on its own loop (`loop.call_soon_threadsafe`). One `asyncio.Event` therefore
  waits across every executor of a run. The synchronous driver binds `runner.complete` itself, so
  an inline executor's report is applied before `submit` returns. The asynchronous driver closes
  the first draft's gap: it had a per-executor `wait` and a driver waiting across several.
- **`rerun`** is read from each job (`job.rerun`, §3.1), not passed per call, so `propagate_rerun`
  is kept.
- **`submit`** takes a sequence. An executor with `batches = False` is given one job per call. One
  with `batches = True` is given every job of a round that the router sent to it, in node order.
- **`cancel`** is called by the driver on every open handle when `fail_fast` stops a run, and when
  the driver itself is interrupted, as the `finally` at `submitter.py:751-756` does now. It is
  called only as the run ends, after `runner.close()`: the jobs of a cancelled handle are not
  reported, and each is recorded `"stopped"` where its workflow failed (§3.1). Cancelling a handle
  in the middle of a run is not supported.
- **A handle** is removed by the driver once all its jobs are reported.
- **Running a job.** The executor runs a job by calling `Job.run` (or `load_and_run` in another
  process, `job.py:723`), which takes the lease, checks the store under it and commits
  (`job.py:400-473`). An executor that runs jobs another way sets `checks_store = False`. It must
  then commit through the same store, or its results last only for the run. The runner should be
  built with `lookup_before_dispatch=True` (§3.1).
- **Not adopted:** `admit`/`release` of a plan's input values, `bind_epoch`, `fragment_size`, and
  reference-passing fragments. A pydra job carries its resolved inputs. A coordinator epoch is a
  fencing concept of a particular queue system (§5). A batching executor chunks its own
  submissions. A system whose executors pass references drives the runner from outside instead
  (§3.5).

**The drivers.** `Submitter` becomes a driver over one runner and its executors. There are two
drivers over the same `ready()`/`complete()`, because one `async` driver cannot keep what `debug`
does now.

A run whose executors are all inline (`debug`, the default) is driven by a synchronous loop, as
`expand_workflow` is now (`submitter.py:548-591`). No event loop runs while a task runs:
`Submitter.submit` calls `worker.run` directly (`:531`). A task may therefore call `asyncio.run`
or run a nested `Submitter` with an asynchronous worker (`run_until_complete`, `:529`), and a
`debug` run inside a notebook's running loop needs no `nest_asyncio`, as today. Each report is
applied before `submit` returns, so `runner.failed` is current when the next job is considered.

```python
def drive_inline(runner, executor):
    executor.bind(runner.complete)           # reports straight into the runner, same thread
    while not runner.done:
        rnd = runner.ready()
        audit(rnd.settled, rnd.unrunnable)
        for job in rnd.dispatch:
            executor.submit([job])           # runs the job; complete() has run on return
            if runner.failed and on_error == "fail_fast":
                raise runner.first_error     # the task's own exception object, as :579-580
        if not rnd.dispatch and not rnd.settled and not rnd.unrunnable:
            if rnd.retry_after is not None:
                time.sleep(rnd.retry_after)  # a workflow lease held by another process
            elif diagnosis := runner.stuck():
                raise RuntimeError(diagnosis)
    raise_entries(runner)                    # WorkflowError from runner.entries, as :757-759
```

Every other run is driven by an asynchronous loop. It owns the event loop as now (`get_open_loop`,
`:1400`, and `_own_loop`, `:323`); inside a running loop it behaves as today's asynchronous path.
An inline executor routed beside asynchronous ones runs on the helper thread of `_run_blocking`
(`:856-870`) and reports through `call_soon_threadsafe` like the others, as a synchronous worker
does beside asynchronous ones now.

```python
async def drive(runner, executors, router):
    loop, progressed = asyncio.get_running_loop(), asyncio.Event()
    def on_outcome(job, out):
        runner.complete(job, out); progressed.set()
    for ex in executors.values():
        ex.bind(lambda job, out: loop.call_soon_threadsafe(on_outcome, job, out))
    try:
        while not runner.done:
            rnd = runner.ready()
            audit(rnd.settled, rnd.unrunnable)
            for name, jobs in group_by(router, rnd.dispatch):
                open_handles.add(executors[name].submit(jobs))
            if rnd.settled or rnd.unrunnable:
                continue                     # their readers may be ready now
            if not rnd.dispatch and not open_handles and rnd.retry_after is None:
                if diagnosis := runner.stuck():
                    raise RuntimeError(diagnosis)
            try:                             # the next outcome, or the next lease attempt
                await asyncio.wait_for(progressed.wait(), rnd.retry_after)
            except TimeoutError:
                pass
            progressed.clear()
            if runner.failed and on_error == "fail_fast":
                break
    finally:
        for handle in open_handles:
            handle.executor.cancel(handle)
    raise_entries(runner)                    # including the first error after a fail_fast break
```

`Submitter.__call__` keeps its signature and return value (`submitter.py:402-514`), including the
implicit split workflow (`:443-465`). The router keeps its signature (`utils/routing.py:11`).

### 3.3 Today's workers become executors with no user-visible change

- **`InlineExecutor(worker)`, for `debug`** (`workers/debug.py:14-28`). `inline = True`. `submit`
  calls `worker.run(job)` in the caller's thread, as `Submitter.submit` does now
  (`submitter.py:531`), and reports before returning, straight into `runner.complete` under the
  synchronous driver (§3.2). Under `fail_fast` that driver re-raises the task's own exception
  object before submitting the next job, as `:579-580` does now. No event loop is running, so
  signal handlers, `ContextVar`s set by the caller, `pdb`, main-thread-only libraries, a nested
  `asyncio.run` and a notebook keep working, and no job runs after the first failure. The helper
  thread of `_run_blocking` (`:856-870`) is used only for a synchronous worker routed beside
  asynchronous ones, as now.
- **`WorkerExecutor(worker)`, for every asynchronous worker,** including third-party plugins found
  through `Worker.plugin` (`workers/base.py:65-95`). It schedules `worker.run(job)` per job on the
  driver's loop and reports when the coroutine ends:
  - **`cf`** (`workers/cf.py:77-126`) returns the `Result`, which is reported as is.
  - **`slurm` and `sge`** return `True`, not a `Result` (`workers/slurm.py:263`,
    `workers/sge.py:387`, `:419`). The `Result` exists only in the store. The adapter reads it with
    `job.result()`. The file may not yet be visible on the submitting host through NFS attribute
    caching. The adapter then retries with backoff up to `visibility_timeout`, by default today's
    eleven seconds (`submitter.py:628-634`). Only after that does it report `Failed` with today's
    diagnosis text. The tolerance moves here because only a store-reading adapter needs it.
  - **Under a `PortableStore`** `job.result()` (`job.py:617-624` reads through `lookup` today)
    reads by `job.committed` when set, otherwise by `<work dir>/_committed.json`, and when that is
    absent after the visibility retry, by `store.read` of the entry at the job's own address. Only
    when that also finds nothing does the adapter report `Failed`, naming the work directory (RFC
    0003 §5.4, §7.2). A job whose outputs were not stored (`stored=False`) is reported as its
    `Result` and its readers run. The same `Job.result()` serves `runner.result()` (§3.1) and the
    final read of `Submitter.__call__` (`submitter.py:503-513`).
  - `batches = False`, except as below.
- **`slurm`** gains `submit_many(jobs)`; `WorkerExecutor` sets `batches = True` for a worker that
  has it. The tick-based grouping (`workers/slurm.py:329-367`) is replaced by the round it is given.
  The array key `(name, resources, cache_root, rerun)` (`:339`) is kept. Before flattening (R6) a
  round comes from one workflow, so names do not repeat within it. After R6 the key adds the
  workflow path, because node names repeat across nested workflows. `_submit_array` (`:369`),
  `max_array_size` (`:74`), the eligibility rules (`:311-327`) and polling (`:423-536`) are
  unchanged.
- **`sge`**: the same, replacing the `collect_jobs_delay` sleep (`workers/sge.py:278`).
  `max_job_array_length` keeps its meaning.
- A worker without `submit_many` keeps per-job submission.

An array can be composed differently: it holds the jobs of one node released in the same round,
where before it held those that reached the worker in the same tick. For a split node whose elements
are released together the two are the same set.

### 3.4 Caching, identity, the lease and the success record

| Concern | Runner | Executor |
|---|---|---|
| Identity | computes `job.checksum` once in the submitting process (`job.py:237-246`), through `__checksum__` or `checksum=` (K2, `compose/base/task.py:483-508`) or the declared `version` (K1), and the context once (`job.py:249-262`) | never rehashes: checksum and context travel with the job (`job.py:192-206`); under a `PortableStore` so do `attempt` and `verify`, and the context is the identity's lookup context (RFC 0003 §4, §7.1) |
| Gate and absence | evaluated first, never keyed, never committed (§2.3(b)) | never sees a gated-off or propagated-absent job |
| Hit before dispatch | `ready()`, through `read_succeeded` (`store.py:547-568`), and through `lookup` when `lookup_before_dispatch`; `find(job)` in their place when the store has it (§3.1) | — |
| Hit under the lease | — | `Job.run` checks the store after taking the lease (`job.py:415-424`) |
| Lease | workflow jobs (§3.1) | leaf jobs, inside `Job.run` (#924 `DirectoryLease`, #928) |
| Commit and success record | workflow jobs: `store.commit`, record written last and only while the lease is held (`store.py:587-620`); withdrawn before re-expansion (`job.py:499`) | leaf jobs: the same calls inside `Job.run` (`job.py:427`, `:459`) |
| Other store writes | — | Slurm requeue removes the job's lease file (`workers/slurm.py:252`) |
| Reuse policy | through `lookup(checksum, context, task)` (`store.py:389-404`) | the same, under the lease |
| Provenance (J1, restated) | `Round.settled` and the audit hook: `reused` for stored and shared jobs, `absent` for gated and propagated ones | `executed` before `commit` |

- So the rule is: **leaf jobs, the executor writes; workflow jobs, the runner writes.** The lease
  (#924, #928) and success-record (#929) code is used unchanged on both sides.
- A `ResultStore` is the only place the two sides meet on disk.
- **A hit served in `ready()` passes only the store's own rules.** No executor sees it. A project
  that must refuse some hits at serve time, for example on licence grounds, must apply the refusal
  in its store's `lookup` or `ReusePolicy.accept`. `read_succeeded` reads through `lookup`, so the
  refusal then applies there too.

### 3.5 Driving the runner from outside

A system that runs jobs its own way, for example by passing references rather than values, uses
`GraphRunner` directly, without `Submitter` or `Executor`:

```python
runner = GraphRunner(task, store, on_error="raise_at_end", lookup_before_dispatch=True)
while not runner.done:
    rnd = runner.ready()
    record(rnd.settled, rnd.unrunnable, rnd.absent_nodes, rnd.loops)  # ...; loops ended
    for job in rnd.dispatch:
        send(job, runner.upstream(job))          # which upstream jobs fed each input
    if rnd.settled or rnd.unrunnable or rnd.absent_nodes or rnd.loops:
        continue                                 # their readers may be ready now
    for job, outcome in receive(timeout=rnd.retry_after):  # returns empty on timeout
        runner.complete(job, outcome)
```

What such a driver must and need not supply:
- **Outputs may be references,** except where the runner reads values. A gate's predicate must
  resolve to a `bool` or an `Absent`. Absence must be reported as pydra's `Absent`, not as a
  reference to one. A value that a downstream splitter splits over must be a real sequence; a
  reference there is refused with a `TypeError` naming the node and the field. The runner also
  resolves each reader's inputs into its task, which coerces them to the declared types, so for now
  every port that carries a reference, output or input, must be typed `Any`; a reference reaching a
  typed port is refused by the type check with an error naming the field. A reference marker that
  type coercion accepts for any declared type is a follow-up.
- **Every settled job is visible** in `Round.settled`, with how and, for absences, the cause, and
  every element blocked by a failure in `Round.unrunnable`, with the upstream nodes that blocked
  it. A node absent as a whole has no job; it is reported once in `Round.absent_nodes`, with its
  `Absent` and the node it inherits from, so following `inherits` from each entry rebuilds every
  absent subgraph from the rounds alone. A driver can therefore log every node as run, reused,
  typed-absent, gated or blocked without the audit hook. `runner.done` stays false while any such
  record is unreported (a twin shared by the last `complete()` is settled after every node is
  done), so the loop above sees every one. A round with only absent nodes, or only loops that
  ended, is progress, as one with only settled jobs is: the driver calls `ready()` again. Each round
  of a loop is an ordinary job, and a loop that ends is reported once in `Round.loops`.
- **It must not block without a bound.** `receive` waits at most `retry_after` when that is set,
  because a workflow job waiting for its lease is advanced only by a later `ready()` (§3.1). A
  driver with nothing in flight and `retry_after` set is waiting, not stuck; it calls `stuck()`
  only when `retry_after` is `None`.
- **Absence reaches supplied keys, transitively.** A driver that supplies checksums has two
  choices, and needs one. Its tasks may declare themselves absent-aware (§2.3(a)): the hook
  receives the absence triples, folds them into its own key, and gets no suffix, so the key keeps
  whatever form the driver gives its keys. This is optional. Otherwise the driver uses the suffixed
  `job.checksum` as it is: the reference it returns for a job carries the whole value, and a
  downstream supplied key that names an upstream output is built from it, not from the upstream's
  key before the suffix. pydra puts no constraint on the form of a supplied checksum beyond one
  path component, and a consumer may re-key the suffixed value into its own form. A key built from
  unsuffixed upstream keys of a task that is not absent-aware does not see an accepted or dropped
  `Absent` two levels down: a report read from a gather would be served from the run in which
  record 7 was present.
- **Infrastructure faults and held queues** are `NotRun(held=True)`. They are not errors, readers
  stay blocked, and the run ends incomplete and resumable. Content failures are `Failed`, or an
  errored `Result`. The mapping, per job:

  | What happened to the job | Outcome |
  |---|---|
  | its content failed and the driver's retries are exhausted | `Failed` (or an errored `Result`) |
  | held by its environment or queue | `NotRun(held=True)`, for each job held |
  | refused by a policy, such as a licence | `Failed`, for each job refused; never an exception raised out of the driver loop |
  | being re-placed after a resource or infrastructure fault | no outcome yet; the job is still in flight |

  A `Failed` makes that job's readers unrunnable and leaves its siblings' readers alone. A run
  whose only remaining jobs are `NotRun` is `done`, lists them in `not_run`, and under `Submitter`
  raises `RunIncomplete`.
- **Its store** is a `ResultStore` adapter over the driver's own store. The runner commits workflow
  jobs to it (§3.1). If the adapter is not durable, workflow results last only for the run, and a
  resumed run re-expands them.
- **What it forwards with a job.** If its store is a `PortableStore`, `send` carries `job.attempt`
  and `job.verify` with the checksum and context, and the `Result` it reports carries `committed`
  (RFC 0003 §5.4, §7.1, §7.2). A job settled by `find` in `ready()` is never sent.

## 4. Migration

### 4.1 Compatibility

- **Unchanged:** `Submitter(...)` arguments and `__call__`; `Worker` and every plugin;
  `PickleStore`; checksums; the cache layout; `WorkflowError`, `errors` and `entries`; the `debug`
  default; `on_error` defaults; error semantics under `debug`, including the caller's thread and no
  job after the first failure (§3.3).
- **Named behaviour changes:** `max_concurrent` counts the whole run rather than each nested
  workflow (R6) and bounds only the submissions of scheduler workers, no longer local workers or
  warm pools (R7); equal-checksum jobs in different nested workflows run once (R6).
- **New and opt-in:** `GraphRunner`, `Round`, `Unrunnable`, `Outcome`, `Executor`, `Lease.try_take`,
  `ResultStore.read_succeeded` (optional), `RunIncomplete`, `Absent`, `absent=`, `when=`/`unless=`,
  `select(n)`, `workflow.loop`, `Round.loops`/`LoopClosed`, `PlanNode.rounds`/`max_rounds` and
  the `"looping"` plan state.
- **Changed internals:** `Submitter.expand_workflow`, `expand_workflow_async`,
  `get_runnable_tasks`, `fetch_finished` and `NodeExecution` move into `pydra.engine.runner`.
  `compose/workflow.py:388-394` calls the runner instead.

### 4.2 Deprecation

- `Submitter.expand_workflow`, `expand_workflow_async` and `get_runnable_tasks` stay for one alpha
  as wrappers that drive a `GraphRunner`, with a `DeprecationWarning`, then are removed.
- `NodeExecution` keeps its name in `pydra.engine.runner` and is re-exported from
  `pydra.engine.submitter` for one alpha.
- No change to a `Worker` subclass is required at any point. `submit_many` is optional.

### 4.3 Delivery

The hard steps are R6 (flattening, with workflow-job commits moving into the runner), E2 (partial
`State`) and R10b (the gate's place in node inputs, state and edges). The others are refactors or
additions behind them.

| PR | Contents | Depends on | Behaviour |
|---|---|---|---|
| R1 | extract `GraphRunner` (`ready`, `complete`, `done`, `stuck`) from `expand_workflow_async` and `NodeExecution`, one runner per workflow job, driven by `Job.run_async` as now | — | none; existing suite unchanged |
| R2 | the two drivers over one runner: synchronous for all-inline runs, asynchronous otherwise; `InlineExecutor` for `debug`; `expand_workflow` becomes a wrapper | R1 | none; `debug` keeps the caller's thread, no running loop, and `fail_fast` order |
| R3 | `Executor` protocol (`bind`, `submit`, `cancel`, `close`), `WorkerExecutor` with the store read and visibility retry for workers that return `True`; the router dispatches to executors | R2 | none |
| R4 | reported completion: `complete()` holds the result on the job, with `Result.committed` when present; `update_status` stops polling dispatched jobs; the visibility retry leaves the loop for the adapter | R3 | none |
| R5 | `submit_many` for Slurm and SGE; tick and sleep grouping removed | R3 | array composition per round (§3.3) |
| R6 | flattening: one runner per call; the runner leases, checks, expands and commits workflow jobs; `Lease.try_take` and `Round.retry_after`; array key gains the workflow path; the workflow-job steps take their `PortableStore` form when RFC 0003 P4 and P5 are in | R4, R5 | named changes (§4.1); tests updated for them |
| R7 | driver model: `Round.settled`, `Round.unrunnable`, `NotRun`/`RunIncomplete`, `upstream()`, `lookup_before_dispatch`, `read_succeeded` in the protocol; `job.attempt` on handed-out jobs, and `find(job)` with `job.verify` when the store has `find` | R4 | opt-in |
| R8 | `plan()` (subsumes J2) | R6, F2, B2 | opt-in |
| E2 | partial `State` (0001 §3.1 step 2): per-element release of nested fan-out, `state_key`, the `"expansion"` phase and `Unrunnable.key`/`block`, including an `Absent` splitter input per element | R1 | 0001's; barrier kept for the six shapes of §2.2, narrowed by the amendment of 2026-12-09; corrects the ragged, empty, combined-source, mixed-scalar and static-combine cases (#945), whose checksums change; the `test_readiness` resplit and bad-input tests change expectations to keys |
| R10a | `Absent`: hashing, `absent=` with its defaults, propagation at release, coercion, `WorkflowOutputs`, the absence suffix for supplied checksums and unhashed fields; whole-node absence for a splitter input; after E2, per-element absence of a splitter input (no elements in that element's sub-state, an absent group read as the `Absent`, downstream partial combines form the absent group, a barrier path reads an empty sub-state and raises `AbsentGroupError` where a combine would keep an absent group). A single value that is an `Absent` propagates under `"drop"` (it has no elements to drop); a combined read of a wholly absent node is that `Absent`, so `"drop"` gives an empty list. A whole-value `Absent` has element index -1 in its triple | R6, E2 | opt-in |
| R10b | `when=`/`unless=`: node inputs, upstream states, lazy reads and edges; the precedence rule, with the gate read before data inputs are resolved; `Settled(how="gated")`, the gated-job identity and `PlanNode.gated`; a `bool` or an `Any`-typed lazy gate checked when read; `select(n)` (`pydra.compose.select`, a callable module, as `pydra.compose` is a namespace package; `from pydra.compose.select import select` also works) | R10a | opt-in |
| R11 | `workflow.loop` as a runtime while-loop: a `LoopTask` whose frame the runner grows one round at a time; `carry=`, `index=`, optional `max_rounds`; outputs `rounds`, `converged`, `stopped`; the cycle stop; a two-round memory window; `Round.loops`, `PlanNode.rounds`/`max_rounds` and state `"looping"`; `GraphRunner.done` waits for an open loop on an unowned root | R6, R10b, E2 | opt-in |

RFC 0003's P8 depends on R4, which passes `Result.committed` through. Its P4 changes how
`Job.result()` reads (§3.3), which the R3 adapter uses unchanged. The `find` and `attempt` parts of
R7 and the `PortableStore` form in R6 can land with or after RFC 0003 P5 and P4; with a
`PickleStore` they are inert. RFC 0003's P4 defines `work_dir` and `attempt`; R7 assigns `attempt`
in `ready()`. Whichever lands first uses the rule of §3.1 ("Under a `PortableStore`:
`job.attempt`"): before R7 the submitter's expansion loop gives the attempt at hand-out, and to
workflow and outer jobs as stated there.

R5 no longer depends on #929, which has merged; the first draft listed it because arrays and the
success-record read changed the same dispatch code. Each PR has tests on `debug` and `cf`, and on
Slurm where relevant. Only R5, R6 and E2 change any existing test expectation, and only for the
behaviours named.

## 5. Open questions for maintainers

- Is `pydra.engine.runner.GraphRunner` the right public home? Should `ready`/`complete` be public
  API in 1.0, or provisional until R10b?
- Should a `Worker` gain `submit_many` directly, or should batching executors have a separate base
  class?
- Is the empty-split idiom enough for routing after E2? If so, ship R10a (`Absent`) and drop R10b
  and R11.
- **Gate precedence.** Is "gate, then absence, then store, then sharing" acceptable, with gated and
  propagated absences never committed? The alternative is to key the gate into identity, at the
  cost of one result in two slots.
- **Who commits a workflow job.** Should the runner take the workflow lease at all after
  flattening, or should workflow jobs be committed without a lease? Their result is a function of
  results that are themselves leased. Today the workflow lease serialises two submitters of the same
  workflow on a shared cache.
- **`Absent` in checksums.** Is hashing `cause` and not `source` right? Is a free-text `cause`
  enough, or should pydra fix a small vocabulary?
- **`absent=` defaults.** `"propagate"` for single values and `"accept"` for combined values: one
  default or two?
- **Where a synchronous executor runs.** Inline in the caller's thread for `debug` (proposed), and on
  the helper thread for a synchronous worker beside asynchronous ones: is that split right?
- **Store visibility.** Is moving the eleven-second tolerance into the adapter, as a
  `visibility_timeout`, acceptable, and what should its default be on NFS?
- **What `ready()` reports.** Is `Round.settled` enough for external drivers, or should settled jobs
  also go through a callback?
- **A not-run outcome.** Is `NotRun(held=...)` with `RunIncomplete` the right shape for
  cancellation and infrastructure holds, and should `retry(job)` be public?
- Does a run identity (an epoch passed to executors, so that a restarted coordinator can fence the
  old one's jobs) belong in the `Executor` protocol, or in the pool plugin (I)?
- Should `select` live in pydra or in a downstream package? (`workflow.loop` needs the runner, so it lives in pydra.)
- Should the deprecated `Submitter` methods be kept for one alpha, or removed in R2, given the 1.0
  alpha status?


## Amendment (2026-11-24): absent modes and the loop's per-call bound

**Section 2.3, absent modes (owner decision D2).** An input field's ``absent=`` is one of:

- ``"propagate"`` (the default, for a single and a combined read alike): the element completes
  absent; the function is not called.
- ``"accept"`` (opt-in): the value is passed as resolved, ``Absent`` included.
- ``"drop"``: a combined value is passed without its absent elements.
- ``"fill"`` with ``fill=<value>``: each ``Absent`` is replaced with the value, and its
  ``(field, element, cause)`` triple always enters the job's absence suffix, so a filled run is
  keyed apart from a run that read the same value for real.

An ``Absent`` left inside the value of a field that does not declare ``accept`` (for example a
single read of a list that holds one) is a resolution error of that element,
``AbsentNotAccepted``; it never reaches the function. This replaces the earlier default under
which a combined read accepted ``Absent``.

**Section 2.3(d), ``max_advances``.** ``GraphRunner(max_advances=)`` (default
``pydra.engine.loop.MAX_ADVANCES`` = 64) bounds the rounds each loop adds during one ``ready``
call. 64 keeps a store replay of a loop to a few driver round trips while every call still hands
control back to the driver within a bounded amount of work; a site with very cheap rounds may raise
it, one whose driver must stay responsive may lower it.

**Records of absent nodes and closed loops.** `AbsentNode` and `LoopClosed` (§3.1) carry
`path`, the workflow jobs that hold the node or the loop as an `ElementPath` (amendment of
2026-12-09).


## Amendment (2026-11-25): bounded work per call, recorded errors, declared capabilities

**Work per `ready` call.** A pass walks each graph from the first node not done (a cursor
reset when the node order changes or a job is retried) up to the first node whose
predecessors include one not started; the progress test reads the same window. A pass walks
only frames not finished, and a released lease clears only the frames waiting on one. A chain
of N stored jobs therefore costs O(N) node looks, not O(N^2).

**Recorded errors.** A worker records the qualified type of a failure, and the exception
itself when it pickles, beside the traceback. The runner reads that exception back; otherwise
it reports a `RecordedError` carrying the type's name. The traceback text is never parsed.

**Executor capabilities.** A worker declares `batches` and `reports_done`; the executor reads
them instead of inspecting signatures. A round refused for one group (an SGE job asking for
more threads than `max_threads`) fails only that group's jobs.

**Absent values.** A `TypeParser` refuses an `Absent` unless built with `accepts_absent=True`
(a field that accepts one, and output reads).

## Amendment (2026-11-25, rev. 5): progress as a count, declared contracts, dead keywords

**Progress.** `GraphRunner.ready` repeats its pass until a pass hands out a job or changes nothing.
It compares a count of changes (`pydra.engine.progress`), not a snapshot of the graph: the node
tables, a node's mode and partial state, a partial node's version and seal, a frame's state, a
loop's rounds and stop, and the runner's handed, checked and reading sets count each change in the
thread that makes it. A runner is driven from one thread.

**Contracts are declared.** The `Executor` protocol declares `serial` (whether the driver feeds it
one job at a time under `fail_fast`); `Outcome` includes None (a worker that returns no result);
`Worker.place(jobs)` answers `plan` (None: no placement). No runner, driver or executor code asks
for a member with `getattr`/`hasattr`; a lint test (`test_no_capability_probes`) lists the probes
that remain on foreign objects, each with its reason.

**Keywords arrive with their behaviour.** `GraphRunner(lookup_before_dispatch=)`, `Round.settled`
and `Round.unrunnable` arrive with the driver model (R7), `Round.retry_after` with flattening (R6);
`Settled.how` gains `"absent"` and `"gated"` with R10a and R10b. `GraphRunner(environment=,
hooks=)` and the drivers' `audit=` are gone: each job takes them from its node and submitter.

**Recorded errors.** A worker records the exception pickled on its own beside the traceback; a
reader that cannot unpickle it (its class is not importable there) gets a `RecordedError` naming
the type, and the rest of the record is still read.

## Amendment (2026-12-09): pairing by state key, element paths, lookups of named outputs and the planned hits

**Axes (§2.2).** An axis is what a final path of a node's state indexes: the upstream output an
inner input splits, named `<source>.<field>[]`, or a split field. The paths that a node ties with
`.` form one axis: those of its own splitter's zips and those of each upstream node it reaches,
static zips included. A node that zips two lists therefore holds them as one axis, and a node that
multiplies them holds two.

**Keyed zips (§2.2, §4.3 E2).** A scalar splitter whose operands are all upstream-state terms, none
of them a source of the node's inner inputs, is a keyed zip when one operand, the carrier, holds
every axis of the others, and no operand that holds the carrier's axes holds them in another order.
The splitter is rewritten to the carrier. The node has the carrier's elements, and each other
operand is aligned: each element reads it at the projection of the element's key onto its axes,
which is the same element, its record's element, or its group. A static aligned upstream is looked
up in an index built once per node. An aligned upstream is not a source of blocks, and a non-split
input read from it is not shape (5). A node that reads an aligned upstream whose axes it does not
hold exactly once records a `PydraStateError` resolution entry and has no job. A scalar splitter
with no carrier keeps the classification and the error it had before: an operand that holds an axis
twice, an operand that holds an axis the carrier does not, two operands that hold the same axes in
other orders, and an operand that ties two axes against one that multiplies them, in either order.
So shapes (1), (2) and (5) are narrowed to what has no carrier.

- A failed or unrunnable aligned element makes only the elements that read it unrunnable. An
  absent aligned element reaches the element that reads it under that reader's `absent=` mode
  (§2.3(a)). The runner's failure rule is unchanged: an aligned key exists only on axes the carrier
  holds, and the carrier depends on the same sources.
- A combiner that names a field of an aligned upstream matches no path of the node, so the node
  stays a barrier (shape 6), with the output it had before.
- Shape (2) on rectangular data (`("_B1", "_B2")` over two element nodes of one split) is now
  partial. Its elements, their order, values, checksums and `state_index` are unchanged; its jobs
  carry `state_key`, are released per element, and are labelled by key. A splitter that multiplies
  is unchanged, including one over two sibling nodes of one split.

**Pairing upstream states with one field (§2.2, 0001 §3.1 step 2).** A scalar splitter of
upstream-state terms and exactly one field of the node, `("_U", "x")` or `("_U", "_V", "x")`, was
refused at construction. `State` now rewrites it to the field and records the upstream nodes in
`State.aligned`. The field is the carrier and the upstream nodes are aligned, as in a keyed zip, so
each item of an inner split reads its record's element, the same item of another node, or another
output of the field's own source. A tuple of upstream states with more than one field, or with a
nested group, raises `PydraStateError`. A node with `State.aligned` is never a barrier, which would
drop the pairing. It records a `PydraStateError` resolution entry, with no job, when the field does
not split an upstream output, when the field's items do not hold the axes of an aligned upstream,
when an operand ties axes the field holds apart, and for any shape that would otherwise be a barrier.

**Inner splits count each upstream element's items (pydra#1140).** The legacy `State` paired an
inner input's items with their upstream elements as if every element held `shape[-1]` items. It
now counts the items of each upstream element, flattened to the input's container dimension. These
results change on every path that uses the legacy `State`, the barrier among them:
- on ragged values, the items that were dropped now run;
- with `container_ndim` above 1, the items of every upstream element after the first, which were
  dropped even on rectangular values, now run; barrier shape (3)'s output now holds every item;
- an upstream element that is not a list pairs with its own element, where it was paired with
  element 0;
- a zip of two inner inputs whose counts per upstream element differ raises `ValueError` ("do not
  have same shape"), where it returned a truncated zip;
- an inner input and a field of the node's own take their shape from one rule: the nested shape
  when the values are rectangular (every element holds the same number of items), else the item
  count of each element, so two ragged inputs of equal total but different counts do not pair. A
  zip of the two pairs as
  before on rectangular values, pairs on ragged values whose counts match, and raises `ValueError`
  when they differ;
- a ragged field of the node's own, with `container_ndim` above 1, splits every item, where it split
  only as many items as it has elements; its zip with a field of one item per element raises
  `ValueError`, where it paired the first items.

An inner split over an upstream with a partial combiner is unchanged on rectangular values. On
ragged values the legacy `State` gives a different number of items than before, and its pairing is
wrong both before and after. The partial path is unaffected: it gives such a node the correct items.

**`upstream(job)` (§3.1).** An aligned input lists the upstream element it read at the
element's projected key, with its state index or key, or each element of the group it read.

**Element paths (§3.1, §3.5).** `ElementPath = tuple[tuple[str, int | tuple | None], ...]` names
the workflow jobs that hold a job or a node, outermost first, each as `(name, element)`: its
`state_key` on a partial node, else its `state_index`, None when it is not split.
- `Job.workflow_elements` is set beside `workflow_path`.
- `JobErrorEntry`, `Unrunnable`, `AbsentNode` and `LoopClosed` carry `path: ElementPath = ()`.
  `LoopClosed.path` names the loop's own job last, and is `()` for the runner's own task.
- `PlanNode.element_path`: for a `looping`, `waiting` or `deferred` workflow job's own entry, that
  job is last. `PlanNode.path` stays the string.
- `JobErrorEntry.reported` is true only for an entry `complete()` records from the driver's
  `Failed` or errored `Result`.
- `GraphRunner.all_entries` gives the entries of every frame, the root's and each nested workflow
  job's, in the order of failure. `entries` stays the root frame's.
- A nested workflow job that fails because its own nodes errored is recorded with phase `"nodes"`,
  where it was `"run"`. Each node's error has an entry of its own.

The string fields stay. What changes for a reader: a filter on `phase == "run"` no longer sees
those entries; `Unrunnable`, `AbsentNode` and `LoopClosed` compare equal only with the same `path`;
a `JobErrorEntry` unpickled from an earlier version (inside `RunIncomplete` or `WorkflowError`) has
neither `path` nor `reported`.

**Lookups of named outputs (§3.1).** `find_before_dispatch(store, job, lookup, outputs=None)` passes
`outputs` to `find`, so a hit holds those outputs alone (RFC 0003 §7.1 and its amendment of
2026-12-09). The runner's own store check reads whole; the keyword is for a caller that settles
jobs by reference.

**`PlanNode.expected_hits` (§3.1, RFC 0005 §7.4).** `plan()` counts what `ready()` would settle.
Without `lookup_before_dispatch` only the jobs whose own address is `present` (one `lstat` each) are
given to the store's `expected_hits`; with it, every formable job is. A `PortableStore` counts the
jobs its `verdict` answers `SERVE` for (RFC 0003 §7.1): an entry of another context or of a
read-only root counts without `lookup_before_dispatch` only for a job whose own address is
`present`, since `verdict` and `find` judge every candidate of such a job, and an entry the hook
verifies, refuses or replaces never counts. A corrupt entry judged `SERVE` counts, since `verdict` reads only
`context.json`. The cost for a job that reaches `verdict` is one listing of its checksum directory
and one `context.json` read per candidate. An error of the reuse hook, or `StoreUnavailable` from
the store's own root, propagates out of `plan()`; `ready()` logs the same error and dispatches the
job. `PickleStore` is unchanged.

**Moving a job (§3.5).** `Job.on(submitter, *, task=None, name=None, resources=None)` is the same
job under another submitter and its store: its record, checksum, absence triples, element,
`workflow_path`, `workflow_elements`, environment and resolved reference are carried and never
rebuilt or resolved again, and its lookup context is the new store's. A `task` that gives another
record is refused (`ValueError`). It is for the coordinator side: the job takes the given
submitter's resident set. A worker rebuilds a job it receives as JSON with `worker_job` (RFC 0005
§5.2).

## Amendment (2026-12-09, rev. 9): lazy fields inside list, tuple and dict inputs

**Entries (§2.3(c), §3.1).** A lazy field inside the list, tuple or dict value of a node input, at
any depth of lists, tuples and dict values, is a read like a direct lazy input, named in the node's
state by its entry key `<field>[<leaf position>]` (`Node.entries`). Before, the graph formed edges
only from direct `LazyOutField` values and the runner resolved only direct lazy fields, so
`Join(vs=[b.out, a.out])` could run before `b` and received the lazy field objects.
- The workflow graph adds an edge from each entry's node, and each element waits on the upstream
  elements its entries read.
- Element `k` reads each entry at its state index and rebuilds the container with its types and
  order kept. Its task, value and checksum equal the literal form, `Join(vs=[b[k], a[k]])`.
- `TypeParser` checks each entry against the type of its position. `upstream(job)` lists an
  entry's upstream jobs under its field. `Task._check_resolved` and `workflow_nodes` see entries.

**State.** Each distinct split node an entry reads adds its upstream state term, as a direct read
does. The terms join as one scalar group, of every split node the node reads, directly or in a
value, and never as an outer product: a container's entries have no field names, so no splitter
could undo one. Elements pair by state key under the keyed zip (§2.2, revision 8), and tied axes
form one compound axis. An unsplit or fully combined upstream is read whole by every element. The
explicit `.split(("_b", "_a"))` means the same. The node's own splitter composes with the group as
it does with direct reads, and a `.combine` over the shared axis works as it does for them. Two
siblings of one split therefore give one element per record, where two direct reads multiply.

**Refusals.** `LazyContainerError` (a `TypeError`) is raised when the node is added or the input is
set, for a lazy field inside another list, tuple, deque or mapping type (subclasses such as
`namedtuple`, `OrderedDict` and `StateArray` included) and for one inside the values of a split
field. Sets and dict keys cannot hold a lazy field, which is unhashable. Objects of other types are
not searched. A node whose entries read upstream nodes with no carrier (none holds every axis of
the others) records a `PydraStateError` resolution entry and has no job, as G-23 does. So does a
static node whose entries read one upstream at a projection of another's elements (one holds fewer
axes): only a partial node reads at a projection.

**Absent and errors (§2.3(a)).** One path settles every value read under its field's `absent=`
mode. An entry is an element of the field's value: a wholly absent entry is propagated, accepted,
filled, or dropped from its container, and the absent elements of a combined entry follow the mode
element-wise, as a combined direct read's do. An `Absent` or an error stays in its own element: an
errored upstream element makes only the matching element unrunnable. An accepted, filled or dropped
element is recorded at its position in the field's value with each combined entry counted as its
elements. A gated-off node reads no entry.

## Amendment (2026-12-09, rev. 10): a combiner groups a split field

**Fan-out and gather (§2.1).** A combiner removes the axis of a split field, or, with
`combine(field, by={field: positions})`, replaces it by a coarser axis whose elements are groups:
`positions[i]` is the group of element `i`, integers in which every value `0..n-1` occurs. The axis
of the field, with every field tied to it, is replaced at its place in the splitter; other combined
fields are removed as before. The node's own elements, their order, `state_index`, `state_key` and
checksums are unchanged: grouping changes only what readers see. A group lists its members in state
order (ascending state index on a static node, ascending element key on a partial node). The caller
chooses the group order; pydra sorts nothing and compares no key values. A key of `by` is spelled as
a combiner name is: an own field, an upstream field (`"rec.row"`), or a group axis, to group groups.

**Axes (§2.2, the amendment of 2026-12-09).** A group axis is a third kind of axis, beside a split
field and `<source>.<field>[]`. It is named `group_axis(field, positions)`,
`"<field>@<digest of positions>"`, so two nodes that group one field by equal positions hold the
same axis, whoever wrote them, and unequal positions give different axes. `State.groupings` maps
each group axis a node or an upstream state holds to its `Grouping`; an axis's lineage is the chain
from a group axis to the field it groups, through that map. To every reader a group axis is an
ordinary split field: it can be read per group, combined, grouped again, or split below.

**Keyed zips (§2.2).** Operands on one grouping hold one axis and pair by key. A scalar splitter
whose operands hold different axes of one lineage (a group axis and the field it groups, or two
groupings of one field) has no positional pairing and is refused (`PydraStateError`, a resolution
entry of the node with no job), on the static and the partial path: when the counts match, as with
one record per group, a positional zip would pair a group with the wrong record. A node that reads
its group's value per record (projection through the positions) is not built. A static and a
partial node that hold equal axes pair whichever is written first: the partial one is the carrier.

**E2 as implemented (§2.2).** A grouped combiner on a partial node keeps the group path (the grouped
path with the field replaced by its group axis) among its group paths. Every coordinate map of the
node that fixes a grouped path also fixes its group path, so blocks, failed blocks and absent
sub-states carry their group. A group closes when its members' sources can produce no more members,
so its reader runs as soon as that group's records have finished. A failed block that fixes a
grouped path fails its group, whose reader reports it. Shape (6) is unchanged. `by` on an inner
field of the node, or on an axis an upstream node splits from an upstream output, and positions
whose length differs from the axis's element count, are node errors (`PydraStateError`).

**Absent (§2.3(a)).** A grouped group covers its members' elements, and the existing rule applies:
a group whose every member sub-state gave an `Absent` reads as that `Absent`, a mixed group holds
its present members, and an absent member element is an item of the group under the reader's
`absent=` mode. A failed or unrunnable member makes only its group's reader unrunnable.

**`upstream(job)` (§3.1).** A read of a group lists its members in state order.

**Compatibility (§4.1).** Without `by` nothing changes. The task hash includes `_group_by` only
when it is set, so the checksum of every task and workflow that does not write `by` is unchanged;
a workflow that writes it has a new checksum, and different positions give different checksums.
Job checksums do not include it.

**Delivery (§4.3).** G-29, after E2: A, `combine(..., by=)` on the static `State`, the task hash,
the lineage rule, one `State` constructor for a node and a top-level task, and a node error for
`by` on a partial node; B, the grouped combiner on a partial node.
