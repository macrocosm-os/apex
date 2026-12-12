"""Running a counted oracle outside the submission's address space.

The exploit this closes was found on `discrete_log_search` and is general to every
competition scored by "operations the submission spent". If the thing doing the counting
lives in the same process as the submission, the submission owns it: it reads the
private attributes, recovers whatever the oracle was hiding, computes the answer off the
books and is charged nothing. On `discrete_log_search` that submission scored a perfect
1.000 against the honest baseline's 0.500.

No amount of in-process hardening fixes it. Name mangling, closures, `__slots__`,
property getters, a C extension — every one of them lives in a process the submission
can introspect, and `gc.get_objects()` alone defeats all of them. The measured resource
has to live where the submission cannot reach it, which means another process.

## Where the boundary goes

The obvious design puts the *submission* in the child. This module puts the *oracle*
there instead, and that choice is deliberate:

* Every solver keeps working unchanged — closures, lambdas, the audit's degenerate
  probes, a submission loaded from a path by `importlib`. None of them are picklable,
  and all of them would have had to be re-plumbed to cross a process boundary.
* There is one code path, not two. An isolation mechanism that the audit exercises
  through a different route than production is an isolation mechanism that rots.

The submission still runs in the referee's process. What it no longer has is anything
worth finding there.

## The counter lives in the child as well, and this is not optional

A first cut at this module counted operations in the parent. That is wrong for the same
reason the original oracle was wrong: the parent *is* the submission's process, so the
counter object is reachable, and so is the pipe. Anything the referee can send down that
pipe, the submission can send too — a privileged "is this the answer?" verb becomes a
free guess, and a parent-side `reset` becomes a free score.

So the child owns a **monotonic** counter and every verb that touches the group is
charged there. The only thing the parent asks for is the running total, which is
read-only and idempotent: a submission that reads it, or calls it a thousand times,
changes nothing. The referee brackets the solve with two reads and the difference is the
score.

## Sealing, which is what makes the count un-resettable

A monotonic counter is not enough on its own. The referee has to ask "how many, and is
this answer right?", and whatever verb answers that is a verb the submission can send
too — so a free verification becomes a free guess, and a reset becomes a free score.

`seal` closes both. It is **one shot**: the first call freezes the operation count,
answers the verification question once, and puts the child into a state where every
counted verb is refused. Later calls return the stored answer unchanged.

The reason this is safe rather than merely awkward is that sealing early is
self-defeating. A submission that seals before it has solved the instance freezes its
count at that moment and then cannot perform another group operation — and without the
oracle there is no other way to touch the group, because the modulus is in this process
and not in its own. The only way to seal a correct answer cheaply is to have found it
cheaply, which is the thing the competition is trying to pay for.

## Secrets are derived in the child, never sent to it

This is the part that is easy to get wrong and silently useless. If the parent computes
the modulus and then hands it to the server, the modulus has already been in the
referee's memory — and the submission runs in that same process, so `gc.get_objects()`
finds it. The parent would have built a pipe around a secret it already leaked.

So the parent sends a **seed and the public parameters**, and the child derives the
secret state itself with a factory named by import path. The parent never holds it, and
Verification crosses the same counted boundary as everything else, so there is no
back channel to abuse.

**`spawn`, not `fork`, and this is load-bearing.** A forked child inherits a copy of the
parent's memory. Here that happens to be harmless in the parent-to-child direction, but
`spawn` also guarantees the child's own derived secrets never appear in a page the
parent once touched, and it keeps the "nothing crosses but the payload" property
reviewable rather than incidental.

## What this does not do

It does not sandbox anything. A submission can still burn CPU, allocate, or crash; those
are the container's problem and the per-instance timeout's, and both already exist. The
guarantee is narrower and is precisely the one that was broken: **the number the
submission is scored on is computed where the submission cannot touch it.**
"""

from __future__ import annotations

import importlib
import multiprocessing as mp
from typing import Any, Callable

#: Wire verbs. Deliberately tiny: a reviewer must be able to read this list and be sure
#: nothing on it carries a secret back to the parent.
_CALL = "call"
_TOTAL = "total"
_SEAL = "seal"
_STOP = "stop"
_OK = "ok"
_ERR = "err"
_OVER = "over"

#: How long the parent waits for the child to answer one request before declaring the
#: channel dead. Generous: a group operation is microseconds, so anything near this is a
#: crashed or wedged child, not a slow one.
_REQUEST_TIMEOUT = 60.0


class RemoteOracleError(RuntimeError):
    """The oracle refused a request, or the channel broke."""


class BudgetExceeded(RemoteOracleError):
    """The submission spent more operations than the instance allows."""


def _server_main(
    conn,
    factory_module: str,
    factory_attr: str,
    factory_args: tuple,
    methods: tuple,
    budget: int,
    cost_module: str,
    cost_attr: str,
) -> None:
    """Entry point in the spawned interpreter. Derives the secrets and serves calls.

    Holds no submission code and imports none: the only thing it ever runs is the
    competition's own factory and the methods that factory's object exposes.
    """
    try:
        module = importlib.import_module(factory_module)
        backend = getattr(module, factory_attr)(*factory_args)
        cost = (
            getattr(importlib.import_module(cost_module), cost_attr)
            if cost_module
            else (lambda method, args: 1)
        )
    except Exception as exc:  # noqa: BLE001
        try:
            conn.send((_ERR, f"oracle factory failed: {type(exc).__name__}: {exc}"))
        except (BrokenPipeError, OSError):
            pass
        return

    ops = 0
    sealed: tuple[int, Any] | None = None
    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):
            return
        tag = message[0]
        if tag == _STOP:
            return
        if tag == _SEAL:
            # One shot. First caller freezes the count and spends the single
            # verification; everyone after gets the same answer back.
            if sealed is None:
                claimed = message[1]
                try:
                    verified = bool(backend.verifies(claimed))
                except Exception:  # noqa: BLE001 - hostile claim
                    verified = False
                sealed = (ops, verified)
            try:
                conn.send((_OK, sealed))
            except (BrokenPipeError, OSError):
                return
            continue
        if tag == "sealed?":
            try:
                conn.send((_OK, sealed is not None))
            except (BrokenPipeError, OSError):
                return
            continue
        if tag == _TOTAL:
            # Read-only and idempotent. Safe to expose to anything that can reach the
            # pipe, which includes the submission, because reading it changes nothing.
            try:
                conn.send((_OK, ops))
            except (BrokenPipeError, OSError):
                return
            continue
        if tag != _CALL:
            conn.send((_ERR, f"protocol violation: {tag!r}"))
            continue
        if sealed is not None:
            conn.send((_ERR, "oracle is sealed: no further group operations on this instance"))
            continue
        _, method, args = message
        if method not in methods:
            conn.send((_ERR, f"no operation {method!r}"))
            continue
        try:
            charge = int(cost(method, args))
        except Exception as exc:  # noqa: BLE001 - hostile arguments reach the cost model
            conn.send((_ERR, f"uncostable call: {type(exc).__name__}: {exc}"))
            continue
        if ops + charge > budget:
            ops = budget + 1
            try:
                conn.send((_OVER, f"operation budget exhausted: need {charge}, cap {budget}"))
            except (BrokenPipeError, OSError):
                return
            continue
        ops += charge
        try:
            value = getattr(backend, method)(*args)
        except Exception as exc:  # noqa: BLE001 - arguments are attacker-controlled
            try:
                conn.send((_ERR, f"{type(exc).__name__}: {exc}"))
            except (BrokenPipeError, OSError):
                return
            continue
        try:
            conn.send((_OK, value))
        except (BrokenPipeError, OSError):
            return
        except Exception as exc:  # noqa: BLE001 - unreturnable value is a backend bug
            try:
                conn.send((_ERR, f"value could not be returned: {type(exc).__name__}: {exc}"))
            except (BrokenPipeError, OSError):
                return


class OracleServer:
    """Parent-side handle on a spawned oracle process, and the authoritative counter.

    Started lazily, on the first operation. That matters for audit cost: the determinism
    check builds instances and compares them without ever touching the group, and paying
    for an interpreter per instance there would be pure waste.
    """

    __slots__ = (
        "_factory_module",
        "_factory_attr",
        "_factory_args",
        "_methods",
        "_budget",
        "_cost_ref",
        "_conn",
        "_process",
        "_closed",
    )

    def __init__(
        self,
        factory_module: str,
        factory_attr: str,
        factory_args: tuple,
        methods: tuple[str, ...],
        budget: int,
        cost_ref: tuple[str, str] | None = None,
    ) -> None:
        self._factory_module = factory_module
        self._factory_attr = factory_attr
        self._factory_args = tuple(factory_args)
        self._methods = tuple(methods)
        self._budget = int(budget)
        #: (module, attribute) naming the child-side cost model. Named rather than
        #: passed as a callable because the child must import it, not unpickle it.
        self._cost_ref = tuple(cost_ref) if cost_ref else ("", "")
        self._conn = None
        self._process = None
        self._closed = False

    # -- lifecycle ----------------------------------------------------------

    def _ensure_started(self) -> None:
        if self._conn is not None:
            return
        if self._closed:
            raise RemoteOracleError("oracle server is closed")
        context = mp.get_context("spawn")  # never fork: see the module docstring
        parent_conn, child_conn = context.Pipe()
        process = context.Process(
            target=_server_main,
            args=(
                child_conn,
                self._factory_module,
                self._factory_attr,
                self._factory_args,
                self._methods,
                self._budget,
                self._cost_ref[0],
                self._cost_ref[1],
            ),
            daemon=True,
        )
        process.start()
        child_conn.close()
        self._conn, self._process = parent_conn, process

    def close(self) -> None:
        self._closed = True
        if self._conn is not None:
            try:
                self._conn.send((_STOP,))
            except (BrokenPipeError, OSError):
                pass
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
        process, self._process = self._process, None
        if process is not None:
            process.join(timeout=2.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2.0)
                if process.is_alive():  # pragma: no cover - only if terminate is ignored
                    process.kill()
                    process.join(timeout=2.0)

    def __del__(self) -> None:  # pragma: no cover - interpreter teardown
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # -- requests -----------------------------------------------------------

    def _exchange(self, message: tuple, what: str) -> Any:
        self._ensure_started()
        try:
            self._conn.send(message)
            if not self._conn.poll(_REQUEST_TIMEOUT):
                raise RemoteOracleError(f"oracle did not answer {what} within the timeout")
            kind, payload = self._conn.recv()
        except (EOFError, BrokenPipeError, OSError) as exc:
            raise RemoteOracleError(f"oracle channel closed: {exc}") from None
        if kind == _OVER:
            raise BudgetExceeded(str(payload))
        if kind == _ERR:
            raise RemoteOracleError(str(payload))
        return payload

    def call(self, method: str, *args) -> Any:
        """A counted operation. Charged in the child, which is the point."""
        return self._exchange((_CALL, method, args), repr(method))

    # -- counter ------------------------------------------------------------

    @property
    def total_ops(self) -> int:
        """The child's monotonic operation count.

        Read-only and idempotent, so it is safe that the submission can reach it. The
        referee brackets a solve with two reads and scores the difference.
        """
        if self._conn is None and self._process is None and not self._closed:
            # Never started: no operation has been charged, and asking would pay for an
            # interpreter to be told zero.
            return 0
        return int(self._exchange((_TOTAL,), "the operation total"))

    def seal(self, claimed: Any = None) -> tuple[int, bool]:
        """Freeze the count and settle the verification, once.

        Returns `(operations_spent, verified)`. Idempotent from the referee's side and
        un-undoable from anyone's: see the module docstring for why a submission that
        calls this early has only harmed itself.
        """
        if self._conn is None and self._process is None and not self._closed:
            # Never started, so nothing was ever spent and nothing can verify.
            self._ensure_started()
        operations, verified = self._exchange((_SEAL, claimed), "the seal")
        return int(operations), bool(verified)

    def is_sealed(self) -> bool:
        """Whether this oracle has already been sealed, asked of the child."""
        if self._conn is None and self._process is None and not self._closed:
            return False
        return bool(self._exchange(("sealed?",), "the seal state"))

    @property
    def budget(self) -> int:
        return self._budget

    # -- identity -----------------------------------------------------------

    def signature(self) -> tuple:
        """What this server *is*, for structural comparison by the audit.

        Deliberately excludes the live connection and the process: two servers built
        from the same factory arguments are the same oracle, whether or not either has
        been started.
        """
        return (
            self._factory_module,
            self._factory_attr,
            self._factory_args,
            self._methods,
            self._budget,
            self._cost_ref,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OracleServer):
            return NotImplemented
        return self.signature() == other.signature()

    def __hash__(self) -> int:
        return hash(self.signature())


class RemoteOracle:
    """What the submission gets. A server handle, the public parameters, nothing else.

    There is no secret here to find. `__slots__` is not the protection — the protection
    is that the values the submission wants are in another process — it simply keeps the
    object honest about carrying no hidden state.

    A submission is free to reach `_server`, or the pipe inside it, and drive the child
    directly. That buys nothing, and the design is what makes it buy nothing: every verb
    the child answers is charged by the child before it answers, the operation total is
    monotonic and read-only, and there is no privileged verb to find.
    """

    __slots__ = ("_server", "_methods", "_public")

    def __init__(self, server: OracleServer, methods: tuple[str, ...], public: dict) -> None:
        self._server = server
        self._methods = tuple(methods)
        self._public = dict(public)

    def __getattr__(self, name: str):
        methods = object.__getattribute__(self, "_methods")
        if name not in methods:
            raise AttributeError(f"oracle has no operation {name!r}")
        server = object.__getattribute__(self, "_server")

        def invoke(*args):
            return server.call(name, *args)

        invoke.__name__ = name
        return invoke

    @property
    def public(self) -> dict:
        return dict(self._public)

    @property
    def ops(self) -> int:
        """Operations spent so far. Readable, and reading it changes nothing."""
        return self._server.total_ops

    @property
    def budget(self) -> int:
        return self._server.budget

    def seal(self, claimed: Any = None) -> tuple[int, bool]:
        """Freeze the count and settle the verification, once. See `OracleServer.seal`.

        Exposed on the proxy rather than hidden behind the server handle, because
        hiding it would be theatre: the submission can reach the server and the pipe
        regardless. It is safe to expose for the reason the module docstring gives —
        sealing early freezes the count but also ends the submission's access to the
        group, so the only cheap seal is an honestly cheap solve.
        """
        return self._server.seal(claimed)

    def is_sealed(self) -> bool:
        """Whether this oracle has been sealed. Asked of the child, not of a local flag."""
        return self._server.is_sealed()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RemoteOracle):
            return NotImplemented
        return self._server == other._server and self._public == other._public

    def __hash__(self) -> int:
        return hash((self._server, tuple(sorted(self._public.items()))))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"RemoteOracle(methods={self._methods}, public={self._public})"
