"""Shared swap-state shortcut for tests that play the writer's role."""


def ready_state(update, provider, *, adopt=True):
    """Prepare a writer's record the way the swap path does: read, then adopt."""
    state, adopt_previous, stale = update._read_swap_state(provider, adopt=adopt)
    update._finish_swap_state(provider, state, adopt_previous, stale)
    return state


def run_with_timeout(call, seconds=10):
    """Run ``call`` in a daemon thread; a call that never returns fails the test.

    A refused write is expected to return; if the guard under test is gone the
    write blocks forever, and a plain call would hang the whole suite instead of
    reporting a failure.
    """
    import threading

    outcome = {}

    def target():
        try:
            outcome["value"] = call()
        except BaseException as exc:  # the test decides what it expected
            outcome["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), f"call blocked for more than {seconds}s"
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def within(seconds):
    """Fail instead of hanging if a lock regression appears.

    Outside the main thread (or where SIGALRM is unavailable) this is a no-op,
    because a signal-based deadline would hit the wrong thread.
    """
    import contextlib
    import signal
    import threading

    if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def guard():
        def handler(signum, frame):
            raise TimeoutError(f"operation exceeded {seconds}s")

        previous = signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)

    return guard()
