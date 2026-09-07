"""
Tests for the two things that have to survive a local run being interrupted:
CHECKPOINT SAVING and W&B LOGGING.

The defects these were written against:

  1 - Resuming started a BRAND-NEW W&B run. wandb.init got
      `id=uuid4() if start_iteration == 0 else None`, and id=None makes wandb
      mint a fresh random id, so `resume="allow"` had nothing to attach to. The
      cold-start id was never written down either, so it was unrecoverable.
      Fixed by persisting the id in the checkpoint dir.

  2 - wandb.finish() was only on the success path, so a crash or Ctrl-C left an
      online run marked "running" forever and an offline run unfinalized (hence
      not syncable).

  3 - A crash or Ctrl-C lost every iteration since the last scheduled save --
      up to CHECKPOINT_EVERY - 1 = 24 of them.

Nothing here trains: `make_train_step` is replaced with a stub that raises, so
the failure paths are exercised without compiling or running a rollout.
"""
import sys
import os
import shutil
import tempfile

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Both must be set BEFORE importing train: CHECKPOINT_DIR is read at import and
# then bound into default arguments, and this is also the assertion that the env
# override works at all.
_TMP_ROOT = tempfile.mkdtemp(prefix="ow_ckpt_test_")
os.environ["ORBITWARS_CHECKPOINT_DIR"] = os.path.join(_TMP_ROOT, "checkpoints")
os.environ["WANDB_MODE"] = "disabled"

import jax
import jax.numpy as jnp

import training.train as T

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"

_n_fail = 0


def check(name, condition, detail=""):
    global _n_fail
    ok = bool(condition)
    if not ok:
        _n_fail += 1
    print(f"[{PASS if ok else FAIL}] {name}" + (f" - {detail}" if detail and not ok else ""))
    return ok


def info(name, detail):
    print(f"[INFO] {name}: {detail}")


def _fresh_dir(tag):
    d = os.path.join(_TMP_ROOT, tag)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    return d


def _tiny_params():
    return {"w": jnp.arange(6.0).reshape(2, 3), "b": jnp.float32(7.0)}


# ============================================================
# A. The env override reached the bound default arguments
# ============================================================
def test_env_override():
    print("\n=== A. ORBITWARS_CHECKPOINT_DIR reaches the DEFAULT ARGUMENTS ===")
    print("    save_checkpoint/find_latest_checkpoint take the directory as a")
    print("    default arg, and Python binds defaults at def time. So setting")
    print("    train.CHECKPOINT_DIR after import is silently ignored -- the env")
    print("    var is the only override that actually lands.")
    import inspect
    want = os.environ["ORBITWARS_CHECKPOINT_DIR"]
    check("module constant picked up the env var", T.CHECKPOINT_DIR == want,
          f"got {T.CHECKPOINT_DIR!r}, want {want!r}")
    for fn in (T.save_checkpoint, T.find_latest_checkpoint, T.get_or_create_wandb_run_id):
        got = inspect.signature(fn).parameters["checkpoint_dir"].default
        check(f"{fn.__name__} default argument is the overridden dir", got == want,
              f"got {got!r}")

    # NEG CONTROL: the trap itself. Reassigning the module global must NOT change
    # the bound default -- if this ever starts passing the other way, the env var
    # has become unnecessary and this whole mechanism can be simplified.
    saved = T.CHECKPOINT_DIR
    T.CHECKPOINT_DIR = os.path.join(_TMP_ROOT, "ignored")
    still = inspect.signature(T.save_checkpoint).parameters["checkpoint_dir"].default
    T.CHECKPOINT_DIR = saved
    check("NEG CONTROL: reassigning train.CHECKPOINT_DIR does NOT move the bound "
          "default (this is why the env var exists)",
          still == want, f"default became {still!r} -- the env var is now redundant")


# ============================================================
# B. Checkpoint save / find / load round trip
# ============================================================
def test_checkpoint_roundtrip():
    print("\n=== B. save -> find_latest -> load recovers params and iteration ===")
    d = _fresh_dir("roundtrip")
    params = _tiny_params()
    opt_state = {"mu": jnp.ones(3), "count": jnp.int32(5)}

    T.save_checkpoint(params, opt_state, 7, checkpoint_dir=d)
    files = sorted(os.listdir(d))
    check("checkpoint written with a zero-padded, sortable name",
          files == ["checkpoint_000007.pkl"], f"got {files}")
    check("no .tmp file left behind (the write was renamed into place)",
          not any(f.endswith(".tmp") for f in files), f"got {files}")

    latest = T.find_latest_checkpoint(d)
    lp, lo, li = T.load_checkpoint(latest)
    check("iteration round-trips", li == 7, f"got {li}")
    check("params round-trip bit-exact",
          bool(jnp.array_equal(lp["w"], params["w"])) and float(lp["b"]) == 7.0)
    check("optimizer state round-trips (resume continues Adam, not restarts it)",
          bool(jnp.array_equal(lo["mu"], opt_state["mu"])) and int(lo["count"]) == 5)

    # find_latest must order by ITERATION, and string sort only does that because
    # the name is zero-padded. Cross 10 and 100 to catch a lexicographic bug.
    for it in (9, 10, 99, 100, 101):
        T.save_checkpoint(params, opt_state, it, checkpoint_dir=d)
    _, _, li = T.load_checkpoint(T.find_latest_checkpoint(d))
    check("find_latest_checkpoint returns the HIGHEST iteration, not the "
          "lexicographically largest name", li == 101, f"got {li}")

    kept = sorted(os.listdir(d))
    ckpts = [f for f in kept if f.startswith("checkpoint_")]
    check(f"pruning keeps exactly KEEP_LAST_N_CHECKPOINTS={T.KEEP_LAST_N_CHECKPOINTS}",
          len(ckpts) == T.KEEP_LAST_N_CHECKPOINTS, f"got {len(ckpts)}: {ckpts}")
    check("pruning removed the OLDEST, not the newest",
          "checkpoint_000101.pkl" in ckpts and "checkpoint_000007.pkl" not in ckpts,
          f"kept {ckpts}")

    check("no checkpoint dir needed up front: find_latest on a missing dir "
          "returns None instead of raising",
          T.find_latest_checkpoint(os.path.join(_TMP_ROOT, "does_not_exist")) is None)


# ============================================================
# C. The W&B run id survives the process
# ============================================================
def test_wandb_run_id_persistence():
    print("\n=== C. W&B run id is stable across resumes ===")
    d = _fresh_dir("runid")
    first = T.get_or_create_wandb_run_id(d)
    check("an id is created on a cold start", bool(first), f"got {first!r}")
    check("it is written to disk (so the NEXT process can find it)",
          os.path.exists(os.path.join(d, "wandb_run_id")))

    second = T.get_or_create_wandb_run_id(d)
    check("a second call returns the SAME id -> wandb.init(resume='allow', id=...) "
          "rejoins the run instead of starting a new one",
          second == first, f"{first!r} -> {second!r}")

    # NEG CONTROL: distinct run directories must not share an id, or two runs
    # would overwrite each other's history.
    other = T.get_or_create_wandb_run_id(_fresh_dir("runid_other"))
    check("NEG CONTROL: a different checkpoint dir gets a DIFFERENT id",
          other != first, f"both dirs returned {first!r}")

    # A truncated/empty file (killed mid-write) must not yield an empty id, which
    # wandb would reject.
    with open(os.path.join(d, "wandb_run_id"), "w") as f:
        f.write("   \n")
    recovered = T.get_or_create_wandb_run_id(d)
    check("an empty/whitespace id file is replaced rather than returned",
          bool(recovered.strip()), f"got {recovered!r}")

    check("the id file is not mistaken for a checkpoint by find_latest",
          T.find_latest_checkpoint(d) is None,
          "wandb_run_id was picked up as a checkpoint")


# ============================================================
# D. Rescue save on abnormal exit
# ============================================================
def test_rescue_save():
    print("\n=== D. _rescue_save: crash/interrupt does not lose the last 24 iters ===")
    d = _fresh_dir("rescue")
    T.CHECKPOINT_DIR = d          # _rescue_save calls save_checkpoint with its default
    import inspect
    T.save_checkpoint.__defaults__ = (d,)   # rebind the bound default for this test
    params, opt_state = _tiny_params(), {"mu": jnp.ones(3)}

    T._rescue_save(params, opt_state, last_completed=-1, last_saved=-1)
    check("nothing is written when no iteration completed yet",
          os.listdir(d) == [], f"got {os.listdir(d)}")

    T._rescue_save(params, opt_state, last_completed=4, last_saved=4)
    check("nothing is rewritten when the last iteration is already checkpointed",
          os.listdir(d) == [], f"got {os.listdir(d)}")

    T._rescue_save(params, opt_state, last_completed=17, last_saved=9)
    check("the 8 iterations since the last scheduled save ARE recovered "
          "(checkpoint written at iteration 17)",
          os.listdir(d) == ["checkpoint_000017.pkl"], f"got {os.listdir(d)}")

    # The failure mode that matters: make_train_step donates the params buffer, so
    # if the jitted step is what raised, the buffer is already deleted. The rescue
    # must not raise a second, misleading error on top of the real traceback.
    dead = jnp.arange(4.0)
    dead.delete()
    raised = None
    try:
        T._rescue_save({"w": dead}, opt_state, last_completed=18, last_saved=9)
    except BaseException as exc:                # noqa: BLE001 - that is the point
        raised = exc
    check("a DELETED (donated) buffer makes the rescue print and give up, never "
          "raise -- otherwise it would mask the real crash",
          raised is None, f"raised {type(raised).__name__}: {raised}")
    check("...and no partial checkpoint file is left behind",
          "checkpoint_000018.pkl" not in os.listdir(d), f"got {os.listdir(d)}")

    T.save_checkpoint.__defaults__ = (os.environ["ORBITWARS_CHECKPOINT_DIR"],)


# ============================================================
# E. train() closes W&B out on every exit path
# ============================================================
def _run_train_expecting(exc_type, tag):
    """Runs train() with make_train_step stubbed to raise on the first call, and
    records how wandb.finish was called. No rollout, no compilation."""
    d = _fresh_dir(tag)
    calls = []

    real_finish, real_make = T.wandb.finish, T.make_train_step
    real_n_envs, real_n_iter, real_dir = T.NUM_ENVS, T.NUM_ITERATIONS, T.CHECKPOINT_DIR
    real_defaults = T.save_checkpoint.__defaults__
    real_find_defaults = T.find_latest_checkpoint.__defaults__
    real_runid_defaults = T.get_or_create_wandb_run_id.__defaults__

    def fake_finish(*a, **kw):
        calls.append(kw.get("exit_code", a[0] if a else None))
        return real_finish(*a, **kw)

    def boom(*a, **kw):
        def _step(*_a, **_kw):
            raise exc_type("stub failure")
        return _step

    T.wandb.finish = fake_finish
    T.make_train_step = boom
    T.NUM_ENVS, T.NUM_ITERATIONS, T.CHECKPOINT_DIR = 2, 1, d
    T.save_checkpoint.__defaults__ = (d,)
    T.find_latest_checkpoint.__defaults__ = (d,)
    T.get_or_create_wandb_run_id.__defaults__ = (d,)
    try:
        propagated = None
        try:
            T.train()
        except BaseException as exc:            # noqa: BLE001 - asserting on it
            propagated = exc
        return calls, propagated, d
    finally:
        T.wandb.finish, T.make_train_step = real_finish, real_make
        T.NUM_ENVS, T.NUM_ITERATIONS, T.CHECKPOINT_DIR = real_n_envs, real_n_iter, real_dir
        T.save_checkpoint.__defaults__ = real_defaults
        T.find_latest_checkpoint.__defaults__ = real_find_defaults
        T.get_or_create_wandb_run_id.__defaults__ = real_runid_defaults


def test_wandb_finish_on_every_path():
    print("\n=== E. wandb.finish() runs on crash AND on Ctrl-C, with the right code ===")
    print("    Previously it was only after the loop, so an aborted run stayed")
    print("    'running' online forever and an offline run was never finalized,")
    print("    which is what makes `wandb sync` refuse it.")

    calls, exc, d = _run_train_expecting(RuntimeError, "finish_crash")
    check("a crash still calls wandb.finish exactly once",
          len(calls) == 1, f"finish called {len(calls)} times: {calls}")
    check("...with exit_code=1, so the run is marked FAILED rather than finished",
          calls == [1], f"got {calls}")
    check("...and the original exception still propagates (not swallowed)",
          isinstance(exc, RuntimeError), f"got {type(exc).__name__}: {exc}")
    check("a run id file was created before the failure, so a retry resumes the "
          "same W&B run", os.path.exists(os.path.join(d, "wandb_run_id")))

    calls, exc, _ = _run_train_expecting(KeyboardInterrupt, "finish_interrupt")
    check("Ctrl-C also calls wandb.finish exactly once",
          len(calls) == 1, f"finish called {len(calls)} times: {calls}")
    check("...with exit_code=0 -- an intentional stop is not a failure",
          calls == [0], f"got {calls}")
    check("...and KeyboardInterrupt still propagates",
          isinstance(exc, KeyboardInterrupt), f"got {type(exc).__name__}")


if __name__ == "__main__":
    try:
        test_env_override()
        test_checkpoint_roundtrip()
        test_wandb_run_id_persistence()
        test_rescue_save()
        test_wandb_finish_on_every_path()
        print("\n" + "=" * 70)
        print("All checks PASSED." if _n_fail == 0 else f"{_n_fail} check(s) FAILED.")
        print("=" * 70)
    finally:
        shutil.rmtree(_TMP_ROOT, ignore_errors=True)
    sys.exit(1 if _n_fail else 0)
