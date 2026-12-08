"""MIG instance remapper.

Models MIG profile changes on offline GPUs: validates a new profile,
decides which existing GPU instances (GI) / compute instances (CI) stay
usable, which tasks migrate, and which tasks must be terminated and
restarted on the new layout.

Migration protocol (two-phase):

1. Stage: new GIs/CIs are created in ``staged`` state.  Old slices are
   NOT released; the old mapping stays the only *active* one.
2. Commit: if every planned task migration succeeds, staged instances
   become active, old instances are retired and their slices released.
   If any migration fails, the staged mapping is discarded and every
   task that was already moved is restored to its original CI, so the
   old and new mappings are never active at the same time.

Invariants enforced at every observable point:

* a GPU owns all slices; an *active* GI owns a contiguous slice range
  and a memory window; active ranges never overlap;
* a CI belongs to exactly one GI and holds at most one task;
* a task is attached to exactly one CI at any moment (no dual mapping);
* old slices are released only after the new mapping is fully active;
* post-migration throughput must be >= 85% of the original layout and
  the new profile may not increase total GPU memory usage.
"""

from collections import namedtuple

MIN_THROUGHPUT_RATIO = 0.85


class ProfileSpec(
    namedtuple("ProfileSpec", ["slices", "memory_gb", "ci_count"])
):
    """One GPU-instance slot inside a MIG profile."""

    __slots__ = ()

    def __new__(cls, slices, memory_gb, ci_count=1):
        if slices <= 0 or memory_gb <= 0 or ci_count <= 0:
            raise ValueError("spec values must be positive")
        return super(ProfileSpec, cls).__new__(
            cls, slices, memory_gb, ci_count
        )


class MigProfile(object):
    """An ordered list of GI slots that should exist on a GPU."""

    def __init__(self, name, specs):
        self.name = name
        self.specs = list(specs)

    @property
    def total_slices(self):
        return sum(spec.slices for spec in self.specs)

    @property
    def total_memory_gb(self):
        return sum(spec.memory_gb for spec in self.specs)


class Task(object):
    """A workload attached to exactly one compute instance."""

    def __init__(self, task_id, slices_needed, memory_needed,
                 migratable=True):
        self.task_id = task_id
        self.slices_needed = slices_needed
        self.memory_needed = memory_needed
        self.migratable = migratable
        self.ci = None
        self.state = "running"  # running | terminated | restarted

    def fits(self, gi):
        return (self.slices_needed <= gi.slices
                and self.memory_needed <= gi.memory_gb)


class ComputeInstance(object):
    _next_id = [0]

    def __init__(self, gi):
        ComputeInstance._next_id[0] += 1
        self.ci_id = ComputeInstance._next_id[0]
        self.gi = gi
        self.task = None

    @property
    def free(self):
        return self.task is None


class GpuInstance(object):
    _next_id = [0]

    def __init__(self, gpu, start, spec, state="active"):
        GpuInstance._next_id[0] += 1
        self.gi_id = GpuInstance._next_id[0]
        self.gpu = gpu
        self.start = start
        self.slices = spec.slices
        self.memory_gb = spec.memory_gb
        self.ci_count = spec.ci_count
        self.state = state  # active | staged | retired
        self.cis = [ComputeInstance(self) for _ in range(spec.ci_count)]

    @property
    def end(self):
        return self.start + self.slices

    def matches(self, start, spec):
        return (self.start == start and self.slices == spec.slices
                and self.memory_gb == spec.memory_gb
                and self.ci_count == spec.ci_count)

    def free_ci(self):
        for ci in self.cis:
            if ci.free:
                return ci
        return None

    def tasks(self):
        return [ci.task for ci in self.cis if ci.task is not None]


class Gpu(object):
    def __init__(self, gpu_id, total_slices, total_memory_gb):
        self.gpu_id = gpu_id
        self.total_slices = total_slices
        self.total_memory_gb = total_memory_gb
        self.gis = []

    def active_gis(self):
        return [gi for gi in self.gis if gi.state == "active"]

    def throughput(self):
        """Slices demanded by tasks currently mapped to active GIs."""
        return sum(task.slices_needed
                   for gi in self.active_gis()
                   for task in gi.tasks())

    def validate_invariants(self):
        """No overlapping active slice ownership; each task on one CI."""
        ranges = sorted((gi.start, gi.end) for gi in self.active_gis())
        for (prev_start, prev_end), (start, end) in zip(ranges, ranges[1:]):
            if start < prev_end:
                raise AssertionError(
                    "overlapping active GIs on %s" % self.gpu_id)
        seen = {}
        for gi in self.gis:
            if gi.state == "retired":
                continue
            for ci in gi.cis:
                task = ci.task
                if task is None:
                    continue
                if task.task_id in seen:
                    raise AssertionError(
                        "task %s attached to two CIs" % task.task_id)
                if task.ci is not ci:
                    raise AssertionError(
                        "task %s back-pointer mismatch" % task.task_id)
                seen[task.task_id] = ci


class ReconfigEvent(
    namedtuple("ReconfigEvent", ["gpu_id", "new_profile"])
):
    __slots__ = ()


class TaskMove(namedtuple("TaskMove", ["task", "source_gi", "target"])):
    """``target`` is a GpuInstance (preserved or staged)."""

    __slots__ = ()


class GpuPlan(object):
    def __init__(self, gpu, profile):
        self.gpu = gpu
        self.profile = profile
        self.placements = []    # (start, ProfileSpec) slots to create
        self.preserved = []     # active GIs kept by the new profile
        self.retired = []       # active GIs invalidated by the profile
        self.moves = []         # TaskMove entries
        self.terminations = []  # tasks with no compatible target
        self.restarts = []      # terminated tasks that fit the new layout
        self.original_throughput = 0
        self.planned_throughput = 0

    @property
    def throughput_ratio(self):
        if self.original_throughput == 0:
            return 1.0
        return float(self.planned_throughput) / self.original_throughput


class Remapper(object):
    def __init__(self, gpus):
        self.gpus = {gpu.gpu_id: gpu for gpu in gpus}

    # -- planning ------------------------------------------------------

    def plan(self, events):
        plans = []
        for event in events:
            gpu = self.gpus[event.gpu_id]
            plans.append(self._plan_gpu(gpu, event.new_profile))
        return plans

    def _plan_gpu(self, gpu, profile):
        if profile.total_slices > gpu.total_slices:
            raise ValueError(
                "profile %s needs %d slices, gpu %s has %d"
                % (profile.name, profile.total_slices,
                   gpu.gpu_id, gpu.total_slices))
        if profile.total_memory_gb > gpu.total_memory_gb:
            raise ValueError(
                "profile %s needs %d GiB, gpu %s has %d; "
                "total GPU memory may not increase"
                % (profile.name, profile.total_memory_gb,
                   gpu.gpu_id, gpu.total_memory_gb))

        plan = GpuPlan(gpu, profile)
        start = 0
        for spec in profile.specs:
            plan.placements.append((start, spec))
            start += spec.slices

        unmatched = list(plan.placements)
        for gi in gpu.active_gis():
            hit = None
            for placement in unmatched:
                if gi.matches(*placement):
                    hit = placement
                    break
            if hit is not None:
                unmatched.remove(hit)
                plan.preserved.append(gi)
            else:
                plan.retired.append(gi)
        plan.placements = unmatched  # only brand-new slots remain

        # Targets for relocation: free CIs on preserved GIs, then CIs on
        # the (future) new GIs.  Track reservations so two tasks are not
        # planned onto the same CI.
        reserved = set()

        def find_target(task):
            for gi in plan.preserved:
                if not task.fits(gi):
                    continue
                for ci in gi.cis:
                    if ci.free and id(ci) not in reserved:
                        reserved.add(id(ci))
                        return gi
            for start_off, spec in plan.placements:
                if (task.slices_needed > spec.slices
                        or task.memory_needed > spec.memory_gb):
                    continue
                for idx in range(spec.ci_count):
                    key = (start_off, idx)
                    if key not in reserved:
                        reserved.add(key)
                        return (start_off, spec)
            return None

        for gi in plan.retired:
            for task in gi.tasks():
                if not task.migratable:
                    plan.terminations.append(task)
                    continue
                target = find_target(task)
                if target is None:
                    plan.terminations.append(task)
                else:
                    plan.moves.append(TaskMove(task, gi, target))

        # Terminated tasks restart on the new layout when a compatible
        # CI is still free after the planned moves.
        for task in plan.terminations:
            if find_target(task) is not None:
                plan.restarts.append(task)

        # Throughput guard: tasks on preserved GIs plus planned moves
        # plus restartable terminations must reach 85% of the original.
        preserved_tasks = [task for gi in plan.preserved
                           for task in gi.tasks()]
        plan.original_throughput = sum(
            task.slices_needed for gi in gpu.active_gis()
            for task in gi.tasks())
        plan.planned_throughput = sum(
            task.slices_needed
            for task in (preserved_tasks
                         + [m.task for m in plan.moves]
                         + plan.restarts))
        return plan

    # -- execution -----------------------------------------------------

    def apply(self, plans, migrate_fn=None,
              min_throughput_ratio=MIN_THROUGHPUT_RATIO):
        """Stage new instances, migrate tasks, commit or roll back.

        ``migrate_fn(task, target_gi)`` may return False or raise to
        simulate a failed task migration; any failure rolls the whole
        plan back so the old mapping stays the only active one.
        Returns True on commit, False on rollback.
        """
        for plan in plans:
            if plan.throughput_ratio < min_throughput_ratio:
                raise ValueError(
                    "profile %s on %s drops throughput to %.1f%% "
                    "(< %.0f%%); reconfiguration rejected"
                    % (plan.profile.name, plan.gpu.gpu_id,
                       100.0 * plan.throughput_ratio,
                       100.0 * min_throughput_ratio))

        staged = []
        for plan in plans:
            for start_off, spec in plan.placements:
                gi = GpuInstance(plan.gpu, start_off, spec, state="staged")
                plan.gpu.gis.append(gi)
                staged.append(gi)

        moved = []
        try:
            for plan in plans:
                staged_by_start = {
                    gi.start: gi for gi in staged if gi.gpu is plan.gpu}
                for move in plan.moves:
                    target = move.target
                    if not isinstance(target, GpuInstance):
                        start_off, _ = target
                        target = staged_by_start[start_off]
                    self._attach(move.task, target)
                    moved.append((move.task, move.source_gi))
                    if migrate_fn is not None:
                        ok = migrate_fn(move.task, target)
                        if ok is False:
                            raise MigrationError(move.task.task_id)
        except Exception:
            self._rollback(plans, staged, moved)
            return False

        self._commit(plans, staged)
        return True

    def _attach(self, task, gi):
        ci = gi.free_ci()
        if ci is None:
            raise MigrationError("no free CI on GI %s" % gi.gi_id)
        if task.ci is not None:
            task.ci.task = None
        ci.task = task
        task.ci = ci

    def _rollback(self, plans, staged, moved):
        # Restore moved tasks to their original (still active) GIs.
        for task, source_gi in moved:
            if task.ci is not None:
                task.ci.task = None
                task.ci = None
            self._attach(task, source_gi)
        # Discard the staged mapping; old slices were never released.
        for gi in staged:
            gi.gpu.gis.remove(gi)
        for plan in plans:
            plan.gpu.validate_invariants()

    def _commit(self, plans, staged):
        for gi in staged:
            gi.state = "active"
        for plan in plans:
            for gi in plan.retired:
                for task in gi.tasks():  # non-migratable leftovers
                    task.ci.task = None
                    task.ci = None
                    task.state = "terminated"
                gi.state = "retired"  # old slices released only now
            # Restart terminated tasks on the new mapping when possible.
            for task in plan.terminations:
                if task.ci is not None:
                    continue
                targets = list(plan.preserved) + [
                    gi for gi in staged if gi.gpu is plan.gpu]
                for gi in targets:
                    if task.fits(gi) and gi.free_ci() is not None:
                        self._attach(task, gi)
                        task.state = "restarted"
                        break
        for plan in plans:
            plan.gpu.validate_invariants()


class MigrationError(Exception):
    pass
