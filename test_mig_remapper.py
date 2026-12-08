"""Tests for MIG profile reconfiguration, migration and rollback."""

import unittest

from mig_remapper import (
    Gpu,
    GpuInstance,
    MigProfile,
    ProfileSpec,
    ReconfigEvent,
    Remapper,
    Task,
)


def build_gpu():
    """gpu0: 8 slices / 40 GiB, two active GIs of 4 slices / 20 GiB."""
    gpu = Gpu("gpu0", total_slices=8, total_memory_gb=40)
    old = MigProfile("old", [ProfileSpec(4, 20, ci_count=1),
                             ProfileSpec(4, 20, ci_count=1)])
    start = 0
    for spec in old.specs:
        gpu.gis.append(GpuInstance(gpu, start, spec, state="active"))
        start += spec.slices
    return gpu


def attach(task, gi):
    ci = gi.free_ci()
    assert ci is not None
    ci.task = task
    task.ci = ci


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.gpu = build_gpu()
        self.remapper = Remapper([self.gpu])

    def test_profile_must_fit_gpu(self):
        too_big = MigProfile("big", [ProfileSpec(9, 40)])
        with self.assertRaises(ValueError):
            self.remapper.plan([ReconfigEvent("gpu0", too_big)])

    def test_profile_may_not_increase_total_memory(self):
        too_much_mem = MigProfile("mem", [ProfileSpec(4, 41)])
        with self.assertRaises(ValueError):
            self.remapper.plan([ReconfigEvent("gpu0", too_much_mem)])
        # Equal to the GPU total is allowed (no increase).
        same = MigProfile("same", [ProfileSpec(8, 40)])
        plans = self.remapper.plan([ReconfigEvent("gpu0", same)])
        self.assertEqual(len(plans), 1)

    def test_preserved_instance_keeps_its_task(self):
        gi0, gi1 = self.gpu.gis
        keep = Task("keep", 4, 20)
        attach(keep, gi0)
        # New profile keeps the 4-slice GI at offset 0, shrinks the rest.
        new = MigProfile("new", [ProfileSpec(4, 20), ProfileSpec(4, 10)])
        plans = self.remapper.plan([ReconfigEvent("gpu0", new)])
        plan = plans[0]
        self.assertEqual(plan.preserved, [gi0])
        self.assertEqual(plan.retired, [gi1])
        self.assertEqual(plan.moves, [])
        self.assertTrue(self.remapper.apply(plans))
        self.assertIs(keep.ci.gi, gi0)
        self.assertEqual(keep.state, "running")
        self.assertEqual(gi0.state, "active")

    def test_migratable_task_is_relocated(self):
        gi0, gi1 = self.gpu.gis
        task = Task("t1", 2, 10)
        attach(task, gi0)
        new = MigProfile("new", [ProfileSpec(8, 40)])
        plans = self.remapper.plan([ReconfigEvent("gpu0", new)])
        plan = plans[0]
        self.assertEqual(plan.retired, [gi0, gi1])
        self.assertEqual([m.task for m in plan.moves], [task])
        self.assertEqual(plan.terminations, [])

    def test_task_without_compatible_instance_is_terminated(self):
        gi0, _ = self.gpu.gis
        big = Task("big", 4, 30)  # needs 30 GiB, no new GI has it
        attach(big, gi0)
        new = MigProfile("new", [ProfileSpec(8, 20)])
        plans = self.remapper.plan([ReconfigEvent("gpu0", new)])
        plan = plans[0]
        self.assertEqual(plan.terminations, [big])
        self.assertEqual(plan.restarts, [])
        # Throughput guard is covered in ThroughputTests; disable it
        # here to exercise termination mechanics in isolation.
        self.assertTrue(self.remapper.apply(plans, min_throughput_ratio=0.0))
        self.assertEqual(big.state, "terminated")
        self.assertIsNone(big.ci)


class CommitTests(unittest.TestCase):
    def setUp(self):
        self.gpu = build_gpu()
        self.remapper = Remapper([self.gpu])

    def test_commit_releases_old_slices_only_after_success(self):
        gi0, gi1 = self.gpu.gis
        t1 = Task("t1", 2, 10)
        t2 = Task("t2", 2, 10)
        attach(t1, gi0)
        attach(t2, gi1)
        new = MigProfile("new", [ProfileSpec(4, 20, ci_count=2),
                                 ProfileSpec(4, 20, ci_count=2)])
        plans = self.remapper.plan([ReconfigEvent("gpu0", new)])

        seen_states = []

        def observe(task, target):
            # While migrating, old mapping is still the only active one.
            seen_states.append([gi.state for gi in self.gpu.gis])
            self.gpu.validate_invariants()
            # The task being moved is on exactly one CI right now.
            self.assertIsNotNone(task.ci)
            self.assertIs(task.ci.task, task)
            return True

        self.assertTrue(self.remapper.apply(plans, migrate_fn=observe))
        for states in seen_states:
            self.assertEqual(states.count("active"), 2)  # old GIs only
        self.assertEqual(gi0.state, "retired")
        self.assertEqual(gi1.state, "retired")
        self.assertEqual(t1.state, "running")
        self.assertIsNotNone(t1.ci)
        self.assertIsNotNone(t2.ci)
        self.assertIsNot(t1.ci.gi, gi0)
        self.gpu.validate_invariants()

    def test_non_migratable_task_is_restarted_on_new_instance(self):
        gi0, _ = self.gpu.gis
        stuck = Task("stuck", 2, 10, migratable=False)
        attach(stuck, gi0)
        new = MigProfile("new", [ProfileSpec(8, 40)])
        plans = self.remapper.plan([ReconfigEvent("gpu0", new)])
        plan = plans[0]
        self.assertEqual(plan.terminations, [stuck])
        self.assertEqual(plan.restarts, [stuck])
        self.assertTrue(self.remapper.apply(plans))
        self.assertEqual(stuck.state, "restarted")
        self.assertIsNotNone(stuck.ci)
        self.assertEqual(stuck.ci.gi.state, "active")
        self.assertIsNot(stuck.ci.gi, gi0)

    def test_no_dual_active_mapping_after_commit(self):
        gi0, gi1 = self.gpu.gis
        t1 = Task("t1", 2, 10)
        attach(t1, gi0)
        new = MigProfile("new", [ProfileSpec(3, 15), ProfileSpec(5, 25)])
        plans = self.remapper.plan([ReconfigEvent("gpu0", new)])
        self.assertTrue(self.remapper.apply(plans))
        active = self.gpu.active_gis()
        self.assertEqual(len(active), 2)
        self.assertNotIn(gi0, active)
        self.assertNotIn(gi1, active)
        # Exactly one active owner per slice range.
        ranges = sorted((gi.start, gi.end) for gi in active)
        self.assertEqual(ranges, [(0, 3), (3, 8)])
        self.gpu.validate_invariants()


class RollbackTests(unittest.TestCase):
    def setUp(self):
        self.gpu = build_gpu()
        self.remapper = Remapper([self.gpu])

    def test_partial_migration_failure_rolls_back(self):
        gi0, gi1 = self.gpu.gis
        t1 = Task("t1", 2, 10)
        t2 = Task("t2", 2, 10)
        attach(t1, gi0)
        attach(t2, gi1)
        old_ci1, old_ci2 = t1.ci, t2.ci
        new = MigProfile("new", [ProfileSpec(4, 20, ci_count=2),
                                 ProfileSpec(4, 20, ci_count=2)])
        plans = self.remapper.plan([ReconfigEvent("gpu0", new)])

        calls = []

        def fail_second(task, target):
            calls.append(task.task_id)
            # First task was detached from its old CI before moving.
            if task.task_id == "t1":
                self.assertIsNone(old_ci1.task)
            return task.task_id != "t2"

        self.assertFalse(self.remapper.apply(plans, migrate_fn=fail_second))
        self.assertEqual(calls, ["t1", "t2"])
        # Both tasks restored to their original CIs.
        self.assertIs(t1.ci, old_ci1)
        self.assertIs(t2.ci, old_ci2)
        self.assertIs(old_ci1.task, t1)
        self.assertIs(old_ci2.task, t2)
        # Staged mapping discarded; old mapping solely active.
        self.assertEqual(self.gpu.gis, [gi0, gi1])
        self.assertEqual([gi.state for gi in self.gpu.gis],
                         ["active", "active"])
        self.gpu.validate_invariants()

    def test_old_slices_not_released_before_commit(self):
        gi0, gi1 = self.gpu.gis
        t1 = Task("t1", 2, 10)
        attach(t1, gi0)
        new = MigProfile("new", [ProfileSpec(8, 40)])
        plans = self.remapper.plan([ReconfigEvent("gpu0", new)])

        def check(task, target):
            # Old GI still owns its slices while migration is in flight.
            self.assertEqual(gi0.state, "active")
            self.assertEqual(target.state, "staged")
            raise RuntimeError("injected failure")

        self.assertFalse(self.remapper.apply(plans, migrate_fn=check))
        self.assertEqual(gi0.state, "active")
        self.assertEqual(gi1.state, "active")
        self.assertIs(t1.ci.gi, gi0)

    def test_rollback_leaves_no_staged_instances(self):
        gi0, _ = self.gpu.gis
        t1 = Task("t1", 2, 10)
        attach(t1, gi0)
        new = MigProfile("new", [ProfileSpec(8, 40)])
        plans = self.remapper.plan([ReconfigEvent("gpu0", new)])
        self.assertFalse(self.remapper.apply(
            plans, migrate_fn=lambda task, target: False))
        states = [gi.state for gi in self.gpu.gis]
        self.assertNotIn("staged", states)
        self.assertNotIn("retired", states)


class ThroughputTests(unittest.TestCase):
    def setUp(self):
        self.gpu = build_gpu()
        self.remapper = Remapper([self.gpu])

    def test_full_migration_keeps_throughput_at_100_percent(self):
        gi0, gi1 = self.gpu.gis
        t1 = Task("t1", 4, 20)
        t2 = Task("t2", 4, 20)
        attach(t1, gi0)
        attach(t2, gi1)
        before = self.gpu.throughput()
        new = MigProfile("new", [ProfileSpec(8, 40, ci_count=2)])
        plans = self.remapper.plan([ReconfigEvent("gpu0", new)])
        self.assertEqual(plans[0].throughput_ratio, 1.0)
        self.assertTrue(self.remapper.apply(plans))
        self.assertGreaterEqual(self.gpu.throughput(), 0.85 * before)
        self.assertEqual(self.gpu.throughput(), before)

    def test_throughput_below_85_percent_rejects_profile(self):
        gi0, gi1 = self.gpu.gis
        # t1 cannot migrate and cannot restart (needs all 8 slices'
        # memory but the new layout shards memory into 10 GiB windows).
        t1 = Task("t1", 4, 30, migratable=False)
        t2 = Task("t2", 1, 5)
        attach(t1, gi0)
        attach(t2, gi1)
        before = self.gpu.throughput()  # 5 slices of demand
        new = MigProfile("new", [ProfileSpec(2, 10), ProfileSpec(2, 10),
                                 ProfileSpec(2, 10), ProfileSpec(2, 10)])
        plans = self.remapper.plan([ReconfigEvent("gpu0", new)])
        plan = plans[0]
        # Only t2 (1 slice) survives: 1/5 = 20% < 85%.
        self.assertLess(plan.throughput_ratio, 0.85)
        with self.assertRaises(ValueError):
            self.remapper.apply(plans)
        # Rejected before staging: nothing changed at all.
        self.assertEqual([gi.state for gi in self.gpu.gis],
                         ["active", "active"])
        self.assertIs(t1.ci.gi, gi0)
        self.assertIs(t2.ci.gi, gi1)
        self.assertEqual(self.gpu.throughput(), before)

    def test_restart_counts_towards_planned_throughput(self):
        gi0, gi1 = self.gpu.gis
        t1 = Task("t1", 4, 20, migratable=False)
        t2 = Task("t2", 4, 20)
        attach(t1, gi0)
        attach(t2, gi1)
        new = MigProfile("new", [ProfileSpec(8, 40, ci_count=2)])
        plans = self.remapper.plan([ReconfigEvent("gpu0", new)])
        plan = plans[0]
        self.assertEqual(plan.terminations, [t1])
        self.assertEqual(plan.restarts, [t1])
        self.assertEqual(plan.throughput_ratio, 1.0)
        self.assertTrue(self.remapper.apply(plans))
        self.assertEqual(t1.state, "restarted")
        self.assertEqual(t2.state, "running")


class EndToEndTests(unittest.TestCase):
    """Simulate the acceptance flow: switch MIG config, restart tasks."""

    def test_switch_config_and_restart_tasks(self):
        gpu = build_gpu()
        remapper = Remapper([gpu])
        gi0, gi1 = gpu.gis
        tasks = [Task("w%d" % i, 2, 10) for i in range(4)]
        # Two tasks per GI is impossible with ci_count=1; use one each
        # plus two queued on the second GI after reconfig.
        attach(tasks[0], gi0)
        attach(tasks[1], gi1)
        before = gpu.throughput()

        new = MigProfile("new", [ProfileSpec(4, 20, ci_count=2),
                                 ProfileSpec(4, 20, ci_count=2)])
        plans = remapper.plan([ReconfigEvent("gpu0", new)])

        # At every migration step: one active mapping, one CI per task.
        def observe(task, target):
            gpu.validate_invariants()
            mapped = [t for t in tasks if t.ci is not None]
            for t in mapped:
                owners = [ci for gi in gpu.gis if gi.state != "retired"
                          for ci in gi.cis if ci.task is t]
                self.assertEqual(len(owners), 1)
            return True

        self.assertTrue(remapper.apply(plans, migrate_fn=observe))
        # Old tasks landed on valid new instances covering their memory.
        for task in (tasks[0], tasks[1]):
            self.assertIsNotNone(task.ci)
            self.assertEqual(task.ci.gi.state, "active")
            self.assertTrue(task.fits(task.ci.gi))
        # Queued tasks can now be placed on the freed CIs.
        for task in tasks[2:]:
            for gi in gpu.active_gis():
                if task.fits(gi) and gi.free_ci() is not None:
                    ci = gi.free_ci()
                    ci.task = task
                    task.ci = ci
                    break
        self.assertTrue(all(t.ci is not None for t in tasks))
        self.assertGreaterEqual(gpu.throughput(), 0.85 * before)
        self.assertEqual(
            sum(gi.memory_gb for gi in gpu.active_gis()),
            gpu.total_memory_gb)
        gpu.validate_invariants()


if __name__ == "__main__":
    unittest.main()
