"""Tests for ``ezpz launch --auto-retry`` (the failover loop).

Coverage targets one row per termination-matrix case plus the
argparse validations. The classifier is a pure function so most
tests can exercise it directly without subprocess overhead. The
loop itself is tested by injecting a stub ``scrape_fn`` and using
a fake ``NodeAllocation`` so we never spawn a real child.

Why no end-to-end test that actually launches a process? The
existing ``test_launch_watchdog.py`` already exercises the
shell-out plumbing (sh -c scripts, SIGTERM handling, watchdog
exit codes). What's unique here is the *classification* and
*swap policy* — those are pure and easier to reason about with
fake inputs.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import pytest

from ezpz.launch import (
    _auto_retry_log_dir,
    _ranks_to_hosts,
    _resolve_auto_retry_allocation,
    _resolve_auto_retry_node_pool,
    parse_args,
)
from ezpz.launch_autoretry import (
    PROVENANCE_BLIND,
    PROVENANCE_SCRAPED,
    AutoRetryConfig,
    BadNodeRecord,
    ClassificationResult,
    NodeAllocation,
    TerminationReason,
    _MAX_CONSECUTIVE_UNATTRIBUTED,
    _backoff_for_attempt,
    _extract_inner_rc,
    _has_crash_patterns,
    _has_progress_markers,
    _strip_ansi,
    classify_attempt,
    derive_spare_count,
    parse_bad_nodes_file,
    run_with_auto_retry,
)

# Most tests don't shell out, but argparse paths and the run-loop
# tests need POSIX-y env semantics (env var inheritance, etc.).
pytestmark = pytest.mark.skipif(
    os.name != "posix",
    reason="auto-retry assumes POSIX subprocess semantics",
)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestPureHelpers:
    """Small pure functions: ANSI stripping, inner_rc, crash detection."""

    def test_strip_ansi_removes_color_codes(self):
        assert (
            _strip_ansi("Execution finished with \x1b[1;36m127\x1b[0m")
            == "Execution finished with 127"
        )

    def test_strip_ansi_passthrough_no_codes(self):
        assert _strip_ansi("no codes") == "no codes"

    def test_extract_inner_rc_basic(self):
        assert _extract_inner_rc("Execution finished with 0\n") == 0
        assert _extract_inner_rc("Execution finished with 137\n") == 137

    def test_extract_inner_rc_ansi(self):
        # The trailer is ANSI-colored in practice; regex on the raw
        # form would pick up the "1" from "[1;36m" instead of 127.
        log = "Execution finished with \x1b[1;36m127\x1b[0m.\n"
        assert _extract_inner_rc(log) == 127

    def test_extract_inner_rc_trailing_punctuation(self):
        # Logger formats it with a period.
        assert _extract_inner_rc("Execution finished with 0.\n") == 0

    def test_extract_inner_rc_takes_last(self):
        # If multiple trailers landed (retry happened upstream),
        # the final outcome wins.
        log = "Execution finished with 0\nExecution finished with 3\n"
        assert _extract_inner_rc(log) == 3

    def test_extract_inner_rc_absent(self):
        assert _extract_inner_rc("nothing here") is None

    def test_crash_patterns_oom(self):
        assert _has_crash_patterns("torch.OutOfMemoryError: ...")

    def test_crash_patterns_gloo(self):
        msg = (
            "RuntimeError: [enforce fail at gloo/.../tcp.cc:127] "
            "Connection closed by peer [10.0.0.1]:53121"
        )
        assert _has_crash_patterns(msg)

    def test_crash_patterns_shepherd(self):
        assert _has_crash_patterns("x4502.hsn: shepherd died from signal 9")

    def test_crash_patterns_negative(self):
        assert not _has_crash_patterns("Training complete\nFinal loss: 0.5")

    def test_crash_patterns_excludes_innocent_rank_11_cascade(self):
        # `rank N died from signal 11` is a downstream cascade from a
        # primary kill on a different node — NOT a bad-node indicator.
        # Same exclusion the scraper applies (job 8466848 postmortem).
        log = (
            "rank 0 died from signal 11\n"
            "rank 1 died from signal 11\n"
            "rank 2 died from signal 11\n"
        )
        assert not _has_crash_patterns(log)

    def test_crash_patterns_excludes_innocent_rank_15_cascade(self):
        # Same for SIGTERM (15) cascading from a primary walltime kill.
        log = (
            "rank 0 died from signal 15\n"
            "rank 1 died from signal 15\n"
        )
        assert not _has_crash_patterns(log)

    def test_crash_patterns_preserves_real_death_among_cascades(self):
        # Critical regression: a real OOM mixed with innocent rank
        # cascades MUST still register as a crash. The strip should
        # only remove the cascade lines, not the real signal.
        log = (
            "rank 0 died from signal 15\n"
            "rank 1 died from signal 11\n"
            "torch.OutOfMemoryError: CUDA OOM\n"
            "rank 2 died from signal 15\n"
        )
        assert _has_crash_patterns(log)

    def test_crash_patterns_preserves_shepherd_9(self):
        # `shepherd died from signal 9` is a PALS daemon kill — real
        # hardware failure, never an innocent cascade. Must still match.
        log = "x4502.hsn: shepherd died from signal 9\n"
        assert _has_crash_patterns(log)

    def test_crash_patterns_preserves_died_from_signal_other_than_11_15(
        self,
    ):
        # Signal 6 = SIGABRT (assertion failures, etc.). Not a cascade
        # signal — still counts.
        log = "rank 4 died from signal 6\n"
        assert _has_crash_patterns(log)

    def test_crash_patterns_real_ur_oom_with_cascade_regression(self):
        # Regression for an actual Aurora torchtitan log shape (job
        # 2026-05-12): 18 successful training steps, then a real
        # level_zero UR_RESULT_ERROR_OUT_OF_RESOURCES, then mpiexec
        # tore down the job and emitted a `rank 14 died from signal 15`
        # cascade line as part of the teardown. The strip should
        # remove the cascade but preserve the OOM signal so the loop
        # correctly retries on a different node.
        log = (
            "step:  1  loss: 12.94587  ...\n"
            "step: 18  loss: 10.27772  ...\n"
            "[rank7]: RuntimeError: level_zero backend failed with "
            "error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)\n"
            "x4610c4s3b0n0.hsn.cm.aurora.alcf.anl.gov: rank 7 exited "
            "with code 1\n"
            "x4610c4s5b0n0.hsn.cm.aurora.alcf.anl.gov: rank 14 died "
            "from signal 15\n"
            "Execution finished with 143.\n"
        )
        assert _has_crash_patterns(log)

    def test_progress_markers_step_equals(self):
        assert _has_progress_markers("iter=10 step=5 loss=0.1")

    @pytest.mark.parametrize(
        "line",
        [
            "iter=12   loss=0.500000 dt=0.010000",  # what ezpz prints
            "step=5 loss=0.1",
            "epoch=3 loss=0.9",
            "batch=17",
            "idx=0",
            "step: 1  loss: 8.2",  # torchtitan style
            "train/iter=40",  # prefixed form
        ],
    )
    def test_progress_markers_accept_every_counter_name(self, line):
        """Any of History.update's counters is evidence of life.

        Matching `step=` alone was #224: `minimal.py` and `test.py`
        both print `iter=`, so a real ezpz job that hit a bad node
        twice was classified as never having started and abandoned
        with spare nodes still free.
        """
        assert _has_progress_markers(line), f"{line!r} should count"

    def test_progress_markers_survive_ansi_color(self, tmp_path):
        r"""Color must not hide progress. Raised as a P1 in review.

        ezpz's logger colorizes when attached to a tty, and the escapes
        land INSIDE the token: `\x1b[36miter\x1b[0m=12` does not match
        `\biter=\d+`. Unfixed, the whole point of #224 would have been
        undone on any normal terminal.

        Asserted through `classify_attempt`, not `_has_progress_markers`
        -- the strip happens in the caller, so testing the helper alone
        would pass while the real path stayed broken.
        """
        log = tmp_path / "a.log"
        log.write_text("\x1b[1;36miter\x1b[0m=\x1b[36m12\x1b[0m loss=0.5\n")
        res = classify_attempt(
            1, log, [], prior_attempt_had_progress=False, has_spares=True
        )
        assert res.has_progress, "ANSI-colored progress was not seen"
        assert res.reason is not TerminationReason.STUCK_PRE_TRAINING

    def test_colored_innocent_cascade_is_still_innocent(self, tmp_path):
        """The same bug, on the crash side.

        A colorized `rank 3 died from signal 15` stopped matching the
        innocent-cascade strip, so a clean walltime kill was read as a
        real crash and burned a spare.
        """
        log = tmp_path / "b.log"
        log.write_text(
            "iter=5\nrank 3 \x1b[31mdied from signal\x1b[0m 15\n"
        )
        res = classify_attempt(
            143, log, [], prior_attempt_had_progress=True, has_spares=True
        )
        assert res.reason is TerminationReason.WALLTIME, (
            f"colored cascade misread as {res.reason.value}"
        )

    @pytest.mark.parametrize(
        "line",
        [
            "loading dataset...\nERROR: cuda",
            "footstep=3",  # \b must not match mid-word
            "step=",  # no number
            "steps are slow",
        ],
    )
    def test_progress_markers_absent(self, line):
        assert not _has_progress_markers(line), f"{line!r} should NOT count"

    def test_derive_spare_count_unused(self):
        assert derive_spare_count(10, 8) == 2

    def test_derive_spare_count_exactly_full(self):
        assert derive_spare_count(8, 8) == 0

    def test_derive_spare_count_overcommitted_clamps(self):
        # Caller asked for more than available — clamp to 0 rather
        # than return negative. The loop will surface this as
        # EXHAUSTED on the first failure.
        assert derive_spare_count(5, 8) == 0

    def test_backoff_progression(self):
        # 5, 10, 20, 40, 60, 60, 60, ...
        assert _backoff_for_attempt(1) == 5.0
        assert _backoff_for_attempt(2) == 10.0
        assert _backoff_for_attempt(3) == 20.0
        assert _backoff_for_attempt(4) == 40.0
        assert _backoff_for_attempt(5) == 60.0
        assert _backoff_for_attempt(10) == 60.0


# ---------------------------------------------------------------------------
# Classifier — one test per termination-matrix row
# ---------------------------------------------------------------------------


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


class TestClassifyAttempt:
    """One test per row of the termination matrix in pr3_handoff.md."""

    def test_success_clean_exit(self, tmp_path):
        log = _write(tmp_path / "log", "Execution finished with 0\n")
        assert classify_attempt(0, log, []).reason is TerminationReason.SUCCESS

    def test_walltime_no_crash_patterns(self, tmp_path):
        log = _write(tmp_path / "log", "Execution finished with 0\n")
        # rc=143 (walltime SIGTERM), no crash signatures in the log
        assert classify_attempt(143, log, []).reason is TerminationReason.WALLTIME

    def test_walltime_with_crash_patterns_is_bad_node(self, tmp_path):
        # Real bad-node failure that races the walltime kill: we DO
        # retry, even though rc=143.
        log = _write(
            tmp_path / "log",
            "Execution finished with 0\nOutOfMemoryError on rank 5\n",
        )
        assert (
            classify_attempt(143, log, []).reason
            is TerminationReason.BAD_NODE_BLIND
        )

    def test_bad_alloc_at_rc143_is_not_walltime(self, tmp_path):
        """REGRESSION (#243): rc=143 + std::bad_alloc must NOT be walltime.

        Reproduces job 8808932 seat t2, which died 2m37s into a 12h job
        and was filed as a clean walltime expiry. The log's only other
        crash-ish lines are `rank N died from signal {11,15}`, which the
        innocent-cascade strip correctly removes -- so without a literal
        for the allocation failure itself, `crash` stayed False and the
        `rc == 143 and not crash` guard fired. No scrape, no rotation,
        and a postmortem pointing at the wrong cause.
        """
        log = _write(
            tmp_path / "log",
            "[rank9]: MemoryError: std::bad_alloc\n"
            "x4719c2s0b0n0.hsn.cm.aurora.alcf.anl.gov: rank 9 died from signal 15\n"
            "x4720c5s7b0n0.hsn.cm.aurora.alcf.anl.gov: rank 2587 died from signal 11\n",
        )
        assert (
            classify_attempt(143, log, []).reason
            is TerminationReason.BAD_NODE_BLIND
        )

    def test_bare_memoryerror_at_rc0_stays_success(self, tmp_path):
        """The bad_alloc literal must not leak onto the rc=0 path.

        `_CRASH_PATTERNS_RX` has a SECOND consumer: the
        `shell_rc == 0 and crash` override. Matching the broad Python
        `MemoryError` there would turn a successful run into a retry on
        nothing more than a benign log line, which is why #243 is fixed
        with the narrow C++ literal instead.
        """
        log = _write(
            tmp_path / "log",
            "Execution finished with 0\n"
            "[W] recovered from MemoryError in probe; continuing\n",
        )
        assert classify_attempt(0, log, []).reason is TerminationReason.SUCCESS

    def test_walltime_with_only_innocent_rank_cascade_is_walltime(
        self, tmp_path
    ):
        # rc=143 + log full of `rank N died from signal 15` (cascade
        # from the walltime SIGTERM raining outward). Without the
        # innocent-cascade strip, the loose `died from signal` would
        # override into a bad-node retry — burning spares for nothing.
        # Must stay WALLTIME.
        log = _write(
            tmp_path / "log",
            "Execution finished with 0\n"
            "rank 0 died from signal 15\n"
            "rank 1 died from signal 15\n"
            "rank 2 died from signal 15\n",
        )
        assert classify_attempt(143, log, []).reason is TerminationReason.WALLTIME

    def test_walltime_with_cascade_and_real_death_is_bad_node(
        self, tmp_path
    ):
        # Mixed log: cascade lines AND a real OOM. The real signal
        # survives the strip → bad-node retry, not walltime.
        log = _write(
            tmp_path / "log",
            "rank 0 died from signal 15\n"
            "torch.OutOfMemoryError: CUDA out of memory\n"
            "rank 1 died from signal 11\n",
        )
        assert (
            classify_attempt(143, log, []).reason
            is TerminationReason.BAD_NODE_BLIND
        )

    def test_pals_nonzero_exit_surfaces_as_143_is_bad_node(self, tmp_path):
        """REGRESSION (live Sunspot job 12471663): on Aurora/Sunspot PALS a
        rank's nonzero application exit tears the job down with SIGTERM, so
        the aggregate shell rc is 143 (== _WALLTIME_RC) and the log shows
        `<host>: rank N exited with code K` (K != 0) alongside innocent
        `rank M died from signal 15` cascade lines. Before the
        `rank N exited with code [1-9]` crash pattern, this classified as a
        clean WALLTIME and the loop did NOT retry a genuine crash. It must
        be a bad-node retry.
        """
        log = _write(
            tmp_path / "log",
            "some training output\n"
            "x1921c2s1b0n0-hsn0.hsn.cm.sunspot.alcf.anl.gov: "
            "rank 0 exited with code 1\n"
            "x1921c2s1b0n0-hsn0.hsn.cm.sunspot.alcf.anl.gov: "
            "rank 11 died from signal 15\n",
        )
        assert (
            classify_attempt(143, log, []).reason
            is TerminationReason.BAD_NODE_BLIND
        )

    def test_pals_mixed_exit_codes_is_bad_node(self, tmp_path):
        """rc=143 where PALS printed BOTH `exited with code 0` (clean ranks)
        AND `exited with code 1` (the crashed rank). Any nonzero exit must
        override the clean-shutdown noise → bad-node retry, not WALLTIME.
        """
        log = _write(
            tmp_path / "log",
            "x1921c2s1b0n0.hsn.cm.sunspot.alcf.anl.gov: "
            "rank 0 exited with code 0\n"
            "x1921c2s1b0n0.hsn.cm.sunspot.alcf.anl.gov: "
            "rank 5 exited with code 1\n"
            "rank 6 died from signal 15\n",
        )
        assert (
            classify_attempt(143, log, []).reason
            is TerminationReason.BAD_NODE_BLIND
        )

    def test_pals_multidigit_exit_code_is_bad_node(self, tmp_path):
        """Exit codes >= 10 (e.g. 137 = 128+SIGKILL/OOM) must count as a
        crash — the pattern is `[1-9][0-9]*`, not a single digit.
        """
        log = _write(
            tmp_path / "log",
            "x1921c2s1b0n0.hsn.cm.sunspot.alcf.anl.gov: "
            "rank 3 exited with code 137\n",
        )
        assert (
            classify_attempt(143, log, []).reason
            is TerminationReason.BAD_NODE_BLIND
        )

    def test_pals_clean_exit_code_0_not_treated_as_crash(self, tmp_path):
        """Guard the `[1-9]` bound: PALS prints `rank N exited with code 0`
        for every rank on a CLEAN shutdown. That must NOT count as a crash,
        so a genuine walltime kill (rc=143) with only code-0 lines + signal
        cascades stays WALLTIME.
        """
        log = _write(
            tmp_path / "log",
            "Execution finished with 0\n"
            "x1921c2s1b0n0-hsn0.hsn.cm.sunspot.alcf.anl.gov: "
            "rank 0 exited with code 0\n"
            "rank 1 died from signal 15\n",
        )
        assert classify_attempt(143, log, []).reason is TerminationReason.WALLTIME

    def test_watchdog_124_triggers_blind(self, tmp_path):
        log = _write(tmp_path / "log", "starting...\n")
        assert (
            classify_attempt(124, log, []).reason
            is TerminationReason.BAD_NODE_BLIND
        )

    def test_nonzero_with_named_bad_node(self, tmp_path):
        log = _write(
            tmp_path / "log",
            "Execution finished with 1\nx4502: shepherd died from signal 9\n",
        )
        assert (
            classify_attempt(1, log, ["x4502.hsn.cm.aurora.alcf.anl.gov"]).reason
            is TerminationReason.BAD_NODE_KNOWN
        )

    def test_nonzero_blind_when_scraper_empty(self, tmp_path):
        log = _write(
            tmp_path / "log", "Execution finished with 1\nrandom error\n"
        )
        assert (
            classify_attempt(1, log, []).reason
            is TerminationReason.BAD_NODE_BLIND
        )

    def test_stuck_pre_training_when_prior_also_zero_steps(self, tmp_path):
        # Prior attempt: no progress. Current attempt: also no progress,
        # AND the scraper named nobody → STUCK_PRE_TRAINING regardless
        # of rc shape.
        log = _write(
            tmp_path / "log", "Execution finished with 1\nimport error\n"
        )
        assert (
            classify_attempt(
                1, log, [], prior_attempt_had_progress=False
            ).reason
            is TerminationReason.STUCK_PRE_TRAINING
        )

    def test_named_host_outranks_zero_progress(self, tmp_path):
        r"""#232: a scraped host is evidence; missing markers are not.

        Absent progress markers are consistent with a job that never
        started AND with a node that died during a long init AND with a
        trainer whose counter this regex does not know (the regex was
        `\bstep=\d+` while every ezpz example emits `iter=`, and that
        shipped). A named host is positive evidence for exactly one of
        those, so it wins.

        Same structure as WALLTIME's `and not crash` clause.
        """
        log = _write(
            tmp_path / "log",
            "Execution finished with 1\n"
            "x4502.hsn.cm.aurora.alcf.anl.gov: shepherd died from "
            "signal 9\n",
        )
        assert (
            classify_attempt(
                1,
                log,
                ["x4502.hsn.cm.aurora.alcf.anl.gov"],
                prior_attempt_had_progress=False,
            ).reason
            is TerminationReason.BAD_NODE_KNOWN
        )

    def test_named_host_with_zero_progress_exhausts_rather_than_stuck(
        self, tmp_path
    ):
        """The named-host override is bounded by the spare pool.

        Failing over on a named host costs a spare each time, so the
        pool ends the loop even when no progress marker ever appears --
        the override cannot spin forever.
        """
        log = _write(
            tmp_path / "log",
            "Execution finished with 1\n"
            "x4502.hsn.cm.aurora.alcf.anl.gov: shepherd died from "
            "signal 9\n",
        )
        assert (
            classify_attempt(
                1,
                log,
                ["x4502.hsn.cm.aurora.alcf.anl.gov"],
                prior_attempt_had_progress=False,
                has_spares=False,
            ).reason
            is TerminationReason.EXHAUSTED
        )

    def test_progress_overrides_stuck_guard(self, tmp_path):
        # The "step=" marker on the CURRENT attempt means training
        # started this time — even if the prior attempt had no
        # progress, we shouldn't bail.
        log = _write(
            tmp_path / "log",
            "Execution finished with 1\niter step=5 loss=0.1\n",
        )
        assert (
            classify_attempt(
                1, log, ["x4502"], prior_attempt_had_progress=False
            ).reason
            is TerminationReason.BAD_NODE_KNOWN
        )

    def test_exhausted_when_no_spares_left_known(self, tmp_path):
        log = _write(tmp_path / "log", "Execution finished with 1\n")
        assert (
            classify_attempt(1, log, ["host"], has_spares=False).reason
            is TerminationReason.EXHAUSTED
        )

    def test_exhausted_when_no_spares_left_blind(self, tmp_path):
        log = _write(tmp_path / "log", "Execution finished with 1\n")
        assert (
            classify_attempt(1, log, [], has_spares=False).reason
            is TerminationReason.EXHAUSTED
        )

    def test_exhausted_when_no_spares_left_watchdog(self, tmp_path):
        log = _write(tmp_path / "log", "hang\n")
        assert (
            classify_attempt(124, log, [], has_spares=False).reason
            is TerminationReason.EXHAUSTED
        )

    def test_wrapper_lied_inner_rc_overrides_clean_shell_exit(
        self, tmp_path
    ):
        # Outer shell said 0 but the inner trailer says 7 — wrapper
        # lied. Treat as failure.
        log = _write(tmp_path / "log", "Execution finished with 7\n")
        assert (
            classify_attempt(0, log, []).reason
            is TerminationReason.BAD_NODE_BLIND
        )

    def test_crash_patterns_override_clean_shell_exit(self, tmp_path):
        # rc=0, no inner trailer, but log has crash signatures —
        # treat as failure (mass-traceback).
        log = _write(
            tmp_path / "log",
            "training...\nUR_RESULT_ERROR_OUT_OF_RESOURCES on rank 4\n",
        )
        assert (
            classify_attempt(0, log, []).reason
            is TerminationReason.BAD_NODE_BLIND
        )

    # -- unattributed storage failures (#231) --------------------------
    #
    # The excerpt below is transcribed from Sunspot job 12473704 (see
    # the issue and docs/guides/fault-injection.md), not invented: a DCP
    # checkpoint write hit ENOSPC, and the two hosts named afterwards
    # are bystanders the PALS teardown cascade printed.

    _ENOSPC_LOG = (
        "iter=40 loss=0.5\n"
        "[rank23]:   File "
        '".../torch/distributed/checkpoint/filesystem.py", '
        "line 520, in create_stream\n"
        "[rank23]:     with path.open(mode) as stream:\n"
        "[rank23]: OSError: [Errno 28] No space left on device\n"
        "\n"
        "x1921c1s1b0n0-hsn0.hsn.cm.sunspot.alcf.anl.gov: rank 16 "
        "exited with code 1\n"
        "x1921c1s4b0n0-hsn0.hsn.cm.sunspot.alcf.anl.gov: rank 0 died "
        "from signal 15\n"
    )

    def test_enospc_is_unattributed_not_a_named_bad_node(self, tmp_path):
        """The bug in #231, at the classifier.

        A named host plus a storage error is NOT a bad node: the error
        explains the death on its own, and the host is whatever the
        teardown cascade happened to print.
        """
        log = _write(tmp_path / "log", self._ENOSPC_LOG)
        res = classify_attempt(
            143,
            log,
            ["x1921c1s4b0n0.hsn.cm.sunspot.alcf.anl.gov"],
            prior_attempt_had_progress=True,
        )
        assert res.reason is TerminationReason.RETRYABLE_UNATTRIBUTED
        assert res.has_unattributed_io is True

    def test_enospc_is_retried_not_terminal(self, tmp_path):
        """Retryable, deliberately.

        The first version of #231 proposed a terminal FATAL_ENVIRONMENT
        on `Errno 28`. On the real incident `/lus/tegu` was 10% full
        with 2 of 4 OSTs at 99-100% and `stripe_count: 1`, so a
        reissued write can land on a healthy OST -- a terminal verdict
        would have killed a recoverable job.
        """
        log = _write(tmp_path / "log", self._ENOSPC_LOG)
        res = classify_attempt(143, log, [], prior_attempt_had_progress=True)
        assert res.reason is TerminationReason.RETRYABLE_UNATTRIBUTED, (
            "an ENOSPC that a retry could survive was made terminal"
        )

    def test_enospc_survives_no_spares(self, tmp_path):
        """No spare is needed to retry in place, so none is required.

        EXHAUSTED here would end a job that a retry could have saved,
        for want of a resource the retry does not use.
        """
        log = _write(tmp_path / "log", self._ENOSPC_LOG)
        assert (
            classify_attempt(
                143,
                log,
                ["x1921c1s4b0n0.hsn.cm.sunspot.alcf.anl.gov"],
                prior_attempt_had_progress=True,
                has_spares=False,
            ).reason
            is TerminationReason.RETRYABLE_UNATTRIBUTED
        )

    def test_enospc_during_init_is_not_stuck_pre_training(self, tmp_path):
        """Ordering vs the progress guard.

        A checkpoint write also happens on the RESUME path, before the
        first progress marker. Two of those in a row must not read as
        "the job never started" -- so the storage check runs first.
        """
        log = _write(
            tmp_path / "log",
            "[rank23]: OSError: [Errno 28] No space left on device\n",
        )
        assert (
            classify_attempt(
                1, log, [], prior_attempt_had_progress=False
            ).reason
            is TerminationReason.RETRYABLE_UNATTRIBUTED
        )

    def test_enospc_does_not_override_clean_walltime(self, tmp_path):
        """Ordering vs the walltime guard.

        Retrying cannot buy more wallclock any more than swapping can,
        so a clean 143 stays WALLTIME even with a storage line present.
        """
        log = _write(
            tmp_path / "log",
            "iter=40\n"
            "[rank23]: OSError: [Errno 28] No space left on device\n"
            "rank 1 died from signal 15\n",
        )
        assert (
            classify_attempt(
                143, log, [], prior_attempt_had_progress=True
            ).reason
            is TerminationReason.WALLTIME
        )

    def test_enospc_budget_falls_back_to_bad_node(self, tmp_path):
        """The bound. Past the budget, resume normal handling.

        Without it a real node fault that happens to emit a stale I/O
        line would retry forever on the same broken host.
        """
        log = _write(tmp_path / "log", self._ENOSPC_LOG)
        res = classify_attempt(
            143,
            log,
            ["x1921c1s4b0n0.hsn.cm.sunspot.alcf.anl.gov"],
            prior_attempt_had_progress=True,
            consecutive_unattributed=_MAX_CONSECUTIVE_UNATTRIBUTED,
        )
        assert res.reason is TerminationReason.BAD_NODE_KNOWN
        assert res.has_unattributed_io is True, (
            "the flag must keep reporting what the LOG said even once "
            "the verdict has flipped -- the loop's counter keys off it, "
            "and a flag that followed the verdict would reset the "
            "budget on the very swap that spent it"
        )

    def test_quota_exceeded_is_also_unattributed(self, tmp_path):
        """EDQUOT gets the same treatment as ENOSPC.

        A per-project quota can be raised, or freed by another job
        finishing, so it is no more terminal than a full OST -- and it
        says just as little about any host.
        """
        log = _write(
            tmp_path / "log",
            "OSError: [Errno 122] Disk quota exceeded\n",
        )
        assert (
            classify_attempt(
                1, log, ["h1"], prior_attempt_had_progress=True
            ).reason
            is TerminationReason.RETRYABLE_UNATTRIBUTED
        )

    @pytest.mark.parametrize(
        "line",
        [
            "PermissionError: [Errno 13] Permission denied: '/lus/x'",
            "OSError: [Errno 30] Read-only file system",
            "FileNotFoundError: [Errno 2] No such file or directory",
        ],
    )
    def test_other_io_errors_are_not_treated_as_unattributed(
        self, tmp_path, line
    ):
        """Being conservative about the pattern list matters more than
        coverage. These are ordinary failures; the normal path already
        surfaces them, and a no-blame retry is the wrong shape.
        """
        log = _write(tmp_path / "log", f"Execution finished with 1\n{line}\n")
        assert (
            classify_attempt(
                1, log, ["h1"], prior_attempt_had_progress=True
            ).reason
            is TerminationReason.BAD_NODE_KNOWN
        )

    def test_missing_log_file_safe(self, tmp_path):
        # Log was never written (the child died before stdout
        # touched disk). Classifier still has to return *something*
        # sensible — should not crash.
        log = tmp_path / "nonexistent.log"
        result = classify_attempt(1, log, [])
        # rc=1, no scraper, no log → blind rotation.
        assert result.reason is TerminationReason.BAD_NODE_BLIND
        # Empty log → no progress markers either.
        assert result.has_progress is False

    def test_returns_classification_result_with_progress_flag(
        self, tmp_path
    ):
        # The classifier returns ClassificationResult so the loop
        # doesn't need a second log read to recompute has_progress.
        log = _write(
            tmp_path / "log",
            "Execution finished with 0\niter step=42 loss=0.1\n",
        )
        result = classify_attempt(0, log, [])
        assert isinstance(result, ClassificationResult)
        assert result.reason is TerminationReason.SUCCESS
        assert result.has_progress is True

    def test_classification_result_no_progress_flag(self, tmp_path):
        log = _write(tmp_path / "log", "Execution finished with 1\n")
        result = classify_attempt(1, log, [])
        assert result.has_progress is False


# ---------------------------------------------------------------------------
# NodeAllocation
# ---------------------------------------------------------------------------


class TestNodeAllocation:
    def _make(self, tmp_path, full=("h1", "h2", "h3", "h4", "h5"), active=3):
        hf = tmp_path / "active.hostfile"
        bf = tmp_path / "bad_nodes.txt"
        return (
            NodeAllocation.from_full_nodelist(list(full), active, hf, bf),
            hf,
            bf,
        )

    def test_split_active_and_spare(self, tmp_path):
        alloc, hf, bf = self._make(tmp_path)
        assert alloc.active == ["h1", "h2", "h3"]
        assert list(alloc.spare) == ["h4", "h5"]
        assert hf.read_text() == "h1\nh2\nh3\n"
        assert bf.read_text() == ""

    def test_split_rejects_too_many_active(self, tmp_path):
        hf = tmp_path / "active.hostfile"
        bf = tmp_path / "bad_nodes.txt"
        with pytest.raises(ValueError, match="only"):
            NodeAllocation.from_full_nodelist(["h1"], 5, hf, bf)

    def test_swap_in_replaces_named_host(self, tmp_path):
        alloc, hf, bf = self._make(tmp_path)
        swaps = alloc.swap_in(["h2"])
        assert swaps == [("h2", "h4")]
        assert alloc.active == ["h1", "h4", "h3"]
        assert list(alloc.spare) == ["h5"]
        # Persisted on disk for the next launcher attempt.
        assert hf.read_text() == "h1\nh4\nh3\n"
        # Bad nodes appended for postmortem, with provenance. No
        # attempt= column: swap_in() was called without one, and an
        # absent column beats a fabricated one.
        assert bf.read_text() == "h2  scraped\n"

    def test_swap_in_skips_hosts_not_in_active(self, tmp_path):
        alloc, _, _ = self._make(tmp_path)
        swaps = alloc.swap_in(["not-in-active"])
        assert swaps == []
        # No spare consumed.
        assert list(alloc.spare) == ["h4", "h5"]

    def test_swap_in_multiple_consumes_multiple_spares(self, tmp_path):
        alloc, hf, _ = self._make(tmp_path)
        swaps = alloc.swap_in(["h1", "h2"])
        assert swaps == [("h1", "h4"), ("h2", "h5")]
        assert alloc.active == ["h4", "h5", "h3"]
        assert list(alloc.spare) == []
        assert hf.read_text() == "h4\nh5\nh3\n"

    def test_swap_in_raises_when_out_of_spares(self, tmp_path):
        alloc, _, _ = self._make(
            tmp_path, full=("h1", "h2", "h3"), active=3
        )
        with pytest.raises(RuntimeError, match="out of spare"):
            alloc.swap_in(["h1"])

    def test_swap_one_blind_rotates_first_active(self, tmp_path):
        alloc, hf, bf = self._make(tmp_path)
        bad, spare = alloc.swap_one_blind()
        assert bad == "h1" and spare == "h4"
        assert alloc.active == ["h4", "h2", "h3"]
        assert list(alloc.spare) == ["h5"]
        assert hf.read_text() == "h4\nh2\nh3\n"
        # Recorded as a GUESS, not as evidence -- nothing implicated h1.
        assert bf.read_text() == "h1  blind\n"

    def test_swap_one_blind_raises_when_no_spares(self, tmp_path):
        alloc, _, _ = self._make(
            tmp_path, full=("h1", "h2"), active=2
        )
        with pytest.raises(RuntimeError, match="out of spare"):
            alloc.swap_one_blind()

    def test_has_spares_property(self, tmp_path):
        alloc, _, _ = self._make(tmp_path)
        assert alloc.has_spares
        # Drain
        alloc.swap_one_blind()
        alloc.swap_one_blind()
        assert not alloc.has_spares


# ---------------------------------------------------------------------------
# Bad-node provenance (#233): evidence vs guess
# ---------------------------------------------------------------------------


class TestBadNodeProvenance:
    """A scraped host was *named* by a failure signature; a blind
    host was evicted on a guess. ``bad_nodes.txt`` recorded them
    identically before #233, so a postmortem could not tell an
    operator which hosts were actually shown to be faulty."""

    def _make(self, tmp_path, full=("h1", "h2", "h3", "h4", "h5"), active=3):
        hf = tmp_path / "active.hostfile"
        bf = tmp_path / "bad_nodes.txt"
        return (
            NodeAllocation.from_full_nodelist(list(full), active, hf, bf),
            bf,
        )

    def test_provenance_words_on_disk_are_the_literal_labels(
        self, tmp_path
    ):
        """Anchor the on-disk words, not just the accessors.

        The other tests here compare ``scraped_bad_hosts()`` against
        ``blind_bad_hosts()``. That passes even if BOTH the writer and
        the accessor's comparison are flipped to the same wrong label,
        because the two stay self-consistent -- verified: a mutant
        flipping ``PROVENANCE_BLIND`` at both the write site and the
        accessor's ``==`` left all 167 tests green.

        An operator greps this file for the word ``blind``, so the word
        itself is the contract. Assert the exact bytes.
        """
        alloc, bf = self._make(tmp_path)
        alloc.swap_in(["h2"], attempt=1)
        alloc.swap_one_blind(attempt=2)
        assert bf.read_text() == "h2  scraped  attempt=1\nh1  blind  attempt=2\n"

    def test_hostname_stays_in_column_one(self, tmp_path):
        # The compatibility contract: bare-hostname consumers keep
        # working because column 1 is still just the hostname.
        alloc, bf = self._make(tmp_path)
        alloc.swap_in(["h2"], attempt=1)
        alloc.swap_one_blind(attempt=2)
        col1 = [line.split()[0] for line in bf.read_text().splitlines()]
        assert col1 == ["h2", "h1"]

    def test_scraped_and_blind_are_distinguishable_on_disk(self, tmp_path):
        alloc, bf = self._make(tmp_path)
        alloc.swap_in(["h2"], attempt=1)
        alloc.swap_one_blind(attempt=2)
        assert bf.read_text() == (
            "h2  scraped  attempt=1\nh1  blind  attempt=2\n"
        )

    def test_attempt_column_omitted_when_unknown(self, tmp_path):
        # Do not fabricate an attempt number the caller never gave.
        alloc, bf = self._make(tmp_path)
        alloc.swap_in(["h2"])
        assert bf.read_text() == "h2  scraped\n"
        assert alloc.bad_nodes[0].attempt is None

    def test_in_memory_records_mirror_the_file(self, tmp_path):
        alloc, bf = self._make(tmp_path)
        alloc.swap_in(["h2"], attempt=1)
        alloc.swap_one_blind(attempt=2)
        assert alloc.bad_nodes == [
            BadNodeRecord("h2", PROVENANCE_SCRAPED, 1),
            BadNodeRecord("h1", PROVENANCE_BLIND, 2),
        ]
        assert alloc.bad_nodes == parse_bad_nodes_file(bf)

    def test_scraped_and_blind_accessors_partition_the_records(
        self, tmp_path
    ):
        # The motivating question for a future final attempt: "was
        # anything actually SHOWN to be bad?" -- h2 was, h1 was not.
        alloc, _ = self._make(tmp_path)
        alloc.swap_in(["h2"], attempt=1)
        alloc.swap_one_blind(attempt=2)
        assert alloc.scraped_bad_hosts() == ["h2"]
        assert alloc.blind_bad_hosts() == ["h1"]

    def test_no_evidence_at_all_when_every_eviction_was_a_guess(
        self, tmp_path
    ):
        alloc, _ = self._make(tmp_path)
        alloc.swap_one_blind(attempt=1)
        alloc.swap_one_blind(attempt=2)
        assert alloc.scraped_bad_hosts() == []
        assert len(alloc.blind_bad_hosts()) == 2

    def test_parse_tolerates_legacy_bare_hostname_file(self, tmp_path):
        # Artifacts written before #233 must stay readable.
        legacy = tmp_path / "bad_nodes.txt"
        legacy.write_text("hostA\nhostB\n")
        assert parse_bad_nodes_file(legacy) == [
            BadNodeRecord("hostA", "", None),
            BadNodeRecord("hostB", "", None),
        ]

    def test_parse_skips_blank_lines(self, tmp_path):
        f = tmp_path / "bad_nodes.txt"
        f.write_text("\nhostA  blind  attempt=3\n\n")
        assert parse_bad_nodes_file(f) == [
            BadNodeRecord("hostA", PROVENANCE_BLIND, 3)
        ]

    def test_parse_of_empty_file_is_empty(self, tmp_path):
        f = tmp_path / "bad_nodes.txt"
        f.write_text("")
        assert parse_bad_nodes_file(f) == []

    def test_parse_tolerates_unparseable_attempt_token(self, tmp_path):
        f = tmp_path / "bad_nodes.txt"
        f.write_text("hostA  blind  attempt=notanumber\n")
        assert parse_bad_nodes_file(f) == [
            BadNodeRecord("hostA", PROVENANCE_BLIND, None)
        ]

    def test_loop_threads_the_real_attempt_number_through(
        self, tmp_path, monkeypatch
    ):
        # Two failing attempts, both unclassified -> two blind
        # rotations, recorded as attempts 1 and 2 (not 0, not 1/1).
        config = _config(tmp_path)
        allocation = _alloc(tmp_path, full=("h1", "h2", "h3", "h4"), active=2)
        runner = _FakeRunner(
            [
                (1, "Execution finished with 1\niter step=1\n"),
                (1, "Execution finished with 1\niter step=2\n"),
                (0, "Execution finished with 0\niter step=3\n"),
            ]
        )
        rc = _run(monkeypatch, config, allocation, runner)
        assert rc == 0
        assert [(r.provenance, r.attempt) for r in allocation.bad_nodes] == [
            (PROVENANCE_BLIND, 1),
            (PROVENANCE_BLIND, 2),
        ]


# ---------------------------------------------------------------------------
# run_with_auto_retry — the loop, with a stubbed scrape_fn
# ---------------------------------------------------------------------------


class _FakeRunner:
    """Stand-in for ``_run_attempt_with_tee``.

    Each call writes ``log_text`` to the requested attempt-N.log
    path and returns the corresponding rc. The list of (rc, log)
    pairs is consumed in order; if exhausted, raises so the test
    catches an unexpected extra attempt.
    """

    def __init__(self, attempts: list[tuple[int, str]]):
        self.attempts = list(attempts)
        self.calls: list[tuple[list[str], Path, int]] = []

    def __call__(self, cmd, log_path: Path, idle_timeout_s: int) -> int:
        if not self.attempts:
            raise AssertionError(
                "ran out of canned attempts — loop made more "
                "attempts than the test expected"
            )
        rc, text = self.attempts.pop(0)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(text)
        self.calls.append((list(cmd), log_path, idle_timeout_s))
        return rc


def _config(tmp_path: Path, **overrides) -> AutoRetryConfig:
    """Test-friendly default AutoRetryConfig (no real cmd)."""
    base = dict(
        cmd=["echo", "x"],
        log_dir=tmp_path / "logs",
        idle_timeout_s=0,  # disable watchdog for tests
        max_failover_retries=None,
    )
    base.update(overrides)
    # mypy/dict-merge tolerance
    return AutoRetryConfig(**base)  # type: ignore[arg-type]


def _alloc(tmp_path: Path, full=("h1", "h2", "h3", "h4"), active=2):
    hf = tmp_path / "active.hostfile"
    bf = tmp_path / "bad_nodes.txt"
    return NodeAllocation.from_full_nodelist(list(full), active, hf, bf)


def _run(
    monkeypatch,
    config,
    allocation,
    fake_runner,  # duck-typed: any callable (cmd, log_path, idle_timeout_s) -> int
    scrape_fn: Callable[[Path], list[str]] = lambda _: [],
    sleep_capture: list | None = None,
):
    """Drive run_with_auto_retry with the fake runner.

    Also monkeypatches time.sleep so the backoff doesn't actually
    sleep during tests — captured into ``sleep_capture`` for
    assertions if provided.
    """
    monkeypatch.setattr(
        "ezpz.launch_autoretry._run_attempt_with_tee", fake_runner
    )

    captured = sleep_capture if sleep_capture is not None else []

    def _no_sleep(s):
        captured.append(s)

    monkeypatch.setattr("ezpz.launch_autoretry.time.sleep", _no_sleep)

    return run_with_auto_retry(config, allocation, scrape_fn=scrape_fn)


class TestRunWithAutoRetry:
    def test_success_first_attempt(self, tmp_path, monkeypatch):
        config = _config(tmp_path)
        allocation = _alloc(tmp_path)
        runner = _FakeRunner([(0, "Execution finished with 0\n")])
        rc = _run(monkeypatch, config, allocation, runner)
        assert rc == 0
        assert len(runner.calls) == 1

    def test_succeeds_on_second_attempt_after_blind_rotation(
        self, tmp_path, monkeypatch
    ):
        config = _config(tmp_path)
        allocation = _alloc(tmp_path)
        runner = _FakeRunner(
            [
                (1, "Execution finished with 1\niter step=1 loss=0.1\n"),
                (0, "Execution finished with 0\n"),
            ]
        )
        rc = _run(monkeypatch, config, allocation, runner)
        assert rc == 0
        assert len(runner.calls) == 2
        # One spare consumed by the blind rotation.
        assert list(allocation.spare) == ["h4"]

    def test_named_bad_node_swap_then_success(
        self, tmp_path, monkeypatch
    ):
        config = _config(tmp_path)
        allocation = _alloc(tmp_path)
        runner = _FakeRunner(
            [
                (1, "Execution finished with 1\niter step=1\n"),
                (0, "Execution finished with 0\n"),
            ]
        )

        def scrape(_log: Path):
            # First call: name h1 as bad. Second call: log shows
            # success, but the loop calls scrape regardless.
            return ["h1"] if not allocation.bad_nodes_path.read_text() else []

        rc = _run(monkeypatch, config, allocation, runner, scrape_fn=scrape)
        assert rc == 0
        # Named swap: h1 → h3 (first spare)
        assert "h1" not in allocation.active
        assert "h3" in allocation.active
        # The loop threads its attempt counter through: h1 was
        # retired on attempt 1, and it was NAMED by the scraper.
        assert (
            allocation.bad_nodes_path.read_text() == "h1  scraped  attempt=1\n"
        )

    def test_walltime_no_retry(self, tmp_path, monkeypatch):
        config = _config(tmp_path)
        allocation = _alloc(tmp_path)
        runner = _FakeRunner([(143, "Execution finished with 0\n")])
        rc = _run(monkeypatch, config, allocation, runner)
        assert rc == 143
        assert len(runner.calls) == 1

    def test_stuck_pre_training_two_zero_progress_attempts(
        self, tmp_path, monkeypatch
    ):
        config = _config(tmp_path)
        allocation = _alloc(tmp_path)
        # Both attempts have NO step= markers → STUCK guard fires
        # on the second attempt.
        runner = _FakeRunner(
            [
                (1, "Execution finished with 1\nimport error\n"),
                (1, "Execution finished with 1\nimport error\n"),
            ]
        )
        rc = _run(monkeypatch, config, allocation, runner)
        assert rc == 1
        assert len(runner.calls) == 2

    def test_unattributed_io_retries_without_consuming_a_spare(
        self, tmp_path, monkeypatch
    ):
        """#231 at the loop: the allocation must be untouched.

        The classifier deciding RETRYABLE_UNATTRIBUTED is only half of
        it -- the loop has to honour that by NOT swapping.
        """
        config = _config(tmp_path)
        allocation = _alloc(tmp_path)
        spares_before = list(allocation.spare)
        enospc = (
            "Execution finished with 1\n"
            "[rank23]: OSError: [Errno 28] No space left on device\n"
        )
        runner = _FakeRunner(
            [(1, enospc), (0, "Execution finished with 0\n")]
        )
        rc = _run(
            monkeypatch,
            config,
            allocation,
            runner,
            scrape_fn=lambda _p: ["h1"],
        )

        assert rc == 0
        assert len(runner.calls) == 2, "the storage failure was not retried"
        assert list(allocation.spare) == spares_before, (
            "a spare was consumed for a failure that named no host"
        )
        assert allocation.bad_nodes_path.read_text() == "", (
            "a healthy host was written to bad_nodes.txt on a storage "
            "failure"
        )
        assert "h1" in allocation.active, "the named bystander was evicted"

    def test_unattributed_budget_is_spent_then_swapping_resumes(
        self, tmp_path, monkeypatch
    ):
        """The bound, threaded end-to-end through the loop.

        The counter keys off the LOG's storage signature, not off the
        verdict: keying off the verdict would reset the budget on the
        very swap that spent it, so the same failure would alternate
        free-retry / swap forever instead of being bounded.

        Every attempt here is an identical ENOSPC. The budget covers
        the first N, then each further attempt burns a spare.
        """
        config = _config(tmp_path)
        # 2 active + 2 spares.
        allocation = _alloc(tmp_path, full=("h1", "h2", "h3", "h4"), active=2)
        enospc = (
            "Execution finished with 1\niter=5\n"
            "[rank23]: OSError: [Errno 28] No space left on device\n"
        )
        # budget free retries, then one attempt per spare, then a final
        # attempt that finds no spares and stops. `_FakeRunner` raises
        # on an extra call, so a regression that removes the bound
        # fails here rather than looping forever.
        n_attempts = _MAX_CONSECUTIVE_UNATTRIBUTED + 2 + 1
        runner = _FakeRunner([(1, enospc)] * n_attempts)
        rc = _run(monkeypatch, config, allocation, runner)

        assert rc == 1
        assert len(runner.calls) == n_attempts, (
            "expected the budget to be spent and then normal swapping to "
            f"resume; got {len(runner.calls)} attempts"
        )
        assert list(allocation.spare) == [], "spares were never consumed"

    def test_exhausted_when_spares_drained(self, tmp_path, monkeypatch):
        config = _config(tmp_path)
        # 1 spare → 1 swap possible, then EXHAUSTED on next failure.
        allocation = _alloc(
            tmp_path, full=("h1", "h2", "h3"), active=2
        )
        runner = _FakeRunner(
            [
                (1, "Execution finished with 1\niter step=1\n"),
                (1, "Execution finished with 1\niter step=2\n"),
            ]
        )
        rc = _run(monkeypatch, config, allocation, runner)
        assert rc == 1
        # 1st attempt fails → blind swap (consumes h3). 2nd attempt
        # fails with no spares left → EXHAUSTED, no 3rd attempt.
        assert len(runner.calls) == 2
        assert list(allocation.spare) == []

    def test_max_failover_retries_cap(self, tmp_path, monkeypatch):
        # 3 spares but cap=1 → attempt 1 + 1 retry = 2 total, then bail.
        config = _config(tmp_path, max_failover_retries=1)
        allocation = _alloc(
            tmp_path, full=("h1", "h2", "h3", "h4", "h5"), active=2
        )
        runner = _FakeRunner(
            [
                (1, "Execution finished with 1\niter step=1\n"),
                (1, "Execution finished with 1\niter step=2\n"),
            ]
        )
        rc = _run(monkeypatch, config, allocation, runner)
        assert rc == 1
        assert len(runner.calls) == 2

    def test_max_failover_retries_zero_no_retry(
        self, tmp_path, monkeypatch
    ):
        # Codex P2 regression: cap=0 means "no retries", just the
        # initial attempt. Previously the loop would sleep for
        # backoff before checking the cap, burning 5s on the way
        # to immediate exit.
        config = _config(tmp_path, max_failover_retries=0)
        allocation = _alloc(tmp_path)
        runner = _FakeRunner(
            [(1, "Execution finished with 1\niter step=1\n")]
        )
        sleeps: list[float] = []
        rc = _run(
            monkeypatch,
            config,
            allocation,
            runner,
            sleep_capture=sleeps,
        )
        assert rc == 1
        assert len(runner.calls) == 1
        # Critical: no backoff sleep was issued on the way to giving
        # up. The runner's first (and only) attempt happens before
        # any sleep call.
        assert sleeps == [], f"unexpected sleeps: {sleeps}"

    def test_max_failover_retries_one_sleeps_once(
        self, tmp_path, monkeypatch
    ):
        # Companion to the cap=0 test: cap=1 means "one retry", so
        # we DO sleep once (before attempt 2) but NOT a second time
        # on the way to the cap-exhausted exit.
        config = _config(tmp_path, max_failover_retries=1)
        allocation = _alloc(
            tmp_path, full=("h1", "h2", "h3", "h4"), active=2
        )
        runner = _FakeRunner(
            [
                (1, "Execution finished with 1\niter step=1\n"),
                (1, "Execution finished with 1\niter step=2\n"),
            ]
        )
        sleeps: list[float] = []
        _run(
            monkeypatch,
            config,
            allocation,
            runner,
            sleep_capture=sleeps,
        )
        # Exactly one backoff sleep (between attempt 1 and 2), none
        # before the cap-exit.
        assert len(sleeps) == 1, f"unexpected sleeps: {sleeps}"

    def test_progress_clears_stuck_guard_for_next_attempt(
        self, tmp_path, monkeypatch
    ):
        # Attempt 1: no progress (would trip the guard on its own).
        # Attempt 2: progress (clears the guard). Attempt 3: no
        # progress again — but prior was YES, so guard doesn't trip.
        config = _config(tmp_path)
        allocation = _alloc(
            tmp_path, full=("h1", "h2", "h3", "h4"), active=2
        )
        runner = _FakeRunner(
            [
                (1, "Execution finished with 1\nimport error\n"),
                (1, "Execution finished with 1\niter step=3 loss=0.2\n"),
                (0, "Execution finished with 0\niter step=10\n"),
            ]
        )
        rc = _run(monkeypatch, config, allocation, runner)
        assert rc == 0
        assert len(runner.calls) == 3

    def test_sigint_during_attempt_returns_interrupted(
        self, tmp_path, monkeypatch
    ):
        # Row 9 of the termination matrix: a KeyboardInterrupt raised
        # by _run_attempt_with_tee (Ctrl-C from the user, or any
        # SIGINT-equivalent during the child's lifetime) propagates
        # up through run_with_auto_retry as INTERRUPTED. Returns
        # 128 + SIGINT (130 on POSIX), logs FAILOVER STOP: interrupted,
        # does not retry.
        import signal as _signal
        config = _config(tmp_path)
        allocation = _alloc(tmp_path)

        sigint_raiser_calls = []

        def _raises_sigint(cmd, log_path: Path, idle_timeout_s: int) -> int:
            # Simulate Ctrl-C: write a partial log (the child got
            # killed mid-attempt) then raise KeyboardInterrupt as
            # the real _run_attempt_with_tee would after SIGINT
            # reaches it.
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("starting...\nkilled by user\n")
            sigint_raiser_calls.append(log_path)
            raise KeyboardInterrupt()

        rc = _run(monkeypatch, config, allocation, _raises_sigint)
        assert rc == 128 + _signal.SIGINT
        # Exactly one attempt before the interrupt — NO retry.
        assert len(sigint_raiser_calls) == 1
        # No nodes swapped — the interrupt short-circuited before
        # the classifier ran.
        assert allocation.bad_nodes_path.read_text() == ""

    def test_sigint_on_first_attempt_doesnt_consume_spares(
        self, tmp_path, monkeypatch
    ):
        # Specifically: Ctrl-C on the very first attempt must not
        # touch the spare pool. Catches a regression where the
        # interrupt handler somehow falls through into the swap
        # logic.
        config = _config(tmp_path)
        allocation = _alloc(tmp_path)
        original_spare = list(allocation.spare)

        def _raises_sigint(cmd, log_path: Path, idle_timeout_s: int) -> int:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("")
            raise KeyboardInterrupt()

        _run(monkeypatch, config, allocation, _raises_sigint)
        assert list(allocation.spare) == original_spare

    def test_unbounded_default_runs_until_exhaustion(
        self, tmp_path, monkeypatch
    ):
        # max_failover_retries=None and 3 spares → loop runs until
        # spares are drained, never hits a numeric cap.
        config = _config(tmp_path, max_failover_retries=None)
        allocation = _alloc(
            tmp_path, full=("h1", "h2", "h3", "h4", "h5"), active=2
        )
        # Each attempt makes some progress (clears STUCK guard)
        # but fails. Should exhaust 3 spares → 4 attempts total
        # (initial + 3 retries), then EXHAUSTED on the 4th's
        # classifier (has_spares=False).
        attempts = [
            (1, f"Execution finished with 1\niter step={i}\n")
            for i in range(1, 5)
        ]
        runner = _FakeRunner(attempts)
        rc = _run(monkeypatch, config, allocation, runner)
        assert rc == 1
        assert len(runner.calls) == 4


# ---------------------------------------------------------------------------
# Argparse: cross-flag validation
# ---------------------------------------------------------------------------


class TestArgparseValidation:
    def test_auto_retry_requires_explicit_size(self):
        """Neither --nproc nor --nhosts -> refuse.

        What auto-retry needs is the ACTIVE HOST COUNT; with no size
        flag at all there is nothing to split the allocation on.
        """
        with pytest.raises(SystemExit, match="requires the active size"):
            parse_args(["--auto-retry", "--", "echo", "x"])

    @pytest.mark.parametrize(
        "flag", ["--nhosts", "-nh", "--nnodes", "--nhost", "--nnode"]
    )
    def test_auto_retry_accepts_nhosts_instead_of_nproc(self, flag):
        """--nhosts states the active host count directly, so it is a
        first-class alternative to --nproc (which only implies it)."""
        args = parse_args(["--auto-retry", flag, "4", "--", "echo", "x"])
        assert args.auto_retry is True
        assert args.nhosts == 4
        assert args.nproc == -1  # never supplied

    @pytest.mark.parametrize("flag,val", [
        ("--nhosts", "0"), ("--nhosts", "-5"),
        ("--np", "0"), ("--np", "-3"),
    ])
    def test_auto_retry_rejects_nonpositive_size(self, flag, val):
        """'provided but invalid' must not be reported as 'not provided'.

        Both flags default to -1, so we can tell the two apart. Telling
        a user who typed `--nhosts 0` to "pass --nhosts" is confusing.
        """
        with pytest.raises(SystemExit, match="must be > 0"):
            parse_args(["--auto-retry", flag, val, "--", "echo", "x"])

    def test_auto_retry_accepts_both_nproc_and_nhosts(self):
        args = parse_args(
            ["--auto-retry", "--np", "48", "--nhosts", "4", "--",
             "echo", "x"]
        )
        assert args.nproc == 48
        assert args.nhosts == 4

    def test_auto_retry_mutex_with_retries(self):
        with pytest.raises(SystemExit, match="mutually exclusive"):
            parse_args(
                ["--auto-retry", "--retries", "3", "--np", "8", "--",
                 "echo", "x"]
            )

    def test_auto_retry_with_zero_retries_is_fine(self):
        # --retries defaults to 0; not providing it shouldn't trip
        # the mutex check (only nonzero --retries conflicts).
        args = parse_args(["--auto-retry", "--np", "8", "--", "echo", "x"])
        assert args.auto_retry is True
        assert args.retries == 0

    def test_spare_nodes_accepts_auto_literal(self):
        args = parse_args(
            ["--auto-retry", "--spare-nodes", "auto", "--np", "8",
             "--", "echo", "x"]
        )
        assert args.spare_nodes == "auto"

    def test_spare_nodes_accepts_int(self):
        args = parse_args(
            ["--auto-retry", "--spare-nodes", "4", "--np", "8",
             "--", "echo", "x"]
        )
        assert args.spare_nodes == 4

    def test_spare_nodes_rejects_uppercase_auto(self):
        # Case-sensitive: only the literal lowercase "auto" works.
        # (Same case-handling lesson as machine= override on the
        # scraper — see ezpz.failover.scrape._resolve_machine_key.)
        with pytest.raises(SystemExit):
            parse_args(
                ["--auto-retry", "--spare-nodes", "AUTO", "--np", "8",
                 "--", "echo", "x"]
            )

    def test_spare_nodes_rejects_negative(self):
        with pytest.raises(SystemExit):
            parse_args(
                ["--auto-retry", "--spare-nodes", "-1", "--np", "8",
                 "--", "echo", "x"]
            )

    def test_max_failover_retries_rejects_negative(self):
        with pytest.raises(SystemExit):
            parse_args(
                ["--auto-retry", "--max-failover-retries", "-1",
                 "--np", "8", "--", "echo", "x"]
            )

    def test_back_compat_no_auto_retry(self):
        # Existing --retries / --timeout flags still work without
        # --auto-retry.
        args = parse_args(
            ["--np", "8", "--retries", "3", "--timeout", "600",
             "--", "echo", "x"]
        )
        assert args.auto_retry is False
        assert args.retries == 3
        assert args.idle_timeout_s == 600


# ---------------------------------------------------------------------------
# Helpers in launch.py — the bridge between CLI args and the loop
# ---------------------------------------------------------------------------


class TestAutoRetryActiveSizeSource:
    """`launch(auto_retry=True)` accepts nhosts OR ngpus.

    The loop only ever needs the ACTIVE HOST COUNT. nhosts states it
    directly; ngpus implies it via ranks->hosts. These tests pin that
    both routes reach _resolve_auto_retry_allocation with the right
    host count, and that nhosts is used VERBATIM (no ranks->hosts
    rounding applied to a number that is already a host count).
    """

    @staticmethod
    def _stub_scheduler(monkeypatch):
        """Make launch() believe it is inside a live PBS job."""
        import ezpz.launch as L

        monkeypatch.setattr(L, "get_active_jobid", lambda: "12345")
        monkeypatch.setattr(
            L, "get_nodelist_of_active_job",
            lambda: [f"h{i}" for i in range(8)],
        )
        monkeypatch.setattr(
            L, "get_hostfile_of_active_job", lambda: None
        )
        return L

    def _capture_nhosts_active(self, monkeypatch, **launch_kw):
        """Run launch() far enough to record the host count it derives."""
        L = self._stub_scheduler(monkeypatch)
        seen = {}

        def _fake_resolve_alloc(pool, nhosts_active, spare, log_dir):
            seen["nhosts_active"] = nhosts_active
            raise _StopHere()

        monkeypatch.setattr(
            L, "_resolve_auto_retry_node_pool", lambda *a, **k: [
                f"h{i}" for i in range(8)
            ]
        )
        monkeypatch.setattr(
            L, "_resolve_auto_retry_allocation", _fake_resolve_alloc
        )
        monkeypatch.setattr(L, "_auto_retry_log_dir", lambda jobid: Path("/tmp"))
        monkeypatch.setattr(L.ezpz, "get_gpus_per_node", lambda: 12)
        try:
            L.launch(cmd_to_launch=["echo", "x"], auto_retry=True, **launch_kw)
        except _StopHere:
            pass
        return seen.get("nhosts_active")

    def test_nhosts_used_verbatim(self, monkeypatch):
        got = self._capture_nhosts_active(monkeypatch, nhosts=4)
        assert got == 4, (
            "nhosts is already a host count and must be used as-is, "
            f"not re-derived; got {got}"
        )

    def test_ngpus_still_converts_to_hosts(self, monkeypatch):
        # 24 ranks / 12 per node -> 2 hosts (unchanged behavior).
        got = self._capture_nhosts_active(monkeypatch, ngpus=24)
        assert got == 2

    def test_nhosts_wins_when_both_given(self, monkeypatch):
        # ngpus=24 would imply 2 hosts; explicit nhosts=3 must win.
        got = self._capture_nhosts_active(monkeypatch, ngpus=24, nhosts=3)
        assert got == 3

    def test_neither_raises(self, monkeypatch):
        L = self._stub_scheduler(monkeypatch)
        with pytest.raises(ValueError, match="nhosts or ngpus"):
            L.launch(cmd_to_launch=["echo", "x"], auto_retry=True)

    def test_nonpositive_nhosts_raises(self, monkeypatch):
        L = self._stub_scheduler(monkeypatch)
        with pytest.raises(ValueError, match="nhosts must be > 0"):
            L.launch(cmd_to_launch=["echo", "x"], auto_retry=True, nhosts=0)

    def test_nhosts_route_does_not_probe_gpus(self, monkeypatch):
        """GPU detection must not run on the nhosts route.

        An explicit host count IS the answer, and
        ezpz.get_gpus_per_node() can raise ModuleNotFoundError on a
        launcher/login node with no torch -- which would break a
        perfectly well-specified `--auto-retry --nhosts N`.
        """
        L = self._stub_scheduler(monkeypatch)

        def _boom():
            raise ModuleNotFoundError("No module named 'torch'")

        monkeypatch.setattr(L.ezpz, "get_gpus_per_node", _boom)
        seen = {}

        def _fake_alloc(pool, nhosts_active, spare, log_dir):
            seen["n"] = nhosts_active
            raise _StopHere()

        monkeypatch.setattr(
            L, "_resolve_auto_retry_node_pool",
            lambda *a, **k: [f"h{i}" for i in range(8)],
        )
        monkeypatch.setattr(L, "_resolve_auto_retry_allocation", _fake_alloc)
        monkeypatch.setattr(L, "_auto_retry_log_dir", lambda jobid: Path("/tmp"))
        try:
            L.launch(cmd_to_launch=["echo", "x"], auto_retry=True, nhosts=4)
        except _StopHere:
            pass
        assert seen.get("n") == 4

    @pytest.mark.parametrize("bad", [0, -4])
    def test_nonpositive_ngpus_raises(self, monkeypatch, bad):
        """Symmetric with the nhosts guard: _ranks_to_hosts(0, n) == 0,
        which would request a zero-host active set."""
        L = self._stub_scheduler(monkeypatch)
        monkeypatch.setattr(L.ezpz, "get_gpus_per_node", lambda: 12)
        with pytest.raises(ValueError, match="ngpus must be > 0"):
            L.launch(cmd_to_launch=["echo", "x"], auto_retry=True, ngpus=bad)


class _StopHere(Exception):
    """Sentinel: stop launch() once the host count has been observed."""


class TestRanksToHosts:
    """Ceiling-divide rank counts to host counts."""

    def test_exact_division(self):
        # 24 ranks on 12-GPU nodes → 2 hosts cleanly.
        assert _ranks_to_hosts(24, 12) == 2

    def test_single_host(self):
        # 8 ranks on 12-GPU nodes → 1 host (everything fits).
        assert _ranks_to_hosts(8, 12) == 1

    def test_round_up_on_overflow(self):
        # 13 ranks on 12-GPU nodes → 2 hosts. The point: a partial
        # host still needs to be reserved or rank 12 has nowhere to
        # land. The opposite (`13 // 12 = 1`) would drop a rank.
        assert _ranks_to_hosts(13, 12) == 2

    def test_polaris_4_gpu_nodes(self):
        # Realistic Polaris example: 12 ranks on 4-GPU nodes.
        assert _ranks_to_hosts(12, 4) == 3
        assert _ranks_to_hosts(13, 4) == 4

    def test_one_rank(self):
        # Edge case: 1 rank always needs 1 host regardless of ppn.
        assert _ranks_to_hosts(1, 12) == 1
        assert _ranks_to_hosts(1, 1) == 1


class TestResolveAutoRetryNodePool:
    """--hostfile beats scheduler nodelist; either-empty errors."""

    def test_hostfile_takes_priority_over_scheduler_nodelist(
        self, tmp_path
    ):
        # User pre-filtered their nodelist (e.g. dropped known-bad
        # nodes from a previous job). Silently switching to the
        # scheduler's larger list would undo that work.
        hf = tmp_path / "filtered.hostfile"
        hf.write_text("good1\ngood2\ngood3\n")
        scheduler = ["bad1", "good1", "bad2", "good2", "bad3", "good3"]
        pool = _resolve_auto_retry_node_pool(hf, scheduler)
        assert pool == ["good1", "good2", "good3"]

    def test_hostfile_strips_whitespace_and_blank_lines(self, tmp_path):
        hf = tmp_path / "messy.hostfile"
        # PBS_NODEFILE-style files can have trailing whitespace and
        # an EOF newline; we tolerate both rather than splitting and
        # producing empty hostnames.
        hf.write_text("  host1  \n\nhost2\n   \nhost3\n\n")
        assert _resolve_auto_retry_node_pool(hf, None) == [
            "host1",
            "host2",
            "host3",
        ]

    def test_falls_back_to_scheduler_nodelist_when_no_hostfile(self):
        pool = _resolve_auto_retry_node_pool(None, ["h1", "h2", "h3"])
        assert pool == ["h1", "h2", "h3"]

    def test_empty_hostfile_errors(self, tmp_path):
        hf = tmp_path / "empty.hostfile"
        hf.write_text("")
        with pytest.raises(SystemExit, match="empty"):
            _resolve_auto_retry_node_pool(hf, ["h1", "h2"])

    def test_hostfile_with_only_whitespace_errors(self, tmp_path):
        # `\n\n   \n\n` is "empty" by the same logic as a truly
        # empty file — all candidate lines were blank.
        hf = tmp_path / "blank.hostfile"
        hf.write_text("\n\n   \n\n")
        with pytest.raises(SystemExit, match="empty"):
            _resolve_auto_retry_node_pool(hf, ["h1"])

    def test_missing_hostfile_errors(self, tmp_path):
        hf = tmp_path / "nonexistent.hostfile"
        with pytest.raises(SystemExit, match="failed to read"):
            _resolve_auto_retry_node_pool(hf, ["h1"])

    def test_no_hostfile_no_scheduler_nodelist_errors(self):
        with pytest.raises(SystemExit, match="failed to read"):
            _resolve_auto_retry_node_pool(None, None)

    def test_no_hostfile_empty_scheduler_nodelist_errors(self):
        with pytest.raises(SystemExit, match="failed to read"):
            _resolve_auto_retry_node_pool(None, [])


class TestAutoRetryLogDir:
    def test_strips_pbs_jobid_suffix(self, tmp_path, monkeypatch):
        # PBS jobids on Aurora are formatted as `<num>.aurora-pbs-...`;
        # the log dir name uses only the leading numeric segment so
        # ls'ing logs/ doesn't get a wall of hostnames.
        monkeypatch.chdir(tmp_path)
        result = _auto_retry_log_dir("12345.aurora-pbs-0001.alcf.anl.gov")
        assert result == tmp_path / "logs" / "failover-12345"

    def test_handles_bare_numeric_jobid(self, tmp_path, monkeypatch):
        # SLURM-style bare numeric jobids — no `.` to split on.
        monkeypatch.chdir(tmp_path)
        result = _auto_retry_log_dir("987654")
        assert result == tmp_path / "logs" / "failover-987654"


class TestResolveAutoRetryAllocation:
    """The bridge: full PBS nodelist → NodeAllocation with active/spare split."""

    def test_auto_default_uses_full_spare_pool(self, tmp_path):
        # 10 nodes, 8 active → "auto" = 2 spares
        nodelist = [f"h{i}" for i in range(10)]
        alloc, hf = _resolve_auto_retry_allocation(
            nodelist, 8, "auto", tmp_path
        )
        assert len(alloc.active) == 8
        assert list(alloc.spare) == ["h8", "h9"]
        assert hf == tmp_path / "active.hostfile"
        # Persisted on disk so the launcher's hostfile arg picks it up.
        assert hf.read_text().splitlines() == alloc.active

    def test_none_treated_as_auto(self, tmp_path):
        # spare_nodes=None (the CLI default when --auto-retry is set
        # but --spare-nodes is omitted) behaves the same as "auto".
        nodelist = [f"h{i}" for i in range(5)]
        alloc, _ = _resolve_auto_retry_allocation(
            nodelist, 3, None, tmp_path
        )
        assert list(alloc.spare) == ["h3", "h4"]

    def test_explicit_int_caps_spare_pool(self, tmp_path):
        # 10 nodes, 8 active, --spare-nodes 1 → use only 1 spare,
        # ignore the other available host. The 10th node sits idle.
        nodelist = [f"h{i}" for i in range(10)]
        alloc, _ = _resolve_auto_retry_allocation(
            nodelist, 8, 1, tmp_path
        )
        assert len(alloc.active) == 8
        assert list(alloc.spare) == ["h8"]

    def test_explicit_int_exceeds_available_errors(self, tmp_path):
        # 10 nodes, 8 active → only 2 spare available. Asking for
        # 5 must error at parse-time-equivalent (SystemExit) rather
        # than silently using 2.
        nodelist = [f"h{i}" for i in range(10)]
        with pytest.raises(SystemExit, match="spare nodes"):
            _resolve_auto_retry_allocation(nodelist, 8, 5, tmp_path)

    def test_nproc_exceeds_allocation_errors(self, tmp_path):
        # 3 nodes, 8 active requested → impossible.
        nodelist = [f"h{i}" for i in range(3)]
        with pytest.raises(SystemExit, match="active hosts"):
            _resolve_auto_retry_allocation(nodelist, 8, "auto", tmp_path)

    def test_single_host_no_spares_succeeds(self, tmp_path):
        # 1 node, 1 active, 0 spare. Legal — the loop will just
        # surface EXHAUSTED on the first failure. We don't refuse
        # at allocation time (user might be debugging on a 1-node job).
        nodelist = ["h0"]
        alloc, _ = _resolve_auto_retry_allocation(
            nodelist, 1, "auto", tmp_path
        )
        assert alloc.active == ["h0"]
        assert list(alloc.spare) == []
        assert not alloc.has_spares

    def test_explicit_zero_spares(self, tmp_path):
        # --spare-nodes 0 explicitly: caller wants the failover loop
        # WITHOUT a swap pool. Useful for testing the classifier
        # paths in isolation. EXHAUSTED on the first failure.
        nodelist = [f"h{i}" for i in range(5)]
        alloc, _ = _resolve_auto_retry_allocation(
            nodelist, 3, 0, tmp_path
        )
        assert len(alloc.active) == 3
        assert list(alloc.spare) == []

    def test_bad_nodes_file_initialized_empty(self, tmp_path):
        nodelist = [f"h{i}" for i in range(5)]
        alloc, _ = _resolve_auto_retry_allocation(
            nodelist, 3, "auto", tmp_path
        )
        assert alloc.bad_nodes_path == tmp_path / "bad_nodes.txt"
        assert alloc.bad_nodes_path.read_text() == ""

    def test_idle_nodes_beyond_active_plus_spare_truncated(self, tmp_path):
        # 20 nodes, 8 active, --spare-nodes 2 → only 10 hosts used.
        # The other 10 sit idle. Mirrors failover_init's truncation.
        nodelist = [f"h{i}" for i in range(20)]
        alloc, _ = _resolve_auto_retry_allocation(
            nodelist, 8, 2, tmp_path
        )
        assert len(alloc.active) == 8
        assert list(alloc.spare) == ["h8", "h9"]
        # h10..h19 are NOT in the allocation.


# ---------------------------------------------------------------------------
# _run_attempt_with_tee — the real subprocess path
# ---------------------------------------------------------------------------


class TestRunAttemptWithTee:
    """The real tee+watchdog path, not the fake-runner test double.

    These exercise the actual subprocess + threading machinery. Skip
    on non-POSIX because the test scripts use `sh -c`.
    """

    def test_full_log_captured_after_child_exit(self, tmp_path):
        # Regression for the Copilot review on PR #144: the reader
        # thread may still be draining stdout when proc.poll() shows
        # an exit code. Previously _run_attempt_with_tee returned
        # immediately on poll, with only a 2s best-effort drain in
        # `finally`. Now it does a 30s explicit drain BEFORE return
        # so the classifier sees the full log.
        #
        # The child writes a large burst right before exit (more
        # than a typical 4-8KB pipe buffer can hold) and we verify
        # every line landed in the log file.
        from ezpz.launch_autoretry import _run_attempt_with_tee

        log_path = tmp_path / "burst.log"
        # 1000 lines of ~50 chars each = ~50KB, well beyond a pipe
        # buffer's instantaneous capacity. The exit comes immediately
        # after the last write, so this is exactly the "child gone
        # but pipe still draining" race.
        script = (
            "for i in $(seq 1 1000); do "
            "echo \"line $i with extra padding to push past buffer ${i}\"; "
            "done"
        )
        rc = _run_attempt_with_tee(
            ["sh", "-c", script],
            log_path,
            idle_timeout_s=0,
        )
        assert rc == 0
        lines = log_path.read_text().splitlines()
        assert len(lines) == 1000, f"got {len(lines)} lines"
        # Specifically: the LAST line — most vulnerable to truncation.
        assert "line 1000" in lines[-1]

    def test_short_program_log_captured(self, tmp_path):
        from ezpz.launch_autoretry import _run_attempt_with_tee

        log_path = tmp_path / "short.log"
        rc = _run_attempt_with_tee(
            ["sh", "-c", "echo hello; echo world"],
            log_path,
            idle_timeout_s=0,
        )
        assert rc == 0
        assert log_path.read_text().splitlines() == ["hello", "world"]

    def test_nonzero_exit_still_drains(self, tmp_path):
        # The drain path runs on any exit, not just success.
        from ezpz.launch_autoretry import _run_attempt_with_tee

        log_path = tmp_path / "fail.log"
        script = "echo before-exit; exit 7"
        rc = _run_attempt_with_tee(
            ["sh", "-c", script], log_path, idle_timeout_s=0
        )
        assert rc == 7
        assert "before-exit" in log_path.read_text()

    def test_non_utf8_bytes_do_not_crash_drain(self, tmp_path):
        """Regression: non-UTF-8 bytes in stdout must NOT crash _drain.

        Caught on Sunspot SFT job 12468338 — a 32-min, 32-node SFT
        run logged the following thread-crash mid-training:

            Exception in thread Thread-2 (_drain):
              File ".../launch_autoretry.py", line 514, in _drain
                for line in proc.stdout:
              File "<frozen codecs>", line 325, in decode
            UnicodeDecodeError: 'utf-8' codec can't decode bytes
              in position 0-1: invalid continuation byte

        Training kept going (tqdm has its own progress writer) but
        the auto-retry watchdog went deaf — if a real crash hit
        after that, it wouldn't have triggered a retry.

        Fix: `errors="replace"` on Popen. The bad byte becomes
        U+FFFD in the log; the drain loop keeps running.

        This test emits a deliberately-broken UTF-8 sequence (a
        bare 0xff byte, which can never start a valid UTF-8 code
        point) followed by normal lines. Pre-fix: drain thread
        dies, log truncates around the bad byte, the post-bad-byte
        lines never land in the log file. Post-fix: bad byte
        replaced, all lines captured.
        """
        from ezpz.launch_autoretry import _run_attempt_with_tee

        log_path = tmp_path / "bad-utf8.log"
        # printf '\xff' emits a single bare 0xff byte. Wrap with
        # ASCII bookends so we can assert lines on either side of
        # it landed in the log.
        script = (
            'echo before-bad-byte; '
            "printf '\\xff\\n'; "
            'echo after-bad-byte'
        )
        rc = _run_attempt_with_tee(
            ["sh", "-c", script], log_path, idle_timeout_s=0
        )
        assert rc == 0
        text = log_path.read_text()
        assert "before-bad-byte" in text, (
            "log missing pre-bad-byte content — drain may have "
            "crashed before flushing"
        )
        assert "after-bad-byte" in text, (
            "Regression: drain thread died on the bad UTF-8 byte. "
            "Without errors='replace' on Popen, the post-bad-byte "
            "lines never reach the log file because the iterator "
            "raises UnicodeDecodeError mid-stream."
        )


# ---------------------------------------------------------------------------
# All-ranks-segfault vs. walltime cascade; deterministic-failure stop
# ---------------------------------------------------------------------------
#
# Aurora job 8929146 (20B, 6144 ranks): every rank hit
# `Fatal Python error: Segmentation fault`, PALS tore the job down with
# SIGTERM, the aggregate was rc=143, and the loop logged
# `FAILOVER STOP: walltime (rc=143, attempt 1)` with ~42,800 s left.
# Cause: `rank N died from signal 11` is stripped as an innocent cascade
# and the crash set had no `Fatal Python error` literal.

_NRANKS = 6144


def _all_ranks_segv_log(n: int = _NRANKS, step: int | None = None) -> str:
    lines = []
    if step is not None:
        lines.append(f"[2026-10-14 10:00:00][I] iter={step} loss=1.0")
    for r in range(n):
        lines.append(f"Fatal Python error: Segmentation fault (rank {r})")
        lines.append(f"x4205c0s2b0n0: rank {r} died from signal 11")
    lines.append("Execution finished with 143")
    return "\n".join(lines) + "\n"


def _walltime_cascade_log(n: int = 1) -> str:
    return (
        "iter=500 loss=0.9\n"
        + "".join(f"x4205c0s2b0n0: rank {r} died from signal 15\n" for r in range(n))
        + "Execution finished with 143\n"
    )


@pytest.fixture
def stop_log(monkeypatch):
    """Capture the loop's log lines (the ezpz logger does not propagate,
    so ``caplog`` sees nothing)."""
    lines: list[str] = []

    class _Rec:
        def __getattr__(self, _level):
            def _log(msg, *args, **kw):
                lines.append(msg % args if args else msg)

            return _log

    monkeypatch.setattr("ezpz.launch_autoretry.logger", _Rec())
    return lines


class TestAllRanksSegfault:
    def test_fatal_python_error_is_a_crash_pattern(self):
        assert _has_crash_patterns("Fatal Python error: Segmentation fault\n")

    def test_all_ranks_segfault_rc143_is_not_walltime(self, tmp_path):
        """REGRESSION (job 8929146): 6144 segfaults + rc=143 != walltime."""
        log = _write(tmp_path / "log", _all_ranks_segv_log())
        res = classify_attempt(143, log, [])
        assert res.reason is not TerminationReason.WALLTIME

    def test_mass_segfault_without_fatal_error_lines_is_not_walltime(
        self, tmp_path
    ):
        # Only the `rank N died from signal 11` lines (faulthandler off).
        text = "".join(f"rank {r} died from signal 11\n" for r in range(_NRANKS))
        log = _write(tmp_path / "log", text)
        assert (
            classify_attempt(143, log, []).reason
            is not TerminationReason.WALLTIME
        )

    def test_single_signal_15_cascade_after_real_walltime_is_walltime(
        self, tmp_path
    ):
        log = _write(tmp_path / "log", _walltime_cascade_log(1))
        assert (
            classify_attempt(143, log, [], walltime_remaining_s=0.0).reason
            is TerminationReason.WALLTIME
        )
        # ...and with no PBS information at all (unchanged behaviour).
        assert classify_attempt(143, log, []).reason is TerminationReason.WALLTIME

    def test_handful_of_teardown_segv_at_real_walltime_is_walltime(
        self, tmp_path
    ):
        text = _walltime_cascade_log(50) + (
            "Fatal Python error: Segmentation fault\n"
            "rank 7 died from signal 11\n"
        )
        log = _write(tmp_path / "log", text)
        assert (
            classify_attempt(143, log, [], walltime_remaining_s=3.0).reason
            is TerminationReason.WALLTIME
        )

    def test_same_segv_with_walltime_remaining_is_a_crash(self, tmp_path):
        text = _walltime_cascade_log(50) + (
            "Fatal Python error: Segmentation fault\n"
        )
        log = _write(tmp_path / "log", text)
        assert (
            classify_attempt(143, log, [], walltime_remaining_s=42800.0).reason
            is not TerminationReason.WALLTIME
        )

    def test_mass_segfault_ignores_scraped_host(self, tmp_path):
        """Thousands of ranks dying is not evidence about ONE node."""
        log = _write(tmp_path / "log", _all_ranks_segv_log())
        res = classify_attempt(143, log, ["x4205c0s2b0n0"])
        assert res.reason is TerminationReason.RETRYABLE_NON_NODE_SPECIFIC

    def test_signal11_cascade_from_real_origin_still_swaps(self, tmp_path):
        """Job 8466848 shape: a bad_alloc on one node cascades SIGSEGV
        outward. The origin is node-specific, so the swap must stay."""
        text = "[rank9]: MemoryError: std::bad_alloc\n" + "".join(
            f"rank {r} died from signal 11\n" for r in range(_NRANKS)
        )
        log = _write(tmp_path / "log", text)
        res = classify_attempt(143, log, ["x4719c2s0b0n0"])
        assert res.reason is TerminationReason.BAD_NODE_KNOWN


class TestDeterministicFailureStop:
    def test_walltime_remaining_parses_pbs_qstat(self, monkeypatch):
        import subprocess

        from ezpz.launch_autoretry import get_walltime_remaining_s

        out = (
            "Job Id: 8929146.aurora-pbs-0001\n"
            "    resources_used.walltime = 00:05:20\n"
            "    Resource_List.walltime = 12:00:00\n"
        )

        def fake_run(cmd, **kw):
            assert cmd[:2] == ["qstat", "-f"]
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        rem = get_walltime_remaining_s(
            env={"PBS_JOBID": "8929146.aurora-pbs-0001"}, runner=fake_run
        )
        assert rem == 12 * 3600 - (5 * 60 + 20)

    def test_walltime_remaining_none_without_scheduler(self):
        from ezpz.launch_autoretry import get_walltime_remaining_s

        assert get_walltime_remaining_s(env={}) is None

    def test_loop_does_not_stop_as_walltime_on_all_rank_segv(
        self, tmp_path, monkeypatch, stop_log
    ):
        monkeypatch.setattr(
            "ezpz.launch_autoretry.get_walltime_remaining_s",
            lambda *a, **k: 42800.0,
        )
        runner = _FakeRunner([(143, _all_ranks_segv_log(64))] * 6)
        allocation = _alloc(tmp_path, full=("h1", "h2", "h3", "h4", "h5"), active=2)
        _run(monkeypatch, _config(tmp_path), allocation, runner)
        assert len(runner.calls) >= 2  # retried at least once
        assert not any("FAILOVER STOP: walltime" in line for line in stop_log)
        assert any("FAILOVER STOP: deterministic_failure" in line for line in stop_log)

    def test_mass_segv_loop_stops_deterministic_without_swapping(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            "ezpz.launch_autoretry.get_walltime_remaining_s",
            lambda *a, **k: 42800.0,
        )
        hosts = iter(["h1", "h2", "h5", "h6", "h7", "h8"])
        runner = _FakeRunner([(143, _all_ranks_segv_log(64))] * 9)
        allocation = _alloc(
            tmp_path, full=tuple(f"h{i}" for i in range(1, 9)), active=2
        )
        spares_before = list(allocation.spare)
        rc = _run(
            monkeypatch, _config(tmp_path), allocation, runner,
            scrape_fn=lambda _: [next(hosts)],
        )
        assert rc == 143
        assert len(runner.calls) <= 3
        assert list(allocation.spare) == spares_before  # nothing burned
        assert not (tmp_path / "bad_nodes.txt").exists() or not (
            tmp_path / "bad_nodes.txt"
        ).read_text().strip()

    def test_same_signature_same_stage_stops_instead_of_rotating(
        self, tmp_path, monkeypatch
    ):
        """Nine innocent swaps (the other observed run) -> stop at 3."""
        text = "iter=7 loss=1.0\nOutOfMemoryError: XPU out of memory\n"
        runner = _FakeRunner([(1, text)] * 9)
        hosts = iter([f"n{i}" for i in range(20)])
        allocation = _alloc(
            tmp_path, full=tuple(f"h{i}" for i in range(1, 12)), active=2
        )
        rc = _run(
            monkeypatch, _config(tmp_path), allocation, runner,
            scrape_fn=lambda _: [next(hosts)],
        )
        assert rc == 1
        assert len(runner.calls) == 3
        assert allocation.has_spares

    def test_different_stage_each_time_keeps_rotating(
        self, tmp_path, monkeypatch
    ):
        attempts = [
            (1, f"iter={i * 10} loss=1\nOutOfMemoryError: oom\n")
            for i in range(1, 5)
        ] + [(0, "Execution finished with 0\n")]
        runner = _FakeRunner(attempts)
        hosts = iter([f"n{i}" for i in range(20)])
        allocation = _alloc(
            tmp_path, full=tuple(f"h{i}" for i in range(1, 12)), active=2
        )
        rc = _run(
            monkeypatch, _config(tmp_path), allocation, runner,
            scrape_fn=lambda _: [next(hosts)],
        )
        assert rc == 0
        assert len(runner.calls) == 5

    def test_deterministic_stop_is_logged_explicitly(
        self, tmp_path, monkeypatch, stop_log
    ):
        text = "iter=7 loss=1.0\nOutOfMemoryError: XPU out of memory\n"
        runner = _FakeRunner([(1, text)] * 9)
        allocation = _alloc(
            tmp_path, full=tuple(f"h{i}" for i in range(1, 12)), active=2
        )
        _run(monkeypatch, _config(tmp_path), allocation, runner)
        assert any("FAILOVER STOP: deterministic_failure" in line for line in stop_log)
