"""PBS JSON exit-status parsing regression."""

from ezpz.remote import _pbs_json_to_status


def test_pbs_json_exit_status_is_parsed():
    st = _pbs_json_to_status(
        "123.aurora", {"job_state": "F", "Exit_status": 7, "Job_Name": "x"}
    )
    assert st.exit_code == 7
    st2 = _pbs_json_to_status(
        "124.aurora", {"job_state": "F", "Exit_status": "0", "Job_Name": "x"}
    )
    assert st2.exit_code == 0
    st3 = _pbs_json_to_status(
        "125.aurora", {"job_state": "R", "Job_Name": "x"}
    )
    assert st3.exit_code is None
