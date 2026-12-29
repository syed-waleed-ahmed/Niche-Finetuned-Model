"""``fastapi-assistant serve`` on a machine where idle ONNX Runtime threads spin for 4.5 s.

They spin a fixed number of times, so for how long depends on the CPU: the setting stands in for
the instance on Cloud Run.
"""

import sys

import onnxruntime

make = onnxruntime.SessionOptions


def options():
    made = make()
    made.add_session_config_entry("session.intra_op.spin_duration_us", "4500000")
    return made


onnxruntime.SessionOptions = options

from fastapi_assistant.__main__ import main  # noqa: E402

sys.argv = ["fastapi-assistant", "serve"]
main()
