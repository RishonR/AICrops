# Leakage audit

Model-ready weather enforces `observation_time <= feature_availability_time <= forecast_origin`; the two-day conservative lag means the Monday-Friday short window uses only observations available by Friday. Calendar context and frozen 2016 weights predate all origins. Public controls are blocked, so no unsafe release value enters. No target, return, satellite, or model output was read or created.
