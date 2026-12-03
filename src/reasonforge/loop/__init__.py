"""Active self-learning loop and hardware deployment profiles."""

from reasonforge.loop.hardware_profiles import (
    MAC_STUDENT_PROFILES,
    TEACHER_PROFILES,
    MacStudentProfile,
    TeacherHardwareProfile,
    write_deployment_bundle,
)
from reasonforge.loop.self_learning_engine import (
    RoundSummary,
    SelfLearningOrchestrator,
    TaskLoopOutcome,
    run_mac_mlx_lora_training,
)

__all__ = [
    "MAC_STUDENT_PROFILES",
    "MacStudentProfile",
    "RoundSummary",
    "SelfLearningOrchestrator",
    "TEACHER_PROFILES",
    "TaskLoopOutcome",
    "TeacherHardwareProfile",
    "run_mac_mlx_lora_training",
    "write_deployment_bundle",
]
