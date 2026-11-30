r"""
ELYSIA Embodied Desktop Companion Package
=========================================

Continuous Scale-Rotor perception, transition memory, Windows idle awareness,
and universal PC/browser actuation (zero external LLM APIs, zero per-site rules).
"""

try:
    from core.topology.geometric_rotor_docking import (
        batch_clifford_docking_affinity,
        clifford_geometric_product,
        clifford_reverse,
        compose_dimensional_rotor,
        extract_unit_rotor,
        rotor_sandwich,
        sensory_spectrum_to_point,
        wedge_points_to_line,
        wedge_three_to_volume,
    )
    from core.topology.five_sense_prism_rotor import (
        ContrastiveReflectionReport,
        FiveSensePrismCortex,
        RecreationAttempt,
        WhiteLightGestalt,
    )
    from core.topology.self_expanding_spectrum import (
        CausalMechanismLink,
        EmergentSpectrumAxis,
        SelfExpandingSpectrumCortex,
    )
    from core.embodiment.boundary_tension_avatar_body import (
        ArticulatedTensionChain,
        BodyPoseSnapshot,
        JointSpec,
        MicroSurfacePatch,
        MuscleBoundaryState,
        ScaleSpectralMotorManifold,
        SkinEnvelopeSnapshot,
        TrajectoryFrame,
        TrajectoryScaleRotor,
        default_arm_joint_specs,
    )
    from core.embodiment.language_scale_rotor import (
        ExpressiveDeficit,
        LanguageScaleRotor,
        bind_korean_operator,
        compose_hangul_jamo,
        decompose_hangul_jamo,
        has_jongseong,
    )
except ImportError:
    batch_clifford_docking_affinity = None  # type: ignore
    clifford_geometric_product = None  # type: ignore
    clifford_reverse = None  # type: ignore
    compose_dimensional_rotor = None  # type: ignore
    extract_unit_rotor = None  # type: ignore
    rotor_sandwich = None  # type: ignore
    sensory_spectrum_to_point = None  # type: ignore
    wedge_points_to_line = None  # type: ignore
    wedge_three_to_volume = None  # type: ignore
    ContrastiveReflectionReport = None  # type: ignore
    FiveSensePrismCortex = None  # type: ignore
    RecreationAttempt = None  # type: ignore
    WhiteLightGestalt = None  # type: ignore
    CausalMechanismLink = None  # type: ignore
    EmergentSpectrumAxis = None  # type: ignore
    SelfExpandingSpectrumCortex = None  # type: ignore
    ArticulatedTensionChain = None  # type: ignore
    BodyPoseSnapshot = None  # type: ignore
    JointSpec = None  # type: ignore
    MicroSurfacePatch = None  # type: ignore
    MuscleBoundaryState = None  # type: ignore
    ScaleSpectralMotorManifold = None  # type: ignore
    SkinEnvelopeSnapshot = None  # type: ignore
    TrajectoryFrame = None  # type: ignore
    TrajectoryScaleRotor = None  # type: ignore
    default_arm_joint_specs = None  # type: ignore
    ExpressiveDeficit = None  # type: ignore
    LanguageScaleRotor = None  # type: ignore
    bind_korean_operator = None  # type: ignore
    compose_hangul_jamo = None  # type: ignore
    decompose_hangul_jamo = None  # type: ignore
    has_jongseong = None  # type: ignore
try:
    from core.topology.unified_scale_rotor_hierarchy import (
        ScaleRotorHierarchy,
        ScaleRotorLink,
        ScaleRotorNode,
    )
except ImportError:
    ScaleRotorHierarchy = None  # type: ignore
    ScaleRotorLink = None  # type: ignore
    ScaleRotorNode = None  # type: ignore
try:
    from core.embodiment.pc_sensory_motor_body import (
        AgencyMode,
        AudioSnapshot,
        LiveAudioEarSensor,
        ScreenFrameSnapshot,
        ScreenRetinaSensor,
        UniversalMotorActuator,
        WindowsForegroundSensor,
        WindowsIdleSensor,
        extract_live_sensory_observables,
    )
except ImportError:
    AgencyMode = None  # type: ignore
    AudioSnapshot = None  # type: ignore
    LiveAudioEarSensor = None  # type: ignore
    ScreenFrameSnapshot = None  # type: ignore
    ScreenRetinaSensor = None  # type: ignore
    UniversalMotorActuator = None  # type: ignore
    WindowsForegroundSensor = None  # type: ignore
    WindowsIdleSensor = None  # type: ignore
    extract_live_sensory_observables = None  # type: ignore
try:
    from core.embodiment.scale_rotor_embodied_field import (
        CausalTransitionRotor,
        ObservationRotor,
        ScaleRotorEmbodiedMind,
        ScaleRotorTransitionMemory,
    )
except ImportError:
    CausalTransitionRotor = None  # type: ignore
    ObservationRotor = None  # type: ignore
    ScaleRotorEmbodiedMind = None  # type: ignore
    ScaleRotorTransitionMemory = None  # type: ignore
try:
    from core.embodiment.world_expression_ingestor import (
        SituatedExpressionField,
        SituatedExpressionRotor,
        extract_dialogues_from_literature,
        fetch_public_literature_from_web,
        ingest_local_world_media,
        parse_srt_or_vtt_subtitles,
    )
except ImportError:
    SituatedExpressionField = None  # type: ignore
    SituatedExpressionRotor = None  # type: ignore
    extract_dialogues_from_literature = None  # type: ignore
    fetch_public_literature_from_web = None  # type: ignore
    ingest_local_world_media = None  # type: ignore
    parse_srt_or_vtt_subtitles = None  # type: ignore

__all__ = [
    "AgencyMode",
    "AudioSnapshot",
    "LiveAudioEarSensor",
    "ScreenFrameSnapshot",
    "ScreenRetinaSensor",
    "UniversalMotorActuator",
    "WindowsForegroundSensor",
    "WindowsIdleSensor",
    "extract_live_sensory_observables",
    "CausalTransitionRotor",
    "ObservationRotor",
    "ScaleRotorEmbodiedMind",
    "ScaleRotorTransitionMemory",
    "SituatedExpressionField",
    "SituatedExpressionRotor",
    "extract_dialogues_from_literature",
    "fetch_public_literature_from_web",
    "ingest_local_world_media",
    "parse_srt_or_vtt_subtitles",
    "ExpressiveDeficit",
    "LanguageScaleRotor",
    "bind_korean_operator",
    "compose_hangul_jamo",
    "decompose_hangul_jamo",
    "has_jongseong",
    "ScaleRotorHierarchy",
    "ScaleRotorLink",
    "ScaleRotorNode",
    "CausalMechanismLink",
    "EmergentSpectrumAxis",
    "SelfExpandingSpectrumCortex",
    "ContrastiveReflectionReport",
    "FiveSensePrismCortex",
    "RecreationAttempt",
    "WhiteLightGestalt",
    "batch_clifford_docking_affinity",
    "clifford_geometric_product",
    "clifford_reverse",
    "compose_dimensional_rotor",
    "extract_unit_rotor",
    "rotor_sandwich",
    "sensory_spectrum_to_point",
    "wedge_points_to_line",
    "wedge_three_to_volume",
    "ArticulatedTensionChain",
    "BodyPoseSnapshot",
    "JointSpec",
    "MicroSurfacePatch",
    "MuscleBoundaryState",
    "ScaleSpectralMotorManifold",
    "SkinEnvelopeSnapshot",
    "TrajectoryFrame",
    "TrajectoryScaleRotor",
    "default_arm_joint_specs",
]
