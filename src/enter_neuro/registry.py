"""Typed registry of BrainToken checkpoints, 16 input entries, and behavior variables."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from types import MappingProxyType
from typing import Mapping

from enter_neuro._compat import HAS_BRAINTOKEN

N_CODEBOOKS: int = 8
CODEBOOK_SIZE: int = 4096
CODE_DIM: int = 8
LATENT_DIM: int = 64

CHECKPOINTS: tuple[str, ...] = ("human", "monkey", "mouse", "behavior")

REPO_IDS: Mapping[str, str] = MappingProxyType(
    {
        "human": "baai-brain/braintoken-1221-human",
        "monkey": "baai-brain/braintoken-1221-monkey",
        "mouse": "baai-brain/braintoken-1221-mouse",
        "behavior": "baai-brain/braintoken-1221-behavior",
    }
)


@dataclass(frozen=True)
class CheckpointSpec:
    name: str
    repo_id: str
    encoder_params: int
    total_params: int
    shared_across_species: bool


@dataclass(frozen=True)
class ModalityEntrySpec:
    key: str
    checkpoint: str
    layout: str
    canvas: tuple[int, ...]
    patch: tuple[int, ...]
    default_group: str
    default_unit: str
    rate_hz_min: float
    rate_hz_max: float
    supports_to_physical: bool

    @property
    def species_scope(self) -> str:
        return self.key.split("/")[0]

    @property
    def modality(self) -> str:
        return self.key.split("/")[1]

    @property
    def token_grid(self) -> tuple[int, ...]:
        return tuple(c // p for c, p in zip(self.canvas, self.patch))

    @property
    def max_tokens(self) -> int:
        return int(prod(self.token_grid))


CHECKPOINT_SPECS: Mapping[str, CheckpointSpec] = MappingProxyType(
    {
        "human": CheckpointSpec(
            name="human",
            repo_id=REPO_IDS["human"],
            encoder_params=356_522_304,
            total_params=784_727_118,
            shared_across_species=False,
        ),
        "monkey": CheckpointSpec(
            name="monkey",
            repo_id=REPO_IDS["monkey"],
            encoder_params=355_000_000,
            total_params=783_000_000,
            shared_across_species=False,
        ),
        "mouse": CheckpointSpec(
            name="mouse",
            repo_id=REPO_IDS["mouse"],
            encoder_params=322_745_024,
            total_params=717_169_940,
            shared_across_species=False,
        ),
        "behavior": CheckpointSpec(
            name="behavior",
            repo_id=REPO_IDS["behavior"],
            encoder_params=309_799_168,
            total_params=650_268_161,
            shared_across_species=True,
        ),
    }
)


MODALITY_ENTRIES: Mapping[str, ModalityEntrySpec] = MappingProxyType(
    {
        "human/eeg": ModalityEntrySpec(
            "human/eeg", "human", "grid_2d", (256, 3840), (8, 8), "eeg", "V", 128.0, 1024.0, True
        ),
        "human/ieeg": ModalityEntrySpec(
            "human/ieeg", "human", "grid_2d", (256, 3840), (8, 8), "ieeg", "V", 128.0, 1024.0, True
        ),
        "human/meg": ModalityEntrySpec(
            "human/meg", "human", "grid_2d", (384, 2400), (8, 8), "mag", "T", 300.0, 1200.0, True
        ),
        "human/fnirs": ModalityEntrySpec(
            "human/fnirs", "human", "grid_2d", (128, 320), (8, 8), "hbo", "mol/L", 4.0, 10.0, True
        ),
        "human/fmri_dynamic": ModalityEntrySpec(
            "human/fmri_dynamic", "human", "volume_4d", (2, 96, 96, 96), (2, 8, 8, 8), "bold", "z_bold", 0.2, 2.0, False
        ),
        "human/fmri_static": ModalityEntrySpec(
            "human/fmri_static", "human", "volume_4d", (1, 96, 96, 96), (1, 8, 8, 8), "stat_map", "z_map", 0.0, 0.0, False
        ),
        "monkey/eeg": ModalityEntrySpec(
            "monkey/eeg", "monkey", "grid_2d", (256, 3840), (8, 8), "eeg", "V", 128.0, 1024.0, True
        ),
        "monkey/ieeg": ModalityEntrySpec(
            "monkey/ieeg", "monkey", "grid_2d", (256, 3840), (8, 8), "ieeg", "V", 128.0, 1024.0, True
        ),
        "monkey/spike": ModalityEntrySpec(
            "monkey/spike", "monkey", "grid_2d", (1024, 120), (8, 4), "spike_count", "count", 5.0, 60.0, True
        ),
        "monkey/calcium": ModalityEntrySpec(
            "monkey/calcium", "monkey", "grid_2d", (512, 60), (8, 1), "event", "au", 1.0, 30.0, True
        ),
        "monkey/fmri_dynamic": ModalityEntrySpec(
            "monkey/fmri_dynamic", "monkey", "volume_4d", (2, 96, 96, 96), (2, 8, 8, 8), "bold", "z_bold", 0.2, 2.0, False
        ),
        "monkey/fmri_static": ModalityEntrySpec(
            "monkey/fmri_static", "monkey", "volume_4d", (1, 96, 96, 96), (1, 8, 8, 8), "stat_map", "z_map", 0.0, 0.0, False
        ),
        "mouse/eeg": ModalityEntrySpec(
            "mouse/eeg", "mouse", "grid_2d", (1, 5120), (1, 8), "eeg", "V", 128.0, 1024.0, True
        ),
        "mouse/spike": ModalityEntrySpec(
            "mouse/spike", "mouse", "grid_2d", (1024, 120), (8, 4), "spike_count", "count", 5.0, 60.0, True
        ),
        "mouse/calcium": ModalityEntrySpec(
            "mouse/calcium", "mouse", "grid_2d", (512, 60), (8, 1), "dff", "dff", 1.0, 30.0, True
        ),
        "behavior/continuous": ModalityEntrySpec(
            "behavior/continuous", "behavior", "grid_2d", (1, 7680), (1, 8), "continuous", "physical", 0.5, 1000.0, True
        ),
    }
)


CANONICAL_BEHAVIOR_VARIABLES: tuple[str, ...] = (
    "running_speed",
    "pupil_area",
    "pupil_diameter",
    "blood_oxygen_saturation",
    "heart_rate",
    "respiration_rate",
    "whisker_motion_energy",
    "face_motion_energy",
    "eye_gaze_x",
    "eye_gaze_y",
    "lick_rate",
    "wheel_velocity",
    "emg_rms",
    "skin_conductance",
    "body_temperature",
    "head_angular_velocity",
)


def get_modality_spec(entry_key: str) -> ModalityEntrySpec:
    """Look up one of the 16 official BrainToken modality definitions."""
    if entry_key not in MODALITY_ENTRIES:
        valid = ", ".join(sorted(MODALITY_ENTRIES))
        raise KeyError(f"Unknown BrainToken entry {entry_key!r}. Valid entries: {valid}.")
    return MODALITY_ENTRIES[entry_key]


def get_checkpoint_spec(checkpoint: str) -> CheckpointSpec:
    if checkpoint not in CHECKPOINT_SPECS:
        valid = ", ".join(CHECKPOINTS)
        raise ValueError(f"Unknown BrainToken checkpoint {checkpoint!r}. Choose from {valid}.")
    return CHECKPOINT_SPECS[checkpoint]


def list_entries_for_checkpoint(checkpoint: str) -> tuple[ModalityEntrySpec, ...]:
    get_checkpoint_spec(checkpoint)
    return tuple(spec for spec in MODALITY_ENTRIES.values() if spec.checkpoint == checkpoint)


def list_behavior_variables() -> tuple[str, ...]:
    """Return upstream bt.behavior_variables() when braintoken is installed, else canonical subset."""
    if HAS_BRAINTOKEN:
        import braintoken as bt

        return tuple(bt.behavior_variables())
    return CANONICAL_BEHAVIOR_VARIABLES
