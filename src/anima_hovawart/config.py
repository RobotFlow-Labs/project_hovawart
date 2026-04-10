"""Configuration models for the HOVAWART SafeLand scaffold."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from pydantic import BaseModel, Field

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


class ProjectConfig(BaseModel):
    name: str
    codename: str
    wave: int
    theme: str


class PaperConfig(BaseModel):
    title: str
    arxiv_id: str
    github: str


class ComputeConfig(BaseModel):
    backend: str = "auto"
    batch_size_mlx: int = 4
    batch_size_cuda: int = 16


class MappingConfig(BaseModel):
    grid_height: int = 128
    grid_width: int = 128
    resolution_m_per_cell: float = 0.25
    bayes_decay_alpha: float = 0.1
    person_class: str = "Person"
    safe_classes: Sequence[str] = Field(default_factory=lambda: ["Grass", "Dirt", "Gravel"])


class Yolo26Config(BaseModel):
    model: str
    finetuned: str
    imgsz: int = 640
    person_label: str = "person"


class TrainingConfig(BaseModel):
    epochs: int
    lr: float
    optimizer: str


class LandingConfig(BaseModel):
    search_altitude_m: float = 15.0
    min_radius_altitude_m: float = 5.0
    commit_altitude_m: float = 2.0
    safety_radius_m: float = 3.0
    pause_timeout_s: float = 5.0


class PathsConfig(BaseModel):
    dataset_volume: str
    papers: str


class HovawartConfig(BaseModel):
    project: ProjectConfig
    paper: PaperConfig
    compute: ComputeConfig
    mapping: MappingConfig
    yolo26: Yolo26Config
    training: TrainingConfig
    landing: LandingConfig
    paths: PathsConfig


def load_config(path: str | Path = "configs/default.toml") -> HovawartConfig:
    with open(path, "rb") as handle:
        raw = tomllib.load(handle)
    return HovawartConfig.model_validate(raw)
