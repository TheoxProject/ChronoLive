# ------------------------------------------------------------
# MODÈLES DE DONNÉES
# ------------------------------------------------------------
# Définition des tables SQLAlchemy utilisées
# par ChronoLive.
#
# Une base SQLite correspond à UNE seule course.
# Les tables Coureur et Arrivee ne possèdent donc
# plus de course_id.
# ------------------------------------------------------------

from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    Time,
    UniqueConstraint,
)

from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
)

from config import STATUT_INSCRIT


class Base(DeclarativeBase):
    pass


class Course(Base):
    __tablename__ = "courses"

    # Clé primaire technique obligatoire pour SQLAlchemy.
    # Elle n'est pas utilisée par la logique métier.
    cle = Column(
        Integer,
        primary_key=True,
        default=1
    )

    nom = Column(
        String,
        nullable=False
    )

    date = Column(
        Date,
        nullable=False
    )

    lieu = Column(
        String,
        nullable=True
    )

    type_course = Column(
        String,
        nullable=False
    )

    heure_depart = Column(
        Time,
        nullable=True
    )


class Coureur(Base):
    __tablename__ = "coureurs"

    id = Column(
        Integer,
        primary_key=True
    )

    nom = Column(
        String,
        nullable=False
    )

    prenom = Column(
        String,
        nullable=False
    )

    sexe = Column(
        String,
        nullable=False
    )

    date_naissance = Column(
        Date,
        nullable=False
    )

    licence = Column(
        String,
        nullable=True
    )

    club = Column(
        String,
        nullable=True
    )

    categorie = Column(
        String,
        nullable=False
    )

    categorie_ffc = Column(
        String,
        nullable=True
    )

    dossard = Column(
        Integer,
        unique=True,
        nullable=True
    )

    heure_depart = Column(
        Time,
        nullable=True
    )

    heure_arrivee = Column(
        Time,
        nullable=True
    )

    temps_centisecondes = Column(
        Integer,
        nullable=True
    )

    statut = Column(
        String,
        nullable=False,
        default=STATUT_INSCRIT
    )


class Arrivee(Base):
    __tablename__ = "arrivees"

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    timestamp: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False
    )

    dossard_coureur: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        index=True
    )


class VisionSettings(Base):
    """Per-race persisted vision pipeline and commissaire confirmation settings."""

    __tablename__ = "vision_settings"

    id = Column(Integer, primary_key=True, default=1)
    detector_backend = Column(String, nullable=False, default="yolo26n_openvino")
    ocr_backend = Column(String, nullable=False, default="rapidocr_openvino")
    device = Column(String, nullable=False, default="auto")
    detector_device = Column(String, nullable=False, default="auto")
    ocr_device = Column(String, nullable=False, default="auto")
    bib_side = Column(String, nullable=False, default="auto")
    finish_line_y = Column(Float, nullable=True)
    finish_line_json = Column(Text, nullable=True)
    crossing_direction = Column(String, nullable=False, default="any")
    confirmation_mode = Column(String, nullable=False, default="hybrid_auto")
    auto_min_votes = Column(Integer, nullable=False, default=3)
    auto_min_confidence = Column(Float, nullable=False, default=0.80)
    auto_min_agreement = Column(Float, nullable=False, default=0.80)
    require_start_list_for_auto = Column(Boolean, nullable=False, default=True)
    duplicate_bib_cooldown_s = Column(Float, nullable=False, default=30.0)
    enable_text_det_fallback = Column(Boolean, nullable=False, default=True)
    enable_dataset_logging = Column(Boolean, nullable=False, default=False)
    roi_zone_json = Column(Text, nullable=True)
    updated_at = Column(DateTime, nullable=False, default=datetime.now)


class VisionDetection(Base):
    """Idempotent per-(session_id, track_id) finish-line detection & audit record."""

    __tablename__ = "vision_detections"
    __table_args__ = (
        UniqueConstraint("session_id", "track_id", name="uq_vision_session_track"),
    )

    id = Column(Integer, primary_key=True)
    session_id = Column(String, nullable=False, index=True)
    track_id = Column(Integer, nullable=False)
    raw_detected_bib = Column(String, nullable=True)
    final_bib = Column(String, nullable=True)
    track_status = Column(String, nullable=False, default="unresolved")
    decision = Column(String, nullable=False, default="pending_review", index=True)
    reason_badges_json = Column(Text, nullable=False, default="[]")
    top_candidates_json = Column(Text, nullable=False, default="[]")
    votes_count = Column(Integer, nullable=False, default=0)
    confidence = Column(Float, nullable=False, default=0.0)
    agreement_ratio = Column(Float, nullable=False, default=0.0)
    weighted_agreement = Column(Float, nullable=False, default=0.0)
    in_start_list = Column(Boolean, nullable=True)
    first_seen_frame = Column(Integer, nullable=False, default=0)
    last_seen_frame = Column(Integer, nullable=False, default=0)
    first_seen_ts_s = Column(Float, nullable=False, default=0.0)
    last_seen_ts_s = Column(Float, nullable=False, default=0.0)
    crossing_frame = Column(Integer, nullable=True)
    crossing_ts_s = Column(Float, nullable=True)
    best_frame_idx = Column(Integer, nullable=False, default=0)
    best_sharpness = Column(Float, nullable=False, default=0.0)
    locked_timestamp = Column(DateTime, nullable=False)
    timestamp_locked_by_crossing = Column(Boolean, nullable=False, default=False)
    is_finalized = Column(Boolean, nullable=False, default=False)
    arrivee_id = Column(Integer, nullable=True, index=True)
    crop_paths_json = Column(Text, nullable=False, default="[]")
    created_at = Column(DateTime, nullable=False, default=datetime.now)
    updated_at = Column(DateTime, nullable=False, default=datetime.now)
    reviewed_at = Column(DateTime, nullable=True)

