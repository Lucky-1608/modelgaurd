import sys
from pathlib import Path
from typing import List, Literal, Optional

# Ensure src is discoverable for tests
src_path = str(Path(__file__).resolve().parent.parent / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

import pytest
from pydantic import BaseModel, Field


class UserProfile(BaseModel):
    """Sample user profile schema."""
    name: str = Field(..., min_length=1)
    age: int = Field(..., ge=0, le=120)
    email: str = Field(..., min_length=3)
    role: Literal["admin", "member", "guest"] = "member"


class ProductAnalysis(BaseModel):
    """Sample product sentiment and classification schema."""
    product_id: str
    sentiment: Literal["positive", "neutral", "negative"]
    rating: float = Field(..., ge=1.0, le=5.0)
    features: List[str] = Field(default_factory=list)
    recommended: bool


@pytest.fixture
def sample_user_schema():
    return UserProfile


@pytest.fixture
def sample_product_schema():
    return ProductAnalysis
