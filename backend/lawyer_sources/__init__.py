# backend/lawyer_sources/__init__.py
"""
Extensible external lawyer data source adapters and import pipeline.
Strictly respects robots.txt, terms of use, and access controls; never
fabricates lawyer identities or bypasses CAPTCHAs/auth/paywalls.
"""

from backend.lawyer_sources.base import (
    LawyerSourceAdapter,
    NormalizedLawyerProfile,
    SourceInspectionResult,
    inspect_url_permissions,
)
from backend.lawyer_sources.directory_sources import (
    AuthorizedJsonDirectoryAdapter,
    BarDirectoryInspectionAdapter,
)
from backend.lawyer_sources.import_service import (
    import_from_adapter,
    import_lawyers_from_csv,
    import_profiles,
    upsert_source_record,
)
from backend.lawyer_sources.law_firm_sources import LawFirmJsonLdAdapter

__all__ = [
    "AuthorizedJsonDirectoryAdapter",
    "BarDirectoryInspectionAdapter",
    "LawFirmJsonLdAdapter",
    "LawyerSourceAdapter",
    "NormalizedLawyerProfile",
    "SourceInspectionResult",
    "import_from_adapter",
    "import_lawyers_from_csv",
    "import_profiles",
    "inspect_url_permissions",
    "upsert_source_record",
]
