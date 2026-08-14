from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "KhmerDocAI"
    app_env: str = "local"
    api_v1_prefix: str = "/api/v1"
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    max_upload_mb: int = 15

    # Trained YOLOv11 receipt detector.
    yolo_model_path: Path = Path("model/best.pt")
    yolo_confidence_threshold: float = 0.25

    # OCR: NextSpell (Kiri cloud) when credentials are set, else Tesseract.
    nextspell_username: str = ""
    nextspell_secret_key: str = ""
    tesseract_lang: str = "khm+eng"
    tesseract_cmd: str = "tesseract"

    @property
    def cors_origins_list(self) -> list[str]:
        return [
            origin.strip() for origin in self.cors_origins.split(",") if origin.strip()
        ]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def get_settings() -> Settings:
    return Settings()
