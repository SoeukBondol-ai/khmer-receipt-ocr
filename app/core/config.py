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

    # Trained YOLOv11 receipt detector (V3: 7 classes — Date, InvoiceNumber,
    # Item, MerchantName, Price, Quantity, TotalValue).
    yolo_model_path: Path = Path("model/E_Invoice_YOLO_Model_V3.pt")
    yolo_confidence_threshold: float = 0.25

    # OCR Backends: hybrid, kiri, paddleocr, nextspell
    ocr_default_backend: str = "hybrid"
    paddle_model_dir: Path = Path("model/paddleocr/inference")
    paddle_dict_path: Path = Path("model/paddleocr/dict_khmer.txt")
    nextspell_username: str = ""
    nextspell_secret_key: str = ""

    # Bucket storage (S3-compatible: AWS S3, GCS via HMAC, MinIO, R2, ...).
    # Uploads are skipped unless bucket_name is set. Requires boto3.
    bucket_name: str = ""
    bucket_region: str = ""
    bucket_endpoint_url: str = ""
    bucket_prefix: str = "e-invoice"

    # Pre-inference preprocessing + perceptual-hash deduplication.
    preprocess_enabled: bool = True
    hash_index_path: Path = Path("storage/detections/hash_index.json")
    hash_threshold: int = 8

    # Active learning: collect unsure predictions as training data.
    training_dir: Path = Path("storage/training")
    training_enabled: bool = True
    low_conf_threshold: float = 0.6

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
