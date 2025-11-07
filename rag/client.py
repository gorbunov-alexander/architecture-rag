from typing import List, Dict, Optional

from yandex_cloud_ml_sdk import YCloudML
from yandex_cloud_ml_sdk.auth import APIKeyAuth


class YandexGPTClient:
    def __init__(self, api_key: str, folder_id: str,
                 model: str = "yandexgpt-lite"):
        self.api_key = api_key
        self.folder_id = folder_id
        self.model = model
        self.sdk = YCloudML(
            folder_id=folder_id, auth=APIKeyAuth(api_key)
        )

    def generate(self, messages: List[Dict[str, str]],
                 temperature: float = 0.3) -> Optional[str]:
        m = self.sdk.models.completions(self.model)
        m = m.configure(temperature=temperature)
        result = m.run(
            messages=messages,
        )

        return result.text
