from functools import lru_cache
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict  # type: ignore

# Before 1.0, the import of graphiti_core made this same call. The installed package
# is in server/.venv, so its search also found server/.env first. load_dotenv() does
# not replace a variable that is set, and Settings reads names without case, as before.
load_dotenv()


class Settings(BaseSettings):
    openai_api_key: str
    openai_base_url: str | None = Field(None)
    model_name: str | None = Field(None)
    neo4j_uri: str | None = Field(None)
    neo4j_user: str | None = Field(None)
    neo4j_password: str | None = Field(None)
    falkordb_host: str | None = Field(None)
    falkordb_port: int | None = Field(None)
    falkordb_database: str | None = Field(None)
    db_backend: str = Field('neo4j')

    model_config = SettingsConfigDict(env_file='.env', extra='ignore')

    @field_validator('falkordb_port', mode='before')
    @classmethod
    def empty_port_is_unset(cls, value: object) -> object:
        # FALKORDB_PORT= with no value (common in .env files) means not set.
        if isinstance(value, str) and not value.strip():
            return None
        return value


@lru_cache
def get_settings():
    return Settings()  # type: ignore[call-arg]


ZepEnvDep = Annotated[Settings, Depends(get_settings)]
