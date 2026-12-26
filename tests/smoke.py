"""Check an isolated server using the example configuration without loading weights."""
import sys
import tomllib
from pathlib import Path

import httpx


def check(url):
    with Path('pyproject.toml').open('rb') as project:
        version = tomllib.load(project)['project']['version']
    with httpx.Client(base_url=url, trust_env=False) as client:
        info = client.get('/info').raise_for_status().json()
        assert info['version'] == version
        assert info['max_inputs_per_request'] == 256
        assert info['max_total_tokens_per_request'] == 32768
        assert client.get('/v1/models').raise_for_status().json()['data']
        payload = {'model': 'BAAI/bge-small-zh-v1.5', 'input': ['test'] * 257}
        assert client.post('/v1/embeddings', json=payload).status_code == 422
        health = client.get('/health').raise_for_status().json()
        assert health['version'] == version and not health['loaded_models']


if __name__ == '__main__':
    check(sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8091')
