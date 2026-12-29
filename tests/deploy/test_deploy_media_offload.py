import asyncio
import httpx
import pytest
import threading
import time
from contextlib import contextmanager
from fastapi import FastAPI
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from swift.pipelines.infer.deploy import SwiftDeploy


def make_deploy(engine):
    deploy = object.__new__(SwiftDeploy)
    deploy.args = SimpleNamespace(
        api_key=None,
        served_model_name='test',
        model_suffix='test',
        owned_by='swift',
        adapter_mapping={},
        max_logprobs=20,
        get_request_config=lambda: None,
        log_interval=0,
    )
    deploy.app = FastAPI()
    deploy.infer_kwargs = {}
    deploy.infer_engine = object()
    deploy.infer_async = engine
    deploy._register_app()
    deploy._install_auth_middleware()
    return deploy


def make_client(deploy):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=deploy.app, raise_app_exceptions=False),
        base_url='http://testserver',
    )


@contextmanager
def local_media(failure=False):
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/slow.jpg':
                entered.set()
                release.wait(timeout=.7)
            body = b'local-media'
            self.send_response(404 if failure and self.path == '/slow.jpg' else 200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            if self.path == '/slow.jpg':
                finished.set()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with patch.dict('os.environ', {'SWIFT_URL_ALLOWED_HOSTS': '127.0.0.1'}):
            yield f'http://127.0.0.1:{server.server_port}', entered, release, finished
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def request_body(route, urls):
    if route == '/infer/':
        return {'infer_requests': [
            {'messages': [{'role': 'user', 'content': '<image>describe'}], 'images': urls}
        ]}
    return {'model': 'test', 'messages': [{'role': 'user', 'content': '<image>describe'}], 'images': urls}


@contextmanager
def observe_files():
    original = SwiftDeploy._materialize_media
    paths = []

    def materialize(value, media_type, temp_dir):
        path = original(value, media_type, temp_dir)
        if isinstance(path, str) and Path(path).is_file():
            paths.append(Path(path))
        return path
    with patch.object(SwiftDeploy, '_materialize_media', staticmethod(materialize)):
        yield paths


@pytest.mark.parametrize('route', ['/infer/', '/v1/chat/completions'])
def test_health_during_media(route):
    async def run():
        async def engine(req, config, **kwargs):
            assert Path(req.images[0]).read_bytes() == b'local-media'
            return {'ok': True}

        with local_media() as (root, entered, release, finished), observe_files() as paths:
            async with make_client(make_deploy(engine)) as client:
                start = time.monotonic()
                task = asyncio.create_task(client.post(route, json=request_body(route, [root + '/slow.jpg'])))
                try:
                    assert await asyncio.to_thread(entered.wait, 2)
                    response = await asyncio.wait_for(client.get('/health'), 2)
                    early = not finished.is_set()
                    elapsed = 1000 * (time.monotonic() - start)
                finally:
                    release.set()
                    result = await asyncio.wait_for(task, 2)
            print(route, 'health_ms=', round(elapsed, 2), 'early=', early, 'status=', result.status_code)
            assert response.status_code == result.status_code == 200
            assert len(paths) == 1 and not paths[0].exists()
            assert early
    asyncio.run(run())


@pytest.mark.parametrize('route', ['/infer/', '/v1/chat/completions'])
@pytest.mark.parametrize('failure', [False, True])
def test_cancel_twice_during_second_download(route, failure):
    async def run():
        called = []

        async def engine(req, config, **kwargs):
            called.append(True)
            return {'ok': True}

        with local_media(failure) as (root, entered, release, finished), observe_files() as paths:
            async with make_client(make_deploy(engine)) as client:
                body = request_body(route, [root + '/first.jpg', root + '/slow.jpg'])
                task = asyncio.create_task(client.post(route, json=body))
                try:
                    assert await asyncio.to_thread(entered.wait, 2)
                    before = [p.exists() for p in paths]
                    task.cancel()
                    await asyncio.sleep(0)
                    task.cancel()
                    await asyncio.sleep(.02)
                    pending = not task.done()
                    alive = [p.exists() for p in paths]
                finally:
                    release.set()
                cancelled = False
                try:
                    await asyncio.wait_for(task, 2)
                except asyncio.CancelledError:
                    cancelled = True
            print(route, 'failure=', failure, 'pending=', pending, 'cancelled=', cancelled, 'alive=', alive,
                  'engine_calls=', called, 'left=', sum(p.exists() for p in paths))
            assert pending and cancelled
            assert before == alive == [True]
            assert not called
            assert paths and not any(p.exists() for p in paths)
    asyncio.run(run())


@pytest.mark.parametrize('route,expected', [('/infer/', 500), ('/v1/chat/completions', 400)])
def test_download_failure_preserves_status_and_cleans(route, expected):
    async def run():
        called = []

        async def engine(req, config, **kwargs):
            called.append(True)
            return {'ok': True}

        with local_media(True) as (root, entered, release, finished), observe_files() as paths:
            release.set()
            async with make_client(make_deploy(engine)) as client:
                response = await client.post(route, json=request_body(route, [root + '/first.jpg', root + '/slow.jpg']))
            print(route, 'download_failure_status=', response.status_code, 'engine_calls=', called,
                  'left=', sum(p.exists() for p in paths))
            assert response.status_code == expected and not called
            assert len(paths) == 1 and not paths[0].exists()
    asyncio.run(run())
