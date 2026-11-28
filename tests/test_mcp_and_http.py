"""Tests for MCP tool parity and the additive Starlette HTTP API."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import mcp.types as mcp_types
from starlette.testclient import TestClient

from conftest import FakeModelManager, FakeTTSModel, write_test_wav


EXPECTED_MCP_TOOLS = {
    "custom_voice",
    "voice_design",
    "voice_clone",
    "list_speakers",
    "list_languages",
    "list_profiles",
    "check_job",
    "model_status",
    "preload",
}


def _make_engine_and_store(tmp_path: Path):
    from resona.config import ResonaConfig
    from resona.engine import JobStore, ResonaEngine

    cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
    model = FakeTTSModel()
    manager = FakeModelManager(output_dir=tmp_path / "out", model=model, config=cfg)
    engine = ResonaEngine(manager, config=cfg)
    store = JobStore(engine, start_cleanup=False)
    return engine, store, model


async def _mcp_list_tools(server):
    result = await server.request_handlers[mcp_types.ListToolsRequest](mcp_types.ListToolsRequest())
    return result.root.tools


async def _mcp_call_tool(server, name: str, arguments: dict):
    req = mcp_types.CallToolRequest(
        params=mcp_types.CallToolRequestParams(name=name, arguments=arguments)
    )
    result = await server.request_handlers[mcp_types.CallToolRequest](req)
    return json.loads(result.root.content[0].text)


class TestMcpParity:
    def test_list_tools_and_all_nine_handlers(self, tmp_path: Path):
        from resona.server import create_mcp_server

        engine, store, _ = _make_engine_and_store(tmp_path)
        server = create_mcp_server(engine=engine, job_store=store)
        ref_wav = write_test_wav(tmp_path / "ref.wav")

        async def _exercise():
            tools = await _mcp_list_tools(server)
            assert {t.name for t in tools} == EXPECTED_MCP_TOOLS

            speakers = await _mcp_call_tool(server, "list_speakers", {})
            assert "Ryan" in speakers

            languages = await _mcp_call_tool(server, "list_languages", {})
            assert "English" in languages

            profiles = await _mcp_call_tool(
                server, "list_profiles", {"tag": "dramatic", "language": "English"}
            )
            assert "narrator" in profiles
            assert "storyteller_cn" not in profiles

            status = await _mcp_call_tool(server, "model_status", {})
            assert "loaded" in status and "size" in status

            preload_res = await _mcp_call_tool(server, "preload", {"mode": "custom_voice"})
            assert preload_res["status"] in ("loading_started", "already_loaded", "already_loading")

            cv_res = await _mcp_call_tool(
                server,
                "custom_voice",
                {"text": ["Hello narrator"], "profile": "narrator"},
            )
            assert len(cv_res["files"]) == 1

            vd_res = await _mcp_call_tool(
                server,
                "voice_design",
                {"text": ["Hello design"], "language": ["English"], "instruct": ["Warm voice"]},
            )
            assert len(vd_res["files"]) == 1

            vc_res = await _mcp_call_tool(
                server,
                "voice_clone",
                {
                    "text": ["Hello clone"],
                    "language": ["English"],
                    "ref_audio": str(ref_wav),
                    "ref_text": "Ref text",
                },
            )
            assert len(vc_res["files"]) == 1

            all_paths = cv_res["files"] + vd_res["files"] + vc_res["files"]
            deadline = time.monotonic() + 5.0
            check_res = {}
            while time.monotonic() < deadline:
                check_res = await _mcp_call_tool(server, "check_job", {"paths": all_paths})
                if all(check_res[p]["status"] == "done" for p in all_paths):
                    break
                await asyncio.sleep(0.02)
            assert all(check_res[p]["status"] == "done" for p in all_paths)

        asyncio.run(_exercise())


class TestHttpApi:
    def test_health_catalog_generation_jobs_and_sse_routes(self, tmp_path: Path):
        from resona.catalog import LANGUAGES, SPEAKERS
        from resona.http_api import create_http_app

        engine, store, _ = _make_engine_and_store(tmp_path)
        starlette_app = create_http_app(engine=engine, job_store=store)

        route_paths = {getattr(r, "path", None) for r in starlette_app.routes}
        assert "/sse" in route_paths

        client = TestClient(starlette_app)

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert "version" in health.json()

        status = client.get("/api/status")
        assert status.status_code == 200
        assert "loaded" in status.json()

        speakers = client.get("/api/speakers")
        assert speakers.status_code == 200
        assert speakers.json() == SPEAKERS

        languages = client.get("/api/languages")
        assert languages.status_code == 200
        assert languages.json() == LANGUAGES

        profiles = client.get("/api/profiles", params={"tag": "dramatic", "language": "English"})
        assert profiles.status_code == 200
        assert "narrator" in profiles.json()
        assert "storyteller_cn" not in profiles.json()

        preload_ok = client.post("/api/preload", json={"mode": "custom_voice"})
        assert preload_ok.status_code == 200

        preload_bad = client.post("/api/preload", json={"mode": "not_a_mode"})
        assert preload_bad.status_code == 400

        gen_bad = client.post(
            "/api/generate/custom_voice",
            json={"text": ["hi"], "language": ["English"], "speaker": ["InvalidSpeaker"]},
        )
        assert gen_bad.status_code == 400

        gen_ok = client.post(
            "/api/generate/custom_voice",
            json={"text": ["Hello HTTP"], "profile": "narrator"},
        )
        assert gen_ok.status_code == 200
        files = gen_ok.json()["files"]
        assert len(files) == 1

        check_bad = client.post("/api/jobs/check", json={})
        assert check_bad.status_code == 400

        deadline = time.monotonic() + 5.0
        check_data = {}
        while time.monotonic() < deadline:
            resp = client.post("/api/jobs/check", json={"paths": files})
            assert resp.status_code == 200
            check_data = resp.json()
            if check_data[files[0]]["status"] == "done":
                break
            time.sleep(0.02)
        assert check_data[files[0]]["status"] == "done"

    def test_api_rejects_origin_header_and_non_json_content_type(self, tmp_path: Path):
        from resona.http_api import create_http_app

        engine, store, _ = _make_engine_and_store(tmp_path)
        client = TestClient(create_http_app(engine=engine, job_store=store))

        origin_headers = {"Origin": "https://evil.example"}
        assert client.get("/api/status", headers=origin_headers).status_code == 403
        assert (
            client.post(
                "/api/preload",
                json={"mode": "custom_voice"},
                headers=origin_headers,
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/generate/custom_voice",
                json={"text": ["hi"]},
                headers=origin_headers,
            ).status_code
            == 403
        )

        assert (
            client.post(
                "/api/preload",
                content='{"mode": "custom_voice"}',
                headers={"Content-Type": "text/plain"},
            ).status_code
            == 415
        )
        assert (
            client.post(
                "/api/generate/custom_voice",
                content='{"text": ["hi"]}',
                headers={"Content-Type": "text/plain"},
            ).status_code
            == 415
        )
        assert (
            client.post(
                "/api/jobs/check",
                content='{"paths": ["x.wav"]}',
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            ).status_code
            == 415
        )

        # Empty body on /api/preload and valid JSON with charset parameter remain allowed.
        assert client.post("/api/preload").status_code == 200
        assert (
            client.post(
                "/api/preload",
                content='{"mode": "custom_voice"}',
                headers={"Content-Type": "application/json; charset=utf-8"},
            ).status_code
            == 200
        )

    def test_api_generate_rejects_paths_outside_output_dir(self, tmp_path: Path):
        from resona.http_api import create_http_app

        engine, store, _ = _make_engine_and_store(tmp_path)
        client = TestClient(create_http_app(engine=engine, job_store=store))

        outside_file = tmp_path / "escape.wav"
        outside_dir = tmp_path / "outside_dir"
        traversal_file = engine.manager.output_dir / ".." / "escape_rel.wav"

        resp_out_path = client.post(
            "/api/generate/custom_voice",
            json={"text": ["hi"], "profile": "narrator", "out_path": str(outside_file)},
        )
        assert resp_out_path.status_code == 400
        assert not outside_file.exists()

        resp_output_path = client.post(
            "/api/generate/custom_voice",
            json={"text": ["hi"], "profile": "narrator", "output_path": str(outside_file)},
        )
        assert resp_output_path.status_code == 400
        assert not outside_file.exists()

        resp_traversal = client.post(
            "/api/generate/custom_voice",
            json={"text": ["hi"], "profile": "narrator", "out_path": str(traversal_file)},
        )
        assert resp_traversal.status_code == 400
        assert not (tmp_path / "escape_rel.wav").exists()

        resp_output_dir = client.post(
            "/api/generate/custom_voice",
            json={"text": ["hi"], "profile": "narrator", "output_dir": str(outside_dir)},
        )
        assert resp_output_dir.status_code == 400
        assert not outside_dir.exists()

        inside_file = engine.manager.output_dir / "nested" / "ok.wav"
        resp_inside = client.post(
            "/api/generate/custom_voice",
            json={"text": ["hi"], "profile": "narrator", "out_path": str(inside_file)},
        )
        assert resp_inside.status_code == 200
