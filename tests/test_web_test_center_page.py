"""web 测试中心页面契约测试。"""

from fastapi.testclient import TestClient


def test_test_center_page_renders_with_expected_sections():
    from vat.web import app as web_app_module

    with TestClient(web_app_module.app) as client:
        response = client.get("/test")

    assert response.status_code == 200
    assert "测试中心" in response.text
    assert "在这里检查接口、提示词、配置和运行环境。" in response.text
    assert "接口测试" in response.text
    assert "全部测试" in response.text
    assert "Prompt 预览" in response.text
    assert "测试输入" in response.text
    assert "配置编辑" in response.text
    assert "Upload 配置" in response.text
    assert "结构化编辑" in response.text
    assert "环境检测" in response.text
    assert "网络检测" in response.text
    assert "测试全部网络" in response.text
    assert "选择要测试的网络" in response.text
    assert "测试所选目标" in response.text
    assert "高级：测试自定义地址" in response.text
    assert 'aria-label="网络业务阶段"' in response.text
    assert 'aria-label="网络主出口"' in response.text
    assert "保存出口" in response.text
    assert "保存并测试" in response.text
    assert "/api/test-center/network/routes" in response.text
    assert "如何复刻这个请求" in response.text
    assert "联调方式" not in response.text
    assert "这里重点看 model / proxy / messages" not in response.text


def test_base_navigation_contains_test_entry():
    from vat.web import app as web_app_module

    with TestClient(web_app_module.app) as client:
        response = client.get("/test")

    assert response.status_code == 200
    assert '>🧪 测试<' in response.text


def test_base_page_uses_bundled_alpine_runtime():
    from vat.web import app as web_app_module

    with TestClient(web_app_module.app) as client:
        page = client.get("/test")
        script = client.get("/static/vendor/alpine-3.14.9.min.js")
        css = client.get("/static/vendor/tailwind-3.4.17.min.css")

    assert page.status_code == 200
    assert '/static/vendor/alpine-3.14.9.min.js' in page.text
    assert 'cdn.jsdelivr.net/npm/alpinejs' not in page.text
    assert script.status_code == 200
    assert len(script.content) > 40000
    assert '/static/vendor/tailwind-3.4.17.min.css' in page.text
    assert 'cdn.tailwindcss.com' not in page.text
    assert css.status_code == 200
    assert len(css.content) > 30000
