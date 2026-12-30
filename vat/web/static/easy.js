// “准备”和“快捷翻译”页面共用。所有要显示的文字都用 textContent，不拼 HTML。
const $ = id => document.getElementById(id);
const REOPEN = "container" in document.body.dataset ? "请确认它在 Docker 里正在运行，然后刷新页面。" : "请双击桌面上的“视频翻译”重新打开。";

function make(tag, props = {}, ...children) {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children.filter(Boolean));
    return node;
}

class Problem extends Error {
    constructor(message, action, status) { super(message); this.action = action; this.status = status; }
}

async function api(url, body, method) {
    const options = body === undefined ? {method: method || "GET"} :
        {method: method || "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
    let response;
    try {
        response = await fetch(url, options);
    } catch (error) {
        throw new Problem("程序已经关闭。" + REOPEN, null, 0);
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw problemFrom(data, response.status);
    return data;
}

function problemFrom(data, status) {
    const detail = data.detail || data.error;
    if (detail && detail.message) return new Problem(detail.message, detail.action, status);
    if (typeof detail === "string" && /[\u4e00-\u9fff]/.test(detail)) return new Problem(detail, null, status);
    return new Problem("程序遇到了问题。请刷新页面再试；仍然不行，请点“检查并修复”。", {label: "检查并修复", url: "/start?repair=1"}, status);
}

function notice(node, message, kind = "", action = null) {
    node.replaceChildren(message || "");
    node.className = "notice " + kind;
    node.hidden = !message;
    if (action) node.append(make("div", {className: "row"}, link(action)));
}

function link({label, url}) {
    const outside = /^https?:/.test(url);
    return make("a", {className: "button small", href: url, textContent: label, target: outside ? "_blank" : "", rel: "noopener"});
}

// 需要别人帮忙时，把技术细节复制给对方；页面上不显示这些看不懂的内容
function copyButton(text) {
    const button = make("button", {className: "small plain", textContent: "复制问题详情", title: "需要别人帮忙时，把复制的内容发给对方"});
    button.onclick = async () => {
        let copied = true;
        try {
            await navigator.clipboard.writeText(text);
        } catch (error) {  // 用局域网地址打开时，浏览器不提供上面的接口
            const area = make("textarea", {value: text});
            document.body.append(area);
            area.select();
            copied = document.execCommand("copy");
            area.remove();
        }
        button.textContent = copied ? "已复制，可以粘贴给帮忙的人" : "没有复制成功，请换一个浏览器再试";
    };
    return button;
}

async function quitProgram() {
    if (!confirm("退出后网页就打不开了，需要时双击桌面图标重新打开。现在退出吗？")) return;
    try {
        await api("/api/setup/quit", {});
    } catch (error) {
        if (error.status !== 409) return alert(error.message);
        if (!confirm(error.message + "\n\n仍然退出吗？")) return;
        try { await api("/api/setup/quit?force=true", {}); }
        catch (again) { return alert(again.message); }
    }
    document.body.replaceChildren(make("main", {}, make("div", {className: "card"},
        make("h1", {textContent: "已退出"}), make("p", {textContent: "可以关掉这个网页了。需要时双击桌面上的“视频翻译”重新打开。"}))));
}

if ($("quit")) $("quit").onclick = event => { event.preventDefault(); quitProgram(); };
