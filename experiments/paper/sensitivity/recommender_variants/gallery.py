"""Package completed sensitivity figures and original downloads in one offline HTML."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from common.io.atomic import atomic_path
from common.io.json import sha
from common.io.references import portable_path, resolve_path

KINDS = {
    "coverage": "任务覆盖",
    "outcomes": "终点与曝光",
    "differences_from_m9": "与 M9 比较",
    "differences_from_random": "与 Random 比较",
    "opinion_minus_structure": "Opinion − Structure",
    "ranked_noise_controls": "排序噪声对照",
    "factor_effects": "因素效应",
    "summary": "因素汇总",
    "cells": "因素分格汇总",
}
SCOPES = {
    "core_e45_kh0": "核心网格 · ε=.45 · history=0",
    "epsilon_e35_kh0": "ε 敏感性 · ε=.35 · history=0",
    "epsilon_e55_kh0": "ε 敏感性 · ε=.55 · history=0",
    "history_e45_kh2": "历史敏感性 · ε=.45 · history=2",
    "history_e45_kh6": "历史敏感性 · ε=.45 · history=6",
}
MIMES = {"png": "image/png", "pdf": "application/pdf", "svg": "image/svg+xml"}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _labels(source, relative):
    path = Path(relative)
    if source == "review":
        scope, kind = path.stem.rsplit("_", 1)
        category = "便携汇总"
    elif source == "metrics":
        scope, kind, category = "canonical", path.stem, "规范四指标"
    else:
        scope = path.parts[0] if len(path.parts) > 1 else "all"
        kind = path.stem
        category = "覆盖" if scope == "all" else ("合并对照" if path.parent.name == "complete_cells" else "逐格点")
    scope_label = SCOPES.get(scope, {"all": "全实验", "canonical": "规范四指标"}.get(scope, scope))
    context = ""
    match = re.fullmatch(r"al(\d+)_q(\d+)_e(\d+)_kh(\d+)_p(\d+)", path.parent.name)
    if match:
        alpha, q, epsilon, history, repost = map(int, match.groups())
        context = f"α={alpha / 100:g} · q={q / 100:g} · p={repost / 100:g} · ε={epsilon / 100:g} · history={history}"
    return dict(scope=scope_label, category=category, kind=KINDS.get(kind, kind), context=context)


def package(analysis, review, output, *, metrics=None):
    analysis, review = (resolve_path(p, base=Path.cwd()) for p in (analysis, review))
    output = Path(output).resolve()
    if output.suffix.lower() != ".html":
        raise ValueError("output must be an HTML file")
    assets, figures, inputs = {}, [], []

    def collect(root, image_root, manifest_path, source, *, require_complete=False):
        manifest = _json(manifest_path)
        if require_complete and manifest.get("state") != "complete":
            raise ValueError("full sensitivity rendering is not complete")
        files = manifest["files"]
        expected_png = {name for name in files if Path(name).suffix == ".png"}
        actual_png = {p.relative_to(image_root).as_posix() for p in image_root.rglob("*.png")}
        if not expected_png or actual_png != expected_png:
            raise ValueError(f"PNG inventory differs from the published manifest: {root}")
        for name, expected in files.items():
            path = (image_root / name).resolve()
            if not path.is_relative_to(image_root):
                raise ValueError("figure path escapes the selected source")
            if sha(path) != expected:
                raise ValueError(f"changed figure: {path}")
        inputs.append(
            dict(
                source=source,
                directory=portable_path(root, base=output.parent),
                path_base="manifest",
                manifest_sha256=sha(manifest_path),
            )
        )
        for name in sorted(expected_png):
            path = Path(name)
            card = dict(id=len(figures), source=source, relative=name, **_labels(source, name), formats={})
            for ext, mime in MIMES.items():
                relative = path.with_suffix("." + ext).as_posix()
                if relative not in files:
                    if ext == "pdf":
                        raise ValueError(f"missing original PDF: {relative}")
                    continue
                raw = (image_root / relative).read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                if digest != files[relative]:
                    raise ValueError("source figure changed during packaging")
                if digest not in assets:
                    assets[digest] = dict(mime=mime, bytes=len(raw), data=base64.b64encode(raw).decode("ascii"))
                card["formats"][ext] = dict(sha256=digest, filename=source + "__" + relative.replace("/", "__"))
            figures.append(card)

    collect(review, review / "figures", review / "figure_manifest.json", "review")
    collect(analysis, analysis, analysis / "render_manifest.json", "analysis", require_complete=True)
    status, progress = {}, {}
    if metrics is not None:
        metrics = resolve_path(metrics, base=Path.cwd())
        if (metrics / "run_status.json").is_file():
            status = _json(metrics / "run_status.json")
        if (metrics / "collection/progress.json").is_file():
            progress = _json(metrics / "collection/progress.json")
        # A completed canonical report is a separate product; incomplete report figures are not mixed in.
        if status.get("state") == "complete":
            report = metrics / "report"
            receipt = _json(report / "report.json")
            if receipt.get("status") != "complete":
                raise ValueError("canonical metric report lacks a complete receipt")
            files = {
                p.relative_to(report).as_posix(): sha(p) for p in report.rglob("*") if p.suffix.lstrip(".") in MIMES
            }
            for name in sorted(name for name in files if name.endswith(".png")):
                card = dict(id=len(figures), source="metrics", relative=name, **_labels("metrics", name), formats={})
                for ext, mime in MIMES.items():
                    relative = Path(name).with_suffix("." + ext).as_posix()
                    if relative in files:
                        raw = (report / relative).read_bytes()
                        digest = hashlib.sha256(raw).hexdigest()
                        if digest != files[relative]:
                            raise ValueError("canonical report changed during packaging")
                        assets.setdefault(
                            digest, dict(mime=mime, bytes=len(raw), data=base64.b64encode(raw).decode("ascii"))
                        )
                        card["formats"][ext] = dict(sha256=digest, filename="metrics__" + relative.replace("/", "__"))
                figures.append(card)
            inputs.append(
                dict(
                    source="metrics",
                    directory=portable_path(report, base=output.parent),
                    path_base="manifest",
                    report_sha256=sha(report / "report.json"),
                    figure_hashes="snapshot hashes calculated at packaging",
                )
            )
    if not figures:
        raise ValueError("no completed figures to package")
    created = datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=9))).isoformat(timespec="seconds")
    payload = dict(
        metadata=dict(
            created_at_jst=created,
            inputs=inputs,
            packager_sha256=sha(Path(__file__)),
            figures=len(figures),
            downloads=sum(len(f["formats"]) for f in figures),
            unique_resources=len(assets),
            original_bytes=sum(a["bytes"] for a in assets.values()),
            canonical_state=status.get("state", "unknown"),
            canonical_phase=status.get("phase"),
            canonical_completed=progress.get("completed_paths"),
            canonical_total=progress.get("planned_paths"),
        ),
        figures=figures,
        assets=assets,
    )
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    document = TEMPLATE.replace("@@PAYLOAD@@", encoded)
    output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(output) as temporary:
        temporary.write_text(document, encoding="utf-8", newline="\n")
    return dict(
        output=str(output),
        figure_groups=len(figures),
        downloads=payload["metadata"]["downloads"],
        unique_resources=len(assets),
        bytes=output.stat().st_size,
        sha256=sha(output),
        canonical_state=payload["metadata"]["canonical_state"],
    )


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src blob: data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; object-src blob:; base-uri 'none'">
<title>推荐敏感性分析 · 单文件图册</title>
<style>
:root{font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;color:#172536;background:#f4f6f9;--line:#d6dfe9;--blue:#19588b}
*{box-sizing:border-box}body{margin:0}main{max-width:1500px;margin:auto;padding:28px}header{background:#fff;border:1px solid var(--line);border-radius:12px;padding:25px}h1{margin:0;font-size:27px;letter-spacing:.02em}h2{font-size:16px;margin:0 0 5px}.muted{color:#5c6b7e}.badge{display:inline-block;border:1px solid #bfd3e3;border-radius:5px;padding:2px 8px;background:#eef5fa;margin-right:6px;font-size:13px}p{margin:10px 0}.note{border-left:3px solid #d9a047;padding-left:12px}details{margin-top:12px}summary{cursor:pointer;color:var(--blue)}.filters{position:sticky;top:0;z-index:2;background:#f4f6f9f5;padding:16px 0 12px;display:flex;gap:10px;flex-wrap:wrap;align-items:center}.filters label{display:flex;gap:5px;align-items:center;color:#526176;font-size:13px}.filters input,.filters select,button{font:inherit;border:1px solid #bac9d8;border-radius:6px;background:white;padding:7px 10px;color:#18364d}.filters input{width:290px}button{cursor:pointer}button:hover{background:#edf5fb;border-color:#7a9dbb}button:disabled{opacity:.4;cursor:default}.toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.count{margin-left:auto;color:#54677c}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:18px}.card{background:white;border:1px solid var(--line);border-radius:10px;padding:16px;min-width:0}.preview{width:100%;border:0;padding:0;display:block;background:#fff;cursor:zoom-in}.preview img{width:100%;height:270px;object-fit:contain;display:block}.card h2{margin:12px 0 4px}.context{color:#52677a;font-size:13px;min-height:21px}.path{overflow-wrap:anywhere;color:#7a8797;font:11px/1.4 monospace;margin-top:8px}.card button{font-size:13px;padding:5px 8px}.pagination{display:flex;justify-content:center;align-items:center;gap:15px;margin:25px 0}.empty{text-align:center;padding:70px;color:#65778b}footer{font-size:12px;color:#6b7c90;margin:25px 0}dialog{border:1px solid #9bacbd;border-radius:10px;width:96vw;max-width:1600px;max-height:96vh;padding:16px;background:#fff;color:#172536}dialog::backdrop{background:#142133cc}.viewer-image{display:block;max-width:100%;max-height:72vh;margin:12px auto;object-fit:contain}.viewer-head{display:flex;justify-content:space-between;gap:15px;align-items:center}.viewer-head h2{font-size:16px}.download-help{font-size:12px;color:#6b7c90}.status{font-size:13px}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:300px;overflow:auto;background:#f5f7fa;padding:12px;font-size:12px}@media(max-width:600px){main{padding:12px}header{padding:16px}h1{font-size:22px}.grid{grid-template-columns:1fr}.filters{position:static}.filters input{width:100%}.filters label:first-child{width:100%}.preview img{height:230px}.count{margin-left:0}}
</style></head><body><main>
<header><h1>推荐敏感性分析</h1><p class="muted">离线单文件图册 · 原始图片与 PDF/SVG 下载均已内嵌</p>
<div id="badges"></div><p>496 组任务、7,056 条轨迹；比较推荐算法、集中程度、噪声，以及 ε／保留历史的敏感性。保留各自自然停止或 20,000 步终点。</p>
<p class="note status" id="status"></p>
<details><summary>统计口径与使用说明</summary><p>原生 P/E 分别描述意见分离度与超额一致性，不作为规范 Iₚ/Iₕ/Iₛ/Iw 的别名。主臂核心网格含 432 组任务；局部 σ=2 等对照仅在中央格点计划内运行，配对样本数以各图标注为准。不同处理臂共享物理初态，终点可因自然停止而不同。</p><p>可按组别、参数范围、图件类型筛选，或搜索 α、q、p、history 和文件名。点击图件放大；使用左右方向键浏览、Esc 关闭。下载资源来自本 HTML 内部，无需原始目录或互联网。</p><p class="download-help">浏览器可能阻止弹出 PDF 标签页；“下载 PDF”可直接保存原始文件。打包时间与来源哈希见清单。</p><button id="manifest">下载图件清单</button><pre id="provenance"></pre></details>
</header>
<div class="filters"><label>检索 <input id="search" type="search" placeholder="例如 p=0.5、history=6、Random"></label><label>组别 <select id="category"></select></label><label>范围 <select id="scope"></select></label><label>图型 <select id="kind"></select></label><button id="reset">清除</button><span class="count" id="count"></span></div>
<div class="grid" id="grid"></div><div class="pagination"><button id="previous">上一页</button><span id="page"></span><button id="next">下一页</button></div>
<footer id="footer"></footer><noscript>需要启用浏览器 JavaScript 才能浏览内嵌图件；所有数据已在此文件中。</noscript>
</main><dialog id="viewer"><div class="viewer-head"><h2 id="viewer-title"></h2><button id="close">关闭 ×</button></div><div class="context" id="viewer-context"></div><img id="viewer-image" class="viewer-image" alt=""><div class="toolbar" id="viewer-actions"></div></dialog>
<script id="embedded-resources" type="application/json">@@PAYLOAD@@</script>
<script>
'use strict';
const dataNode=document.getElementById('embedded-resources');
const data=JSON.parse(dataNode.textContent);dataNode.remove();
const $=id=>document.getElementById(id), urls=new Map(), size=24;
let filtered=[...data.figures], page=0, active=null;
const text=(tag,value,cls)=>{const e=document.createElement(tag);e.textContent=value;if(cls)e.className=cls;return e;};
function resourceURL(digest){if(!urls.has(digest)){const item=data.assets[digest],raw=atob(item.data),bytes=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);urls.set(digest,URL.createObjectURL(new Blob([bytes],{type:item.mime})));}return urls.get(digest);}
function save(blob,name){const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),20000);}
function download(card,format){const file=card.formats[format],a=document.createElement('a');a.href=resourceURL(file.sha256);a.download=file.filename;a.click();}
function button(label,action){const b=text('button',label);b.type='button';b.addEventListener('click',action);return b;}
function title(card){return card.scope+'｜'+card.kind;}
function actionButtons(card,box){box.append(button('下载 PNG',()=>download(card,'png')));if(card.formats.pdf){box.append(button('打开 PDF',()=>window.open(resourceURL(card.formats.pdf.sha256),'_blank','noopener')),button('下载 PDF',()=>download(card,'pdf')));}if(card.formats.svg)box.append(button('下载 SVG',()=>download(card,'svg')));}
function show(card){active=card.id;$('viewer-title').textContent=title(card);$('viewer-context').textContent=card.context||card.category;$('viewer-image').src=resourceURL(card.formats.png.sha256);$('viewer-image').alt=title(card);const box=$('viewer-actions');box.replaceChildren(button('← 上一图',()=>move(-1)),button('下一图 →',()=>move(1)));actionButtons(card,box);if(!$('viewer').open)$('viewer').showModal();}
function move(step){const index=filtered.findIndex(x=>x.id===active);if(index>=0)show(filtered[(index+step+filtered.length)%filtered.length]);}
function render(){const max=Math.max(1,Math.ceil(filtered.length/size));page=Math.min(page,max-1);const grid=$('grid');grid.replaceChildren();for(const card of filtered.slice(page*size,(page+1)*size)){const node=text('article','','card'),view=button('',()=>show(card));view.className='preview';view.setAttribute('aria-label','放大 '+title(card));const img=document.createElement('img');img.loading='lazy';img.src=resourceURL(card.formats.png.sha256);img.alt=title(card);view.append(img);node.append(view,text('h2',title(card)),text('div',card.context||card.category,'context'));const actions=text('div','','toolbar');actionButtons(card,actions);node.append(actions,text('div',card.source+'/'+card.relative,'path'));grid.append(node);}if(!filtered.length)grid.append(text('div','没有匹配的图件，请调整筛选条件。','empty'));$('count').textContent=filtered.length+' / '+data.figures.length+' 组';$('page').textContent=(page+1)+' / '+max+' 页';$('previous').disabled=page===0;$('next').disabled=page>=max-1;}
function filter(){const query=$('search').value.trim().toLocaleLowerCase();filtered=data.figures.filter(card=>['category','scope','kind'].every(k=>!$(k).value||card[k]===$(k).value)&&(!query||[card.scope,card.category,card.kind,card.context,card.relative].join(' ').toLocaleLowerCase().includes(query)));page=0;render();}
for(const id of ['category','scope','kind']){const select=$(id);const all=text('option','全部');all.value='';select.append(all);for(const value of [...new Set(data.figures.map(c=>c[id]))]){const option=text('option',value);option.value=value;select.append(option);}select.addEventListener('change',filter);}
let timer;$('search').addEventListener('input',()=>{clearTimeout(timer);timer=setTimeout(filter,150);});$('reset').addEventListener('click',()=>{for(const id of ['search','category','scope','kind'])$(id).value='';filter();});
$('previous').addEventListener('click',()=>{page--;render();});$('next').addEventListener('click',()=>{page++;render();});$('close').addEventListener('click',()=>$('viewer').close());
document.addEventListener('keydown',event=>{if($('viewer').open&&event.key==='ArrowLeft')move(-1);if($('viewer').open&&event.key==='ArrowRight')move(1);});
const meta=data.metadata;for(const label of [meta.figures+' 组图件',meta.downloads+' 份内嵌资源','可离线放大与下载'])$('badges').append(text('span',label,'badge'));
$('status').textContent=meta.canonical_state==='complete'?'规范四指标报告已完成；其已生成图件同时收入本图册。':'当前收录已完成的原生 P/E 与敏感性汇总图。规范四指标报告尚未完成'+(meta.canonical_completed!=null?'（打包时已提交 '+meta.canonical_completed+'/'+meta.canonical_total+' 条轨迹）':'')+'。记录状态：'+meta.canonical_state+'；这是打包时的文件快照，不代表进程仍在运行。未完成的规范图件没有混入。';
$('footer').textContent='打包于 '+meta.created_at_jst+' · 单文件包含原始分辨率 PNG、原始 PDF 及已有 SVG；不请求外部资源。';
const inventory={metadata:meta,figures:data.figures,resources:Object.fromEntries(Object.entries(data.assets).map(([sha,x])=>[sha,{mime:x.mime,bytes:x.bytes}]))};
$('provenance').textContent=JSON.stringify({created_at_jst:meta.created_at_jst,packager_sha256:meta.packager_sha256,inputs:meta.inputs},null,2);
$('manifest').addEventListener('click',()=>save(new Blob([JSON.stringify(inventory,null,2)],{type:'application/json'}),'sensitivity-figure-inventory.json'));
render();window.offlineGallery={figures:data.figures.length,downloads:meta.downloads,filter,resourceURL};
</script></body></html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, help="Canonical metric status/report snapshot, when available")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(package(args.analysis, args.review, args.output, metrics=args.metrics), indent=2))


if __name__ == "__main__":
    main()
