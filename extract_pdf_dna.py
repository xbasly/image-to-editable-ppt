# -*- coding: utf-8 -*-
"""
extract_pdf_dna.py  —  PDF/PPTX 设计 DNA 提取器
用法:
    python extract_pdf_dna.py <input.pdf> <out_dir>

产出:
    pages/pXX.png            每页高分辨率截图
    assets/pXX_imgNN.*       每页提取的位图素材(去重后)
    palette/palette.json     全文档调色板(占比+示例)
    fonts/fonts.json         字体清单(名称/字号/颜色/使用次数)
    layout/layout.json       每页文字块几何布局(对齐/边距/栅格推断)
    report/design_dna.json   汇总的设计 DNA
    report/design_dna.md     人读版报告
"""
import sys, os, json, collections, math, hashlib
import fitz  # PyMuPDF
import numpy as np
from PIL import Image


# ---------------------------------------------------------------- 工具函数
def rgb_to_hex(rgb):
    return "#%02X%02X%02X" % (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def color_dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def quantize_palette(img, n=12, sample=200_000):
    """对 PIL 图像做中位切分, 返回 [(hex, ratio)] 按占比降序"""
    im = img.convert("RGB")
    w, h = im.size
    if w * h > sample:
        s = math.sqrt(sample / (w * h))
        im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    q = im.quantize(colors=n, method=Image.MEDIANCUT)
    pal = q.getpalette()
    counts = collections.Counter(q.getdata())
    total = sum(counts.values())
    out = []
    for idx, c in counts.most_common(n):
        rgb = tuple(pal[idx * 3: idx * 3 + 3])
        out.append({"hex": rgb_to_hex(rgb), "ratio": round(c / total, 4)})
    return out


def merge_palettes(all_page_pals, tol=36, top=16):
    """把每页调色板按颜色距离聚类, 合并出全局调色板"""
    buckets = []
    for pal in all_page_pals:
        for c in pal:
            rgb = hex_to_rgb(c["hex"])
            for b in buckets:
                if color_dist(rgb, b["rgb"]) < tol:
                    b["weight"] += c["ratio"]
                    b["members"].append(c["hex"])
                    break
            else:
                buckets.append({"rgb": rgb, "weight": c["ratio"], "members": [c["hex"]]})
    buckets.sort(key=lambda x: -x["weight"])
    tot = sum(b["weight"] for b in buckets) or 1
    out = []
    for b in buckets[:top]:
        out.append({
            "hex": rgb_to_hex(b["rgb"]),
            "ratio": round(b["weight"] / tot, 4),
            "raw_weight": round(b["weight"], 3),
        })
    return out


def classify_color(rgb):
    r, g, b = [v / 255 for v in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    v, s = mx, 0 if mx == 0 else (mx - mn) / mx
    if v > 0.93 and s < 0.08:
        return "中性-白/浅底"
    if v < 0.18 and s < 0.25:
        return "中性-深色/正文"
    if s < 0.12:
        return "中性-灰阶"
    # 色相
    h = 0
    d = mx - mn
    if d:
        if mx == r:
            h = (60 * ((g - b) / d) + 360) % 360
        elif mx == g:
            h = 60 * ((b - r) / d) + 120
        else:
            h = 60 * ((r - g) / d) + 240
    names = [(15, "红"), (45, "橙"), (70, "黄"), (160, "绿"),
             (200, "青"), (260, "蓝"), (290, "紫"), (335, "洋红"), (360, "红")]
    for t, n in names:
        if h < t:
            return f"品牌色-{n}(H{h:.0f})"
    return "其他"


def rect_iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0.0


# ---------------------------------------------------------------- 主流程
def main(pdf_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for sub in ("pages", "assets", "palette", "fonts", "layout", "report"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    doc = fitz.open(pdf_path)
    n_pages = doc.page_count
    print(f"[i] 页数 = {n_pages}")

    doc_meta = doc.metadata or {}
    # 页面尺寸(用于推断 16:9 / 4:3)
    sizes = collections.Counter()
    for p in doc:
        r = p.rect
        sizes[(round(r.width), round(r.height))] += 1

    # 全局累计容器
    font_counter = collections.Counter()      # (family, size, color) -> count
    font_family_counter = collections.Counter()
    size_counter = collections.Counter()
    text_color_counter = collections.Counter()
    page_palettes = []
    page_records = []
    layout_pages = []
    seen_img_hash = {}
    asset_index = []

    for pno in range(n_pages):
        page = doc[pno]
        tag = f"p{pno + 1:02d}"
        pw, ph = page.rect.width, page.rect.height

        # ---------- 1) 渲染整页 PNG (150 dpi 视觉, 400 dpi 备用于取色)
        pm_vis = page.get_pixmap(dpi=150)
        vis_path = os.path.join(out_dir, "pages", f"{tag}.png")
        pm_vis.save(vis_path)

        pm_hi = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", (pm_hi.width, pm_hi.height), pm_hi.samples)

        # ---------- 2) 调色板 (整页)
        pal = quantize_palette(img, n=12)
        page_palettes.append(pal)

        # ---------- 3) 文字 span 级信息
        d = page.get_text("dict")
        spans = []
        for blk in d.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for line in blk.get("lines", []):
                for sp in line.get("spans", []):
                    txt = sp.get("text", "")
                    if not txt.strip():
                        continue
                    col = sp.get("color", 0)
                    rgb = ((col >> 16) & 255, (col >> 8) & 255, col & 255)
                    fam = sp.get("font", "?")
                    size = round(sp.get("size", 0), 1)
                    font_counter[(fam, size, rgb_to_hex(rgb))] += 1
                    font_family_counter[fam] += 1
                    size_counter[size] += 1
                    text_color_counter[rgb_to_hex(rgb)] += 1
                    spans.append({
                        "text": txt.strip(),
                        "font": fam,
                        "size": size,
                        "color": rgb_to_hex(rgb),
                        "flags": sp.get("flags", 0),
                        "bbox": [round(v, 1) for v in sp.get("bbox", (0, 0, 0, 0))],
                    })

        # ---------- 4) 版面几何: 文字块 + 对齐推断
        blocks = [b for b in d.get("blocks", []) if b.get("type") == 0]
        lefts, rights, tops = [], [], []
        for b in blocks:
            x0, y0, x1, y1 = b["bbox"]
            if (x1 - x0) > 4 and (y1 - y0) > 4:
                lefts.append(x0); rights.append(x1); tops.append(y0)
        # 对齐: 文本块左边缘聚类 (容差 = 页宽 1.5%)
        tol = pw * 0.015
        lh = collections.Counter(round(x / tol) * tol for x in lefts)
        rh = collections.Counter(round(x / tol) * tol for x in rights)
        col_centers = sorted([k for k, v in lh.items() if v >= 2])
        layout_pages.append({
            "page": pno + 1,
            "size_pt": [round(pw, 1), round(ph, 1)],
            "n_text_blocks": len(blocks),
            "left_edges_pt": [round(v, 1) for v in lefts],
            "right_edges_pt": [round(v, 1) for v in rights],
            "top_edges_pt": [round(v, 1) for v in tops],
            "margin_left_pt": round(min(lefts), 1) if lefts else None,
            "margin_right_pt": round(pw - max(rights), 1) if rights else None,
            "margin_top_pt": round(min(tops), 1) if tops else None,
            "margin_bottom_pt": round(ph - max([b["bbox"][3] for b in blocks]), 1) if blocks else None,
            "col_left_candidates_pt": [round(v, 1) for v in col_centers],
        })

        # ---------- 5) 位图素材: 提取 + 与整页互相关去重
        img_blocks = page.get_images(full=True)
        page_assets = []
        for i, info in enumerate(img_blocks):
            xref = info[0]
            try:
                base = doc.extract_image(xref)
            except Exception:
                continue
            raw = base.get("image")
            if not raw or len(raw) < 2048:      # 过滤极小噪点/装饰
                continue
            ext = base.get("ext", "png")
            h = hashlib.md5(raw).hexdigest()[:10]
            if h in seen_img_hash:
                page_assets.append({"xref": xref, "dup_of": seen_img_hash[h]})
                continue
            fname = f"{tag}_img{i:02d}_{h}.{ext}"
            fpath = os.path.join(out_dir, "assets", fname)
            with open(fpath, "wb") as f:
                f.write(raw)
            seen_img_hash[h] = fname
            w_, h_ = base.get("width", 0), base.get("height", 0)
            # 该图在页面上的显示位置与尺寸(用于判断是否整页底图)
            info_rects = page.get_image_rects(xref)
            disp = None
            cover = 0.0
            if info_rects:
                r0 = info_rects[0]
                disp = [round(r0.x0, 1), round(r0.y0, 1), round(r0.x1, 1), round(r0.y1, 1)]
                cover = round((r0.width * r0.height) / (pw * ph), 3)
            rec = {
                "file": fname,
                "xref": xref,
                "px": [w_, h_],
                "bytes": len(raw),
                "display_rect_pt": disp,
                "page_coverage": cover,
                "role": "整页底图/大图" if cover > 0.5 else ("装饰元素" if cover < 0.02 else "内容配图"),
            }
            page_assets.append(rec)
            asset_index.append({"page": pno + 1, **rec})

        # 矢量绘图统计(形状/线条/色块)
        n_drawings = 0
        try:
            n_drawings = len(page.get_drawings())
        except Exception:
            pass

        page_records.append({
            "page": pno + 1,
            "size_pt": [round(pw, 1), round(ph, 1)],
            "n_spans": len(spans),
            "n_text_blocks": len(blocks),
            "n_images": len(page_assets),
            "n_drawings": n_drawings,
            "palette": pal,
            "asset_files": [a.get("file") for a in page_assets if a.get("file")],
        })

        # 每页文字 dump (供后续 LLM 读结构)
        with open(os.path.join(out_dir, "layout", f"{tag}.txt"), "w", encoding="utf-8") as f:
            for s in spans:
                f.write(f"{s['bbox']}\t{s['size']}\t{s['color']}\t{s['font']}\t{s['text']}\n")

        print(f"  [{tag}] spans={len(spans):4d} imgs={len(page_assets):2d} draws={n_drawings:3d} pal={pal[0]['hex']}")

    # ------------------------------------------------------------ 汇总
    global_pal = merge_palettes(page_palettes, tol=36, top=16)
    for c in global_pal:
        c["type"] = classify_color(hex_to_rgb(c["hex"]))

    fonts_global = [
        {"font": f, "count": c}
        for f, c in font_family_counter.most_common()
    ]
    sizes_global = [{"size_pt": s, "count": c} for s, c in size_counter.most_common(20)]
    text_colors = [{"hex": h, "count": c} for h, c in text_color_counter.most_common(15)]
    span_styles = [
        {"font": f, "size_pt": s, "color": h, "count": c}
        for (f, s, h), c in font_counter.most_common(30)
    ]

    # 栅格推断: 最稳定的左边缘 = 主栅格线
    all_lefts = collections.Counter()
    for lp in layout_pages:
        tol = lp["size_pt"][0] * 0.015
        for v in lp["left_edges_pt"]:
            all_lefts[round(v / tol) * tol] += 1
    grid_lines = [round(k, 1) for k, v in sorted(all_lefts.items(), key=lambda x: -x[1])[:8]]

    margins = {
        "left_pt": [lp["margin_left_pt"] for lp in layout_pages if lp["margin_left_pt"] is not None],
        "right_pt": [lp["margin_right_pt"] for lp in layout_pages if lp["margin_right_pt"] is not None],
        "top_pt": [lp["margin_top_pt"] for lp in layout_pages if lp["margin_top_pt"] is not None],
    }
    margin_stats = {k: {"min": round(min(v), 1), "median": round(float(np.median(v)), 1), "max": round(max(v), 1)}
                    for k, v in margins.items() if v}

    dna = {
        "source": {"file": os.path.basename(pdf_path), "pages": n_pages,
                   "size_MB": round(os.path.getsize(pdf_path) / 1024 / 1024, 1)},
        "metadata": {k: v for k, v in doc_meta.items() if v},
        "page_sizes_pt": [{"w": k[0], "h": k[1], "count": v} for k, v in sizes.most_common()],
        "aspect_ratio": round(sizes.most_common(1)[0][0][0] / sizes.most_common(1)[0][0][1], 3),
        "palette_global": global_pal,
        "palette_per_page": page_palettes,
        "fonts": fonts_global,
        "font_sizes": sizes_global,
        "text_colors": text_colors,
        "span_styles": span_styles,
        "grid_lines_pt": grid_lines,
        "margin_stats_pt": margin_stats,
        "layout_per_page": layout_pages,
        "pages": page_records,
        "assets": asset_index,
        "stats": {
            "unique_assets": len(seen_img_hash),
            "total_asset_refs": len(asset_index),
            "unique_font_families": len(font_family_counter),
            "unique_font_sizes": len(size_counter),
        },
    }

    with open(os.path.join(out_dir, "report", "design_dna.json"), "w", encoding="utf-8") as f:
        json.dump(dna, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "palette", "palette.json"), "w", encoding="utf-8") as f:
        json.dump({"global": global_pal, "per_page": page_palettes}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "fonts", "fonts.json"), "w", encoding="utf-8") as f:
        json.dump({"families": fonts_global, "sizes": sizes_global,
                   "text_colors": text_colors, "span_styles": span_styles}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "layout", "layout.json"), "w", encoding="utf-8") as f:
        json.dump({"grid_lines_pt": grid_lines, "margin_stats_pt": margin_stats,
                   "pages": layout_pages}, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------ Markdown 报告
    lines = []
    A = lines.append
    A(f"# 设计 DNA 解析报告 — {os.path.basename(pdf_path)}\n")
    A(f"- 页数：**{n_pages}**　文件大小：**{dna['source']['size_MB']} MB**")
    A(f"- 页面尺寸：{dna['page_sizes_pt'][0]['w']}×{dna['page_sizes_pt'][0]['h']} pt　"
      f"宽高比 **{dna['aspect_ratio']}**")
    A(f"- 唯一位图素材：**{dna['stats']['unique_assets']}** 个　"
      f"字体族：**{dna['stats']['unique_font_families']}**　字号档位：**{dna['stats']['unique_font_sizes']}**\n")

    A("## 1. 全局调色板\n")
    A("| # | 色值 | 占比 | 角色判定 | 色块 |")
    A("|---|------|------|----------|------|")
    for i, c in enumerate(global_pal, 1):
        A(f"| {i} | `{c['hex']}` | {c['ratio']*100:.1f}% | {c['type']} | ![]({c['hex']}) |")
    A("")

    A("## 2. 字体系统\n")
    A("### 字体族使用频次")
    A("| 字体 | 出现次数 |")
    A("|------|----------|")
    for f in fonts_global[:15]:
        A(f"| {f['font']} | {f['count']} |")
    A("")
    A("### 字号阶梯")
    A("| 字号(pt) | 出现次数 |")
    A("|----------|----------|")
    for s in sizes_global[:12]:
        A(f"| {s['size_pt']} | {s['count']} |")
    A("")
    A("### 文字颜色 TOP")
    A("| 色值 | 出现次数 |")
    A("|------|----------|")
    for c in text_colors[:10]:
        A(f"| `{c['hex']}` | {c['count']} |")
    A("")

    A("## 3. 版面栅格\n")
    A(f"- 栅格线（左边缘高频位置, pt）：`{grid_lines}`")
    if margin_stats:
        A("- 页边距统计 (pt)：")
        for k, v in margin_stats.items():
            A(f"  - {k}: min {v['min']} / median **{v['median']}** / max {v['max']}")
    A("")

    A("## 4. 逐页概览\n")
    A("| 页 | 文字跨度 | 文本块 | 图片 | 矢量图形 | 主色 | 主题色2 |")
    A("|----|----------|--------|------|----------|------|---------|")
    for r in page_records:
        A(f"| {r['page']} | {r['n_spans']} | {r['n_text_blocks']} | {r['n_images']} | "
          f"{r['n_drawings']} | `{r['palette'][0]['hex']}` | "
          f"`{r['palette'][1]['hex'] if len(r['palette'])>1 else '-'}` |")
    A("")

    A("## 5. 素材清单（按页）\n")
    for r in page_records:
        if r["asset_files"]:
            A(f"- **P{r['page']}**: " + ", ".join(f"`{a}`" for a in r["asset_files"]))
    A("")

    with open(os.path.join(out_dir, "report", "design_dna.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n[done] 输出目录:", out_dir)
    print("  全局调色板 TOP6:", [c["hex"] for c in global_pal[:6]])
    print("  字体族:", [f["font"] for f in fonts_global[:6]])
    print("  字号阶梯:", [s["size_pt"] for s in sizes_global[:8]])
    print("  唯一素材数:", dna["stats"]["unique_assets"])


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
