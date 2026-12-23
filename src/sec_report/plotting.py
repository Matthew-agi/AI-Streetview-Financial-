import json
import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SUPPORTED_CHARTS = {"Scatter", "Line", "MultiLine", "Bar", "Histogram", "Waterfall", "Heatmap", "Pie"}


@dataclass
class ChartCall:
    chart_type: str
    params: Dict[str, Any]
    start: int
    end: int


def _coerce_params(raw: str) -> Dict[str, Any]:
    raw = raw.strip()
    if not raw:
        return {}
    # Prefer JSON, fall back to Python literal for leniency.
    try:
        return json.loads(raw)
    except Exception:
        try:
            return ast.literal_eval(raw)
        except Exception as exc:
            raise ValueError(f"Unable to parse chart params: {exc}") from exc


def _find_matching_paren(text: str, start_idx: int) -> int:
    depth = 0
    in_str = False
    quote_char = ""
    escape = False
    for i in range(start_idx, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote_char:
                in_str = False
            continue
        if ch in ("'", '"'):
            in_str = True
            quote_char = ch
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def parse_chart_calls(text: str) -> List[ChartCall]:
    calls: List[ChartCall] = []
    idx = 0
    while idx < len(text):
        match_idx = -1
        match_type = None
        open_paren_idx = -1
        for chart_type in SUPPORTED_CHARTS:
            pos = text.find(chart_type, idx)
            while pos != -1:
                # Ensure word boundary
                if pos > 0 and text[pos - 1].isalnum():
                    pos = text.find(chart_type, pos + len(chart_type))
                    continue
                cursor = pos + len(chart_type)
                while cursor < len(text) and text[cursor].isspace():
                    cursor += 1
                if cursor < len(text) and text[cursor] == "(":
                    if match_idx == -1 or pos < match_idx:
                        match_idx = pos
                        match_type = chart_type
                        open_paren_idx = cursor
                    break
                pos = text.find(chart_type, pos + len(chart_type))
        if match_idx == -1 or match_type is None or open_paren_idx == -1:
            break
        end_paren_idx = _find_matching_paren(text, open_paren_idx)
        if end_paren_idx == -1:
            break
        raw_params = text[open_paren_idx + 1 : end_paren_idx]
        try:
            params = _coerce_params(raw_params)
        except Exception as exc:
            print(f"[WARN] Skipping {match_type} chart call due to parse error: {exc}")
            idx = end_paren_idx + 1
            continue
        if not isinstance(params, dict):
            print(f"[WARN] Skipping {match_type} chart call: params must be an object/dict.")
            idx = end_paren_idx + 1
            continue
        calls.append(ChartCall(match_type, params, match_idx, end_paren_idx + 1))
        idx = end_paren_idx + 1
    return calls


def _safe_list(value) -> List[Any]:
    if value is None:
        return []
    return list(value)


def _infer_figsize(params: Dict[str, Any]) -> Tuple[float, float]:
    width = params.get("width", 8)
    height = params.get("height", 4.5)
    try:
        return float(width), float(height)
    except Exception:
        return 8.0, 4.5


def _apply_common_styles(ax, params: Dict[str, Any]) -> None:
    title = params.get("title")
    x_label = params.get("x_label")
    y_label = params.get("y_label")
    if title:
        ax.set_title(title)
    if x_label:
        ax.set_xlabel(x_label)
    if y_label:
        ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.2)


def _linear_regression(x_vals: List[float], y_vals: List[float]) -> Tuple[float, float, float]:
    if len(x_vals) < 2 or len(y_vals) < 2:
        return 0.0, 0.0, 0.0
    x = np.array(x_vals, dtype=float)
    y = np.array(y_vals, dtype=float)
    coeffs = np.polyfit(x, y, 1)
    slope, intercept = coeffs[0], coeffs[1]
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot != 0 else 0.0
    return slope, intercept, r2


def _maybe_cast_categories(values: List[Any]) -> Tuple[List[Any], Optional[List[str]]]:
    if not values:
        return values, None
    if all(isinstance(v, (int, float)) for v in values):
        return values, None
    labels = [str(v) for v in values]
    return list(range(len(values))), labels


def _build_category_map(values: List[Any]) -> Tuple[Dict[Any, int], List[str]]:
    labels: List[str] = []
    mapping: Dict[Any, int] = {}
    for v in values:
        key = str(v)
        if key not in mapping:
            mapping[key] = len(labels)
            labels.append(key)
    return mapping, labels


def render_chart(chart_type: str, params: Dict[str, Any], output_path: Path) -> str:
    fig, ax = plt.subplots(figsize=_infer_figsize(params))
    title = params.get("title", chart_type)

    if chart_type == "Scatter":
        groups = params.get("groups")
        points = params.get("points")
        labels = []

        # Normalize to grouped points when requested or when group/color keys appear.
        normalized_groups = []
        if groups:
            normalized_groups = groups
        elif points and any(("group" in p or "color" in p) for p in points):
            grouped: Dict[str, Dict[str, Any]] = {}
            for p in points:
                group_name = p.get("group") or p.get("series") or "Series"
                bucket = grouped.setdefault(group_name, {"name": group_name, "points": [], "color": p.get("color")})
                if p.get("color") and not bucket.get("color"):
                    bucket["color"] = p.get("color")
                bucket["points"].append(p)
            normalized_groups = list(grouped.values())

        if normalized_groups:
            all_x = []
            all_y = []
            for g in normalized_groups:
                for p in _safe_list(g.get("points")):
                    all_x.append(p.get("x"))
                    all_y.append(p.get("y"))

            x_is_numeric = all(isinstance(v, (int, float)) for v in all_x if v is not None)
            y_is_numeric = all(isinstance(v, (int, float)) for v in all_y if v is not None)
            x_map = y_map = None
            x_labels = y_labels = None
            if not x_is_numeric:
                x_map, x_labels = _build_category_map(all_x)
            if not y_is_numeric:
                y_map, y_labels = _build_category_map(all_y)

            palette = plt.get_cmap("tab10")
            xs_flat = []
            ys_flat = []
            for idx, g in enumerate(normalized_groups):
                g_points = _safe_list(g.get("points"))
                xs = []
                ys = []
                labels = []
                for p in g_points:
                    x_val = p.get("x")
                    y_val = p.get("y")
                    if x_map is not None:
                        x_val = x_map.get(str(x_val))
                    if y_map is not None:
                        y_val = y_map.get(str(y_val))
                    xs.append(x_val)
                    ys.append(y_val)
                    labels.append(p.get("label"))
                    xs_flat.append(x_val)
                    ys_flat.append(y_val)
                color = g.get("color") or palette(idx % palette.N)
                ax.scatter(xs, ys, label=g.get("name", f"Series {idx+1}"), color=color)
                for i, label in enumerate(labels):
                    if label:
                        ax.annotate(str(label), (xs[i], ys[i]), fontsize=8, alpha=0.8)
            ax.legend()
            if x_labels:
                ax.set_xticks(range(len(x_labels)), x_labels, rotation=45, ha="right")
            if y_labels:
                ax.set_yticks(range(len(y_labels)), y_labels)
            xs_mapped = xs_flat
            ys_mapped = ys_flat
        else:
            if points:
                xs = [p.get("x") for p in points]
                ys = [p.get("y") for p in points]
                labels = [p.get("label") for p in points]
            else:
                xs = _safe_list(params.get("x"))
                ys = _safe_list(params.get("y"))
                labels = _safe_list(params.get("labels"))
            xs_mapped, x_labels = _maybe_cast_categories(xs)
            ys_mapped, y_labels = _maybe_cast_categories(ys)
            ax.scatter(xs_mapped, ys_mapped)
            if labels:
                for i, label in enumerate(labels):
                    if label:
                        ax.annotate(str(label), (xs_mapped[i], ys_mapped[i]), fontsize=8, alpha=0.8)
            if x_labels:
                ax.set_xticks(range(len(x_labels)), x_labels, rotation=45, ha="right")
            if y_labels:
                ax.set_yticks(range(len(y_labels)), y_labels)
        trend = params.get("trendline")
        if trend:
            try:
                x_num = [float(v) for v in xs_mapped]
                y_num = [float(v) for v in ys_mapped]
                slope, intercept, r2 = _linear_regression(x_num, y_num)
                x_min, x_max = min(x_num), max(x_num)
                x_line = np.array([x_min, x_max])
                y_line = slope * x_line + intercept
                label = "Trendline"
                if isinstance(trend, dict):
                    label = trend.get("label", label)
                ax.plot(x_line, y_line, linestyle="--", linewidth=1.5, label=label)
                if params.get("show_r2"):
                    ax.text(
                        0.02,
                        0.98,
                        f"R²={r2:.2f}",
                        transform=ax.transAxes,
                        ha="left",
                        va="top",
                        fontsize=8,
                        bbox=dict(facecolor="white", alpha=0.6, edgecolor="none"),
                    )
                ax.legend()
            except Exception:
                pass

    elif chart_type == "Line":
        xs = _safe_list(params.get("x"))
        ys = _safe_list(params.get("y"))
        xs_mapped, x_labels = _maybe_cast_categories(xs)
        ax.plot(xs_mapped, ys, marker="o")
        if x_labels:
            ax.set_xticks(range(len(x_labels)), x_labels, rotation=45, ha="right")

    elif chart_type == "MultiLine":
        series = _safe_list(params.get("series"))
        for s in series:
            name = s.get("name", "Series")
            xs = _safe_list(s.get("x", params.get("x")))
            ys = _safe_list(s.get("y"))
            xs_mapped, x_labels = _maybe_cast_categories(xs)
            ax.plot(xs_mapped, ys, marker="o", label=name)
            if x_labels:
                ax.set_xticks(range(len(x_labels)), x_labels, rotation=45, ha="right")
        ax.legend()

    elif chart_type == "Bar":
        labels = _safe_list(params.get("labels"))
        values = _safe_list(params.get("values"))
        series = _safe_list(params.get("series"))
        stacked = bool(params.get("stacked", False))
        if series:
            num_series = len(series)
            indices = list(range(len(labels)))
            if stacked:
                bottoms = [0] * len(labels)
                for s in series:
                    vals = _safe_list(s.get("values"))
                    ax.bar(indices, vals, bottom=bottoms, label=s.get("name", "Series"))
                    bottoms = [b + v for b, v in zip(bottoms, vals)]
            else:
                width = 0.8 / max(num_series, 1)
                for i, s in enumerate(series):
                    vals = _safe_list(s.get("values"))
                    offset = [idx + i * width for idx in indices]
                    ax.bar(offset, vals, width=width, label=s.get("name", "Series"))
                ax.set_xticks([idx + width * (num_series - 1) / 2 for idx in indices], labels)
            ax.legend()
        else:
            indices = list(range(len(labels)))
            ax.bar(indices, values)
            ax.set_xticks(indices, labels)

    elif chart_type == "Histogram":
        values = _safe_list(params.get("values"))
        bins = params.get("bins", 10)
        ax.hist(values, bins=bins, alpha=0.8)

    elif chart_type == "Pie":
        labels = _safe_list(params.get("labels"))
        values = _safe_list(params.get("values"))
        explode = params.get("explode")
        colors = params.get("colors")
        ax.pie(values, labels=labels, explode=explode, colors=colors, autopct=params.get("autopct", "%1.0f%%"))
        ax.axis("equal")

    elif chart_type == "Heatmap":
        raw_values = params.get("values", [])
        x_labels = _safe_list(params.get("x_labels"))
        y_labels = _safe_list(params.get("y_labels"))
        value_map = params.get("value_map")
        annotate = bool(params.get("annotate", True))
        fmt = params.get("format", ".2f")

        values = []
        annotations = []
        for row in raw_values:
            row_vals = []
            row_ann = []
            for v in row:
                if isinstance(v, str):
                    row_ann.append(v)
                    if value_map:
                        row_vals.append(value_map.get(v, np.nan))
                    else:
                        row_vals.append(np.nan)
                else:
                    row_ann.append(v)
                    row_vals.append(v)
            values.append(row_vals)
            annotations.append(row_ann)

        mat = np.array(values, dtype=float)
        im = ax.imshow(mat, aspect="auto", cmap=params.get("cmap", "viridis"))
        fig.colorbar(im, ax=ax)
        if x_labels:
            ax.set_xticks(range(len(x_labels)), x_labels, rotation=45, ha="right")
        if y_labels:
            ax.set_yticks(range(len(y_labels)), y_labels)
        if annotate:
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    val = annotations[i][j]
                    try:
                        if isinstance(val, (int, float)):
                            label = format(val, fmt)
                        else:
                            label = str(val)
                    except Exception:
                        label = str(val)
                    ax.text(j, i, label, ha="center", va="center", fontsize=8, color="white")

    elif chart_type == "Waterfall":
        steps = params.get("steps")
        if steps:
            labels = [s.get("label", "") for s in steps]
            values = [s.get("value", 0) for s in steps]
            types = [s.get("type", "change") for s in steps]
        else:
            labels = _safe_list(params.get("labels"))
            values = _safe_list(params.get("values"))
            types = ["change"] * len(values)
            if types:
                types[0] = "start"
            if params.get("show_total", False):
                types[-1] = "total"

        cumulative = []
        running = 0
        for val, t in zip(values, types):
            if t == "start":
                running = val
                cumulative.append(running)
            elif t == "total":
                cumulative.append(running)
            else:
                running += val
                cumulative.append(running)

        bar_starts = []
        bar_heights = []
        colors = []
        running = 0
        for val, t in zip(values, types):
            if t == "start":
                bar_starts.append(0)
                bar_heights.append(val)
                colors.append(params.get("start_color", "#4e79a7"))
                running = val
            elif t == "total":
                bar_starts.append(0)
                bar_heights.append(running)
                colors.append(params.get("total_color", "#59a14f"))
            else:
                bar_starts.append(running if val >= 0 else running + val)
                bar_heights.append(abs(val))
                colors.append(params.get("increase_color", "#59a14f") if val >= 0 else params.get("decrease_color", "#e15759"))
                running += val

        indices = list(range(len(labels)))
        ax.bar(indices, bar_heights, bottom=bar_starts, color=colors)
        ax.set_xticks(indices, labels, rotation=45, ha="right")

    else:
        plt.close(fig)
        raise ValueError(f"Unsupported chart type: {chart_type}")

    _apply_common_styles(ax, params)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return title


def render_charts_in_text(
    text: str,
    output_dir: Path,
    report_slug: str,
) -> str:
    try:
        calls = parse_chart_calls(text)
    except Exception as exc:
        print(f"[WARN] Chart parsing failed: {exc}. Leaving chart calls unmodified.")
        return text
    if not calls:
        return text

    charts_dir = Path(output_dir) / "charts" / report_slug
    new_parts: List[str] = []
    last_idx = 0

    for i, call in enumerate(calls, start=1):
        new_parts.append(text[last_idx:call.start])
        filename = f"chart_{i:02d}_{call.chart_type.lower()}.png"
        output_path = charts_dir / filename
        try:
            title = render_chart(call.chart_type, call.params, output_path)
            rel_path = Path("charts") / report_slug / filename
            caption = call.params.get("caption")
            md = f"![{title}]({rel_path.as_posix()})"
            if caption:
                md += f"\n*{caption}*"
            new_parts.append(md)
        except Exception as exc:
            new_parts.append(text[call.start:call.end])
            new_parts.append(f"\n<!-- Chart render failed: {exc} -->\n")
        last_idx = call.end

    new_parts.append(text[last_idx:])
    return "".join(new_parts)
