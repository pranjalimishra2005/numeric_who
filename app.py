"""
app.py
------
Gradio GUI for the WHO Life Expectancy Predictor.

Run locally:
    python app.py

Deploy on Hugging Face Spaces:
    Push this repo; HF will call `python app.py` automatically.
"""

import sys
from pathlib import Path

import gradio as gr

from predict import Predictor
from utils import FEATURE_LABELS, PRESETS, check_artifacts

# ── Boot check ────────────────────────────────────────────────
ok, missing = check_artifacts()
if not ok:
    print("❌ Model artifacts not found. Run `python train.py` first.")
    print("   Missing files:")
    for m in missing:
        print(f"     {m}")
    sys.exit(1)

# ── Load predictor (once at startup) ─────────────────────────
predictor = Predictor()
SELECTED  = predictor.selected_features
STATS     = predictor.feature_stats
MODEL_NAME = predictor.best_model_name
MODEL_R2   = predictor.best_r2

# ════════════════════════════════════════════════════════════════
# CSS – dark professional theme
# ════════════════════════════════════════════════════════════════

CUSTOM_CSS = """
/* ── Container ─────────────────────────────────────────── */
.gradio-container {
    max-width: 1100px !important;
    margin: 0 auto !important;
    font-family: 'Inter', 'Segoe UI', Arial, sans-serif !important;
    background: #f0f4f8 !important;
}

/* ── Header card ────────────────────────────────────────── */
.header-card {
    background: linear-gradient(135deg, #0f2044 0%, #1a3a6e 60%, #0d5c8c 100%);
    border-radius: 18px;
    padding: 28px 32px;
    margin-bottom: 20px;
    color: white;
    box-shadow: 0 8px 32px rgba(15, 32, 68, 0.3);
}
.header-card h1 { font-size: 2rem; margin: 0 0 6px 0; font-weight: 800; letter-spacing: -0.5px; }
.header-card p  { font-size: 0.95rem; color: #b8d0f0; margin: 0; line-height: 1.5; }

/* ── Section cards ──────────────────────────────────────── */
.section-card {
    background: white;
    border-radius: 16px;
    padding: 22px 24px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    margin-bottom: 16px;
}
.section-title {
    font-size: 1rem;
    font-weight: 700;
    color: #1a3a6e;
    margin-bottom: 14px;
    padding-bottom: 8px;
    border-bottom: 2px solid #e8eef7;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── Model info banner ──────────────────────────────────── */
.model-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #e8f0fe;
    color: #1a3a6e;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.82rem;
    font-weight: 600;
    border: 1px solid #c5d8f8;
}

/* ── Buttons ────────────────────────────────────────────── */
.predict-btn {
    background: linear-gradient(90deg, #1a3a6e, #0d5c8c) !important;
    color: white !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 12px 24px !important;
    border: none !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 15px rgba(26,58,110,0.25) !important;
}
.predict-btn:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(26,58,110,0.35) !important;
}
.reset-btn {
    background: white !important;
    color: #1a3a6e !important;
    border: 2px solid #c5d8f8 !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}
.reset-btn:hover {
    background: #e8f0fe !important;
}

/* ── Sliders & dropdowns ────────────────────────────────── */
.gr-slider input[type=range] { accent-color: #1a3a6e; }
label { font-weight: 500 !important; color: #2d3748 !important; font-size: 0.875rem !important; }

/* ── Output ─────────────────────────────────────────────── */
.output-area { border: none !important; background: transparent !important; }
"""

# ════════════════════════════════════════════════════════════════
# Helper: build HTML output card
# ════════════════════════════════════════════════════════════════

def _result_html(pred: float, bar_pct: float, model_name: str, r2: float,
                 input_summary: list) -> str:
    # Colour band
    if pred >= 75:
        colour, emoji, label = "#10b981", "🟢", "High"
    elif pred >= 60:
        colour, emoji, label = "#f59e0b", "🟡", "Moderate"
    else:
        colour, emoji, label = "#ef4444", "🔴", "Low"

    rows = "".join(
        f'<tr><td style="color:#94a3b8;padding:3px 12px 3px 0">{k}</td>'
        f'<td style="font-weight:600;color:#e2e8f0">{v}</td></tr>'
        for k, v in input_summary
    )

    return f"""
    <div style="
        background: linear-gradient(160deg, #0d1b2a 0%, #0f2044 100%);
        border-radius: 20px;
        padding: 28px 30px;
        color: white;
        font-family: 'Inter', 'Segoe UI', Arial, sans-serif;
        box-shadow: 0 12px 40px rgba(0,0,0,0.35);
        border: 1px solid #1e3a5f;
    ">
        <!-- Title -->
        <div style="font-size:0.8rem;color:#64748b;letter-spacing:2px;
                    text-transform:uppercase;margin-bottom:4px;">
            PREDICTION RESULT
        </div>

        <!-- Main number -->
        <div style="font-size:3.2rem;font-weight:900;letter-spacing:-1px;
                    color:{colour};line-height:1.1;margin-bottom:4px;">
            {pred:.1f} <span style="font-size:1.5rem;font-weight:600;color:#94a3b8;">years</span>
        </div>

        <!-- Status badge -->
        <div style="display:inline-flex;align-items:center;gap:6px;
                    background:rgba(255,255,255,0.08);border-radius:20px;
                    padding:4px 14px;margin-bottom:18px;font-size:0.82rem;
                    font-weight:600;color:{colour};">
            {emoji} {label} Life Expectancy
        </div>

        <!-- Progress bar -->
        <div style="margin-bottom:6px;font-size:0.75rem;color:#94a3b8;">
            Global scale: 30 – 90 years
        </div>
        <div style="width:100%;background:#1e3a5f;height:14px;
                    border-radius:7px;overflow:hidden;margin-bottom:20px;">
            <div style="width:{bar_pct:.1f}%;background:linear-gradient(90deg,{colour},{colour}cc);
                        height:100%;border-radius:7px;transition:width 0.4s ease;"></div>
        </div>

        <!-- Divider -->
        <hr style="border:0;border-top:1px solid #1e3a5f;margin:16px 0;">

        <!-- Input summary -->
        <div style="font-size:0.8rem;color:#64748b;
                    letter-spacing:1px;text-transform:uppercase;margin-bottom:8px;">
            Input Summary
        </div>
        <table style="width:100%;border-collapse:collapse;font-size:0.83rem;">
            {rows}
        </table>

        <!-- Divider -->
        <hr style="border:0;border-top:1px solid #1e3a5f;margin:16px 0;">

        <!-- Model info -->
        <div style="display:flex;justify-content:space-between;
                    font-size:0.78rem;color:#64748b;">
            <span>🤖 Model: <b style="color:#93c5fd">{model_name}</b></span>
            <span>📈 R² = <b style="color:#86efac">{r2:.4f}</b></span>
        </div>
    </div>
    """


def _error_html(msg: str) -> str:
    return f"""
    <div style="
        background:#1a0a0a;border-radius:16px;padding:24px;
        border:1px solid #7f1d1d;color:#fca5a5;font-family:monospace;
    ">
        <b>⚠️ Prediction Error</b><br><br>{msg}
        <br><br><small style="color:#6b7280;">
        Check that all inputs are within valid ranges and try again.</small>
    </div>
    """


# ════════════════════════════════════════════════════════════════
# Core prediction function (called by Gradio)
# ════════════════════════════════════════════════════════════════

def predict_fn(*args):
    input_dict = {feat: val for feat, val in zip(SELECTED, args)}

    result = predictor.predict(input_dict)

    if result["error"]:
        return _error_html(result["error"])

    pred    = result["prediction"]
    bar_pct = result["bar_pct"]

    # Build a readable input summary for the card
    summary = []
    for feat, val in input_dict.items():
        label = FEATURE_LABELS.get(feat, feat)
        if feat == "status":
            display = "Developed" if int(val) == 1 else "Developing"
        elif isinstance(val, float) and val >= 1000:
            display = f"{val:,.0f}"
        else:
            display = f"{val:.2f}" if isinstance(val, float) else str(val)
        summary.append((label, display))

    return _result_html(pred, bar_pct, result["model_name"], result["r2"], summary)


# ════════════════════════════════════════════════════════════════
# Preset handlers
# ════════════════════════════════════════════════════════════════

def apply_preset(preset_name: str):
    preset = PRESETS[preset_name]
    vals   = []
    for feat in SELECTED:
        if feat in preset:
            vals.append(preset[feat])
        else:
            vals.append(STATS[feat]["median"] if feat in STATS else 0.0)
    return vals


def reset_fn():
    vals = []
    for feat in SELECTED:
        if feat == "status":
            vals.append(0)
        elif feat in STATS:
            vals.append(STATS[feat]["median"])
        else:
            vals.append(0.0)
    return vals


# ════════════════════════════════════════════════════════════════
# BUILD GRADIO APP
# ════════════════════════════════════════════════════════════════

with gr.Blocks(theme=gr.themes.Soft(), css=CUSTOM_CSS, title="Life Expectancy Predictor") as demo:

    # ── Header ────────────────────────────────────────────────
    gr.HTML(f"""
    <div class="header-card">
        <h1>🌍 WHO Life Expectancy Predictor</h1>
        <p>Adjust the health and socio-economic indicators below to estimate national life expectancy.
           Powered by a machine-learning ensemble trained on WHO data (2000–2015).</p>
        <br>
        <span class="model-badge">🤖 {MODEL_NAME}</span>
        &nbsp;
        <span class="model-badge">📈 R² = {MODEL_R2:.4f}</span>
    </div>
    """)

    with gr.Row(equal_height=False):

        # ── LEFT PANEL: Inputs ─────────────────────────────────
        with gr.Column(scale=1, min_width=340):

            # Preset buttons
            gr.HTML('<div class="section-card"><div class="section-title">⚡ Quick Presets</div>')
            with gr.Row():
                btn_dev  = gr.Button("🌱 Developing Country", size="sm")
                btn_devd = gr.Button("🏙️ Developed Country",  size="sm")
            gr.HTML("</div>")

            # Input sliders / dropdowns
            gr.HTML('<div class="section-card"><div class="section-title">📊 Health & Socioeconomic Indicators</div>')

            inputs = []
            for feat in SELECTED:
                label = FEATURE_LABELS.get(feat, feat.replace("_", " ").title())

                if feat == "status":
                    comp = gr.Dropdown(
                        choices=[(0, "Developing (0)"), (1, "Developed (1)")],
                        value=0,
                        label=label,
                        info="Country's development classification",
                    )
                else:
                    stats   = STATS.get(feat, {})
                    lo      = stats.get("min",    0.0)
                    hi      = stats.get("max",  100.0)
                    default = stats.get("median", 50.0)
                    span    = max(hi - lo, 1e-6)
                    step    = round(span / 200, 4)

                    comp = gr.Slider(
                        minimum=round(lo, 2),
                        maximum=round(hi, 2),
                        value=round(default, 2),
                        step=step,
                        label=label,
                    )
                inputs.append(comp)

            gr.HTML("</div>")

            # Action buttons
            with gr.Row():
                reset_btn   = gr.Button("↺ Reset",  elem_classes=["reset-btn"])
                predict_btn = gr.Button("🔍 Predict Life Expectancy",
                                        variant="primary",
                                        elem_classes=["predict-btn"])

        # ── RIGHT PANEL: Output ────────────────────────────────
        with gr.Column(scale=1, min_width=340):
            gr.HTML('<div class="section-card"><div class="section-title">📋 Prediction Output</div>')
            output = gr.HTML(
                value="""
                <div style="
                    background:#f8faff;border-radius:16px;padding:40px 24px;
                    text-align:center;color:#94a3b8;border:2px dashed #c5d8f8;
                    font-family:'Inter',sans-serif;
                ">
                    <div style="font-size:3rem;margin-bottom:12px;">🌍</div>
                    <div style="font-size:1rem;font-weight:600;margin-bottom:6px;color:#1a3a6e;">
                        Ready to predict
                    </div>
                    <div style="font-size:0.875rem;">
                        Adjust the sliders on the left and click <b>Predict</b>.
                    </div>
                </div>
                """,
                elem_classes=["output-area"],
            )
            gr.HTML("</div>")

            # Model info
            gr.HTML(f"""
            <div class="section-card" style="margin-top:0">
                <div class="section-title">ℹ️ About This Model</div>
                <table style="width:100%;font-size:0.83rem;border-collapse:collapse;color:#4a5568">
                    <tr>
                        <td style="padding:4px 12px 4px 0;color:#718096">Algorithm</td>
                        <td style="font-weight:600">{MODEL_NAME}</td>
                    </tr>
                    <tr>
                        <td style="padding:4px 12px 4px 0;color:#718096">R² Score</td>
                        <td style="font-weight:600">{MODEL_R2:.4f}</td>
                    </tr>
                    <tr>
                        <td style="padding:4px 12px 4px 0;color:#718096">Features used</td>
                        <td style="font-weight:600">{len(SELECTED)}</td>
                    </tr>
                    <tr>
                        <td style="padding:4px 12px 4px 0;color:#718096">Training data</td>
                        <td style="font-weight:600">WHO (2000–2015)</td>
                    </tr>
                    <tr>
                        <td style="padding:4px 12px 4px 0;color:#718096">Output range</td>
                        <td style="font-weight:600">30 – 90 years</td>
                    </tr>
                </table>
            </div>
            """)

    # ── Wire up events ─────────────────────────────────────────
    predict_btn.click(fn=predict_fn, inputs=inputs, outputs=output)
    reset_btn.click(fn=reset_fn,   inputs=[],     outputs=inputs)

    btn_dev.click(
        fn=lambda: apply_preset("Developing Country"), inputs=[], outputs=inputs)
    btn_devd.click(
        fn=lambda: apply_preset("Developed Country"),  inputs=[], outputs=inputs)


# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",   # required for HF Spaces / Docker
        server_port=7860,
        share=True,
    )
