import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ThreatSense UBA — Insider Threat Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Load model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.pkl"
    with open(model_path, "rb") as f:
        return pickle.load(f)

model = load_model()

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Dark theme override */
[data-testid="stAppViewContainer"] { background-color: #060b14; }
[data-testid="stSidebar"] { background-color: #0d1117; border-right: 1px solid #1e293b; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] p { color: #94a3b8 !important; }
h1, h2, h3 { color: #f1f5f9 !important; }
p, li { color: #94a3b8; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #0d1117;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 14px 18px;
}
[data-testid="metric-container"] label { color: #64748b !important; font-size: 12px !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #f1f5f9 !important; }

/* Risk result boxes */
.risk-high   { background:#1c0808; border:2px solid #ef4444; border-radius:12px; padding:20px 24px; }
.risk-medium { background:#1c1000; border:2px solid #f59e0b; border-radius:12px; padding:20px 24px; }
.risk-low    { background:#081c10; border:2px solid #22c55e; border-radius:12px; padding:20px 24px; }
.risk-high h2   { color:#ef4444 !important; }
.risk-medium h2 { color:#f59e0b !important; }
.risk-low h2    { color:#22c55e !important; }

/* Flag badges */
.flag-active   { background:#450a0a; color:#fca5a5; padding:4px 10px; border-radius:5px;
                 border:1px solid #7f1d1d; display:inline-block; margin:3px; font-size:12px; }
.flag-inactive { background:#0f172a; color:#475569; padding:4px 10px; border-radius:5px;
                 border:1px solid #1e293b; display:inline-block; margin:3px; font-size:12px;
                 text-decoration:line-through; }

/* Section headers */
.section-label {
    font-size: 11px; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; color: #3b82f6; margin-bottom: 10px;
}

.info-box {
    background: #0f1f3d; border: 1px solid #1e3a6e; border-radius: 10px;
    padding: 14px 18px; margin: 10px 0;
}
.info-box p { color: #93c5fd !important; margin: 0; font-size: 13px; line-height: 1.7; }

.rec-card {
    background: #0f172a; border: 1px solid #1e293b; border-radius: 8px;
    padding: 12px 16px; margin: 6px 0;
}
.rec-card p { color: #94a3b8 !important; margin: 0; font-size: 13px; }
.rec-title { color: #e2e8f0 !important; font-weight: 600; font-size: 14px; }

/* Divider */
hr { border-color: #1e293b !important; }
</style>
""", unsafe_allow_html=True)


# ── Helper: compute UBA risk flags from raw inputs ────────────────────────────
def compute_flags(inputs: dict) -> dict:
    return {
        "RISK_off_campus":            int(inputs["Off Campus"] == "Yes"),
        "RISK_outside_hours":         int("outside" in inputs["Access Time"].lower()),
        "RISK_shared_device":         int("shared" in inputs["Device"].lower()),
        "RISK_poor_password_hygiene": int(inputs["Password Change"] in ["Rarely", "Never"]),
        "RISK_shared_login":          int(inputs["Shared Login"] in ["Occasionally", "Frequently"]),
        "RISK_used_others_login":     int(inputs["Used Others Login"] == "Yes"),
        "RISK_unrelated_info":        int(inputs["Unrelated Info"] == "Yes"),
        "RISK_stay_logged_in":        int(inputs["Stay Logged In"] == "Yes"),
        "RISK_large_transfer":        int(inputs["Large Data Transfer"] == "Yes"),
        "RISK_bypass":                int(inputs["Bypass Restrictions"] == "Yes"),
    }

def risk_level_from_score(s):
    return "Low" if s <= 2 else ("Medium" if s <= 4 else "High")

FLAG_LABELS = {
    "RISK_off_campus":            "Off-campus access",
    "RISK_outside_hours":         "Outside official hours",
    "RISK_shared_device":         "Shared/public device",
    "RISK_poor_password_hygiene": "Poor password hygiene",
    "RISK_shared_login":          "Shared login credentials",
    "RISK_used_others_login":     "Used another's login",
    "RISK_unrelated_info":        "Accessed unrelated info",
    "RISK_stay_logged_in":        "Stayed logged in beyond need",
    "RISK_large_transfer":        "Large data transfer",
    "RISK_bypass":                "Bypassed restrictions",
}

# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛡️ ThreatSense UBA")
    st.caption("Insider Threat Detection System")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["📊 Research Dashboard", "🔍 Live Detection", "🤖 ML Models"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("""
    <div style='font-size:12px; color:#475569; line-height:1.8'>
    <b style='color:#64748b'>Study scope</b><br>
    • 151 respondents<br>
    • LASU · UNILAG · Miva<br>
    • 10 UBA risk indicators<br>
    • 6 ML classifiers tested<br>
    • Best model: AdaBoost (F1=0.50)
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════════
# PAGE 1: RESEARCH DASHBOARD
# ════════════════════════════════════════════════════════════════════════════════
if page == "📊 Research Dashboard":
    st.markdown('<p class="section-label">Research Study · 3 Nigerian Universities</p>', unsafe_allow_html=True)
    st.title("Insider Threat Detection via User Behaviour Analytics")
    st.markdown("Survey-based UBA study of **151 university system users**. Six ML classifiers trained to detect high-risk behavioural patterns across LASU, UNILAG and Miva Open University.")
    st.markdown("---")

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Respondents", "151", "3 universities")
    c2.metric("🔴 High Risk", "17", "11.3% of total")
    c3.metric("🟡 Medium Risk", "72", "47.7% of total")
    c4.metric("🟢 Low Risk", "62", "41.1% of total")
    c5.metric("Mean Risk Score", "2.87", "out of 10")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<p class="section-label">Risk Level Distribution</p>', unsafe_allow_html=True)
        fig = go.Figure(go.Pie(
            labels=["Low", "Medium", "High"],
            values=[62, 72, 17],
            hole=0.55,
            marker_colors=["#22c55e", "#f59e0b", "#ef4444"],
            textinfo="label+percent",
            textfont=dict(color="white", size=13)
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="white", showlegend=False, height=320,
            margin=dict(t=10, b=10)
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<p class="section-label">Distribution by University</p>', unsafe_allow_html=True)
        uni_df = pd.DataFrame({
            "University": ["LASU", "UNILAG", "Miva"],
            "Low":    [18, 26, 18],
            "Medium": [27, 29, 16],
            "High":   [7,  7,  3],
        })
        fig2 = go.Figure()
        for col, color in [("Low","#22c55e"), ("Medium","#f59e0b"), ("High","#ef4444")]:
            fig2.add_trace(go.Bar(
                name=col, x=uni_df["University"], y=uni_df[col],
                marker_color=color
            ))
        fig2.update_layout(
            barmode="stack", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="white", height=320, margin=dict(t=10,b=10),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(gridcolor="#1e293b"), yaxis=dict(gridcolor="#1e293b")
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Indicator prevalence
    st.markdown("---")
    st.markdown('<p class="section-label">UBA Risk Indicator Prevalence — % of respondents triggering each flag</p>', unsafe_allow_html=True)

    indicators = pd.DataFrame({
        "Indicator": [
            "Off-campus access", "Stay logged in beyond need", "Poor password hygiene",
            "Shared login credentials", "Accessed unrelated info", "Used another's login",
            "Outside official hours", "Large data transfer", "Bypassed restrictions", "Shared/public device"
        ],
        "Percent": [69.5, 52.3, 32.5, 27.8, 23.8, 22.5, 21.2, 16.6, 11.3, 9.3]
    }).sort_values("Percent", ascending=True)

    fig3 = go.Figure(go.Bar(
        x=indicators["Percent"], y=indicators["Indicator"],
        orientation="h",
        marker=dict(
            color=indicators["Percent"],
            colorscale=[[0,"#22c55e"],[0.4,"#f59e0b"],[1,"#ef4444"]]
        ),
        text=indicators["Percent"].apply(lambda x: f"{x}%"),
        textposition="outside", textfont=dict(color="white", size=11)
    ))
    fig3.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="white", height=380, margin=dict(t=10, b=10, r=60),
        xaxis=dict(range=[0,85], gridcolor="#1e293b", ticksuffix="%"),
        yaxis=dict(gridcolor="#1e293b")
    )
    st.plotly_chart(fig3, use_container_width=True)

    # By role
    st.markdown("---")
    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<p class="section-label">High-Risk Rate by User Role</p>', unsafe_allow_html=True)
        roles = pd.DataFrame({
            "Role": ["Student", "Non-academic staff", "Academic staff", "ICT staff"],
            "High-Risk %": [12.87, 12.5, 5.0, 0.0]
        })
        fig4 = go.Figure(go.Bar(
            x=roles["Role"], y=roles["High-Risk %"],
            marker_color=["#ef4444","#f59e0b","#f59e0b","#22c55e"],
            text=roles["High-Risk %"].apply(lambda x: f"{x}%"),
            textposition="outside", textfont=dict(color="white")
        ))
        fig4.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="white", height=300, margin=dict(t=30,b=10),
            yaxis=dict(gridcolor="#1e293b", ticksuffix="%"),
            xaxis=dict(gridcolor="#1e293b")
        )
        st.plotly_chart(fig4, use_container_width=True)

    with col4:
        st.markdown('<p class="section-label">Risk Score Distribution (Histogram)</p>', unsafe_allow_html=True)
        score_data = pd.DataFrame({
            "Score": [0,1,2,3,4,5,6,7],
            "Count": [4,12,46,32,40,12,4,1]
        })
        colors = ["#22c55e","#22c55e","#22c55e","#f59e0b","#f59e0b","#ef4444","#ef4444","#ef4444"]
        fig5 = go.Figure(go.Bar(
            x=score_data["Score"], y=score_data["Count"],
            marker_color=colors,
            text=score_data["Count"], textposition="outside", textfont=dict(color="white")
        ))
        fig5.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="white", height=300, margin=dict(t=30,b=10),
            xaxis=dict(title="Risk Score", gridcolor="#1e293b", dtick=1),
            yaxis=dict(title="Frequency", gridcolor="#1e293b")
        )
        st.plotly_chart(fig5, use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div class="info-box">
    <p><b style='color:#60a5fa'>Key finding:</b> 11.3% of university system users exhibit high-risk behaviour patterns.
    Off-campus access (69.5%) is the most prevalent risk indicator, followed by staying logged in beyond need (52.3%).
    Students show the highest high-risk rate by role (12.87%), while ICT staff show the lowest (0%).
    </p>
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 2: LIVE DETECTION
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Live Detection":
    st.markdown('<p class="section-label">AdaBoost Classifier · Deployed Model</p>', unsafe_allow_html=True)
    st.title("Live Insider Threat Detection")
    st.markdown("Enter a user's behavioural profile. The trained **AdaBoost model** computes their UBA risk score and classifies their threat level.")
    st.markdown("---")

    # Quick presets
    st.markdown("**Quick presets for demo:**")
    pc1, pc2, pc3 = st.columns([1,1,4])
    preset = None
    if pc1.button("⚠️ High-Risk Profile"):
        preset = "high"
    if pc2.button("✅ Low-Risk Profile"):
        preset = "low"

    # Define preset values
    HIGH_PRESET = {
        "Role": "Student", "University": "University of Lagos (UNILAG)",
        "Frequency": "Multiple times daily", "Device": "Mobile phone",
        "Access Time": "Mostly outside official hours", "Off Campus": "Yes",
        "Aware Monitoring": "No", "Password Change": "Never",
        "Shared Login": "Frequently", "Used Others Login": "Yes",
        "Unrelated Info": "Yes", "Stay Logged In": "Yes",
        "Large Data Transfer": "No", "Bypass Restrictions": "No",
    }
    LOW_PRESET = {
        "Role": "ICT staff", "University": "Lagos State University (LASU)",
        "Frequency": "Once daily", "Device": "Office desktop",
        "Access Time": "Mostly during official hours", "Off Campus": "No",
        "Aware Monitoring": "Yes", "Password Change": "Regularly",
        "Shared Login": "Never", "Used Others Login": "No",
        "Unrelated Info": "No", "Stay Logged In": "No",
        "Large Data Transfer": "No", "Bypass Restrictions": "No",
    }

    # Init session state with defaults
    if "form" not in st.session_state:
        st.session_state.form = {k: v[0] for k, v in {
            "Role": ["Student","Academic staff","Non-academic staff","ICT staff"],
            "University": ["Lagos State University (LASU)","University of Lagos (UNILAG)","Miva Open University"],
            "Frequency": ["Multiple times daily","Once daily","A few times a week","Rarely"],
            "Device": ["Personal laptop","Mobile phone","Office desktop","Shared computer"],
            "Access Time": ["Mostly during official hours","Both equally","Mostly outside official hours"],
            "Off Campus": ["No","Yes"],
            "Aware Monitoring": ["Yes","No"],
            "Password Change": ["Regularly","Occasionally","Rarely","Never"],
            "Shared Login": ["Never","Occasionally","Frequently"],
            "Used Others Login": ["No","Yes"],
            "Unrelated Info": ["No","Yes"],
            "Stay Logged In": ["No","Yes"],
            "Large Data Transfer": ["No","Yes"],
            "Bypass Restrictions": ["No","Yes"],
        }.items()}

    if preset == "high":
        st.session_state.form = HIGH_PRESET
        st.rerun()
    if preset == "low":
        st.session_state.form = LOW_PRESET
        st.rerun()

    st.markdown("---")

    # Form layout
    OPTS = {
        "Role": ["Student","Academic staff","Non-academic staff","ICT staff"],
        "University": ["Lagos State University (LASU)","University of Lagos (UNILAG)","Miva Open University"],
        "Frequency": ["Multiple times daily","Once daily","A few times a week","Rarely"],
        "Device": ["Personal laptop","Mobile phone","Office desktop","Shared computer"],
        "Access Time": ["Mostly during official hours","Both equally","Mostly outside official hours"],
        "Off Campus": ["No","Yes"],
        "Aware Monitoring": ["Yes","No"],
        "Password Change": ["Regularly","Occasionally","Rarely","Never"],
        "Shared Login": ["Never","Occasionally","Frequently"],
        "Used Others Login": ["No","Yes"],
        "Unrelated Info": ["No","Yes"],
        "Stay Logged In": ["No","Yes"],
        "Large Data Transfer": ["No","Yes"],
        "Bypass Restrictions": ["No","Yes"],
    }
    FIELD_LABELS = {
        "Role": "User Role", "University": "University",
        "Frequency": "Login Frequency", "Device": "Primary Device",
        "Access Time": "Access Time Pattern", "Off Campus": "Off-Campus Access",
        "Aware Monitoring": "Aware of Monitoring", "Password Change": "Password Change Habit",
        "Shared Login": "Shares Login Credentials", "Used Others Login": "Used Another Person's Login",
        "Unrelated Info": "Accessed Unrelated Information", "Stay Logged In": "Stays Logged In Beyond Need",
        "Large Data Transfer": "Large Data Transfer Attempts", "Bypass Restrictions": "Bypassed Security Restrictions",
    }

    # Render form using columns
    field_keys = list(OPTS.keys())
    inputs = {}
    for i in range(0, len(field_keys), 3):
        cols = st.columns(3)
        for j, key in enumerate(field_keys[i:i+3]):
            with cols[j]:
                current = st.session_state.form.get(key, OPTS[key][0])
                idx = OPTS[key].index(current) if current in OPTS[key] else 0
                inputs[key] = st.selectbox(FIELD_LABELS[key], OPTS[key], index=idx, key=f"sel_{key}")

    st.session_state.form = inputs
    st.markdown("---")

    # Live score preview
    flags = compute_flags(inputs)
    raw_score = sum(flags.values())
    raw_level = risk_level_from_score(raw_score)

    lc_map = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#22c55e"}
    st.markdown(f"""
    <div style='display:flex; align-items:center; gap:16px; padding:12px 20px;
         background:#0d1117; border:1px solid #1e293b; border-radius:10px; margin-bottom:20px;'>
        <span style='color:#64748b; font-size:13px;'>Live UBA score preview</span>
        <div style='display:flex; gap:4px; flex:1'>
            {"".join([f"<div style='flex:1; height:10px; border-radius:2px; background:{'"+lc_map[raw_level]+"' if i < raw_score else '#1e293b'};'></div>" for i in range(10)])}
        </div>
        <span style='color:#94a3b8; font-size:13px;'>{raw_score}/10</span>
        <span style='padding:4px 14px; border-radius:6px; font-size:13px; font-weight:700;
              background:{"#450a0a" if raw_level=="High" else "#451a03" if raw_level=="Medium" else "#052e16"};
              color:{lc_map[raw_level]};'>{raw_level} Risk</span>
    </div>
    """, unsafe_allow_html=True)

    # Run prediction button
    if st.button("🔍 Run Threat Detection Analysis", type="primary", use_container_width=True):
        with st.spinner("Running AdaBoost classifier…"):

            # Build feature row exactly matching training
            row = pd.DataFrame([{
                **flags,
                "Role": inputs["Role"],
                "University": inputs["University"],
                "Frequency": inputs["Frequency"],
                "Device": inputs["Device"],
                "Access Time": inputs["Access Time"],
                "Off Campus": inputs["Off Campus"],
                "Password Change": inputs["Password Change"],
                "Shared Login": inputs["Shared Login"],
            }])

            pred = model.predict(row)[0]
            prob = model.predict_proba(row)[0]
            prob_high = prob[1]

            # Override with UBA score for explainability
            score_val = raw_score
            level_val = raw_level

            # ── Result display ──────────────────────────────────────────────
            st.markdown("---")
            st.markdown('<p class="section-label">Threat Assessment Result</p>', unsafe_allow_html=True)

            level_class = level_val.lower()
            level_emoji = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}[level_val]

            st.markdown(f"""
            <div class="risk-{level_class}">
                <h2>{level_emoji} {level_val} Risk — Score {score_val}/10</h2>
                <p style='color:#94a3b8; margin:8px 0 4px 0; font-size:14px;'>
                    Model prediction: <b style='color:{"#ef4444" if pred==1 else "#22c55e"}'>
                    {"HIGH RISK" if pred==1 else "NOT HIGH RISK"}</b>
                    &nbsp;·&nbsp; Probability of high risk: <b>{prob_high*100:.1f}%</b>
                    &nbsp;·&nbsp; Active flags: <b>{score_val}/10</b>
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")

            # ── UBA Flags grid ─────────────────────────────────────────────
            st.markdown('<p class="section-label">UBA Risk Flags</p>', unsafe_allow_html=True)
            flag_html = ""
            for k, v in flags.items():
                label = FLAG_LABELS[k]
                flag_html += f'<span class="flag-{"active" if v else "inactive"}">{"⚠ " if v else "✓ "}{label}</span>'
            st.markdown(flag_html, unsafe_allow_html=True)

            st.markdown("---")

            # ── Probability gauge ──────────────────────────────────────────
            col_g1, col_g2 = st.columns([1,2])

            with col_g1:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob_high * 100,
                    number={"suffix": "%", "font": {"color": "white", "size": 32}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#64748b", "tickfont": {"color": "#64748b"}},
                        "bar": {"color": lc_map[level_val]},
                        "bgcolor": "#1e293b",
                        "steps": [
                            {"range": [0,30], "color": "#0a1c10"},
                            {"range": [30,60], "color": "#1c1200"},
                            {"range": [60,100], "color": "#1c0808"},
                        ],
                        "threshold": {"line": {"color": "white", "width": 2}, "value": prob_high*100}
                    }
                ))
                fig_gauge.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", font_color="white",
                    height=240, margin=dict(t=20,b=10,l=20,r=20)
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

            with col_g2:
                # Recommendations based on level
                st.markdown('<p class="section-label">Recommendations</p>', unsafe_allow_html=True)

                recs = {
                    "High": [
                        ("🚨 Immediate Review", "Immediate", "Escalate to security team. Review full access logs for this user immediately."),
                        ("🔒 Suspend Suspicious Sessions", "Immediate", "Force logout and review all active sessions. Check for data exfiltration."),
                        ("📋 Audit Trail Analysis", "Short-term", "Pull complete activity logs for the past 90 days and flag anomalies."),
                        ("🔐 Enforce MFA", "Short-term", "Mandate multi-factor authentication for all future logins."),
                    ],
                    "Medium": [
                        ("⚠️ Enhanced Monitoring", "Short-term", "Place this user under elevated monitoring for the next 30 days."),
                        ("🔑 Password Policy", "Short-term", "Send mandatory password reset and enforce complexity requirements."),
                        ("📚 Security Training", "Ongoing", "Enrol in next cybersecurity awareness training session."),
                    ],
                    "Low": [
                        ("✅ Standard Monitoring", "Ongoing", "No immediate action needed. Maintain routine security checks."),
                        ("📚 Preventive Training", "Ongoing", "Include in periodic cybersecurity awareness programme."),
                    ]
                }

                priority_color = {"Immediate": "#fca5a5", "Short-term": "#fcd34d", "Ongoing": "#86efac"}
                priority_bg    = {"Immediate": "#450a0a", "Short-term": "#451a03", "Ongoing": "#052e16"}

                for title, priority, detail in recs[level_val]:
                    pc = priority_color[priority]
                    pb = priority_bg[priority]
                    st.markdown(f"""
                    <div class="rec-card">
                        <div style='display:flex; align-items:center; gap:8px; margin-bottom:5px;'>
                            <span class="rec-title">{title}</span>
                            <span style='padding:2px 8px; border-radius:4px; font-size:10px; font-weight:700;
                                  background:{pb}; color:{pc};'>{priority}</span>
                        </div>
                        <p>{detail}</p>
                    </div>
                    """, unsafe_allow_html=True)

            # ── IT actions ─────────────────────────────────────────────────
            st.markdown("---")
            st.markdown('<p class="section-label">IT / Security Team Actions</p>', unsafe_allow_html=True)

            it_actions = {
                "High": [
                    "◉ Enable real-time alerts on this user account",
                    "◉ Cross-reference access logs with data movement records",
                    "◉ Interview user's line manager within 24 hours",
                    "◉ Check for USB/external storage connection events",
                    "◉ Review email attachments sent externally in past 30 days",
                ],
                "Medium": [
                    "◉ Increase log sampling frequency to every 15 minutes",
                    "◉ Verify role-based access permissions are correctly scoped",
                    "◉ Review shared login incidents if flagged",
                    "◉ Schedule security awareness follow-up",
                ],
                "Low": [
                    "◉ Continue standard log retention schedule",
                    "◉ Include in quarterly security review",
                    "◉ Confirm access permissions match current role",
                ]
            }

            cols_it = st.columns(2)
            for i, action in enumerate(it_actions[level_val]):
                with cols_it[i % 2]:
                    st.markdown(f"""
                    <div style='background:#0f172a; border:1px solid #1e293b; border-radius:8px;
                         padding:10px 14px; margin-bottom:8px; font-size:12px; color:#94a3b8;'>
                        {action}
                    </div>
                    """, unsafe_allow_html=True)

            # ── Score bar breakdown ────────────────────────────────────────
            st.markdown("---")
            st.markdown('<p class="section-label">Risk Score Breakdown</p>', unsafe_allow_html=True)
            fig_bar = go.Figure(go.Bar(
                x=[FLAG_LABELS[k] for k in flags],
                y=list(flags.values()),
                marker_color=[lc_map[level_val] if v else "#1e293b" for v in flags.values()],
                text=["Active" if v else "" for v in flags.values()],
                textposition="outside", textfont=dict(color=lc_map[level_val])
            ))
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="white", height=280, margin=dict(t=20,b=80),
                xaxis=dict(tickangle=-30, gridcolor="#1e293b"),
                yaxis=dict(gridcolor="#1e293b", tickvals=[0,1], ticktext=["Inactive","Active"])
            )
            st.plotly_chart(fig_bar, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 3: ML MODELS
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🤖 ML Models":
    st.markdown('<p class="section-label">Six classifiers evaluated · AdaBoost deployed</p>', unsafe_allow_html=True)
    st.title("Machine Learning Model Performance")
    st.markdown("Models trained on 10 UBA risk flags + behavioural features. Stratified 75/25 train-test split. **F1 score is the key metric** — not accuracy — due to class imbalance.")
    st.markdown("---")

    # Model metrics table
    models_df = pd.DataFrame([
        {"Model": "AdaBoost",            "Accuracy": 84.2, "Precision": 37.5, "Recall": 75.0, "F1": 50.0, "Deployed": "✅"},
        {"Model": "Logistic Regression", "Accuracy": 78.9, "Precision": 30.0, "Recall": 75.0, "F1": 42.9, "Deployed": ""},
        {"Model": "Random Forest",       "Accuracy": 86.8, "Precision": 0.0,  "Recall": 0.0,  "F1": 0.0,  "Deployed": ""},
        {"Model": "Gradient Boosting",   "Accuracy": 84.2, "Precision": 0.0,  "Recall": 0.0,  "F1": 0.0,  "Deployed": ""},
        {"Model": "Extra Trees",         "Accuracy": 84.2, "Precision": 0.0,  "Recall": 0.0,  "F1": 0.0,  "Deployed": ""},
        {"Model": "SVM (RBF)",           "Accuracy": 78.9, "Precision": 0.0,  "Recall": 0.0,  "F1": 0.0,  "Deployed": ""},
    ])

    st.dataframe(
        models_df.style
        .highlight_max(subset=["Accuracy","F1"], color="#0f2d1a")
        .format({"Accuracy": "{:.1f}%", "Precision": "{:.1f}%", "Recall": "{:.1f}%", "F1": "{:.1f}%"}),
        use_container_width=True, hide_index=True
    )

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<p class="section-label">Accuracy Comparison</p>', unsafe_allow_html=True)
        fig_acc = go.Figure(go.Bar(
            x=models_df["Model"], y=models_df["Accuracy"],
            marker_color=["#3b82f6" if m=="AdaBoost" else "#1e3a6e" for m in models_df["Model"]],
            text=models_df["Accuracy"].apply(lambda x: f"{x:.1f}%"),
            textposition="outside", textfont=dict(color="white")
        ))
        fig_acc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="white", height=320, margin=dict(t=30,b=60),
            xaxis=dict(tickangle=-20, gridcolor="#1e293b"),
            yaxis=dict(range=[70,92], gridcolor="#1e293b", ticksuffix="%")
        )
        st.plotly_chart(fig_acc, use_container_width=True)

    with col2:
        st.markdown('<p class="section-label">F1 Score (minority class detection)</p>', unsafe_allow_html=True)
        fig_f1 = go.Figure(go.Bar(
            x=models_df["Model"], y=models_df["F1"],
            marker_color=["#3b82f6" if m=="AdaBoost" else "#1e3a6e" for m in models_df["Model"]],
            text=models_df["F1"].apply(lambda x: f"{x:.1f}%"),
            textposition="outside", textfont=dict(color="white")
        ))
        fig_f1.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="white", height=320, margin=dict(t=30,b=60),
            xaxis=dict(tickangle=-20, gridcolor="#1e293b"),
            yaxis=dict(range=[0,65], gridcolor="#1e293b", ticksuffix="%")
        )
        st.plotly_chart(fig_f1, use_container_width=True)

    # Grouped bar: P / R / F1
    st.markdown("---")
    st.markdown('<p class="section-label">Precision · Recall · F1 by Model</p>', unsafe_allow_html=True)
    fig_prf = go.Figure()
    for metric, color in [("Precision","#3b82f6"),("Recall","#f59e0b"),("F1","#22c55e")]:
        fig_prf.add_trace(go.Bar(
            name=metric, x=models_df["Model"], y=models_df[metric],
            marker_color=color,
            text=models_df[metric].apply(lambda x: f"{x:.0f}%" if x>0 else ""),
            textposition="outside", textfont=dict(color="white", size=10)
        ))
    fig_prf.update_layout(
        barmode="group", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="white", height=340, margin=dict(t=20,b=60),
        xaxis=dict(tickangle=-20, gridcolor="#1e293b"),
        yaxis=dict(range=[0,90], gridcolor="#1e293b", ticksuffix="%"),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    st.plotly_chart(fig_prf, use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div class="info-box">
    <p><b style='color:#60a5fa'>Why AdaBoost is deployed despite lower accuracy than Random Forest:</b><br>
    Random Forest achieves 86.8% accuracy by predicting <i>everyone</i> as non-high-risk — giving 0% recall
    on actual threats. AdaBoost correctly identifies <b>75% of true high-risk users (Recall = 0.75)</b> with
    an F1 of 0.50. In security contexts, a missed threat (false negative) is far more costly than a false alarm.
    AdaBoost is the only model that meaningfully detects the minority threat class.
    </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="section-label">Feature Engineering — 10 UBA Risk Flags derived from survey responses</p>', unsafe_allow_html=True)

    feat_df = pd.DataFrame({
        "UBA Feature": list(FLAG_LABELS.values()),
        "Source Column": ["Off Campus","Access Time","Device","Password Change","Shared Login",
                          "Used Others Login","Unrelated Info","Stay Logged In","Large Data Transfer","Bypass Restrictions"],
        "Condition": ["== Yes","contains 'outside'","contains 'shared'","in [Rarely, Never]",
                      "in [Occasionally, Frequently]","== Yes","== Yes","== Yes","== Yes","== Yes"],
        "Prevalence": ["69.5%","21.2%","9.3%","32.5%","27.8%","22.5%","23.8%","52.3%","16.6%","11.3%"]
    })
    st.dataframe(feat_df, use_container_width=True, hide_index=True)
