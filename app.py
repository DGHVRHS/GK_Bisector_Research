import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore
import os

st.set_page_config(
    page_title="Goalkeeper Bisector & Positional Scouting Model",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# High-Contrast Light Theme Custom CSS (with responsive metric sizing to prevent text truncation)
st.markdown("""
    <style>
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
    }
    h1, h2, h3, h4, label {
        color: #0f172a !important;
        font-family: 'Inter', sans-serif;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        padding: 14px 16px !important;
        border-radius: 10px !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    div[data-testid="stMetricLabel"] > label {
        color: #475569 !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
    }
    div[data-testid="stMetricValue"] > div {
        color: #0f172a !important;
        font-weight: 700 !important;
        font-size: 1.45rem !important;
        white-space: normal !important;
        overflow-wrap: break-word !important;
        line-height: 1.25 !important;
    }
    .scout-callout {
        background-color: #ffffff;
        border-left: 5px solid #0284c7;
        border-top: 1px solid #e2e8f0;
        border-right: 1px solid #e2e8f0;
        border-bottom: 1px solid #e2e8f0;
        padding: 18px 22px;
        border-radius: 8px;
        margin-bottom: 20px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    }
    .scout-callout h4 {
        margin-top: 0;
        margin-bottom: 10px;
        color: #0284c7 !important;
        font-size: 1.05rem;
    }
    .scout-callout ul {
        margin-bottom: 0;
        padding-left: 20px;
        color: #1e293b;
        line-height: 1.6;
    }
    .profile-banner {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 6px solid #0284c7;
        padding: 14px 20px;
        border-radius: 8px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    candidate_files = [
        "goalkeeper_shot_analysis_jsa.csv",
        "goalkeeper_shot_analysis (1).csv",
        "goalkeeper_shot_analysis.csv"
    ]
    for fname in candidate_files:
        if os.path.exists(fname):
            return pd.read_csv(fname)
    st.error("Missing dataset. Please ensure 'goalkeeper_shot_analysis_jsa.csv' is in the root directory.")
    return pd.DataFrame()

df = load_data()

def classify_archetype(row):
    pos_good = row['total_gsaa'] >= 0
    ref_good = row['reflex_gsaa'] >= 0
    if pos_good and ref_good:
        return "Complete Elite"
    elif pos_good and not ref_good:
        return "Tactical Organizer"
    elif not pos_good and ref_good:
        return "Athletic Rescuer"
    else:
        return "High-Risk Target"

ARCHETYPE_DESCRIPTIONS = {
    "Complete Elite": ("#059669", "Positive pre-shot positioning (GSAA_pos ≥ 0) AND positive post-shot shot-stopping."),
    "Tactical Organizer": ("#0284c7", "Suppresses shot quality via disciplined angle alignment before the strike, even with average reflex saves."),
    "Athletic Rescuer": ("#d97706", "Concedes extra positional risk via drift/depth, but compensates with elite post-shot diving and reflexes."),
    "High-Risk Target": ("#dc2626", "Below-average pre-shot spatial alignment and post-shot shot-stopping relative to baseline xG.")
}

@st.cache_data
def compute_rankings(data, min_shots, zone_filter="All", sort_metric="total_gsaa"):
    if data.empty:
        return pd.DataFrame()
        
    filtered_data = data.copy()
    if zone_filter != "All":
        filtered_data = filtered_data[filtered_data['angle_zone'] == zone_filter]
        
    gk_stats = filtered_data.groupby('goalkeeper').agg(
        matches_played=('match_id', 'nunique'),
        shots_faced=('is_goal', 'count'),
        actual_goals=('is_goal', 'sum'),
        total_xg_pre=('pre_shot_xg', 'sum'),
        total_p_goal_pos=('model_goal_prob', 'sum'),
        avg_pre_shot_xg=('pre_shot_xg', 'mean'),
        avg_model_prob=('model_goal_prob', 'mean'),
        avg_bisector_error=('bisector_dist', 'mean'),
        avg_depth=('gk_depth', 'mean'),
        avg_occlusion=('occlusion_count', 'mean'),
        avg_shap_risk=('shap_bisector_impact', 'mean'),
        total_gsaa=('positional_gsaa', 'sum'),
        optimal_align_pct=('bisector_dist', lambda s: (s <= 0.25).mean() * 100),
        danger_drift_pct=('bisector_dist', lambda s: (s > 2.0).mean() * 100),
        over_ext_pct=('gk_depth', lambda s: (s > 3.0).mean() * 100)
    ).reset_index()

    filtered = gk_stats[gk_stats['shots_faced'] >= min_shots].copy()
    if filtered.empty:
        return filtered

    filtered['gsaa_per_shot'] = filtered['total_gsaa'] / filtered['shots_faced']
    filtered['gsaa_pos_per_100'] = filtered['gsaa_per_shot'] * 100
    filtered['reflex_gsaa'] = filtered['total_p_goal_pos'] - filtered['actual_goals']
    filtered['reflex_gsaa_per_100'] = (filtered['reflex_gsaa'] / filtered['shots_faced']) * 100
    filtered['net_gsaa'] = filtered['total_xg_pre'] - filtered['actual_goals']
    filtered['archetype'] = filtered.apply(classify_archetype, axis=1)
    
    if len(filtered) >= 2:
        filtered['z_prob'] = -zscore(filtered['avg_model_prob'])
        filtered['z_bisector'] = -zscore(filtered['avg_bisector_error'])
        filtered['z_gsaa'] = zscore(filtered['gsaa_per_shot'])
        filtered['calibrated_scouting_score'] = (
            (0.40 * filtered['z_prob']) +
            (0.30 * filtered['z_bisector']) +
            (0.30 * filtered['z_gsaa'])
        )
    else:
        filtered['calibrated_scouting_score'] = 0.0

    return filtered.sort_values(by=sort_metric, ascending=False).reset_index(drop=True)

# Sidebar Navigation
st.sidebar.title("⚽ Navigation & Filters")
page = st.sidebar.radio("Select View:", [
    "📊 Executive Scouting Dashboard",
    "🎯 Goalkeeper Deep Dive Profile",
    "📐 Tactical Risk Drivers & Model Validation",
    "🧭 Interactive Geometry Simulator",
    "📥 Export & Download Center"
])

st.sidebar.markdown("---")
st.sidebar.subheader("Filter Settings")
min_shots = st.sidebar.slider("Minimum Shots Faced Filter:", 1, 300, 100)
zone_filter = st.sidebar.selectbox("Angle Zone Filter:", ["All", "Central", "Wide/Tight"])
sort_choice = st.sidebar.selectbox(
    "Leaderboard Sort Metric:",
    options=["total_gsaa", "gsaa_pos_per_100", "net_gsaa", "optimal_align_pct", "calibrated_scouting_score"],
    format_func=lambda x: {
        "total_gsaa": "Total Positional GSAA (Paper Default)",
        "gsaa_pos_per_100": "Positional GSAA / 100 Shots",
        "net_gsaa": "Net Total GSAA (Positioning + Reflexes)",
        "optimal_align_pct": "Optimal Alignment % (≤ 0.25 yds)",
        "calibrated_scouting_score": "Calibrated Composite Index"
    }[x]
)

with st.sidebar.expander("📖 Scout Metric Glossary"):
    st.markdown("""
    * **GSAA_pos:** Pre-shot xG minus positional goal probability ($xG_{pre} - P(Goal)_{pos}$). Positive = saves goals via positioning before the shot.
    * **Reflex GSAA:** Positional goal probability minus actual goals ($P(Goal)_{pos} - Goals$). Isolates post-shot diving & reflexes.
    * **Bisector Error:** Yards off the ideal shot-to-goalpost center ray ($\le 0.25\text{y}$ optimal; $> 2.0\text{y}$ danger zone).
    * **Line Depth:** Yards advanced off the goal line ($> 3.0\text{y}$ increases lob/cutback exposure).
    """)

rankings_df = compute_rankings(df, min_shots, zone_filter, sort_choice)

st.title("⚽ Goalkeeper Bisector & Positional Scouting Model")
st.caption("Separating Pre-Shot Spatial Positioning ($GSAA_{pos}$) from Post-Shot Execution | StatsBomb Open Data ($N = 98,871$ Shots, $3,961$ Matches)")

# PAGE 1: EXECUTIVE DASHBOARD
if page == "📊 Executive Scouting Dashboard":
    st.subheader("League Positional Scouting Leaderboard")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Shots Analyzed", f"{len(df):,}" if not df.empty else "0")
    col2.metric("Goalkeepers Evaluated", f"{len(rankings_df):,}")
    col3.metric("Optimal Alignment Rate", f"{(df['bisector_dist'] <= 0.25).mean()*100:.1f}%" if not df.empty else "N/A", delta="≤ 0.25 yds benchmark", delta_color="off")
    col4.metric("Severe Drift Rate", f"{(df['bisector_dist'] > 2.0).mean()*100:.1f}%" if not df.empty else "N/A", delta="> 2.00 yds danger zone", delta_color="off")
    col5.metric("Over-Extension Rate", f"{(df['gk_depth'] > 3.0).mean()*100:.1f}%" if not df.empty else "N/A", delta="> 3.00 yds off goal line", delta_color="off")
    
    if not rankings_df.empty:
        archetype_filter = st.multiselect(
            "Filter Leaderboard by Goalkeeper Archetype:",
            options=["Complete Elite", "Tactical Organizer", "Athletic Rescuer", "High-Risk Target"],
            default=["Complete Elite", "Tactical Organizer", "Athletic Rescuer", "High-Risk Target"]
        )
        display_df = rankings_df[rankings_df['archetype'].isin(archetype_filter)]

        st.dataframe(
            display_df[[
                'goalkeeper', 'archetype', 'matches_played', 'shots_faced', 'actual_goals',
                'total_gsaa', 'gsaa_pos_per_100', 'reflex_gsaa', 'net_gsaa',
                'optimal_align_pct', 'danger_drift_pct', 'over_ext_pct'
            ]]
            .rename(columns={
                'goalkeeper': 'Goalkeeper',
                'archetype': 'Scouting Profile',
                'matches_played': 'Matches',
                'shots_faced': 'Shots',
                'actual_goals': 'Goals',
                'total_gsaa': 'Total GSAA_pos',
                'gsaa_pos_per_100': 'GSAA_pos / 100',
                'reflex_gsaa': 'Reflex GSAA',
                'net_gsaa': 'Net Total GSAA',
                'optimal_align_pct': 'Optimal Align % (≤0.25y)',
                'danger_drift_pct': 'Danger Drift % (>2.0y)',
                'over_ext_pct': 'Over-Ext % (>3.0y)'
            })
            .style.format({
                'Total GSAA_pos': '{:+.2f}',
                'GSAA_pos / 100': '{:+.2f}',
                'Reflex GSAA': '{:+.2f}',
                'Net Total GSAA': '{:+.2f}',
                'Optimal Align % (≤0.25y)': '{:.1f}%',
                'Danger Drift % (>2.0y)': '{:.1f}%',
                'Over-Ext % (>3.0y)': '{:.1f}%'
            })
            .background_gradient(subset=['Total GSAA_pos'], cmap='Blues'),
            use_container_width=True
        )
        
        st.markdown("---")
        st.subheader("Recruitment Archetypes & Spatial Efficiency")
        
        c_chart1, c_chart2 = st.columns(2)
        
        with c_chart1:
            st.markdown("##### Pre-Shot Positioning vs. Post-Shot Shot-Stopping (Per 100 Shots)")
            fig, ax = plt.subplots(figsize=(7, 4.8))
            fig.patch.set_facecolor('#ffffff')
            ax.set_facecolor('#f8fafc')

            palette = {
                "Complete Elite": "#059669",
                "Tactical Organizer": "#0284c7",
                "Athletic Rescuer": "#d97706",
                "High-Risk Target": "#dc2626"
            }
            for arch, group in display_df.groupby('archetype'):
                ax.scatter(
                    group['gsaa_pos_per_100'],
                    group['reflex_gsaa_per_100'],
                    label=arch,
                    color=palette.get(arch, '#64748b'),
                    s=70,
                    alpha=0.85,
                    edgecolors='#0f172a',
                    linewidths=0.5
                )

            ax.axhline(0, color='#94a3b8', linestyle='--', linewidth=1)
            ax.axvline(0, color='#94a3b8', linestyle='--', linewidth=1)

            highlight_names = set(display_df.nlargest(3, 'total_gsaa')['goalkeeper']).union(
                set(display_df.nsmallest(2, 'total_gsaa')['goalkeeper'])
            )
            for _, row in display_df[display_df['goalkeeper'].isin(highlight_names)].iterrows():
                ax.annotate(
                    row['goalkeeper'].split()[-1],
                    (row['gsaa_pos_per_100'], row['reflex_gsaa_per_100']),
                    xytext=(5, 4),
                    textcoords='offset points',
                    fontsize=8.5,
                    fontweight='bold',
                    color='#0f172a'
                )

            ax.set_xlabel("Pre-Shot Positional GSAA / 100 Shots (Spatial IQ)", color='#475569')
            ax.set_ylabel("Post-Shot Reflex GSAA / 100 Shots (Diving & Reaction)", color='#475569')
            ax.set_title("Separating Positioning Quality from Reflex Execution", color='#0f172a', fontweight='bold')
            ax.legend(facecolor='#ffffff', edgecolor='#e2e8f0', labelcolor='#0f172a', fontsize=8.5, loc='best')
            ax.grid(True, linestyle=':', alpha=0.5, color='#cbd5e1')
            st.pyplot(fig)
            
        with c_chart2:
            st.markdown("##### Positional GSAA per 100 Shots vs. Bisector Error")
            fig, ax = plt.subplots(figsize=(7, 4.8))
            fig.patch.set_facecolor('#ffffff')
            ax.set_facecolor('#f8fafc')
            
            scatter = ax.scatter(
                display_df['avg_bisector_error'], 
                display_df['gsaa_pos_per_100'], 
                c=display_df['total_gsaa'], 
                cmap='Blues', 
                s=75, 
                edgecolors='#0f172a',
                linewidths=0.5
            )
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label("Total GSAA_pos", color='#0f172a')
            
            top_annot = display_df.nlargest(3, 'total_gsaa')
            for _, row in top_annot.iterrows():
                ax.annotate(row['goalkeeper'].split()[-1], (row['avg_bisector_error'], row['gsaa_pos_per_100']),
                            xytext=(5, 5), textcoords='offset points', fontsize=9, fontweight='bold', color='#0284c7')
            
            ax.axhline(0, color='#94a3b8', linestyle='--', alpha=0.7)
            ax.set_xlabel("Average Bisector Error (Yards)", color='#475569')
            ax.set_ylabel("Positional GSAA / 100 Shots", color='#475569')
            ax.set_title("Bisector Alignment Efficiency", color='#0f172a', fontweight='bold')
            ax.grid(True, linestyle=':', alpha=0.5, color='#cbd5e1')
            st.pyplot(fig)

# PAGE 2: GOALKEEPER DEEP DIVE PROFILE
elif page == "🎯 Goalkeeper Deep Dive Profile":
    if not rankings_df.empty:
        sel_col1, sel_col2, sel_col3 = st.columns([2, 1, 2])
        with sel_col2:
            order_mode = st.selectbox("Dropdown Order:", ["Leaderboard Rank", "Alphabetical (A–Z)"])
        
        gk_list = sorted(rankings_df['goalkeeper'].unique()) if order_mode == "Alphabetical (A–Z)" else rankings_df['goalkeeper'].tolist()
        
        with sel_col1:
            selected_gk = st.selectbox("Select Primary Goalkeeper:", gk_list)
        with sel_col3:
            compare_gk = st.selectbox("Compare Head-to-Head With (Optional):", ["None"] + [g for g in gk_list if g != selected_gk])

        gk_data = df[df['goalkeeper'] == selected_gk].copy()
        gk_rank = rankings_df[rankings_df['goalkeeper'] == selected_gk].iloc[0]
        arch = gk_rank['archetype']
        arch_color, arch_desc = ARCHETYPE_DESCRIPTIONS[arch]

        # Clean full-width Scouting Profile Banner so text never clips or truncates
        st.markdown(f"""
            <div class="profile-banner" style="border-left-color: {arch_color};">
                <div>
                    <span style="font-size: 0.85rem; color: #475569; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;">Scouting Profile Archetype</span><br>
                    <span style="font-size: 1.35rem; font-weight: 800; color: {arch_color};">{arch}</span>
                    <span style="font-size: 0.95rem; color: #334155; margin-left: 10px;">— {arch_desc}</span>
                </div>
                <div style="text-align: right; color: #475569; font-size: 0.9rem;">
                    <strong>Matches Analyzed:</strong> {int(gk_rank['matches_played'])}
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        # 5 spacious KPI boxes with plenty of room for every number
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Shots Faced", f"{int(gk_rank['shots_faced']):,}")
        m2.metric("Goals Conceded", f"{int(gk_rank['actual_goals']):,}")
        m3.metric("Total GSAA_pos", f"{gk_rank['total_gsaa']:+.2f}", delta=f"{gk_rank['gsaa_pos_per_100']:+.2f} / 100 shots")
        m4.metric("Post-Shot Reflex GSAA", f"{gk_rank['reflex_gsaa']:+.2f}", delta=f"Net: {gk_rank['net_gsaa']:+.2f} GSAA")
        m5.metric("Avg Bisector / Depth", f"{gk_rank['avg_bisector_error']:.2f}y / {gk_rank['avg_depth']:.2f}y")

        # Optional Head-to-Head Comparison Table
        if compare_gk != "None":
            comp_rank = rankings_df[rankings_df['goalkeeper'] == compare_gk].iloc[0]
            st.markdown(f"##### ⚖️ Head-to-Head Scouting Comparison: **{selected_gk}** vs. **{compare_gk}**")
            comp_df = pd.DataFrame([gk_rank, comp_rank])[[
                'goalkeeper', 'archetype', 'shots_faced', 'actual_goals',
                'total_gsaa', 'gsaa_pos_per_100', 'reflex_gsaa', 'net_gsaa',
                'avg_bisector_error', 'avg_depth', 'optimal_align_pct', 'danger_drift_pct', 'over_ext_pct'
            ]].rename(columns={
                'goalkeeper': 'Goalkeeper',
                'archetype': 'Profile',
                'shots_faced': 'Shots',
                'actual_goals': 'Goals',
                'total_gsaa': 'Total GSAA_pos',
                'gsaa_pos_per_100': 'GSAA_pos / 100',
                'reflex_gsaa': 'Reflex GSAA',
                'net_gsaa': 'Net GSAA',
                'avg_bisector_error': 'Bisector Err (y)',
                'avg_depth': 'Depth (y)',
                'optimal_align_pct': 'Optimal % (≤0.25y)',
                'danger_drift_pct': 'Drift % (>2.0y)',
                'over_ext_pct': 'Over-Ext % (>3.0y)'
            })
            st.dataframe(
                comp_df.style.format({
                    'Total GSAA_pos': '{:+.2f}',
                    'GSAA_pos / 100': '{:+.2f}',
                    'Reflex GSAA': '{:+.2f}',
                    'Net GSAA': '{:+.2f}',
                    'Bisector Err (y)': '{:.2f}',
                    'Depth (y)': '{:.2f}',
                    'Optimal % (≤0.25y)': '{:.1f}%',
                    'Drift % (>2.0y)': '{:.1f}%',
                    'Over-Ext % (>3.0y)': '{:.1f}%'
                }),
                use_container_width=True,
                hide_index=True
            )
        
        st.markdown("---")
        col_p1, col_p2 = st.columns([3, 2])
        
        with col_p1:
            st.subheader(f"Tactical Shot & Conceded Goal Diagnostic Map: {selected_gk}")
            fig, ax = plt.subplots(figsize=(9, 6))
            fig.patch.set_facecolor('#ffffff')
            ax.set_facecolor('#f8fafc')
            
            ax.plot([70, 120, 120, 70, 70], [0, 0, 80, 80, 0], color='#cbd5e1', linewidth=1.5)
            ax.plot([102, 102, 120, 120], [18, 62, 62, 18], color='#cbd5e1', linestyle='--', linewidth=1.2)
            ax.plot([120, 120], [36, 44], color='#0f172a', linewidth=5, label='Goal Line (36–44 yds)')
            
            saves = gk_data[gk_data['is_goal'] == 0]
            goals = gk_data[gk_data['is_goal'] == 1]

            goals_drift = goals[goals['bisector_dist'] > 2.0]
            goals_overext = goals[(goals['bisector_dist'] <= 2.0) & (goals['gk_depth'] > 3.0)]
            goals_aligned = goals[(goals['bisector_dist'] <= 2.0) & (goals['gk_depth'] <= 3.0)]
            
            ax.scatter(saves['shot_x'], saves['shot_y'], c='#94a3b8', label=f'Saved / Non-Goal ({len(saves)})', s=40, alpha=0.45)
            ax.scatter(gk_data['gk_x'], gk_data['gk_y'], c='#059669', label='GK Freeze-Frame Position', marker='^', s=40, alpha=0.55)
            
            if not goals_aligned.empty:
                ax.scatter(goals_aligned['shot_x'], goals_aligned['shot_y'], c='#0284c7', label=f'Goal: Sound Position ({len(goals_aligned)})', s=75, marker='X')
            if not goals_overext.empty:
                ax.scatter(goals_overext['shot_x'], goals_overext['shot_y'], c='#d97706', label=f'Goal: Over-Extended >3y ({len(goals_overext)})', s=85, marker='X')
            if not goals_drift.empty:
                ax.scatter(goals_drift['shot_x'], goals_drift['shot_y'], c='#dc2626', label=f'Goal: Severe Drift >2y ({len(goals_drift)})', s=95, marker='X')
            
            ax.set_xlim(70, 122)
            ax.set_ylim(5, 75)
            ax.set_title(f"Conceded Goals by Positional Cause (N={len(gk_data)} Shots)", color='#0f172a', fontweight='bold')
            ax.set_xlabel("Pitch Length X (Yards)", color='#475569')
            ax.set_ylabel("Pitch Width Y (Yards)", color='#475569')
            ax.legend(facecolor='#ffffff', edgecolor='#e2e8f0', labelcolor='#0f172a', loc='upper left', fontsize=8.5)
            ax.grid(True, linestyle=':', alpha=0.4, color='#cbd5e1')
            st.pyplot(fig)
            
        with col_p2:
            st.subheader("Pre-Shot vs. Post-Shot Value & Zone Splits")
            
            fig, ax = plt.subplots(figsize=(6, 3.2))
            fig.patch.set_facecolor('#ffffff')
            ax.set_facecolor('#f8fafc')

            stages = ['Pre-Shot xG\n(Shot Difficulty)', 'Positional P(Goal)\n(After Positioning)', 'Actual Goals\n(After Execution)']
            vals = [gk_rank['total_xg_pre'], gk_rank['total_p_goal_pos'], gk_rank['actual_goals']]
            colors = ['#94a3b8', '#0284c7', '#059669' if gk_rank['actual_goals'] <= gk_rank['total_xg_pre'] else '#dc2626']

            bars = ax.bar(stages, vals, color=colors, width=0.5)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, v + max(vals)*0.02, f"{v:.1f}", ha='center', fontweight='bold', color='#0f172a', fontsize=9)
            ax.set_ylim(0, max(vals) * 1.18 if max(vals) > 0 else 1)
            ax.set_ylabel("Cumulative Goals / xG", color='#475569')
            ax.set_title("Cumulative Goal Prevention Funnel", color='#0f172a', fontweight='bold', fontsize=10.5)
            ax.grid(True, linestyle=':', alpha=0.4, color='#cbd5e1', axis='y')
            st.pyplot(fig)

            st.markdown("##### Angle Zone Breakdown (Central ≥25° vs. Wide/Tight)")
            gk_zone = gk_data.groupby('angle_zone').agg(
                shots=('is_goal', 'count'),
                goals=('is_goal', 'sum'),
                bisector_err=('bisector_dist', 'mean'),
                avg_depth=('gk_depth', 'mean'),
                gsaa_pos=('positional_gsaa', 'sum')
            ).reset_index()
            gk_zone['gsaa_per_100'] = (gk_zone['gsaa_pos'] / gk_zone['shots']) * 100

            st.dataframe(
                gk_zone.rename(columns={
                    'angle_zone': 'Angle Zone',
                    'shots': 'Shots',
                    'goals': 'Goals',
                    'bisector_err': 'Bisector Err (y)',
                    'avg_depth': 'Depth (y)',
                    'gsaa_pos': 'GSAA_pos',
                    'gsaa_per_100': 'GSAA / 100'
                }).style.format({
                    'Bisector Err (y)': '{:.2f}',
                    'Depth (y)': '{:.2f}',
                    'GSAA_pos': '{:+.2f}',
                    'GSAA / 100': '{:+.2f}'
                }),
                use_container_width=True,
                hide_index=True
            )

# PAGE 3: TACTICAL RISK DRIVERS & MODEL VALIDATION
elif page == "📐 Tactical Risk Drivers & Model Validation":
    st.subheader("📐 Tactical Risk Drivers & Positional Benchmarks")
    
    st.markdown("""
        <div class="scout-callout">
            <h4>🔍 Key Scouting Takeaways: How to Read These Metrics on Film</h4>
            <ul>
                <li><strong>Optimal Alignment Zone (≤ 0.25 yds off-bisector):</strong> Goalkeepers who stay tightly centered on the shot-to-post bisector hold goal conversion to <strong>8.97%</strong> (reducing expected goal risk by <strong>-0.033 SHAP</strong>).</li>
                <li><strong>The 2-Yard Danger Threshold (2.00–5.00 yds off-bisector):</strong> Severe lateral misalignment causes goal conversion to nearly triple to <strong>26.60%</strong> (adding <strong>+0.053 SHAP</strong> in pure positional risk), forcing keepers to rely on low-percentage reflex dives.</li>
                <li><strong>Over-Extension Penalty (&gt; 3.0 yds off the goal line):</strong> While stepping up cuts down angle on close-range shots, advancing beyond 3.0 yards correlates negatively with <em>GSAA<sub>pos</sub></em> (<strong>r = -0.281</strong>), exposing keepers to lobbed finishes and square cutbacks.</li>
                <li><strong>Traffic &amp; Screened Sightlines:</strong> Checking <em>occlusion count</em> alongside bisector drift reveals whether a keeper drifted off-center deliberately to peek around defenders or due to poor footwork setup.</li>
            </ul>
        </div>
    """, unsafe_allow_html=True)

    depth_corr = df['gk_depth'].corr(df['positional_gsaa']) if not df.empty else -0.281
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("Optimal Alignment Goal Rate", "8.97%", delta="≤ 0.25 yds off-bisector", delta_color="off")
    m_col2.metric("Severe Drift Goal Rate", "26.60%", delta="+17.63% risk vs. optimal", delta_color="inverse")
    m_col3.metric("Depth vs. GSAA_pos (r)", f"{depth_corr:.3f}", delta="Penalty > 3.0 yds depth", delta_color="off")
    m_col4.metric("Empirical Shot Sample", f"{len(df):,}" if not df.empty else "98,871", delta="3,961 Matches", delta_color="off")

    st.markdown("##### Empirical Breakdown by Angle Bisector Distance Bins (Table 1 Replication)")
    if not df.empty:
        bins = [0.00, 0.25, 0.50, 1.00, 2.00, 5.00]
        labels = ["(0.00, 0.25]", "(0.25, 0.50]", "(0.50, 1.00]", "(1.00, 2.00]", "(2.00, 5.00]"]
        df_binned = df.copy()
        df_binned['bisector_bin'] = pd.cut(df_binned['bisector_dist'], bins=bins, labels=labels, include_lowest=True)
        
        bin_table = df_binned.groupby('bisector_bin', observed=False).agg(
            shot_count=('is_goal', 'count'),
            actual_goals=('is_goal', 'sum'),
            goal_rate=('is_goal', lambda x: x.mean() * 100),
            mean_xg_pre=('pre_shot_xg', 'mean'),
            mean_p_goal=('model_goal_prob', 'mean'),
            shap_impact=('shap_bisector_impact', 'mean')
        ).reset_index()

        st.dataframe(
            bin_table.rename(columns={
                'bisector_bin': 'Bisector Dist. (yd)',
                'shot_count': 'Shot Count',
                'actual_goals': 'Actual Goals',
                'goal_rate': 'Goal Rate (%)',
                'mean_xg_pre': 'Mean xG_pre',
                'mean_p_goal': 'Mean P(Goal)_pos',
                'shap_impact': 'Mean SHAP Impact'
            }).style.format({
                'Shot Count': '{:,}',
                'Actual Goals': '{:,}',
                'Goal Rate (%)': '{:.2f}%',
                'Mean xG_pre': '{:.3f}',
                'Mean P(Goal)_pos': '{:.3f}',
                'Mean SHAP Impact': '{:+.3f}'
            }),
            use_container_width=True,
            hide_index=True
        )

    st.markdown("---")
    col_s1, col_s2 = st.columns(2)
    
    with col_s1:
        st.markdown("##### Key Feature Correlations with Goal Probability & GSAA")
        num_cols = ['bisector_dist', 'gk_depth', 'occlusion_count', 'shot_dist', 'shot_angle', 'pre_shot_xg', 'model_goal_prob', 'positional_gsaa']
        corr = df[num_cols].corr()
        
        fig, ax = plt.subplots(figsize=(7, 5.5))
        fig.patch.set_facecolor('#ffffff')
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", ax=ax, cbar=False, square=True)
        ax.set_title("Spatial & Probability Feature Correlation Matrix", color='#0f172a', fontweight='bold')
        st.pyplot(fig)
        
    with col_s2:
        st.markdown("##### TreeSHAP Attribution: Bisector Error vs. Goal Risk")
        fig, ax = plt.subplots(figsize=(7, 5.5))
        fig.patch.set_facecolor('#ffffff')
        ax.set_facecolor('#f8fafc')
        
        sample_df = df.sample(min(15000, len(df)), random_state=42)
        scatter = ax.scatter(sample_df['bisector_dist'], sample_df['shap_bisector_impact'], c=sample_df['shot_dist'], cmap='viridis', alpha=0.4, s=18)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label("Shot Distance (Yards)", color='#0f172a')
        
        ax.axhline(0, color='#dc2626', linestyle='--', label='Neutral SHAP Impact (0.00)')
        ax.set_xlabel("Bisector Distance Error (Yards)", color='#475569')
        ax.set_ylabel("TreeSHAP Value (Goal Risk Contribution)", color='#475569')
        ax.set_title("Marginal Risk Added by Off-Bisector Positioning", color='#0f172a', fontweight='bold')
        ax.legend(facecolor='#ffffff', edgecolor='#e2e8f0', labelcolor='#0f172a')
        ax.grid(True, linestyle=':', alpha=0.4, color='#cbd5e1')
        st.pyplot(fig)

    with st.expander("ℹ️ Technical Model Validation & Calibration Details (For Analysts)"):
        st.markdown("""
        * **Architecture:** Calibrated XGBoost Classifier (`n_estimators=100`, `max_depth=3`, `learning_rate=0.05`) with Isotonic Regression probability calibration.
        * **Validation Scheme:** 5-Fold Match-Grouped Cross-Validation across 3,961 matches to prevent intra-match leakage.
        * **Out-of-Fold Performance:** ROC AUC = **0.807** | Log Loss = **0.262** | Brier Score = **0.075**.
        """)

# PAGE 4: INTERACTIVE GEOMETRY SIMULATOR
elif page == "🧭 Interactive Geometry Simulator":
    st.subheader("Interactive Angle Bisector & Positional xG Simulator")

    preset = st.radio(
        "Load Tactical Match Scenario Preset:",
        [
            "Custom Slider Setup",
            "Central Edge of Box (18 yds, screened)",
            "Tight-Angle Cutback (8 yds, wide)",
            "1v1 Breakaway Over-Extension (12 yds)"
        ],
        horizontal=True
    )

    preset_defaults = {
        "Custom Slider Setup": (105.0, 30.0, 3.0, 1.2, 1),
        "Central Edge of Box (18 yds, screened)": (102.0, 40.0, 2.5, 2.2, 2),
        "Tight-Angle Cutback (8 yds, wide)": (113.0, 24.0, 1.5, 1.8, 0),
        "1v1 Breakaway Over-Extension (12 yds)": (108.0, 38.0, 5.5, 0.8, 0)
    }
    def_x, def_y, def_depth, def_drift, def_occ = preset_defaults[preset]
    
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
    with col_ctrl1:
        shot_x = st.slider("Shot X Position (Yards):", 70.0, 118.0, def_x, step=0.5)
        shot_y = st.slider("Shot Y Position (Yards):", 10.0, 70.0, def_y, step=0.5)
    with col_ctrl2:
        depth = st.slider("GK Depth off Goal Line (Yards, max 12.0):", 0.5, 12.0, def_depth, step=0.25)
        drift = st.slider("GK Lateral Drift off Bisector (Yards):", -5.0, 5.0, def_drift, step=0.1)
    with col_ctrl3:
        occlusion = st.slider("Defender Occlusion Corridor Count (1.5y buffer):", 0, 4, def_occ, step=1)

    p1 = np.array([120.0, 36.0])
    p2 = np.array([120.0, 44.0])
    shot = np.array([shot_x, shot_y])
    
    shot_dist = np.sqrt((120.0 - shot_x)**2 + (40.0 - shot_y)**2)
    
    v1 = p1 - shot
    v2 = p2 - shot
    
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    shot_angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    
    u1 = v1 / np.linalg.norm(v1)
    u2 = v2 / np.linalg.norm(v2)
    b_vec = (u1 + u2) / np.linalg.norm(u1 + u2)
    b_perp = np.array([-b_vec[1], b_vec[0]])
    
    t_goal = (120.0 - shot_x) / b_vec[0]
    bisector_goal_pt = shot + t_goal * b_vec
    
    t_gk = ((120.0 - depth) - shot_x) / b_vec[0]
    ideal_gk = shot + t_gk * b_vec
    actual_gk = ideal_gk + drift * b_perp
    
    w_vec = actual_gk - shot
    bisector_error = abs(w_vec[0] * b_vec[1] - w_vec[1] * b_vec[0])

    logit_base = (0.06 * shot_angle_deg) - (0.14 * shot_dist) - (0.12 * occlusion) + 0.25
    base_xg = 1.0 / (1.0 + np.exp(-logit_base))
    
    lateral_penalty = 0.25 * (bisector_error ** 1.5)
    depth_penalty = 0.10 * (max(0.0, depth - 3.0) ** 2)
    
    logit_pos = logit_base + lateral_penalty + depth_penalty
    positional_xg = 1.0 / (1.0 + np.exp(-logit_pos))
    sim_gsaa_pos = base_xg - positional_xg

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Shot Distance / Angle", f"{shot_dist:.1f}y / {shot_angle_deg:.1f}°")
    m2.metric("Occlusion Defenders", f"{occlusion} in sightline")
    m3.metric("Baseline xG_pre", f"{base_xg:.3f}")
    m4.metric("Positional P(Goal)", f"{positional_xg:.3f}", delta=f"{sim_gsaa_pos:+.3f} GSAA_pos")
    m5.metric("Bisector Error (d_bisector)", f"{bisector_error:.2f} yds")

    fig, ax = plt.subplots(figsize=(10, 5.8))
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#f8fafc')
    
    ax.plot([102, 102, 120, 120], [18, 62, 62, 18], color='#cbd5e1', linestyle='--', linewidth=1.5, label='18-Yard Box')
    ax.plot([114, 114, 120, 120], [30, 50, 50, 30], color='#cbd5e1', linestyle=':', linewidth=1.2, label='6-Yard Box')
    ax.plot([120, 120], [36, 44], color='#dc2626', linewidth=6, label='Goal Line (8 yds)', zorder=4)
    
    ax.fill([shot_x, 120, 120], [shot_y, 36, 44], color='#3b82f6', alpha=0.12, label='Shot Goal Cone')
    ax.plot([shot_x, 120], [shot_y, 36], color='#2563eb', linestyle=':', linewidth=1.2)
    ax.plot([shot_x, 120], [shot_y, 44], color='#2563eb', linestyle=':', linewidth=1.2)
    
    ax.plot([shot_x, bisector_goal_pt[0]], [shot_y, bisector_goal_pt[1]], color='#059669', linestyle='--', linewidth=2, label='Angle Bisector Ray')
    
    ax.scatter([shot_x], [shot_y], color='#d97706', s=140, zorder=5, label='Shot Origin')
    ax.scatter([ideal_gk[0]], [ideal_gk[1]], color='#059669', s=130, marker='o', zorder=5, label='Optimal Bisector Position')
    ax.scatter([actual_gk[0]], [actual_gk[1]], color='#dc2626', s=130, marker='^', zorder=5, label='Actual GK Position')
    
    if bisector_error > 0.05:
        ax.plot([ideal_gk[0], actual_gk[0]], [ideal_gk[1], actual_gk[1]], color='#dc2626', linestyle='-', linewidth=2, label='Bisector Error Vector')
    
    ax.set_xlim(min(88, shot_x - 5), 122)
    ax.set_ylim(10, 70)
    ax.set_title(f"Tactical Simulator — Baseline xG: {base_xg:.3f} | Positional P(Goal): {positional_xg:.3f} | GSAA_pos: {sim_gsaa_pos:+.3f}", color='#0f172a', fontweight='bold', fontsize=11)
    ax.set_xlabel("Pitch X (Yards)", color='#475569')
    ax.set_ylabel("Pitch Y (Yards)", color='#475569')
    ax.tick_params(colors='#0f172a')
    ax.grid(True, linestyle='--', alpha=0.3, color='#cbd5e1')
    
    for spine in ax.spines.values():
        spine.set_color('#cbd5e1')
        
    ax.legend(facecolor='#ffffff', edgecolor='#e2e8f0', labelcolor='#0f172a', loc='upper left')
    st.pyplot(fig)

# PAGE 5: EXPORT CENTER
elif page == "📥 Export & Download Center":
    st.subheader("Export Scouting Dossiers & Datasets")
    if not rankings_df.empty:
        col_e1, col_e2 = st.columns(2)
        with col_e1:
            st.markdown("##### 1. Recruitment Dossier Summary (Shortlist Ready)")
            st.caption("Includes Archetype classification, Pre-Shot vs. Post-Shot GSAA splits, and Threshold Rates.")
            dossier_cols = [
                'goalkeeper', 'archetype', 'matches_played', 'shots_faced', 'actual_goals',
                'total_gsaa', 'gsaa_pos_per_100', 'reflex_gsaa', 'net_gsaa',
                'avg_bisector_error', 'avg_depth', 'optimal_align_pct', 'danger_drift_pct', 'over_ext_pct'
            ]
            st.download_button(
                "Download Scouting Dossier CSV",
                rankings_df[dossier_cols].to_csv(index=False),
                "goalkeeper_scouting_dossier.csv",
                "text/csv"
            )
        with col_e2:
            st.markdown("##### 2. Full Processed Shot-Level Dataset")
            st.caption("All 98,871 spatial freeze-frame shot records with bisector error, depth, occlusion, and SHAP values.")
            st.download_button(
                "Download Processed Shots CSV",
                df.to_csv(index=False),
                "goalkeeper_shot_analysis_full.csv",
                "text/csv"
            )
