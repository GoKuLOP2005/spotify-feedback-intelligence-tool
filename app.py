import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ── Page Config ────────────────────────────────────────────────
st.set_page_config(
    page_title="Product Feedback Intelligence Tool",
    page_icon="🎧",
    layout="wide"
)

# ── Load Data ──────────────────────────────────────────────────
@st.cache_data
def load_data():
    reviews    = pd.read_csv('data/spotify_reviews_final.csv')
    theme_stats = pd.read_csv('data/spotify_theme_stats.csv')
    backlog    = pd.read_csv('data/spotify_backlog.csv')
    reviews['date'] = pd.to_datetime(reviews['date'], utc=True)
    return reviews, theme_stats, backlog

df, theme_stats, backlog = load_data()

# ── Sidebar ────────────────────────────────────────────────────
st.sidebar.image(
    "https://img.icons8.com/ios/100/feedback.png", width=60
)
st.sidebar.title("🎧 Feedback Intel")
st.sidebar.markdown("---")

# Filters
selected_themes = st.sidebar.multiselect(
    "Filter by Theme",
    options=sorted(df['theme'].unique()),
    default=sorted(df['theme'].unique())
)

selected_sentiment = st.sidebar.multiselect(
    "Filter by Sentiment",
    options=['Positive', 'Neutral', 'Negative'],
    default=['Positive', 'Neutral', 'Negative']
)

selected_ratings = st.sidebar.multiselect(
    "Filter by Rating",
    options=[1, 2, 3, 4, 5],
    default=[1, 2, 3, 4, 5]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**App:** Spotify")
st.sidebar.markdown(f"**Total Reviews:** {len(df):,}")
st.sidebar.markdown("**Model:** MiniLM + KMeans")

# Apply filters
filtered = df[
    (df['theme'].isin(selected_themes)) &
    (df['sentiment_label'].isin(selected_sentiment)) &
    (df['rating'].isin(selected_ratings))
]

# ── Header ─────────────────────────────────────────────────────
st.title("🎧 Product Feedback Intelligence Tool")
st.markdown("**Spotify · Play Store Reviews · NLP-Powered PM Dashboard**")
st.markdown("---")

# ── KPI Cards ──────────────────────────────────────────────────
total        = len(filtered)
negative_pct = (filtered['sentiment_label'] == 'Negative').mean()
avg_rating   = filtered['rating'].mean()
critical     = len(backlog[backlog['Priority'] == '🔴 Critical'])
themes_count = filtered['theme'].nunique()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Reviews Analyzed",   f"{total:,}")
k2.metric("Negative Sentiment", f"{negative_pct:.1%}")
k3.metric("Avg Rating",         f"{avg_rating:.2f} ⭐")
k4.metric("Critical Themes",    critical)
k5.metric("Active Themes",      themes_count)

st.markdown("---")

# ── Section 1: Feature Backlog ─────────────────────────────────
st.subheader("📋 Prioritized Feature Backlog")

col1, col2 = st.columns([3, 2])

with col1:
    # Priority bar chart
    colors = theme_stats['priority_label'].map({
        '🔴 Critical': '#e74c3c',
        '🟡 High':     '#f39c12',
        '🟢 Monitor':  '#2ecc71'
    })

    fig_backlog = go.Figure()
    fig_backlog.add_trace(go.Bar(
        x=theme_stats['priority_score'],
        y=theme_stats['theme'],
        orientation='h',
        marker_color=colors,
        text=theme_stats['priority_label'],
        textposition='outside',
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Priority Score: %{x:.3f}<br>"
            "Reviews: %{customdata[0]}<br>"
            "Negative Rate: %{customdata[1]}<extra></extra>"
        ),
        customdata=theme_stats[['review_count', 'negative_rate']].values
    ))
    fig_backlog.update_layout(
        title='Themes Ranked by Priority Score',
        xaxis_title='Priority Score',
        height=420,
        xaxis=dict(range=[0, 1.1]),
        yaxis=dict(autorange='reversed'),
        margin=dict(l=10, r=120, t=40, b=10)
    )
    st.plotly_chart(fig_backlog, use_container_width=True)

with col2:
    # Backlog table
    st.markdown("**Full Backlog**")
    st.dataframe(
        backlog[['Rank', 'Theme', 'Reviews', 
                 'Negative Rate', 'Priority']],
        use_container_width=True,
        hide_index=True,
        height=400
    )

st.markdown("---")

# ── Section 2: Sentiment Overview ─────────────────────────────
st.subheader("💬 Sentiment Breakdown")

s1, s2 = st.columns(2)

with s1:
    # Sentiment donut
    sentiment_counts = filtered['sentiment_label'].value_counts()
    fig_donut = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        color=sentiment_counts.index,
        color_discrete_map={
            'Positive': '#2ecc71',
            'Neutral':  '#95a5a6',
            'Negative': '#e74c3c'
        },
        hole=0.45,
        title='Overall Sentiment Distribution'
    )
    fig_donut.update_layout(height=380)
    st.plotly_chart(fig_donut, use_container_width=True)

with s2:
    # Sentiment per theme stacked bar
    sent_theme = filtered.groupby(
        ['theme', 'sentiment_label']
    ).size().unstack(fill_value=0).reset_index()

    fig_sent = px.bar(
        sent_theme.melt(id_vars='theme',
                        var_name='Sentiment',
                        value_name='Count'),
        x='Count', y='theme',
        color='Sentiment',
        orientation='h',
        color_discrete_map={
            'Positive': '#2ecc71',
            'Neutral':  '#95a5a6',
            'Negative': '#e74c3c'
        },
        title='Sentiment per Theme',
        barmode='stack'
    )
    fig_sent.update_layout(
        height=380,
        yaxis=dict(autorange='reversed')
    )
    st.plotly_chart(fig_sent, use_container_width=True)

st.markdown("---")

# ── Section 3: Theme Deep Dive ─────────────────────────────────
st.subheader("🔬 Theme Deep Dive")

selected_theme = st.selectbox(
    "Select a theme to explore",
    options=sorted(df['theme'].unique())
)

theme_df = filtered[filtered['theme'] == selected_theme]

if len(theme_df) == 0:
    st.warning("No reviews match current filters for this theme.")
else:
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Reviews",          len(theme_df))
    t2.metric("Avg Rating",       f"{theme_df['rating'].mean():.2f} ⭐")
    t3.metric("Negative Rate",
              f"{(theme_df['sentiment_label']=='Negative').mean():.1%}")
    t4.metric("Avg Thumbs Up",    f"{theme_df['thumbs_up'].mean():.1f}")

    d1, d2 = st.columns(2)

    with d1:
        # Rating distribution for this theme
        fig_rat = px.histogram(
            theme_df, x='rating',
            color_discrete_sequence=['#3498db'],
            title=f'Rating Distribution — {selected_theme}',
            nbins=5
        )
        fig_rat.update_layout(height=320)
        st.plotly_chart(fig_rat, use_container_width=True)

    with d2:
        # Sentiment breakdown for this theme
        sent_counts = theme_df['sentiment_label'].value_counts()
        fig_ts = px.pie(
            values=sent_counts.values,
            names=sent_counts.index,
            color=sent_counts.index,
            color_discrete_map={
                'Positive': '#2ecc71',
                'Neutral':  '#95a5a6',
                'Negative': '#e74c3c'
            },
            title=f'Sentiment — {selected_theme}',
            hole=0.4
        )
        fig_ts.update_layout(height=320)
        st.plotly_chart(fig_ts, use_container_width=True)

    # Sample reviews for this theme
    st.markdown(f"**Sample Reviews — {selected_theme}**")

    sample_reviews = theme_df.sort_values(
        'thumbs_up', ascending=False
    )[['review', 'rating', 'sentiment_label', 
       'thumbs_up']].head(10)

    sample_reviews.columns = [
        'Review', 'Rating', 'Sentiment', 'Thumbs Up'
    ]
    st.dataframe(
        sample_reviews,
        use_container_width=True,
        hide_index=True
    )

st.markdown("---")

# ── Section 4: Export ──────────────────────────────────────────
st.subheader("⬇️ Export")

ex1, ex2 = st.columns(2)

with ex1:
    st.markdown("**Export Filtered Reviews**")
    csv_reviews = filtered[[
        'review', 'rating', 'theme',
        'sentiment_label', 'thumbs_up', 'date'
    ]].to_csv(index=False)

    st.download_button(
        label="📥 Download Filtered Reviews (CSV)",
        data=csv_reviews,
        file_name="spotify_filtered_reviews.csv",
        mime="text/csv"
    )

with ex2:
    st.markdown("**Export Feature Backlog**")
    csv_backlog = backlog.to_csv(index=False)

    st.download_button(
        label="📥 Download Feature Backlog (CSV)",
        data=csv_backlog,
        file_name="spotify_feature_backlog.csv",
        mime="text/csv"
    )

st.markdown("---")
st.caption(
    "Built with Spotify Play Store Reviews · "
    "Sentence Transformers · KMeans · Streamlit · "
    "by Gokul Raj"
)
