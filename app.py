import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import pickle
import warnings
import re
from datetime import datetime
import io
import base64

# Configure page
st.set_page_config(
    page_title="Netflix Titles Analysis Dashboard",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful UI
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #E50914, #B81D24);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        font-family: 'Arial', sans-serif;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    
    .warning-box {
        background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #ff6b35;
        margin: 1rem 0;
        color: #333333;
    }
    
    .warning-box h4 {
        color: #ff6b35;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    
    .warning-box p {
        color: #333333;
        margin: 0.5rem 0;
        font-weight: 500;
    }
    
    .warning-box ul {
        color: #333333;
        margin: 0.5rem 0;
        padding-left: 1.5rem;
    }
    
    .warning-box li {
        color: #333333;
        margin: 0.25rem 0;
    }
    
    .success-box {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin: 1rem 0;
        color: #333333;
    }
    
    .success-box h4 {
        color: #4CAF50;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    
    .success-box p {
        color: #333333;
        margin: 0.5rem 0;
        font-weight: 500;
    }
    
    /* Fix tab consistency and visibility */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background-color: #f8f9fa;
        padding: 0.5rem;
        border-radius: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 3.5rem;
        min-width: 120px;
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 6px;
        margin: 0 0.25rem;
        padding: 0.75rem 1rem;
        font-weight: 500;
        color: #333333;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #f0f0f0;
        border-color: #E50914;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #E50914;
        color: white;
        border-color: #E50914;
        box-shadow: 0 2px 4px rgba(229, 9, 20, 0.3);
    }
    
    .stTabs [aria-selected="true"]:hover {
        background-color: #B81D24;
        color: white;
    }
    
    /* Ensure text is visible */
    .stTabs [data-baseweb="tab"] span {
        color: inherit;
        font-size: 14px;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] span {
        color: white;
        font-weight: 600;
    }
    
    .plotly-chart {
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #f8f9fa;
    }
    
    /* Filter section styling */
    .filter-section {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px solid #E50914;
        margin-bottom: 1rem;
        color: #333333;
        box-shadow: 0 2px 8px rgba(229, 9, 20, 0.1);
    }
    
    .filter-section h4 {
        color: #E50914;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    
    .filter-section p {
        color: #333333;
        margin: 0.5rem 0;
        font-weight: 500;
    }
    
    .filter-section strong {
        color: #E50914;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'df' not in st.session_state:
    st.session_state.df = None

@st.cache_data
def load_data():
    """Load and preprocess the Netflix titles data"""
    try:
        df = pd.read_csv('netflix_titles.csv')
        
        # Clean the data
        df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')
        df['release_year'] = pd.to_numeric(df['release_year'], errors='coerce')
        
        # Extract duration in minutes for movies
        df['duration_minutes'] = df['duration'].apply(lambda x: 
            int(re.findall(r'\d+', str(x))[0]) if pd.notna(x) and re.findall(r'\d+', str(x)) else None)
        
        # Clean country column
        df['country'] = df['country'].fillna('Unknown')
        df['country'] = df['country'].apply(lambda x: x.split(',')[0].strip() if pd.notna(x) else 'Unknown')
        
        # Clean director column
        df['director'] = df['director'].fillna('Unknown')
        
        # Clean cast column
        df['cast'] = df['cast'].fillna('Unknown')
        
        # Clean rating column
        df['rating'] = df['rating'].fillna('Unknown')
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

def display_data_overview(df):
    """Display comprehensive data overview"""
    st.markdown("## 📊 Data Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>Total Titles</h3>
            <h2>{}</h2>
        </div>
        """.format(len(df)), unsafe_allow_html=True)
    
    with col2:
        movies_count = len(df[df['type'] == 'Movie'])
        st.markdown("""
        <div class="metric-card">
            <h3>Movies</h3>
            <h2>{}</h2>
        </div>
        """.format(movies_count), unsafe_allow_html=True)
    
    with col3:
        tv_shows_count = len(df[df['type'] == 'TV Show'])
        st.markdown("""
        <div class="metric-card">
            <h3>TV Shows</h3>
            <h2>{}</h2>
        </div>
        """.format(tv_shows_count), unsafe_allow_html=True)
    
    with col4:
        avg_year = int(df['release_year'].mean())
        st.markdown("""
        <div class="metric-card">
            <h3>Avg Release Year</h3>
            <h2>{}</h2>
        </div>
        """.format(avg_year), unsafe_allow_html=True)
    
    # Data info
    st.markdown("### Dataset Information")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Dataset Shape:**")
        st.info(f"{df.shape[0]} rows × {df.shape[1]} columns")
        
        st.markdown("**Missing Values:**")
        missing_data = df.isnull().sum()
        missing_df = pd.DataFrame({
            'Column': missing_data.index,
            'Missing Count': missing_data.values,
            'Percentage': (missing_data.values / len(df) * 100).round(2)
        })
        st.dataframe(missing_df, use_container_width=True)
    
    with col2:
        st.markdown("**Data Types:**")
        dtype_df = pd.DataFrame({
            'Column': df.dtypes.index,
            'Data Type': df.dtypes.values
        })
        st.dataframe(dtype_df, use_container_width=True)
        
        st.markdown("**Sample Data:**")
        st.dataframe(df.head(), use_container_width=True)

def create_visualizations(df):
    """Create comprehensive data visualizations"""
    st.markdown("## 📈 Data Visualizations")
    
    # Use session state dataframe if available
    if df is None and st.session_state.df is not None:
        df = st.session_state.df
    
    if df is None or len(df) == 0:
        st.error("❌ No data available for visualization. Please check if data is loaded.")
        return
    
    # Sidebar filters
    with st.sidebar:
        st.markdown("### 🔍 Filter Options")
        st.markdown("---")
        
        # Content Type Filter
        content_type = st.selectbox(
            "📺 Content Type",
            ['All', 'Movie', 'TV Show'],
            help="Filter by content type"
        )
        
        st.markdown("---")
        
        # Year Range Filter
        st.markdown("**📅 Release Year Range**")
        year_range = st.slider(
            "Select year range",
            int(df['release_year'].min()), 
            int(df['release_year'].max()),
            (int(df['release_year'].min()), int(df['release_year'].max())),
            help="Filter content by release year range"
        )
        
        st.markdown("---")
        
        # Rating Filter
        st.markdown("**⭐ Rating Filter**")
        rating_filter = st.multiselect(
            "Select ratings",
            df['rating'].unique(), 
            default=df['rating'].unique(),
            help="Filter by content ratings"
        )
        
        st.markdown("---")
        
        # Country Filter
        st.markdown("**🌍 Country Filter**")
        top_countries = df['country'].value_counts().head(20).index.tolist()
        country_filter = st.multiselect(
            "Select countries",
            top_countries,
            default=[],
            help="Filter by top 20 countries"
        )
        
        st.markdown("---")
        
        # Genre Filter
        st.markdown("**🎭 Genre Filter**")
        all_genres = []
        for genres in df['listed_in'].dropna():
            all_genres.extend([g.strip() for g in genres.split(',')])
        unique_genres = sorted(list(set(all_genres)))
        genre_filter = st.multiselect(
            "Select genres",
            unique_genres[:50],  # Limit to top 50 genres
            default=[],
            help="Filter by content genres"
        )
        
        st.markdown("---")
        
        # Apply Filters Button
        col1, col2 = st.columns(2)
        with col1:
            apply_filters = st.button("🚀 Apply Filters", type="primary")
        with col2:
            reset_filters = st.button("🔄 Reset", type="secondary")
        
        if reset_filters:
            st.session_state.filters_applied = False
            st.rerun()
    
    # Apply filters
    filtered_df = df.copy()
    
    if apply_filters or st.session_state.get('filters_applied', False):
        if content_type != 'All':
            filtered_df = filtered_df[filtered_df['type'] == content_type]
        
        filtered_df = filtered_df[
            (filtered_df['release_year'] >= year_range[0]) & 
            (filtered_df['release_year'] <= year_range[1])
        ]
        
        if rating_filter:
            filtered_df = filtered_df[filtered_df['rating'].isin(rating_filter)]
        
        if country_filter:
            filtered_df = filtered_df[filtered_df['country'].isin(country_filter)]
        
        if genre_filter:
            genre_mask = filtered_df['listed_in'].str.contains('|'.join(genre_filter), na=False)
            filtered_df = filtered_df[genre_mask]
        
        st.session_state.filters_applied = True
    else:
        # Show all data initially
        st.session_state.filters_applied = False
    
    # Display filter summary
    if st.session_state.get('filters_applied', False):
        st.markdown("""
        <div class="filter-section">
            <h4>📊 Applied Filters Summary</h4>
            <p><strong>Content Type:</strong> <span style="color: #333333;">{}</span></p>
            <p><strong>Year Range:</strong> <span style="color: #333333;">{} - {}</span></p>
            <p><strong>Ratings:</strong> <span style="color: #333333;">{}</span></p>
            <p><strong>Countries:</strong> <span style="color: #333333;">{}</span></p>
            <p><strong>Genres:</strong> <span style="color: #333333;">{}</span></p>
            <p><strong>Filtered Results:</strong> <span style="color: #333333;">{} records</span></p>
        </div>
        """.format(
            content_type,
            year_range[0], year_range[1],
            len(rating_filter) if rating_filter else "All",
            len(country_filter) if country_filter else "All",
            len(genre_filter) if genre_filter else "All",
            len(filtered_df)
        ), unsafe_allow_html=True)
    
    if len(filtered_df) == 0:
        st.markdown("""
        <div class="warning-box">
            <h4>⚠️ No Data Found</h4>
            <p>No data matches the selected filters. Please try:</p>
            <ul>
                <li>Broadening your year range</li>
                <li>Selecting more ratings</li>
                <li>Choosing different countries</li>
                <li>Selecting different genres</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        return
    
    # Visualizations
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Distribution Analysis", "🌍 Geographic Analysis", "📅 Temporal Analysis", "🎭 Content Analysis"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            # Content Type Distribution
            fig_type = px.pie(filtered_df, names='type', title='Content Type Distribution',
                            color_discrete_sequence=['#E50914', '#B81D24'])
            fig_type.update_layout(height=400)
            st.plotly_chart(fig_type, use_container_width=True)
        
        with col2:
            # Rating Distribution
            rating_counts = filtered_df['rating'].value_counts().head(10)
            fig_rating = px.bar(x=rating_counts.index, y=rating_counts.values,
                              title='Top 10 Ratings Distribution',
                              color_discrete_sequence=['#E50914'])
            fig_rating.update_layout(height=400, xaxis_title="Rating", yaxis_title="Count")
            st.plotly_chart(fig_rating, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            # Top Countries
            top_countries = filtered_df['country'].value_counts().head(15)
            fig_countries = px.bar(x=top_countries.values, y=top_countries.index,
                                 orientation='h', title='Top 15 Countries',
                                 color_discrete_sequence=['#E50914'])
            fig_countries.update_layout(height=500, xaxis_title="Count", yaxis_title="Country")
            st.plotly_chart(fig_countries, use_container_width=True)
        
        with col2:
            # World Map (simplified)
            country_counts = filtered_df['country'].value_counts()
            fig_map = px.choropleth(
                locations=country_counts.index,
                locationmode='country names',
                color=country_counts.values,
                title='Content Distribution by Country',
                color_continuous_scale='Reds'
            )
            fig_map.update_layout(height=500)
            st.plotly_chart(fig_map, use_container_width=True)
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            # Release Year Distribution
            fig_year = px.histogram(filtered_df, x='release_year', nbins=30,
                                  title='Release Year Distribution',
                                  color_discrete_sequence=['#E50914'])
            fig_year.update_layout(height=400, xaxis_title="Release Year", yaxis_title="Count")
            st.plotly_chart(fig_year, use_container_width=True)
        
        with col2:
            # Monthly Added Content
            if 'date_added' in filtered_df.columns and filtered_df['date_added'].notna().any():
                monthly_added = filtered_df['date_added'].dt.to_period('M').value_counts().sort_index()
                fig_monthly = px.line(x=monthly_added.index.astype(str), y=monthly_added.values,
                                    title='Content Added by Month',
                                    color_discrete_sequence=['#E50914'])
                fig_monthly.update_layout(height=400, xaxis_title="Month", yaxis_title="Count")
                st.plotly_chart(fig_monthly, use_container_width=True)
    
    with tab4:
        col1, col2 = st.columns(2)
        
        with col1:
            # Duration Analysis (for movies)
            if 'duration_minutes' in filtered_df.columns:
                movie_duration = filtered_df[filtered_df['type'] == 'Movie']['duration_minutes'].dropna()
                if len(movie_duration) > 0:
                    fig_duration = px.histogram(x=movie_duration, nbins=30,
                                              title='Movie Duration Distribution',
                                              color_discrete_sequence=['#E50914'])
                    fig_duration.update_layout(height=400, xaxis_title="Duration (minutes)", yaxis_title="Count")
                    st.plotly_chart(fig_duration, use_container_width=True)
        
        with col2:
            # Genre Analysis
            if 'listed_in' in filtered_df.columns:
                genres = []
                for genre_list in filtered_df['listed_in'].dropna():
                    genres.extend([g.strip() for g in genre_list.split(',')])
                
                genre_counts = pd.Series(genres).value_counts().head(15)
                fig_genres = px.bar(x=genre_counts.values, y=genre_counts.index,
                                  orientation='h', title='Top 15 Genres',
                                  color_discrete_sequence=['#E50914'])
                fig_genres.update_layout(height=500, xaxis_title="Count", yaxis_title="Genre")
                st.plotly_chart(fig_genres, use_container_width=True)

def perform_eda(df):
    """Perform Exploratory Data Analysis"""
    st.markdown("## 🔍 Exploratory Data Analysis")
    
    tab1, tab2, tab3 = st.tabs(["📋 Data Quality", "🔗 Correlation Analysis", "📊 Statistical Insights"])
    
    with tab1:
        st.markdown("### Data Quality Assessment")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Missing values heatmap
            missing_data = df.isnull().sum()
            missing_percentage = (missing_data / len(df) * 100).round(2)
            
            fig_missing = go.Figure(data=[
                go.Bar(x=missing_percentage.index, y=missing_percentage.values,
                      marker_color='#E50914')
            ])
            fig_missing.update_layout(
                title='Missing Values Percentage by Column',
                xaxis_title="Columns",
                yaxis_title="Missing Percentage (%)",
                height=400
            )
            st.plotly_chart(fig_missing, use_container_width=True)
        
        with col2:
            # Data completeness
            completeness = ((len(df) - missing_data) / len(df) * 100).round(2)
            fig_completeness = go.Figure(data=[
                go.Bar(x=completeness.index, y=completeness.values,
                      marker_color='#4CAF50')
            ])
            fig_completeness.update_layout(
                title='Data Completeness by Column',
                xaxis_title="Columns",
                yaxis_title="Completeness (%)",
                height=400
            )
            st.plotly_chart(fig_completeness, use_container_width=True)
    
    with tab2:
        st.markdown("### Correlation Analysis")
        
        # Create correlation matrix for numerical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 1:
            corr_matrix = df[numerical_cols].corr()
            
            fig_corr = px.imshow(corr_matrix,
                                title='Correlation Matrix',
                                color_continuous_scale='RdBu',
                                aspect='auto')
            fig_corr.update_layout(height=500)
            st.plotly_chart(fig_corr, use_container_width=True)
        else:
            st.info("Not enough numerical columns for correlation analysis.")
    
    with tab3:
        st.markdown("### Statistical Insights")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Numerical Summary Statistics:**")
            if 'duration_minutes' in df.columns:
                duration_stats = df[df['type'] == 'Movie']['duration_minutes'].describe()
                st.dataframe(duration_stats.to_frame(), use_container_width=True)
            
            st.markdown("**Release Year Statistics:**")
            year_stats = df['release_year'].describe()
            st.dataframe(year_stats.to_frame(), use_container_width=True)
        
        with col2:
            st.markdown("**Content Type Distribution:**")
            type_dist = df['type'].value_counts()
            st.dataframe(type_dist.to_frame(), use_container_width=True)
            
            st.markdown("**Top Ratings:**")
            rating_dist = df['rating'].value_counts().head(10)
            st.dataframe(rating_dist.to_frame(), use_container_width=True)

def statistical_analysis(df):
    """Perform statistical analysis"""
    st.markdown("## 📊 Statistical Analysis")
    
    tab1, tab2, tab3 = st.tabs(["📈 Descriptive Statistics", "🎯 Hypothesis Testing", "📊 Advanced Analytics"])
    
    with tab1:
        st.markdown("### Descriptive Statistics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Content Type Analysis:**")
            type_stats = df['type'].value_counts()
            st.dataframe(type_stats.to_frame(), use_container_width=True)
            
            # Calculate percentages
            type_percentages = (type_stats / len(df) * 100).round(2)
            st.markdown("**Percentage Distribution:**")
            st.dataframe(type_percentages.to_frame(), use_container_width=True)
        
        with col2:
            st.markdown("**Release Year Analysis:**")
            year_stats = df['release_year'].describe()
            st.dataframe(year_stats.to_frame(), use_container_width=True)
            
            # Decade analysis
            df['decade'] = (df['release_year'] // 10) * 10
            decade_counts = df['decade'].value_counts().sort_index()
            st.markdown("**Content by Decade:**")
            st.dataframe(decade_counts.to_frame(), use_container_width=True)
    
    with tab2:
        st.markdown("### Hypothesis Testing")
        
        st.markdown("**Content Type vs Release Year Analysis:**")
        
        # ANOVA test for release year differences between content types
        movies_years = df[df['type'] == 'Movie']['release_year'].dropna()
        tv_years = df[df['type'] == 'TV Show']['release_year'].dropna()
        
        if len(movies_years) > 0 and len(tv_years) > 0:
            from scipy import stats
            
            # Perform t-test
            t_stat, p_value = stats.ttest_ind(movies_years, tv_years)
            
            st.markdown(f"""
            **T-Test Results (Movies vs TV Shows Release Years):**
            - T-statistic: {t_stat:.4f}
            - P-value: {p_value:.4f}
            - Significance: {'Significant' if p_value < 0.05 else 'Not Significant'}
            """)
            
            # Box plot comparison
            fig_box = px.box(df, x='type', y='release_year',
                           title='Release Year Distribution by Content Type',
                           color_discrete_sequence=['#E50914', '#B81D24'])
            fig_box.update_layout(height=400)
            st.plotly_chart(fig_box, use_container_width=True)
    
    with tab3:
        st.markdown("### Advanced Analytics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Time series analysis
            if 'date_added' in df.columns and df['date_added'].notna().any():
                monthly_trend = df['date_added'].dt.to_period('M').value_counts().sort_index()
                
                fig_trend = px.line(x=monthly_trend.index.astype(str), y=monthly_trend.values,
                                  title='Content Addition Trend Over Time',
                                  color_discrete_sequence=['#E50914'])
                fig_trend.update_layout(height=400, xaxis_title="Month", yaxis_title="Content Added")
                st.plotly_chart(fig_trend, use_container_width=True)
        
        with col2:
            # Rating analysis
            rating_analysis = df['rating'].value_counts()
            fig_rating_analysis = px.pie(values=rating_analysis.values, names=rating_analysis.index,
                                       title='Rating Distribution',
                                       color_discrete_sequence=px.colors.qualitative.Set3)
            fig_rating_analysis.update_layout(height=400)
            st.plotly_chart(fig_rating_analysis, use_container_width=True)

def prepare_data_for_modeling(df):
    """Prepare data for machine learning models"""
    # Create features for modeling
    model_df = df.copy()
    
    # Feature engineering
    model_df['has_director'] = (model_df['director'] != 'Unknown').astype(int)
    model_df['has_cast'] = (model_df['cast'] != 'Unknown').astype(int)
    model_df['description_length'] = model_df['description'].str.len()
    model_df['title_length'] = model_df['title'].str.len()
    
    # Create genre features
    if 'listed_in' in model_df.columns:
        all_genres = []
        for genres in model_df['listed_in'].dropna():
            all_genres.extend([g.strip() for g in genres.split(',')])
        
        top_genres = pd.Series(all_genres).value_counts().head(10).index
        
        for genre in top_genres:
            model_df[f'genre_{genre.lower().replace(" ", "_")}'] = model_df['listed_in'].str.contains(genre, na=False).astype(int)
    
    # Encode categorical variables
    le_type = LabelEncoder()
    le_rating = LabelEncoder()
    
    model_df['type_encoded'] = le_type.fit_transform(model_df['type'])
    model_df['rating_encoded'] = le_rating.fit_transform(model_df['rating'])
    
    # Select features for modeling
    feature_cols = ['type_encoded', 'rating_encoded', 'release_year', 'has_director', 
                   'has_cast', 'description_length', 'title_length']
    
    # Add genre features
    genre_cols = [col for col in model_df.columns if col.startswith('genre_')]
    feature_cols.extend(genre_cols)
    
    # Add duration for movies
    if 'duration_minutes' in model_df.columns:
        feature_cols.append('duration_minutes')
        model_df['duration_minutes'] = model_df['duration_minutes'].fillna(model_df['duration_minutes'].median())
    
    # Remove rows with missing values in features
    model_df = model_df.dropna(subset=feature_cols)
    
    return model_df, feature_cols, le_type, le_rating

def train_models(df, feature_cols):
    """Train multiple machine learning models"""
    st.markdown("## 🤖 Model Application")
    
    # Prepare data
    X = df[feature_cols]
    y = df['type_encoded']  # Predict content type
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Initialize models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
    }
    
    results = {}
    
    for name, model in models.items():
        st.markdown(f"### Training {name}...")
        
        # Train model
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions': y_pred,
            'true_values': y_test
        }
        
        # Display results
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Accuracy", f"{accuracy:.3f}")
        
        with col2:
            st.metric("CV Mean", f"{cv_scores.mean():.3f}")
        
        with col3:
            st.metric("CV Std", f"{cv_scores.std():.3f}")
        
        st.markdown("---")
    
    return results, scaler

def model_interpretation(results, feature_cols):
    """Interpret model results and feature importance"""
    st.markdown("## 🔍 Model Interpretation")
    
    # Find best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
    best_model = results[best_model_name]
    
    st.markdown(f"### Best Model: {best_model_name}")
    st.markdown(f"**Accuracy:** {best_model['accuracy']:.3f}")
    st.markdown(f"**Cross-validation Score:** {best_model['cv_mean']:.3f} ± {best_model['cv_std']:.3f}")
    
    # Feature importance for tree-based models
    if hasattr(best_model['model'], 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': best_model['model'].feature_importances_
        }).sort_values('importance', ascending=False)
        
        fig_importance = px.bar(feature_importance.head(15), x='importance', y='feature',
                              orientation='h', title='Top 15 Feature Importances',
                              color_discrete_sequence=['#E50914'])
        fig_importance.update_layout(height=500, xaxis_title="Importance", yaxis_title="Feature")
        st.plotly_chart(fig_importance, use_container_width=True)
    
    # Confusion matrix
    st.markdown("### Confusion Matrix")
    cm = confusion_matrix(best_model['true_values'], best_model['predictions'])
    
    fig_cm = px.imshow(cm, text_auto=True, aspect="auto",
                       title="Confusion Matrix",
                       color_continuous_scale='Reds')
    fig_cm.update_layout(height=400)
    st.plotly_chart(fig_cm, use_container_width=True)
    
    # Classification report
    st.markdown("### Classification Report")
    report = classification_report(best_model['true_values'], best_model['predictions'], output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df, use_container_width=True)
    
    return best_model_name, best_model

def export_section(best_model_name, best_model, scaler, feature_cols):
    """Export functionality for the best model"""
    st.markdown("## 📤 Export Section")
    
    tab1, tab2, tab3 = st.tabs(["💾 Model Export", "📋 Code Export", "📊 Report Export"])
    
    with tab1:
        st.markdown("### Export Best Model")
        
        # Create model package
        model_data = {
            'model': best_model['model'],
            'scaler': scaler,
            'feature_cols': feature_cols,
            'model_name': best_model_name,
            'accuracy': best_model['accuracy'],
            'export_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Save model
        model_bytes = pickle.dumps(model_data)
        
        st.download_button(
            label="Download Best Model",
            data=model_bytes,
            file_name=f"netflix_model_{best_model_name.lower().replace(' ', '_')}.pkl",
            mime="application/octet-stream"
        )
        
        st.success("✅ Model exported successfully!")
    
    with tab2:
        st.markdown("### Export Complete Code")
        
        # Generate complete code
        code = f"""
# Netflix Titles Analysis - Complete Code
# Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

# Load your data
df = pd.read_csv('netflix_titles.csv')

# Load the trained model
with open('netflix_model_{best_model_name.lower().replace(" ", "_")}.pkl', 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
scaler = model_data['scaler']
feature_cols = model_data['feature_cols']

# Function to predict content type
def predict_content_type(data):
    # Prepare features (implement the same preprocessing as in training)
    # This is a simplified version - you'll need to implement the full preprocessing
    features = data[feature_cols]
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)
    return prediction

# Usage example
# prediction = predict_content_type(your_data)
# print(f"Predicted content type: {{'Movie' if prediction[0] == 0 else 'TV Show'}}")
"""
        
        st.code(code, language='python')
        
        st.download_button(
            label="Download Code",
            data=code,
            file_name="netflix_analysis_code.py",
            mime="text/plain"
        )
    
    with tab3:
        st.markdown("### Export Analysis Report")
        
        # Generate report
        report = f"""
# Netflix Titles Analysis Report
Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Model Performance Summary
- Best Model: {best_model_name}
- Accuracy: {best_model['accuracy']:.3f}
- Cross-validation Score: {best_model['cv_mean']:.3f} ± {best_model['cv_std']:.3f}

## Key Features Used
{chr(10).join([f"- {feature}" for feature in feature_cols])}

## Recommendations
1. The model can predict content type (Movie vs TV Show) with {best_model['accuracy']:.1%} accuracy
2. Consider using this model for content classification tasks
3. Regular retraining with new data is recommended

## Technical Details
- Feature scaling: StandardScaler
- Cross-validation: 5-fold
- Random state: 42 for reproducibility
"""
        
        st.text_area("Analysis Report", report, height=300)
        
        st.download_button(
            label="Download Report",
            data=report,
            file_name="netflix_analysis_report.txt",
            mime="text/plain"
        )

def main():
    """Main application function"""
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎬 Netflix Titles Analysis Dashboard</h1>
        <p>Comprehensive analysis and machine learning insights for Netflix content</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data first
    with st.spinner("Loading Netflix titles data..."):
        df = load_data()
    
    if df is None:
        st.error("❌ Failed to load data. Please check if 'netflix_titles.csv' exists in the current directory.")
        return
    
    # Store dataframe in session state
    st.session_state.df = df
    st.session_state.data_loaded = True
    
    # Sidebar header (after data is loaded)
    with st.sidebar:
        st.markdown("## 🎬 Netflix Analysis")
        st.markdown("---")
        
        # Dataset info
        st.markdown("### 📊 Dataset Info")
        st.metric("Total Records", f"{len(df):,}")
        st.metric("Movies", f"{len(df[df['type'] == 'Movie']):,}")
        st.metric("TV Shows", f"{len(df[df['type'] == 'TV Show']):,}")
        
        st.markdown("---")
        
        # Clear filters button
        if st.button("🗑️ Clear All Filters", type="secondary"):
            st.session_state.filters_applied = False
            st.rerun()
        
        st.markdown("---")
    
    # Main tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "📊 Data Overview", 
        "📈 Visualizations", 
        "🔍 EDA", 
        "📊 Statistics",
        "🤖 Models",
        "🔍 Interpretation",
        "📤 Export"
    ])
    
    with tab1:
        display_data_overview(df)
    
    with tab2:
        create_visualizations(df)
    
    with tab3:
        perform_eda(df)
    
    with tab4:
        statistical_analysis(df)
    
    with tab5:
        if st.button("🚀 Train Models", type="primary"):
            with st.spinner("Preparing data and training models..."):
                try:
                    model_df, feature_cols, le_type, le_rating = prepare_data_for_modeling(df)
                    
                    if len(model_df) < 100:
                        st.warning("⚠️ Insufficient data for reliable model training. Need at least 100 samples.")
                        return
                    
                    results, scaler = train_models(model_df, feature_cols)
                    st.session_state.results = results
                    st.session_state.scaler = scaler
                    st.session_state.feature_cols = feature_cols
                    st.session_state.models_trained = True
                    
                    st.success("✅ Models trained successfully!")
                    
                except Exception as e:
                    st.error(f"❌ Error training models: {str(e)}")
                    st.markdown("""
                    <div class="warning-box">
                        <strong>⚠️ Training Error:</strong><br>
                        This might be due to insufficient data or missing features. 
                        Please check your data quality and try again.
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("Click the button above to train machine learning models.")
    
    with tab6:
        if st.session_state.models_trained:
            best_model_name, best_model = model_interpretation(
                st.session_state.results, 
                st.session_state.feature_cols
            )
            st.session_state.best_model_name = best_model_name
            st.session_state.best_model = best_model
        else:
            st.info("Please train models first in the 'Models' tab.")
    
    with tab7:
        if st.session_state.models_trained:
            export_section(
                st.session_state.best_model_name,
                st.session_state.best_model,
                st.session_state.scaler,
                st.session_state.feature_cols
            )
        else:
            st.info("Please train models first to access export functionality.")

if __name__ == "__main__":
    main() 