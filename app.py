import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# -----------------------------
# PAGE SETTINGS
# -----------------------------

st.set_page_config(
    page_title="Road Safety Analytics",
    layout="wide",
)

# -----------------------------
# DESIGN TOKENS
# -----------------------------

BLUE = "#3B82F6"
BLUE_SOFT = "#E8EEF8"
YELLOW = "#EAB308"
GREEN = "#22A06B"
RED = "#E5584A"
TEXT = "#1F2937"
MUTED = "#6B7280"
GRID = "#EDF0F5"

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
})

st.markdown("""
<style>
    :root {
        --blue: #3B82F6; --blue-soft: #E8EEF8; --text: #1F2937;
        --muted: #6B7280; --line: #E8ECF2; --bg: #F3F6FB;
    }
    .stApp { background: var(--bg); color: var(--text); }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { padding: 1.2rem 2rem 2rem; max-width: 1280px; }
    h1, h2, h3, h4 { color: var(--text); font-weight: 600; }
    p, label { color: var(--text); }

    /* Sidebar */
    [data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--line); }
    .brand { font-size: 1.5rem; font-weight: 700; color: #111827; margin-bottom: 0.8rem; }
    .project-box { background: var(--blue-soft); border-radius: 6px; padding: 0.8rem 0.9rem; margin-bottom: 1.3rem; }
    .project-box b { font-size: 0.9rem; }
    .project-box div { color: var(--muted); font-size: 0.78rem; }
    .menu-title { font-weight: 600; font-size: 0.95rem; margin: 0.2rem 0 0.4rem; }
    .side-note { color: var(--muted); font-size: 0.8rem; line-height: 1.7; }

    div[data-testid="stButton"], div[data-testid="stButton"] button,
    div[data-testid="stFormSubmitButton"], div[data-testid="stFormSubmitButton"] button { width: 100%; }

    /* All primary buttons are blue */
    button[kind="primary"], button[data-testid="stBaseButton-primary"],
    button[data-testid="stBaseButton-primaryFormSubmit"] {
        background: var(--blue); border: 1px solid var(--blue); color: #FFFFFF;
        border-radius: 5px; box-shadow: none; font-weight: 500;
    }

    /* Sidebar menu shortcut buttons */
    [class*="st-key-nav_"] button {
        justify-content: flex-start; background: transparent; border: 0;
        box-shadow: none; color: #4B5563; min-height: 2.5rem;
        border-radius: 6px; padding-left: 0.8rem; font-weight: 500;
    }
    [class*="st-key-nav_"] button p { color: inherit; }
    [class*="st-key-nav_"] button:hover { background: #F3F6FB; color: #111827; }
    [class*="st-key-nav_"] button[kind="primary"],
    [class*="st-key-nav_"] button[data-testid="stBaseButton-primary"],
    [class*="st-key-nav_"] button[kind="primary"]:hover,
    [class*="st-key-nav_"] button[data-testid="stBaseButton-primary"]:hover {
        background: var(--blue-soft); color: var(--blue); border: 0; font-weight: 600;
    }

    /* Top bar */
    .topbar {
        background: #FFFFFF; border-radius: 6px; padding: 0.9rem 1.3rem;
        display: flex; justify-content: space-between; align-items: center;
        box-shadow: 0 1px 3px rgba(16,24,40,0.08); margin-bottom: 1.2rem;
    }
    .topbar-title { font-size: 1.25rem; font-weight: 650; color: #111827; }
    .topbar-sub { color: var(--muted); font-size: 0.85rem; margin-top: 0.1rem; }
    .chip { background: var(--blue-soft); color: #2F5FB3; font-size: 0.78rem; padding: 0.25rem 0.65rem; border-radius: 4px; margin-left: 0.4rem; }

    /* Cards */
    [class*="st-key-card-"] {
        background: #FFFFFF; border-radius: 6px; padding: 1.1rem 1.3rem 1.3rem;
        box-shadow: 0 1px 3px rgba(16,24,40,0.08);
    }
    .card-title {
        display: flex; justify-content: space-between; align-items: baseline;
        font-weight: 600; font-size: 0.98rem; padding-bottom: 0.7rem;
        border-bottom: 1px solid var(--line);
    }
    .card-note { font-weight: 400; color: var(--muted); font-size: 0.78rem; }
    .small-note { color: var(--muted); font-size: 0.82rem; }

    /* KPI cards */
    .kpi {
        background: #FFFFFF; border-radius: 6px; padding: 1rem 1.2rem;
        box-shadow: 0 1px 3px rgba(16,24,40,0.08); min-height: 138px;
    }
    .kpi-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.7rem; }
    .tag { background: #5B9BF0; color: #FFFFFF; font-size: 0.68rem; padding: 0.1rem 0.5rem; border-radius: 3px; }
    .kpi-value { font-size: 1.7rem; font-weight: 700; color: #111827; line-height: 1.2; }
    .kpi-label { color: var(--muted); font-size: 0.84rem; margin-top: 0.15rem; }

    /* Progress bars */
    .bar { height: 6px; background: var(--blue-soft); border-radius: 3px; overflow: hidden; width: 100%; margin-top: 0.6rem; }
    .bar > span { display: block; height: 100%; background: var(--blue); border-radius: 3px; }

    /* Tables */
    .tbl { width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-top: 0.4rem; }
    .tbl th { background: #F5F8FC; text-align: left; font-weight: 600; padding: 0.6rem 0.8rem; border-bottom: 1px solid var(--line); color: #374151; }
    .tbl td { padding: 0.7rem 0.8rem; border-bottom: 1px solid #F0F3F8; color: var(--text); }
    .rate { display: flex; align-items: center; gap: 0.6rem; }
    .rate .bar { width: 90px; margin-top: 0; }

    /* Badges */
    .badge { padding: 0.12rem 0.55rem; border-radius: 3px; font-size: 0.72rem; font-weight: 500; white-space: nowrap; }
    .b-red { background: #FDECEA; color: #C0392B; }
    .b-green { background: #E3F6EA; color: #1E8E4E; }
    .b-yellow { background: #FEF5D8; color: #9A6B00; }
    .b-blue { background: #E6EFFD; color: #2563EB; }

    /* Stat rows */
    .stat-label { color: var(--muted); font-size: 0.82rem; }
    .stat-value { font-size: 1.15rem; font-weight: 650; margin-bottom: 0.7rem; }

    div[data-testid="stForm"] { border: 0; padding: 0; }
    div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 6px; }
    .footer { color: #9CA3AF; font-size: 0.75rem; text-align: center; padding-top: 1rem; }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# HELPERS
# -----------------------------

_cards = [0]


def card(title, note=""):
    """Create a white card with a title. Use `with card(...):` to fill it."""
    _cards[0] += 1
    box = st.container(key=f"card-{_cards[0]}")
    with box:
        st.markdown(
            f'<div class="card-title"><span>{title}</span>'
            f'<span class="card-note">{note}</span></div>',
            unsafe_allow_html=True,
        )
    return box


def kpi_cards(items):
    """items: (tag, value, label, progress_percent_or_None)"""
    for col, (tag, value, label, pct) in zip(st.columns(len(items)), items):
        bar = (
            f'<div class="bar"><span style="width:{pct:.0f}%"></span></div>'
            if pct is not None else ""
        )
        col.markdown(
            f'<div class="kpi"><div class="kpi-top">'
            f'<span class="tag">{tag}</span></div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-label">{label}</div>{bar}</div>',
            unsafe_allow_html=True,
        )


def html_table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows
    )
    st.markdown(
        f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>',
        unsafe_allow_html=True,
    )


def rate_table(frame, group_col, label):
    overall = frame["Accident_Occurred"].mean() * 100
    grouped = (
        frame.groupby(group_col)["Accident_Occurred"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
    )
    rows = []
    for name, r in grouped.iterrows():
        rate = r["mean"] * 100
        badge = (
            '<span class="badge b-red">Above average</span>'
            if rate > overall
            else '<span class="badge b-green">Below average</span>'
        )
        rows.append([
            f"<b>{name}</b>",
            f"{int(r['count']):,}",
            f'<div class="rate"><div class="bar"><span style="width:{rate:.0f}%"></span></div>'
            f"<b>{rate:.1f}%</b></div>",
            badge,
        ])
    html_table([label, "Records", "Accident rate", "Compared with average"], rows)
    st.markdown(
        f'<div class="small-note" style="margin-top:0.6rem;">'
        f"Overall accident rate: {overall:.1f}%</div>",
        unsafe_allow_html=True,
    )


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def donut(percent, color, center_text, sub_text, size=3.0):
    fig, ax = plt.subplots(figsize=(size, size))
    ax.pie(
        [percent, 100 - percent],
        colors=[color, BLUE_SOFT],
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.26, "edgecolor": "white"},
    )
    ax.text(0, 0.06, center_text, ha="center", va="center",
            fontsize=18, fontweight="bold", color="#111827")
    ax.text(0, -0.2, sub_text, ha="center", va="center", fontsize=8, color=MUTED)
    ax.set_aspect("equal")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def set_page(page_name):
    st.session_state.page = page_name


# -----------------------------
# LOAD DATASET
# -----------------------------

@st.cache_data
def load_data():
    return pd.read_csv("road_safety_4000.csv")


try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "Dataset not found. Place road_safety_4000.csv in the same folder "
        "as app.py, then reload the page."
    )
    st.stop()

required_columns = [
    "Month", "Area_Type", "Road_Type",
    "Speed_Limit_kmh", "Weather", "Visibility_m",
    "Vehicle_Type", "Accident_Occurred",
]

missing_columns = [c for c in required_columns if c not in df.columns]
if missing_columns:
    st.error(f"The dataset is missing these required columns: {missing_columns}")
    st.stop()

# -----------------------------
# DATA CLEANING
# -----------------------------

data = df.copy()

data["Weather"] = data["Weather"].astype("string").str.strip().str.title()
for col in ["Visibility_m", "Speed_Limit_kmh", "Month", "Accident_Occurred"]:
    data[col] = pd.to_numeric(data[col], errors="coerce")

weather_medians = data.groupby("Weather")["Visibility_m"].median()
global_median = data["Visibility_m"].median()

data["Visibility_m"] = (
    data["Visibility_m"]
    .fillna(data["Weather"].map(weather_medians))
    .fillna(global_median)
)
data = data.dropna(subset=required_columns)

if data.empty:
    st.error("No usable records remain after data cleaning.")
    st.stop()

data["Accident_Occurred"] = data["Accident_Occurred"].astype(int)

if data["Accident_Occurred"].nunique() < 2:
    st.error("The target column must contain both classes: 0 = No Accident and 1 = Accident.")
    st.stop()

# -----------------------------
# MODEL TRAINING
# -----------------------------

categorical_features = ["Area_Type", "Road_Type", "Weather", "Vehicle_Type"]
numerical_features = ["Month", "Speed_Limit_kmh", "Visibility_m"]


@st.cache_resource
def train_model(frame):
    X = frame[categorical_features + numerical_features]
    y = frame["Accident_Occurred"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numerical", StandardScaler(), numerical_features),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100, max_depth=8,
            class_weight="balanced", random_state=42,
        )),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline, X_train, X_test, y_train, y_test


model, X_train, X_test, y_train, y_test = train_model(data)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
cm = confusion_matrix(y_test, predictions, labels=[0, 1])

# -----------------------------
# NAVIGATION
# -----------------------------

pages = {
    "Overview": "A summary of the road safety records.",
    "Dataset Inspection": "Look at the raw data, column types, and missing values.",
    "Data Cleaning": "See what was fixed before the model was trained.",
    "Model Results": "Check how well the Random Forest model performs.",
    "Prediction": "Enter road and weather details to estimate accident risk.",
}

if "page" not in st.session_state:
    st.session_state.page = "Overview"

with st.sidebar:
    st.markdown('<div class="brand">Road Safety</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="project-box"><b>Road Safety Analytics</b>'
        "<div>Data mining project</div></div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="menu-title">Dashboard Menu</div>', unsafe_allow_html=True)

    for name in pages:
        st.button(
            name,
            key=f"nav_{name}",
            on_click=set_page,
            args=(name,),
            type="primary" if st.session_state.page == name else "secondary",
        )

    st.divider()
    st.markdown('<div class="menu-title">Model information</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-note">Algorithm: Random Forest<br>'
        "Predicts: accident occurrence<br>"
        "Class 0: No accident<br>Class 1: Accident</div>",
        unsafe_allow_html=True,
    )

page = st.session_state.page

# -----------------------------
# TOP BAR
# -----------------------------

st.markdown(
    f'<div class="topbar"><div><div class="topbar-title">{page}</div>'
    f'<div class="topbar-sub">{pages[page]}</div></div>'
    f'<div><span class="chip">Random Forest</span>'
    f'<span class="chip">Target: Accident_Occurred</span></div></div>',
    unsafe_allow_html=True,
)

# -----------------------------
# OVERVIEW
# -----------------------------

if page == "Overview":

    total_records = len(df)
    total_accidents = int((df["Accident_Occurred"] == 1).sum())
    total_non_accidents = int((df["Accident_Occurred"] == 0).sum())
    accident_pct = total_accidents / total_records * 100 if total_records else 0

    kpi_cards([
        ("Records", f"{total_records:,}", "Total records", None),
        ("Accidents", f"{total_accidents:,}", "Accidents recorded", accident_pct),
        ("Safe", f"{total_non_accidents:,}", "No accident recorded", 100 - accident_pct),
        ("Columns", f"{len(df.columns)}", "Attributes in the dataset", None),
    ])

    st.write("")
    left, right = st.columns([1, 1.25])

    with left:
        with card("Accident Overview", "All records"):
            c1, c2 = st.columns([1, 1])
            with c1:
                donut(accident_pct, BLUE, f"{accident_pct:.1f}%", "accident rate")
            with c2:
                st.markdown(
                    f'<div class="stat-label">Total records</div>'
                    f'<div class="stat-value">{total_records:,}</div>'
                    f'<div class="stat-label">Accidents</div>'
                    f'<div class="stat-value">{total_accidents:,}</div>'
                    f'<div class="stat-label">No accidents</div>'
                    f'<div class="stat-value">{total_non_accidents:,}</div>',
                    unsafe_allow_html=True,
                )
                st.button(
                    "View model results", key="go_model", type="primary",
                    on_click=set_page, args=("Model Results",),
                )

    with right:
        with card("Records by Month", "Number of records"):
            month_counts = (
                pd.crosstab(data["Month"].astype(int), data["Accident_Occurred"])
                .reindex(index=range(1, 13), columns=[0, 1], fill_value=0)
            )
            labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                      "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            x = list(range(12))
            fig, ax = plt.subplots(figsize=(7, 3.1))
            ax.bar([i - 0.2 for i in x], month_counts[0], width=0.38,
                   color=BLUE, label="No accident")
            ax.bar([i + 0.2 for i in x], month_counts[1], width=0.38,
                   color=YELLOW, label="Accident")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8)
            style_axes(ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.write("")
    t1, t2 = st.columns(2)
    with t1:
        with card("Accident Rate by Road Type", "Highest first"):
            rate_table(data, "Road_Type", "Road type")
    with t2:
        with card("Accident Rate by Weather", "Highest first"):
            rate_table(data, "Weather", "Weather")

# -----------------------------
# DATASET INSPECTION
# -----------------------------

elif page == "Dataset Inspection":

    kpi_cards([
        ("Rows", f"{len(df):,}", "Records", None),
        ("Columns", f"{len(df.columns)}", "Attributes", None),
        ("Missing", f"{int(df.isnull().sum().sum()):,}", "Empty cells", None),
        ("Duplicates", f"{int(df.duplicated().sum()):,}", "Duplicate rows", None),
    ])

    st.write("")
    with card("Dataset Preview", "First 20 rows"):
        st.dataframe(df.head(20), hide_index=True)

    st.write("")
    with card("Columns", "Type and missing values for each column"):
        st.dataframe(
            pd.DataFrame({
                "Column": df.columns,
                "Data type": df.dtypes.astype(str).values,
                "Missing values": df.isnull().sum().values,
                "Unique values": df.nunique().values,
            }),
            hide_index=True,
        )

    st.write("")
    with card("Descriptive Statistics", "Count, average, minimum, maximum, and more"):
        st.dataframe(df.describe(include="all").T)

# -----------------------------
# DATA CLEANING
# -----------------------------

elif page == "Data Cleaning":

    missing_before = int(df["Visibility_m"].isnull().sum())
    missing_after = int(data["Visibility_m"].isnull().sum())
    rows_removed = len(df) - len(data)

    kpi_cards([
        ("Before", f"{missing_before:,}", "Missing visibility values", None),
        ("After", f"{missing_after:,}", "Missing visibility values", None),
        ("Duplicates", f"{int(df.duplicated().sum()):,}", "Duplicate rows found", None),
        ("Removed", f"{rows_removed:,}", "Incomplete rows removed", None),
    ])

    st.write("")
    with card("Cleaning Steps", "What was done to the data"):
        done = '<span class="badge b-green">Done</span>'
        html_table(
            ["Step", "What was done", "Status"],
            [
                ["<b>Weather labels</b>", "Removed extra spaces and standardized capitalization.", done],
                ["<b>Number columns</b>", "Converted Visibility, Speed Limit, and Month to numbers.", done],
                ["<b>Missing visibility</b>", "Filled with the median visibility of the same weather type.", done],
                ["<b>Incomplete rows</b>", "Removed rows still missing a required value.", done],
            ],
        )
        st.markdown(
            '<div class="small-note" style="margin-top:0.8rem;">Weather categories now in the data: '
            + ", ".join(sorted(data["Weather"].dropna().unique().tolist()))
            + "</div>",
            unsafe_allow_html=True,
        )

    st.write("")
    c1, c2 = st.columns(2)

    with c1:
        with card("Outlier Check", "IQR method"):
            outlier_rows = []
            for column in ["Visibility_m", "Speed_Limit_kmh"]:
                values = data[column].dropna()
                q1, q3 = values.quantile(0.25), values.quantile(0.75)
                iqr = q3 - q1
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                count = int(((values < lower) | (values > upper)).sum())
                outlier_rows.append([
                    f"<b>{column}</b>", f"{lower:.1f}", f"{upper:.1f}",
                    f'<span class="badge {"b-yellow" if count else "b-green"}">{count:,}</span>',
                ])
            html_table(["Attribute", "Lower bound", "Upper bound", "Outliers"], outlier_rows)
            st.markdown(
                '<div class="small-note" style="margin-top:0.6rem;">'
                "Outliers are values far outside the typical range.</div>",
                unsafe_allow_html=True,
            )

    with c2:
        with card("Prepared for the Model", "Train and test split"):
            n_features = model.named_steps["preprocessor"].transform(X_train).shape[1]
            html_table(
                ["Item", "Value"],
                [
                    ["Training records (80%)", f"<b>{len(X_train):,}</b>"],
                    ["Testing records (20%)", f"<b>{len(X_test):,}</b>"],
                    ["Model input features", f"<b>{n_features:,}</b>"],
                    ["Category encoding", "OneHotEncoder"],
                    ["Number scaling", "StandardScaler"],
                ],
            )

    st.write("")
    with card("Columns Not Used for Prediction"):
        html_table(
            ["Column", "Reason"],
            [
                ["<b>Record_ID</b>", "Only an identifier. It has no useful pattern."],
                ["<b>Accident_Severity</b>", "Left out because the target is Accident_Occurred, not severity."],
            ],
        )

# -----------------------------
# MODEL RESULTS
# -----------------------------

elif page == "Model Results":

    kpi_cards([
        ("Accuracy", f"{accuracy:.1%}", "Predictions that were correct", accuracy * 100),
        ("Precision", f"{precision:.1%}", "Predicted accidents that were real", precision * 100),
        ("Recall", f"{recall:.1%}", "Real accidents the model found", recall * 100),
        ("F1-score", f"{f1:.1%}", "Balance of precision and recall", f1 * 100),
    ])

    st.write("")
    left, right = st.columns(2)

    with left:
        with card("Confusion Matrix", "Rows: actual, columns: predicted"):
            fig, ax = plt.subplots(figsize=(4.6, 3.5))
            ax.imshow(cm, cmap="Blues")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["No accident", "Accident"])
            ax.set_yticklabels(["No accident", "Accident"])
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                            fontsize=15, fontweight="bold",
                            color="white" if cm[i, j] > cm.max() / 2 else "#111827")
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(length=0)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with right:
        with card("Top 10 Important Features", "What the model relied on most"):
            names = model.named_steps["preprocessor"].get_feature_names_out()
            importance_df = pd.DataFrame({
                "Feature": [n.split("__", 1)[-1].replace("_", " ") for n in names],
                "Importance": model.named_steps["classifier"].feature_importances_,
            }).sort_values("Importance", ascending=False).head(10)

            fig, ax = plt.subplots(figsize=(4.6, 3.5))
            ax.barh(importance_df["Feature"], importance_df["Importance"],
                    color=BLUE, height=0.6)
            ax.invert_yaxis()
            ax.set_xlabel("Importance")
            style_axes(ax, grid_axis="x")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.write("")
    with card("Classification Report", "Results for each class"):
        report = classification_report(
            y_test, predictions, labels=[0, 1],
            target_names=["No accident", "Accident"],
            output_dict=True, zero_division=0,
        )
        st.dataframe(pd.DataFrame(report).T.round(3))

    st.write("")
    with card("How to read these results"):
        html_table(
            ["Measure", "Plain meaning"],
            [
                ["<b>Accuracy</b>", "Out of all test records, the share the model got right."],
                ["<b>Precision</b>", "When the model says accident, how often it is correct."],
                ["<b>Recall</b>", "Out of all real accidents, how many the model caught."],
                ["<b>F1-score</b>", "One number that balances precision and recall."],
            ],
        )
        st.markdown(
            '<div class="small-note" style="margin-top:0.6rem;">'
            "Results come from the current dataset and test split, so they may differ "
            "from earlier manuscript drafts.</div>",
            unsafe_allow_html=True,
        )

# -----------------------------
# PREDICTION
# -----------------------------

elif page == "Prediction":

    form_col, result_col = st.columns([1.15, 1])

    with form_col:
        with card("Road and Weather Details", "Fill in all fields"):
            with st.form("prediction_form"):
                a, b = st.columns(2)
                with a:
                    month = st.number_input("Month (1–12)", min_value=1, max_value=12, value=6)
                    area = st.selectbox("Area type", sorted(data["Area_Type"].dropna().unique()))
                    road = st.selectbox("Road type", sorted(data["Road_Type"].dropna().unique()))
                    speed = st.number_input(
                        "Speed limit (km/h)", min_value=1.0,
                        value=float(data["Speed_Limit_kmh"].median()),
                    )
                with b:
                    weather = st.selectbox("Weather", sorted(data["Weather"].dropna().unique()))
                    visibility = st.number_input(
                        "Visibility (meters)", min_value=0.0,
                        value=float(data["Visibility_m"].median()),
                    )
                    vehicle = st.selectbox("Vehicle type", sorted(data["Vehicle_Type"].dropna().unique()))

                submitted = st.form_submit_button("Predict accident risk", type="primary")

    with result_col:
        with card("Prediction Result"):
            if not submitted:
                st.markdown(
                    '<div class="small-note" style="padding:2rem 0;">'
                    "Fill in the details and click <b>Predict accident risk</b>. "
                    "The result will appear here.</div>",
                    unsafe_allow_html=True,
                )
            else:
                new_record = pd.DataFrame([{
                    "Month": month,
                    "Area_Type": area,
                    "Road_Type": road,
                    "Speed_Limit_kmh": speed,
                    "Weather": weather,
                    "Visibility_m": visibility,
                    "Vehicle_Type": vehicle,
                }])

                result = model.predict(new_record)[0]
                probability = model.predict_proba(new_record)[0]
                accident_index = list(model.named_steps["classifier"].classes_).index(1)
                p = float(probability[accident_index])

                if p < 0.33:
                    level, color, badge = "Low", GREEN, "b-green"
                elif p < 0.66:
                    level, color, badge = "Moderate", YELLOW, "b-yellow"
                else:
                    level, color, badge = "High", RED, "b-red"

                donut(p * 100, color, f"{p:.0%}", "accident probability")

                outcome = "Accident" if result == 1 else "No accident"
                st.markdown(
                    f'<div class="stat-label">Model prediction</div>'
                    f'<div class="stat-value">{outcome}</div>'
                    f'<div class="stat-label">Estimated risk level</div>'
                    f'<div style="margin-bottom:0.7rem;"><span class="badge {badge}">{level}</span></div>',
                    unsafe_allow_html=True,
                )

    if submitted:
        st.markdown(
            '<div class="small-note" style="margin-top:0.8rem;">'
            "This is a model-based estimate for educational analysis. It is not a "
            "guarantee or a real-time road safety warning.</div>",
            unsafe_allow_html=True,
        )

# -----------------------------
# FOOTER
# -----------------------------

st.markdown(
    '<div class="footer">Road Safety Risk Classification Using Accident and Weather Records. '
    "Built with Python, Pandas, Scikit-learn, Matplotlib, and Streamlit.</div>",
    unsafe_allow_html=True,
)